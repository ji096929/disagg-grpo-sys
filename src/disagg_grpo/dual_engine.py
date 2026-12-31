# SPDX-License-Identifier: Apache-2.0
"""多进程双引擎训推分离协调器：活体 `vLLM 0.29.1.musa` V1 Rollout Pool + `FSDP2` Actor Trainer Pool。

核心架构：
- Rollout Pool：`P` 个独立进程（`spawn` 启动），每个进程在 import `torch`/`vllm` 前锁定
  `MUSA_VISIBLE_DEVICES=<gpu_id>`，独立运行 1 个 `vLLM` V1 引擎（`tensor_parallel_size=1`,
  `enforce_eager=True`, `worker_extension_cls="disagg_grpo.vllm_refit_worker.DisaggGrpoVllmWorkerExtension"`）。
- Trainer Pool：`T` 个独立进程，共同可见 `train_gpu_ids`，组建专属 PyTorch `mccl` 训练进程组并
  构建 FSDP2 Actor（`4P4T` 支持 FP32 主权重 + BF16 混合精度防 `lr=1e-6` 下溢，且支持独立 `fully_shard(embed_tokens)`）。
- 跨引擎 MCCL 权重热同步桥：Trainer Rank 0（`refit_rank=0`）与全部 `P` 个活体 `vLLM` Worker
  （`refit_rank=1..P`）并发加入同一 `StatelessProcessGroup` + `PyNcclCommunicator`（自动加载 `libmccl.so`），
  与 FSDP2 训练通信组完全物理隔离，零死锁风险。
- 内置 `--mock-smoke` / CPU 本地仿真后端，确保全部 RPC 协议、分桶零误差与训练闭环可在无 GPU 环境下完整单测。
"""

from __future__ import annotations

import contextlib
import gc
import multiprocessing as mp
import os
import shutil
import socket
import sys
import tempfile
import time
import traceback
from dataclasses import dataclass, field
from typing import Any

import torch

from .grpo_system import (
    DeviceRuntime,
    Qwen3GRPOConfig,
    Qwen3GRPOModel,
    S4000_MCCL_RECOMMENDED_ENV,
    _HFQwen3SafetensorsLoader,
)
from .varlen_packer import (
    SequenceItem,
    assign_sequences_to_ranks,
    compute_balance_metrics,
    compute_grpo_loss_packed,
    pack_rank_items_into_microbatches,
    pack_sequences,
)
from .vllm_refit_worker import (
    build_refit_bucket_plans,
    compare_canonical_digests,
    compute_canonical_weight_digest,
    dtype_to_str,
    local_to_hf_param_name,
    pack_state_dict_to_buckets,
    unpack_bucket_to_named_tensors,
)
from .weight_sync import materialize_full_tensor

try:
    from torch.distributed.tensor import DTensor
except ImportError:  # pragma: no cover
    DTensor = None  # type: ignore[assignment]


def find_free_tcp_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def ensure_src_in_pythonpath() -> str:
    """将 `src/` 目录注入 `os.environ['PYTHONPATH']`，确保 vLLM V1 衍生的 EngineCore 子进程能导入扩展类。"""
    src_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    cur = os.environ.get("PYTHONPATH", "")
    parts = [p for p in cur.split(os.pathsep) if p]
    if src_dir not in parts:
        os.environ["PYTHONPATH"] = os.pathsep.join([src_dir] + parts) if parts else src_dir
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)
    return src_dir


def _set_mccl_env_defaults() -> None:
    for k, v in S4000_MCCL_RECOMMENDED_ENV.items():
        os.environ.setdefault(k, v)
    os.environ.setdefault("MCCL_MIN_NCHANNELS", "28")


def _device_sync(device: torch.device) -> None:
    if device.type == "musa" and hasattr(torch, "musa"):
        torch.musa.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


def _device_empty_cache(device: torch.device) -> None:
    if device.type == "musa" and hasattr(torch, "musa"):
        torch.musa.empty_cache()
    elif device.type == "cuda":
        torch.cuda.empty_cache()


@contextlib.contextmanager
def _scoped_env(overrides: dict[str, str]):
    """在 `spawn` 启动子进程前临时覆写父进程环境变量，确保子进程在 `import torch_musa` 前已锁定物理 GPU。"""
    prev: dict[str, str | None] = {k: os.environ.get(k) for k in overrides}
    try:
        for k, v in overrides.items():
            os.environ[k] = str(v)
        yield
    finally:
        for k, old_v in prev.items():
            if old_v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = old_v


def _now_mono_us() -> float:
    """跨进程一致的主机单调时钟（微秒），用于对齐 Perfetto 多引擎时间轴与 Kineto Trace。"""
    return time.perf_counter_ns() / 1000.0


def _device_stream(device: torch.device) -> Any:
    if device.type == "musa" and hasattr(torch, "musa"):
        s = torch.musa.current_stream(device)
        return s if hasattr(s, "cuda_stream") else None
    if device.type == "cuda":
        return torch.cuda.current_stream(device)
    return None


class _CPUOffloadAdamW:
    """FSDP2 安全的 CPU 卸载 FP32 AdamW 优化器（释放每卡 16.38 GiB 显存，数学与 `torch.optim.AdamW` 严格等价）。

    将一阶矩 `exp_avg` 与二阶矩 `exp_avg_sq` 驻留主机内存，更新时逐参数分片流式搬运至设备端完成
    FP32 偏置修正更新并写回主机内存；兼容 `DTensor` 与普通 `Tensor`，避免 `foreach` 峰值尖峰。
    """

    def __init__(
        self,
        params: Any,
        *,
        lr: float = 1e-6,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
    ) -> None:
        self._params: list[torch.nn.Parameter] = [p for p in params if p.requires_grad]
        self.param_groups: list[dict[str, Any]] = [
            {
                "params": self._params,
                "lr": float(lr),
                "betas": (float(betas[0]), float(betas[1])),
                "eps": float(eps),
                "weight_decay": float(weight_decay),
            }
        ]
        self._state: dict[int, dict[str, Any]] = {}

    def zero_grad(self, set_to_none: bool = True) -> None:
        for p in self._params:
            if set_to_none:
                p.grad = None
            elif p.grad is not None:
                p.grad.zero_()

    @torch.no_grad()
    def step(self) -> None:
        pg = self.param_groups[0]
        lr = float(pg["lr"])
        beta1, beta2 = pg["betas"]
        eps = float(pg["eps"])
        wd = float(pg["weight_decay"])

        for idx, p in enumerate(self._params):
            if p.grad is None:
                continue
            local_p = p.to_local() if (DTensor is not None and isinstance(p, DTensor)) else p
            local_g = p.grad.to_local() if (DTensor is not None and isinstance(p.grad, DTensor)) else p.grad
            if local_p.numel() == 0 or local_g.numel() == 0:
                continue

            dev = local_p.device
            st = self._state.get(idx)
            if st is None:
                st = {
                    "step": 0,
                    "exp_avg": torch.zeros(local_p.shape, dtype=torch.float32, device="cpu"),
                    "exp_avg_sq": torch.zeros(local_p.shape, dtype=torch.float32, device="cpu"),
                }
                self._state[idx] = st

            st["step"] += 1
            step_t = st["step"]
            m_gpu = st["exp_avg"].to(device=dev)
            v_gpu = st["exp_avg_sq"].to(device=dev)
            g_fp32 = local_g.detach().float() if local_g.dtype != torch.float32 else local_g.detach()
            p_fp32 = local_p if local_p.dtype == torch.float32 else local_p.float()

            if wd != 0.0:
                p_fp32.mul_(1.0 - lr * wd)
            m_gpu.mul_(beta1).add_(g_fp32, alpha=1.0 - beta1)
            v_gpu.mul_(beta2).addcmul_(g_fp32, g_fp32, value=1.0 - beta2)

            bc1 = 1.0 - (beta1 ** step_t)
            bc2 = 1.0 - (beta2 ** step_t)
            step_size = lr / bc1
            denom = (v_gpu.sqrt() / (bc2 ** 0.5)).add_(eps)
            p_fp32.addcdiv_(m_gpu, denom, value=-step_size)

            if local_p.dtype != torch.float32:
                local_p.copy_(p_fp32.to(dtype=local_p.dtype))
            st["exp_avg"].copy_(m_gpu.cpu())
            st["exp_avg_sq"].copy_(v_gpu.cpu())
            del m_gpu, v_gpu, denom


def _clip_grad_norm_fsdp2(
    model: torch.nn.Module,
    max_norm: float,
    device: torch.device,
    train_pg: Any = None,
) -> float:
    """FSDP2 安全的全局梯度 L2 范数裁剪（全程使用 `float32` 归约，规避 MCCL `float64 MAX` 缺陷）。"""
    import torch.distributed as dist

    sq_norm = torch.zeros((), dtype=torch.float32, device=device)
    grads: list[torch.Tensor] = []
    for p in model.parameters():
        if p.grad is None:
            continue
        g = p.grad
        local_g = g.to_local() if (DTensor is not None and isinstance(g, DTensor)) else g
        if local_g.numel() > 0:
            sq_norm = sq_norm + local_g.detach().float().pow(2).sum()
            grads.append(local_g)

    if dist.is_initialized() and train_pg is not None:
        dist.all_reduce(sq_norm, op=dist.ReduceOp.SUM, group=train_pg)
    elif dist.is_initialized():
        dist.all_reduce(sq_norm, op=dist.ReduceOp.SUM)

    total_norm = float(torch.sqrt(sq_norm).item())
    if max_norm > 0.0 and total_norm > max_norm:
        scale = float(max_norm) / (total_norm + 1e-6)
        with torch.no_grad():
            for lg in grads:
                lg.mul_(scale)
    return total_norm


def _build_dual_fsdp2_model(
    cfg: Qwen3GRPOConfig,
    runtime: DeviceRuntime,
    device: torch.device,
    train_ranks: list[int],
    train_pg: Any,
    *,
    master_dtype: torch.dtype,
    compute_dtype: torch.dtype,
    activation_checkpointing: bool,
    seed: int,
    model_dir: str | None,
    requires_grad: bool = True,
) -> Qwen3GRPOModel:
    """在 Trainer 进程组上逐层构建 FSDP2 模型（支持 FP32 主权重 + BF16 混合精度与独立 `embed_tokens` 分片）。"""
    import torch.distributed as dist

    hf_loader = _HFQwen3SafetensorsLoader(model_dir) if model_dir else None

    def _init_mod(mod: torch.nn.Module, s: int, mod_prefix: str) -> None:
        mod.to_empty(device=device)
        mod.to(dtype=master_dtype)
        if hf_loader is not None:
            hf_loader.load_into_module(mod, mod_prefix, device=device, dtype=master_dtype)
            return
        gen = torch.Generator(device=device)
        gen.manual_seed(s)
        with torch.no_grad():
            for n, p in mod.named_parameters():
                if "norm" in n:
                    p.fill_(1.0)
                else:
                    p.normal_(0.0, 0.02, generator=gen)

    try:
        use_fsdp = (
            dist.is_initialized()
            and len(train_ranks) > 1
            and runtime.device_type in ("musa", "cuda")
        )
        if use_fsdp:
            from torch.distributed.device_mesh import DeviceMesh
            from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard

            mesh = DeviceMesh.from_group(
                train_pg,
                runtime.device_type,
                mesh=train_ranks,
                mesh_dim_names=("dp_shard",),
            )
            mp_policy = MixedPrecisionPolicy(
                param_dtype=compute_dtype,
                reduce_dtype=torch.float32,
            )
            with torch.device("meta"):
                model = Qwen3GRPOModel(cfg, use_activation_checkpointing=activation_checkpointing)
            for idx, layer in enumerate(model.layers):
                _init_mod(layer, seed + idx + 1, f"layers.{idx}")
                fully_shard(layer, mesh=mesh, mp_policy=mp_policy)
            _init_mod(model.embed_tokens, seed + 1000, "embed_tokens")
            fully_shard(model.embed_tokens, mesh=mesh, mp_policy=mp_policy)
            _init_mod(model.norm, seed + 1001, "norm")
            _init_mod(model.lm_head, seed + 1002, "lm_head")
            fully_shard(model, mesh=mesh, mp_policy=mp_policy)
        else:
            model = Qwen3GRPOModel(cfg, use_activation_checkpointing=activation_checkpointing).to(
                device=device, dtype=master_dtype
            )
            if hf_loader is not None:
                hf_loader.load_into_module(model, "", device=device, dtype=master_dtype)
            else:
                model.init_deterministic_weights(seed=seed)

        if not requires_grad:
            for p in model.parameters():
                p.requires_grad_(False)
            model.eval()
        return model
    finally:
        if hf_loader is not None:
            hf_loader.close()


# ---------------------------------------------------------------------------
# Rollout Worker 子进程（支持真实 vLLM V1 引擎与本地 Mock 引擎）
# ---------------------------------------------------------------------------


def _rollout_worker_main(
    worker_idx: int,
    gpu_id: int,
    backend: str,
    model_dir: str | None,
    cfg_dict: dict[str, Any],
    gpu_memory_utilization: float,
    max_model_len: int,
    seed: int,
    cmd_q: Any,
    resp_q: Any,
) -> None:
    """单个 Rollout 进程主循环：启动前绑定独立 GPU，响应调度器的生成与权重热同步指令。"""
    try:
        ensure_src_in_pythonpath()
        _set_mccl_env_defaults()

        if backend == "vllm":
            # 必须在 import torch / torch_musa / vllm 之前隔离可见 GPU！
            os.environ["MUSA_VISIBLE_DEVICES"] = str(gpu_id)
            os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)

            try:
                import torch_musa  # noqa: F401
            except ImportError:
                pass
            from vllm import LLM, SamplingParams

            t_init0 = time.perf_counter()
            # MTT S4000 (MP22) 的 C++ FlashAttention 核仅支持 page_size in (32, 64)；
            # vLLM 默认 block_size=16 会静默触发 flash_attn/vllm_interface.py 异常并回退到纯 Python 循环。
            llm = LLM(
                model=str(model_dir),
                tensor_parallel_size=1,
                dtype="bfloat16",
                enforce_eager=True,
                block_size=32,
                gpu_memory_utilization=float(gpu_memory_utilization),
                max_model_len=int(max_model_len),
                trust_remote_code=True,
                worker_extension_cls="disagg_grpo.vllm_refit_worker.DisaggGrpoVllmWorkerExtension",
            )
            init_ms = (time.perf_counter() - t_init0) * 1e3
            resp_q.put({"status": "ready", "worker_idx": worker_idx, "gpu_id": gpu_id, "init_ms": init_ms})

            while True:
                msg = cmd_q.get()
                cmd = msg["cmd"]
                if cmd == "shutdown":
                    try:
                        llm.collective_rpc("grpo_destroy_weight_sync_group")
                    except Exception:
                        pass
                    del llm
                    gc.collect()
                    if hasattr(torch, "musa") and torch.musa.is_available():
                        torch.musa.empty_cache()
                    elif torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    resp_q.put({"status": "ok", "worker_idx": worker_idx})
                    break

                if cmd == "init_refit":
                    res = llm.collective_rpc(
                        "grpo_init_weight_sync_group",
                        args=(
                            msg["master_address"],
                            int(msg["master_port"]),
                            int(msg["rank_offset"]),
                            int(msg["world_size"]),
                        ),
                    )
                    resp_q.put({"status": "ok", "worker_idx": worker_idx, "result": res[0] if res else {}})

                elif cmd == "recv_buckets":
                    t_rec0 = _now_mono_us()
                    res = llm.collective_rpc(
                        "grpo_receive_weight_buckets",
                        args=(msg["bucket_jobs"], int(msg.get("src_rank", 0))),
                    )
                    t_rec1 = _now_mono_us()
                    out_r = dict(res[0]) if res else {}
                    out_r["worker_idx"] = worker_idx
                    out_r["gpu_id"] = gpu_id
                    out_r["t_start_us"] = t_rec0
                    out_r["t_end_us"] = t_rec1
                    resp_q.put({"status": "ok", "worker_idx": worker_idx, "result": out_r})

                elif cmd == "recv_single_batch":
                    res = llm.collective_rpc(
                        "grpo_receive_single_weights_batch",
                        args=(msg["tensor_specs"], int(msg.get("src_rank", 0))),
                    )
                    resp_q.put({"status": "ok", "worker_idx": worker_idx, "result": res[0] if res else {}})

                elif cmd == "reload_disk":
                    res = llm.collective_rpc(
                        "grpo_reload_weights_from_disk",
                        args=(msg["weights_path"],),
                    )
                    resp_q.put({"status": "ok", "worker_idx": worker_idx, "result": res[0] if res else {}})

                elif cmd == "digest":
                    res = llm.collective_rpc(
                        "grpo_compute_weight_digest",
                        args=(msg.get("sample_names"), bool(msg.get("full_digest", True))),
                    )
                    resp_q.put({"status": "ok", "worker_idx": worker_idx, "result": res[0] if res else {}})

                elif cmd == "generate":
                    sp = SamplingParams(
                        temperature=float(msg.get("temperature", 0.7)),
                        top_p=float(msg.get("top_p", 0.95)),
                        max_tokens=int(msg.get("max_tokens", 512)),
                        logprobs=1,
                        stop_token_ids=msg.get("stop_token_ids") or None,
                    )
                    if "prompt_token_ids" in msg and msg["prompt_token_ids"] is not None:
                        vllm_inputs: Any = [{"prompt_token_ids": list(ids)} for ids in msg["prompt_token_ids"]]
                    else:
                        vllm_inputs = list(msg["prompts"])

                    t0 = time.perf_counter()
                    t_gen0_us = _now_mono_us()
                    outputs = llm.generate(vllm_inputs, sampling_params=sp, use_tqdm=False)
                    t_gen1_us = _now_mono_us()
                    wall_ms = (time.perf_counter() - t0) * 1e3

                    parsed: list[dict[str, Any]] = []
                    total_gen_tokens = 0
                    for out in outputs:
                        seq = out.outputs[0]
                        tok_ids = [int(x) for x in seq.token_ids]
                        total_gen_tokens += len(tok_ids)
                        lps: list[float] = []
                        raw_lps = getattr(seq, "logprobs", None) or []
                        for pos, tid in enumerate(tok_ids):
                            lp_val = -1.0
                            if pos < len(raw_lps) and raw_lps[pos]:
                                step_dict = raw_lps[pos]
                                if tid in step_dict:
                                    lp_val = float(step_dict[tid].logprob)
                                else:
                                    first_v = next(iter(step_dict.values()))
                                    lp_val = float(getattr(first_v, "logprob", -1.0))
                            lps.append(lp_val)
                        parsed.append(
                            {
                                "prompt_token_ids": [int(x) for x in (out.prompt_token_ids or [])],
                                "token_ids": tok_ids,
                                "logprobs": lps,
                                "text": str(seq.text),
                                "finish_reason": str(seq.finish_reason or ""),
                            }
                        )
                    resp_q.put(
                        {
                            "status": "ok",
                            "worker_idx": worker_idx,
                            "gpu_id": gpu_id,
                            "wall_ms": wall_ms,
                            "t_start_us": t_gen0_us,
                            "t_end_us": t_gen1_us,
                            "num_seqs": len(parsed),
                            "gen_tokens": total_gen_tokens,
                            "outputs": parsed,
                        }
                    )
                else:
                    raise ValueError(f"Rollout worker 未知指令: {cmd!r}")
            return

        # ---------------- Mock CPU 后端（用于 --mock-smoke / --cpu-smoke） ----------------
        cfg = Qwen3GRPOConfig(**cfg_dict)
        model = Qwen3GRPOModel(cfg, use_activation_checkpointing=False).to(dtype=torch.float32)
        model.init_deterministic_weights(seed=seed)
        hf_param_map = {local_to_hf_param_name(n): p for n, p in model.named_parameters()}
        resp_q.put({"status": "ready", "worker_idx": worker_idx, "gpu_id": gpu_id, "init_ms": 1.0})

        while True:
            msg = cmd_q.get()
            cmd = msg["cmd"]
            if cmd == "shutdown":
                resp_q.put({"status": "ok", "worker_idx": worker_idx})
                break

            if cmd == "init_refit":
                resp_q.put(
                    {
                        "status": "ok",
                        "worker_idx": worker_idx,
                        "result": {
                            "refit_rank": int(msg["rank_offset"]),
                            "world_size": int(msg["world_size"]),
                            "device": "cpu",
                            "platform": "mock_cpu",
                            "is_sleep_mode_available": False,
                        },
                    }
                )
            elif cmd == "mock_apply_buckets":
                t0 = time.perf_counter()
                t_rec0 = _now_mono_us()
                partial_staging: dict[str, torch.Tensor] = {}
                n_loaded = 0
                total_bytes = 0
                for buf_cpu, specs in msg["packed_buckets"]:
                    total_bytes += int(buf_cpu.numel()) * buf_cpu.element_size()
                    unpacked = unpack_bucket_to_named_tensors(buf_cpu, specs, partial_staging=partial_staging)
                    with torch.no_grad():
                        for name, tensor in unpacked:
                            if name in hf_param_map:
                                hf_param_map[name].data.copy_(tensor.to(dtype=hf_param_map[name].dtype))
                                n_loaded += 1
                t_rec1 = _now_mono_us()
                load_ms = (time.perf_counter() - t0) * 1e3
                resp_q.put(
                    {
                        "status": "ok",
                        "worker_idx": worker_idx,
                        "result": {
                            "worker_idx": worker_idx,
                            "gpu_id": gpu_id,
                            "t_start_us": t_rec0,
                            "t_end_us": t_rec1,
                            "comm_ms": 0.2 * len(msg["packed_buckets"]),
                            "load_ms": load_ms,
                            "n_tensors": n_loaded,
                            "num_buckets": len(msg["packed_buckets"]),
                            "total_bytes": total_bytes,
                        },
                    }
                )
            elif cmd == "reload_disk":
                t0 = time.perf_counter()
                sd = torch.load(msg["weights_path"], map_location="cpu", weights_only=True)
                total_bytes = 0
                with torch.no_grad():
                    for k, v in sd.items():
                        if k in hf_param_map:
                            hf_param_map[k].data.copy_(v.to(dtype=hf_param_map[k].dtype))
                            total_bytes += int(v.numel()) * v.element_size()
                ms = (time.perf_counter() - t0) * 1e3
                resp_q.put(
                    {
                        "status": "ok",
                        "worker_idx": worker_idx,
                        "result": {"io_ms": ms * 0.5, "load_ms": ms * 0.5, "n_tensors": len(sd), "total_bytes": total_bytes},
                    }
                )
            elif cmd == "digest":
                dig = compute_canonical_weight_digest(
                    [(local_to_hf_param_name(n), p) for n, p in model.named_parameters()],
                    num_heads=cfg.num_attention_heads,
                    num_kv_heads=cfg.num_key_value_heads,
                    head_dim=cfg.head_dim,
                    target_dtype=torch.bfloat16 if msg.get("as_bf16", False) else None,
                    sample_names=msg.get("sample_names"),
                    full_digest=bool(msg.get("full_digest", True)),
                )
                resp_q.put({"status": "ok", "worker_idx": worker_idx, "result": dig})
            elif cmd == "generate":
                t0 = time.perf_counter()
                t_gen0_us = _now_mono_us()
                max_toks = int(msg.get("max_tokens", 32))
                prompts = msg.get("prompts") or []
                prompt_toks_list = msg.get("prompt_token_ids")
                n_req = len(prompt_toks_list) if prompt_toks_list is not None else len(prompts)
                gold_hints = msg.get("mock_gold_answers") or []
                policy_ver = int(msg.get("policy_version", 0))
                parsed = []
                total_gen_tokens = 0
                for idx in range(n_req):
                    p_ids = (
                        list(prompt_toks_list[idx])
                        if prompt_toks_list is not None
                        else [10 + (ord(c) % max(cfg.vocab_size - 16, 8)) for c in str(prompts[idx])[:24]] or [11, 12]
                    )
                    # 随 policy_version 稳步提高格式与正确率，便于本地 CPU 冒烟验证完整链路
                    gen_len = min(max_toks, 8 + ((idx * 7 + worker_idx * 5) % max(max_toks - 6, 4)))
                    tok_ids = [10 + ((idx * 13 + t * 7 + policy_ver) % max(cfg.vocab_size - 16, 8)) for t in range(gen_len)]
                    total_gen_tokens += len(tok_ids)
                    lps = [-0.6 - 0.01 * (t % 10) for t in range(gen_len)]
                    gold = gold_hints[idx] if idx < len(gold_hints) else "42"
                    hit_correct = ((idx + policy_ver) % 3 == 0)
                    text = f"Step 1: compute carefully. Final answer: \\boxed{{{gold if hit_correct else '99999'}}}"
                    parsed.append(
                        {
                            "prompt_token_ids": p_ids,
                            "token_ids": tok_ids,
                            "logprobs": lps,
                            "text": text,
                            "finish_reason": "stop" if gen_len < max_toks else "length",
                        }
                    )
                t_gen1_us = _now_mono_us()
                wall_ms = (time.perf_counter() - t0) * 1e3 + 0.5
                resp_q.put(
                    {
                        "status": "ok",
                        "worker_idx": worker_idx,
                        "gpu_id": gpu_id,
                        "wall_ms": wall_ms,
                        "t_start_us": t_gen0_us,
                        "t_end_us": t_gen1_us,
                        "num_seqs": len(parsed),
                        "gen_tokens": total_gen_tokens,
                        "outputs": parsed,
                    }
                )
            else:
                raise ValueError(f"Mock Rollout worker 未知指令: {cmd!r}")
    except Exception:
        resp_q.put({"status": "error", "worker_idx": worker_idx, "traceback": traceback.format_exc()})


# ---------------------------------------------------------------------------
# FSDP2 Trainer 子进程（支持多卡 MUSA/CUDA FSDP2 与单进程 CPU Mock）
# ---------------------------------------------------------------------------


def _trainer_worker_main(
    trainer_rank: int,
    trainer_world_size: int,
    train_gpu_ids: list[int],
    train_master_port: int,
    backend: str,
    model_dir: str | None,
    cfg_dict: dict[str, Any],
    master_dtype_mode: str,
    lr: float,
    use_ref_model: bool,
    activation_checkpointing: bool,
    seed: int,
    cmd_q: Any,
    resp_q: Any,
) -> None:
    """FSDP2 Actor Trainer 进程主循环（Trainer Rank 0 同时承担跨引擎 MCCL 广播源）。"""
    import torch.distributed as dist

    pynccl_comm = None
    stateless_pg = None
    try:
        ensure_src_in_pythonpath()
        _set_mccl_env_defaults()

        if backend != "mock":
            os.environ["MUSA_VISIBLE_DEVICES"] = ",".join(str(g) for g in train_gpu_ids)
            os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(str(g) for g in train_gpu_ids)
            os.environ["MASTER_ADDR"] = "127.0.0.1"
            os.environ["MASTER_PORT"] = str(train_master_port)
            os.environ["RANK"] = str(trainer_rank)
            os.environ["WORLD_SIZE"] = str(trainer_world_size)
            os.environ["LOCAL_RANK"] = str(trainer_rank)
            try:
                import torch_musa  # noqa: F401
            except ImportError:
                pass
            runtime = DeviceRuntime()
        else:
            runtime = DeviceRuntime("cpu")

        if trainer_world_size > 1 and backend != "mock":
            runtime.set_device(trainer_rank)
            dist.init_process_group(
                backend=runtime.backend_name,
                rank=trainer_rank,
                world_size=trainer_world_size,
            )
            device = runtime.device(trainer_rank)
            train_pg = dist.group.WORLD
        else:
            runtime.set_device(0)
            device = runtime.device(0)
            train_pg = None

        cfg = Qwen3GRPOConfig(**cfg_dict)
        if runtime.device_type in ("musa", "cuda"):
            compute_dtype = torch.bfloat16
            if master_dtype_mode == "fp32":
                master_dtype = torch.float32
            elif master_dtype_mode == "bf16":
                master_dtype = torch.bfloat16
            else:
                # auto: >=4 张训练卡用 FP32 主权重避免 lr=1e-6 BF16 ULP 下溢；2 卡受 48 GiB 约束用 BF16
                master_dtype = torch.float32 if trainer_world_size >= 4 else torch.bfloat16
            refit_dtype = torch.bfloat16
        else:
            compute_dtype = torch.float32
            master_dtype = torch.float32
            refit_dtype = torch.float32

        t_init0 = time.perf_counter()
        actor = _build_dual_fsdp2_model(
            cfg,
            runtime,
            device,
            list(range(trainer_world_size)),
            train_pg,
            master_dtype=master_dtype,
            compute_dtype=compute_dtype,
            activation_checkpointing=activation_checkpointing,
            seed=seed,
            model_dir=model_dir,
            requires_grad=True,
        )
        ref_model = None
        if use_ref_model and (trainer_world_size >= 4 or runtime.device_type == "cpu"):
            ref_model = _build_dual_fsdp2_model(
                cfg,
                runtime,
                device,
                list(range(trainer_world_size)),
                train_pg,
                master_dtype=compute_dtype,
                compute_dtype=compute_dtype,
                activation_checkpointing=False,
                seed=seed,
                model_dir=model_dir,
                requires_grad=False,
            )

        if runtime.device_type in ("musa", "cuda"):
            # 48 GiB S4000 上采用流式 CPU 卸载 FP32 AdamW：释放每卡 16.38 GiB 优化器状态显存，
            # 保留完整 FP32 主权重 + 活体 ref_model 零 OOM 运行 40 步长尾 GRPO。
            optimizer: Any = _CPUOffloadAdamW(
                actor.parameters(), lr=float(lr), betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01
            )
        else:
            optimizer = torch.optim.AdamW(
                actor.parameters(), lr=float(lr), betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01
            )
        init_ms = (time.perf_counter() - t_init0) * 1e3

        # 确定性参数列表与 HF 规范名映射
        named_param_list = list(actor.named_parameters())
        hf_metas = [
            (local_to_hf_param_name(n), tuple(int(d) for d in p.shape), refit_dtype)
            for n, p in named_param_list
        ]
        send_buf_single: torch.Tensor | None = None
        my_gpu_id = int(train_gpu_ids[trainer_rank]) if trainer_rank < len(train_gpu_ids) else int(trainer_rank)
        active_profiler: Any = None
        profiler_used = False

        if dist.is_initialized():
            dist.barrier()
        resp_q.put(
            {
                "status": "ready",
                "trainer_rank": trainer_rank,
                "gpu_id": my_gpu_id,
                "device": str(device),
                "master_dtype": dtype_to_str(master_dtype),
                "refit_dtype": dtype_to_str(refit_dtype),
                "has_ref_model": ref_model is not None,
                "init_ms": init_ms,
                "num_params": len(named_param_list),
            }
        )

        while True:
            msg = cmd_q.get()
            cmd = msg["cmd"]
            if cmd == "shutdown":
                if active_profiler is not None:
                    try:
                        active_profiler.__exit__(None, None, None)
                    except Exception:
                        pass
                    active_profiler = None
                send_buf_single = None
                if pynccl_comm is not None:
                    del pynccl_comm
                    pynccl_comm = None
                if stateless_pg is not None:
                    del stateless_pg
                    stateless_pg = None
                if dist.is_initialized():
                    dist.barrier()
                    dist.destroy_process_group()
                resp_q.put({"status": "ok", "trainer_rank": trainer_rank})
                # torch_musa 2.11 Kineto 析构在进程正常退出阶段可能挂起：刷新队列后安全快速退出
                if profiler_used and runtime.device_type == "musa":
                    try:
                        resp_q.close()
                        resp_q.join_thread()
                    except Exception:
                        pass
                    sys.stdout.flush()
                    sys.stderr.flush()
                    os._exit(0)
                break

            if cmd == "start_profiler":
                _device_sync(device)
                prof_info: dict[str, Any] = {
                    "trainer_rank": trainer_rank,
                    "gpu_id": my_gpu_id,
                    "active": False,
                    "anchor_mono_us": _now_mono_us(),
                    "activities": [],
                }
                if trainer_rank == 0:
                    if active_profiler is not None:
                        try:
                            active_profiler.__exit__(None, None, None)
                        except Exception:
                            pass
                    acts = runtime.profiler_activities()
                    active_profiler = torch.profiler.profile(
                        activities=acts,
                        record_shapes=bool(msg.get("record_shapes", True)),
                        profile_memory=False,
                        with_stack=False,
                    )
                    active_profiler.__enter__()
                    profiler_used = True
                    anchor_mono_us = _now_mono_us()
                    with torch.profiler.record_function("__disagg_grpo_clock_anchor__"):
                        _ = torch.ones(4, dtype=torch.float32).sum()
                    prof_info["active"] = True
                    prof_info["anchor_mono_us"] = anchor_mono_us
                    prof_info["activities"] = [str(a) for a in acts]
                if dist.is_initialized():
                    dist.barrier()
                resp_q.put({"status": "ok", "trainer_rank": trainer_rank, "result": prof_info})
                continue

            if cmd == "stop_profiler":
                _device_sync(device)
                stop_info: dict[str, Any] = {
                    "trainer_rank": trainer_rank,
                    "gpu_id": my_gpu_id,
                    "exported": False,
                    "raw_trace_path": None,
                    "stop_mono_us": _now_mono_us(),
                }
                if trainer_rank == 0 and active_profiler is not None:
                    raw_trace_path = str(msg["raw_trace_path"])
                    raw_dir = os.path.dirname(raw_trace_path)
                    if raw_dir:
                        os.makedirs(raw_dir, exist_ok=True)
                    active_profiler.__exit__(None, None, None)
                    active_profiler.export_chrome_trace(raw_trace_path)
                    active_profiler = None
                    stop_info["exported"] = True
                    stop_info["raw_trace_path"] = raw_trace_path
                    stop_info["stop_mono_us"] = _now_mono_us()
                if dist.is_initialized():
                    dist.barrier()
                resp_q.put({"status": "ok", "trainer_rank": trainer_rank, "result": stop_info})
                continue

            if cmd == "init_refit":
                info: dict[str, Any] = {"refit_rank": 0}
                if trainer_rank == 0 and backend != "mock":
                    from vllm.distributed.device_communicators.pynccl import PyNcclCommunicator
                    from vllm.distributed.utils import StatelessProcessGroup

                    stateless_pg = StatelessProcessGroup.create(
                        host=str(msg["master_address"]),
                        port=int(msg["master_port"]),
                        rank=0,
                        world_size=int(msg["world_size"]),
                    )
                    pynccl_comm = PyNcclCommunicator(stateless_pg, device=device)
                    info["world_size"] = int(msg["world_size"])
                    info["device"] = str(device)
                if dist.is_initialized():
                    dist.barrier()
                resp_q.put({"status": "ok", "trainer_rank": trainer_rank, "result": info})

            elif cmd == "get_refit_plans":
                bucket_mb = float(msg["bucket_mb"])
                plans = build_refit_bucket_plans(hf_metas, bucket_mb=bucket_mb)
                bucket_jobs = [(list(pl.param_specs), pl.bucket_numel, pl.dtype_str) for pl in plans]
                tensor_specs = [(name, list(shape), dtype_to_str(dt)) for name, shape, dt in hf_metas]
                resp_q.put(
                    {
                        "status": "ok",
                        "trainer_rank": trainer_rank,
                        "bucket_jobs": bucket_jobs,
                        "tensor_specs": tensor_specs,
                    }
                )

            elif cmd == "actor_digest":
                sample_names = msg.get("sample_names")
                full_digest = bool(msg.get("full_digest", True))
                # 全部训练卡同步执行 FSDP2 full_tensor；仅 Rank 0 逐参数卸载至 CPU 计算规范指纹，
                # 杜绝 399 个完整参数同时驻留 GPU（+16 GiB）引发 OOM！
                if trainer_rank == 0:
                    def _iter_hf_full() -> Any:
                        for local_n, p in named_param_list:
                            raw_full = materialize_full_tensor(p)
                            cpu_t = raw_full.to(dtype=refit_dtype).contiguous().cpu()
                            del raw_full
                            yield (local_to_hf_param_name(local_n), cpu_t)

                    dig = compute_canonical_weight_digest(
                        _iter_hf_full(),
                        num_heads=cfg.num_attention_heads,
                        num_kv_heads=cfg.num_key_value_heads,
                        head_dim=cfg.head_dim,
                        sample_names=sample_names,
                        full_digest=full_digest,
                    )
                else:
                    for _, p in named_param_list:
                        raw_full = materialize_full_tensor(p)
                        del raw_full
                    dig = {}
                _device_empty_cache(device)
                if dist.is_initialized():
                    dist.barrier()
                resp_q.put({"status": "ok", "trainer_rank": trainer_rank, "result": dig})

            elif cmd == "refit_bucketed":
                bucket_mb = float(msg["bucket_mb"])
                plans = build_refit_bucket_plans(hf_metas, bucket_mb=bucket_mb)
                local_map = {local_to_hf_param_name(n): p for n, p in named_param_list}
                _device_sync(device)
                t_start = time.perf_counter()
                t_refit0_us = _now_mono_us()
                pack_ms = 0.0
                comm_ms = 0.0
                total_bytes = 0
                peak_staging_bytes = 0
                bucket_spans: list[dict[str, Any]] = []
                max_bucket_numel = max((pl.bucket_numel for pl in plans), default=0)
                if trainer_rank == 0 and max_bucket_numel > 0:
                    if (
                        send_buf_single is None
                        or send_buf_single.dtype != refit_dtype
                        or send_buf_single.device != device
                        or int(send_buf_single.numel()) < max_bucket_numel
                    ):
                        send_buf_single = None
                        _device_empty_cache(device)
                        send_buf_single = torch.empty(max_bucket_numel, dtype=refit_dtype, device=device)
                    peak_staging_bytes = max_bucket_numel * send_buf_single.element_size()

                # 全训练卡严格对称追踪已聚合的超大张量，杜绝 FSDP2 AllGather 不对称死锁！
                materialized_seen: set[str] = set()
                mat_cache: dict[str, torch.Tensor] = {}
                mock_packed_out: list[tuple[torch.Tensor, list[Any]]] = []
                stream = _device_stream(device)

                with torch.profiler.record_function("mccl_refit_bucketed_total"):
                    for b_idx, pl in enumerate(plans):
                        tp0 = time.perf_counter()
                        tp_us0 = _now_mono_us()
                        buf = send_buf_single[: pl.bucket_numel] if (trainer_rank == 0 and send_buf_single is not None) else None

                        with torch.profiler.record_function("mccl_refit_bucket_pack"):
                            for spec in pl.param_specs:
                                hf_name = spec[0]
                                is_partial_spec = (len(spec) == 7)
                                is_final_chunk = (not is_partial_spec) or bool(spec[6])

                                if hf_name not in materialized_seen:
                                    raw_full = materialize_full_tensor(local_map[hf_name])
                                    full_t = raw_full.to(dtype=refit_dtype).contiguous() if trainer_rank == 0 else None
                                    del raw_full
                                    if is_partial_spec and not is_final_chunk:
                                        materialized_seen.add(hf_name)
                                        if trainer_rank == 0 and full_t is not None:
                                            mat_cache[hf_name] = full_t
                                else:
                                    full_t = mat_cache.get(hf_name) if trainer_rank == 0 else None

                                if trainer_rank == 0 and buf is not None and full_t is not None:
                                    flat = full_t.reshape(-1)
                                    if not is_partial_spec:
                                        _, _, off, numel = spec
                                        buf[off : off + numel].copy_(flat)
                                    else:
                                        _, _, off, chunk_n, p_start, p_end, _ = spec
                                        buf[off : off + chunk_n].copy_(flat[p_start:p_end])

                                if is_partial_spec and is_final_chunk:
                                    materialized_seen.discard(hf_name)
                                    mat_cache.pop(hf_name, None)

                            _device_sync(device)
                        tp_us1 = _now_mono_us()
                        pack_ms += (time.perf_counter() - tp0) * 1e3

                        tc0 = time.perf_counter()
                        tc_us0 = _now_mono_us()
                        bucket_bytes = 0
                        with torch.profiler.record_function("mccl_refit_bucket_broadcast"):
                            if trainer_rank == 0 and buf is not None:
                                bucket_bytes = int(buf.numel()) * buf.element_size()
                                total_bytes += bucket_bytes
                                if backend != "mock":
                                    assert pynccl_comm is not None
                                    if stream is not None:
                                        pynccl_comm.broadcast(buf, src=0, stream=stream)
                                    else:
                                        pynccl_comm.broadcast(buf, src=0)
                                    _device_sync(device)
                                else:
                                    mock_packed_out.append((buf.detach().cpu().clone(), list(pl.param_specs)))
                        tc_us1 = _now_mono_us()
                        comm_ms += (time.perf_counter() - tc0) * 1e3

                        if trainer_rank == 0:
                            bucket_spans.append(
                                {
                                    "bucket_idx": b_idx,
                                    "pack_start_us": tp_us0,
                                    "pack_end_us": tp_us1,
                                    "comm_start_us": tc_us0,
                                    "comm_end_us": tc_us1,
                                    "bucket_bytes": bucket_bytes,
                                    "num_params": len(pl.param_specs),
                                }
                            )

                materialized_seen.clear()
                mat_cache.clear()
                if dist.is_initialized():
                    dist.barrier()
                t_refit1_us = _now_mono_us()
                total_ms = (time.perf_counter() - t_start) * 1e3
                resp_q.put(
                    {
                        "status": "ok",
                        "trainer_rank": trainer_rank,
                        "result": {
                            "trainer_rank": trainer_rank,
                            "gpu_id": my_gpu_id,
                            "t_start_us": t_refit0_us,
                            "t_end_us": t_refit1_us,
                            "pack_ms": pack_ms,
                            "comm_ms": comm_ms,
                            "total_ms": total_ms,
                            "total_bytes": total_bytes,
                            "num_buckets": len(plans),
                            "peak_staging_mb": peak_staging_bytes / (1024.0 * 1024.0),
                            "bucket_spans": bucket_spans if trainer_rank == 0 else None,
                            "mock_packed_buckets": mock_packed_out if backend == "mock" else None,
                        },
                    }
                )

            elif cmd == "refit_per_tensor":
                _device_sync(device)
                t_start = time.perf_counter()
                pack_ms = 0.0
                comm_ms = 0.0
                total_bytes = 0
                peak_staging_bytes = 0
                stream = _device_stream(device)

                for local_n, p in named_param_list:
                    tp0 = time.perf_counter()
                    raw_full = materialize_full_tensor(p)
                    t_send = raw_full.to(dtype=refit_dtype).contiguous() if trainer_rank == 0 else None
                    del raw_full
                    _device_sync(device)
                    pack_ms += (time.perf_counter() - tp0) * 1e3

                    tc0 = time.perf_counter()
                    if trainer_rank == 0 and t_send is not None:
                        nb = int(t_send.numel()) * t_send.element_size()
                        total_bytes += nb
                        peak_staging_bytes = max(peak_staging_bytes, nb)
                        if backend != "mock":
                            assert pynccl_comm is not None
                            if stream is not None:
                                pynccl_comm.broadcast(t_send, src=0, stream=stream)
                            else:
                                pynccl_comm.broadcast(t_send, src=0)
                            _device_sync(device)
                    comm_ms += (time.perf_counter() - tc0) * 1e3

                if dist.is_initialized():
                    dist.barrier()
                total_ms = (time.perf_counter() - t_start) * 1e3
                resp_q.put(
                    {
                        "status": "ok",
                        "trainer_rank": trainer_rank,
                        "result": {
                            "pack_ms": pack_ms,
                            "comm_ms": comm_ms,
                            "total_ms": total_ms,
                            "total_bytes": total_bytes,
                            "num_buckets": len(named_param_list),
                            "peak_staging_mb": peak_staging_bytes / (1024.0 * 1024.0),
                        },
                    }
                )

            elif cmd == "refit_disk":
                weights_path = str(msg["weights_path"])
                _device_sync(device)
                t_start = time.perf_counter()
                cpu_state: dict[str, torch.Tensor] = {}
                total_bytes = 0
                for local_n, p in named_param_list:
                    raw_full = materialize_full_tensor(p)
                    if trainer_rank == 0:
                        t_cpu = raw_full.to(dtype=refit_dtype).contiguous().cpu()
                        cpu_state[local_to_hf_param_name(local_n)] = t_cpu
                        total_bytes += int(t_cpu.numel()) * t_cpu.element_size()
                    del raw_full

                save_ms = 0.0
                if trainer_rank == 0:
                    ts0 = time.perf_counter()
                    os.makedirs(os.path.dirname(weights_path), exist_ok=True)
                    if weights_path.endswith(".safetensors"):
                        from safetensors.torch import save_file

                        save_file(cpu_state, weights_path)
                    else:
                        torch.save(cpu_state, weights_path)
                    save_ms = (time.perf_counter() - ts0) * 1e3
                cpu_state.clear()
                if dist.is_initialized():
                    dist.barrier()
                total_ms = (time.perf_counter() - t_start) * 1e3
                resp_q.put(
                    {
                        "status": "ok",
                        "trainer_rank": trainer_rank,
                        "result": {
                            "save_ms": save_ms,
                            "total_ms": total_ms,
                            "total_bytes": total_bytes,
                            "weights_path": weights_path,
                            "peak_staging_mb": total_bytes / (1024.0 * 1024.0),
                        },
                    }
                )

            elif cmd == "train_step":
                raw_items = msg["items"]
                pack_strategy = str(msg.get("pack_strategy", "hybrid_cost"))
                alpha = msg.get("alpha")
                beta = msg.get("beta")
                clip_eps = float(msg.get("clip_eps", 0.2))
                beta_kl = float(msg.get("beta_kl", 0.01))
                grad_clip = float(msg.get("grad_clip", 1.0))
                max_tokens_per_pack = int(msg.get("max_tokens_per_pack", 6144))
                override_lr = msg.get("override_lr")
                saved_lrs = [float(pg_opt["lr"]) for pg_opt in optimizer.param_groups]
                if override_lr is not None:
                    for pg_opt in optimizer.param_groups:
                        pg_opt["lr"] = float(override_lr)

                seq_items: list[SequenceItem] = []
                for idx, it in enumerate(raw_items):
                    p_ids = list(it["prompt_ids"])
                    r_ids = list(it["response_ids"])
                    if not p_ids or not r_ids:
                        continue
                    old_lps = it.get("old_log_probs")
                    seq_items.append(
                        SequenceItem(
                            sample_id=int(it.get("sample_id", idx)),
                            group_id=int(it.get("group_id", 0)),
                            input_ids=torch.tensor(p_ids + r_ids, dtype=torch.long),
                            prompt_len=len(p_ids),
                            response_len=len(r_ids),
                            advantage=float(it["advantage"]),
                            old_log_probs=torch.tensor(old_lps, dtype=torch.float32) if old_lps is not None else None,
                            ref_log_probs=None,
                        )
                    )

                assignments = assign_sequences_to_ranks(
                    seq_items,
                    num_ranks=trainer_world_size,
                    strategy=pack_strategy,  # type: ignore[arg-type]
                    alpha=alpha,
                    beta=beta,
                )
                bal = compute_balance_metrics(assignments, strategy=pack_strategy)
                my_items = assignments[trainer_rank]
                microbatches = (
                    pack_rank_items_into_microbatches(my_items, max_tokens_per_pack=max_tokens_per_pack)
                    if my_items
                    else []
                )
                # 对齐各卡 microbatch 数量，保证 FSDP2 反向 AllGather/ReduceScatter 次数严格一致！
                n_mb_t = torch.tensor([len(microbatches)], dtype=torch.int32, device=device)
                if dist.is_initialized():
                    dist.all_reduce(n_mb_t, op=dist.ReduceOp.MAX)
                max_mb = max(int(n_mb_t.item()), 1)

                runtime.reset_peak_memory(device)
                actor.train()
                optimizer.zero_grad(set_to_none=True)
                _device_sync(device)
                t0 = time.perf_counter()
                t_train0_us = _now_mono_us()

                loss_acc = 0.0
                pg_acc = 0.0
                kl_acc = 0.0
                clip_acc = 0.0
                valid_mb = 0
                local_max_is_ratio = 1.0
                local_p99_weighted = 0.0
                local_is_capped_tokens = 0.0
                local_valid_tokens = 0.0
                raw_is_clip = msg.get("is_clip_max", 2.0)
                is_clip_max: float | None = None if raw_is_clip is None else float(raw_is_clip)

                with torch.profiler.record_function("fsdp2_grpo_train_step"):
                    fwd_bwd_start_us = _now_mono_us()
                    for mb_idx in range(max_mb):
                        with torch.profiler.record_function("fsdp2_microbatch_fwd_bwd"):
                            if mb_idx < len(microbatches) and microbatches[mb_idx]:
                                packed = pack_sequences(microbatches[mb_idx], device=device)
                                if ref_model is not None:
                                    with torch.no_grad():
                                        ref_lp = ref_model.compute_packed_log_probs(packed, varlen_backend="per_seq")
                                    packed.ref_log_probs = torch.where(
                                        packed.loss_mask, ref_lp.float(), torch.zeros_like(ref_lp.float())
                                    )
                                else:
                                    # 无独立参考模型时，以 old_log_probs 作锚点防单步策略剧烈漂移
                                    packed.ref_log_probs = packed.old_log_probs.clone()

                                pol_lp = actor.compute_packed_log_probs(packed, varlen_backend="per_seq")
                                # 若未提供外部行为对数概率，退化为在轨 detach
                                if not any(it.old_log_probs is not None for it in microbatches[mb_idx]):
                                    packed.old_log_probs = torch.where(
                                        packed.loss_mask, pol_lp.detach().float(), torch.zeros_like(pol_lp.float())
                                    )

                                # Off-Policy IS Clip：在标准 PPO-clip [1-eps, 1+eps] 外按 is_clip_max (>0) 截断极端离策略权重比
                                loss_mb, stats = compute_grpo_loss_packed(
                                    pol_lp,
                                    packed,
                                    clip_eps_low=clip_eps,
                                    clip_eps_high=clip_eps,
                                    beta_kl=beta_kl,
                                    reduction="token_mean",
                                    is_clip_max=is_clip_max,
                                )
                                scaled_loss = loss_mb / float(max(len(microbatches), 1))
                                scaled_loss.backward()
                                loss_acc += float(stats["loss"])
                                pg_acc += float(stats["pg_loss"])
                                kl_acc += float(stats["kl"])
                                clip_acc += float(stats["clip_fraction"])
                                mb_toks = float(stats["valid_response_tokens"])
                                local_max_is_ratio = max(local_max_is_ratio, float(stats["max_is_ratio"]))
                                local_p99_weighted += float(stats["p99_is_ratio"]) * mb_toks
                                local_is_capped_tokens += float(stats["is_capped_frac"]) * mb_toks
                                local_valid_tokens += mb_toks
                                valid_mb += 1
                            else:
                                # 空槽位虚拟零梯度前反传：必须与 if 分支按完全一致顺序调用 ref_model 与 actor，
                                # 确保 FSDP2 各卡的 AllGather / ReduceScatter 集合通信严格对齐不发生错位碰撞！
                                dummy_item = SequenceItem(
                                    sample_id=-1,
                                    group_id=-1,
                                    input_ids=torch.tensor([1, 2, 3, 4], dtype=torch.long),
                                    prompt_len=2,
                                    response_len=2,
                                    advantage=0.0,
                                )
                                dummy_packed = pack_sequences([dummy_item], device=device)
                                if ref_model is not None:
                                    with torch.no_grad():
                                        _ = ref_model.compute_packed_log_probs(dummy_packed, varlen_backend="per_seq")
                                dummy_lp = actor.compute_packed_log_probs(dummy_packed, varlen_backend="per_seq")
                                (dummy_lp.float().sum() * 0.0).backward()
                    _device_sync(device)
                    fwd_bwd_end_us = _now_mono_us()

                    grad_clip_start_us = _now_mono_us()
                    with torch.profiler.record_function("fsdp2_grad_clip"):
                        grad_norm = _clip_grad_norm_fsdp2(actor, max_norm=grad_clip, device=device, train_pg=train_pg)
                    _device_sync(device)
                    grad_clip_end_us = _now_mono_us()

                    opt_start_us = _now_mono_us()
                    with torch.profiler.record_function("cpu_offload_adamw_step"):
                        optimizer.step()
                        optimizer.zero_grad(set_to_none=True)
                    if override_lr is not None:
                        for pg_opt, old_lr in zip(optimizer.param_groups, saved_lrs):
                            pg_opt["lr"] = old_lr
                    _device_sync(device)
                    opt_end_us = _now_mono_us()

                t_train1_us = _now_mono_us()
                train_ms = (time.perf_counter() - t0) * 1e3
                peak_gb = runtime.peak_memory_gb(device)
                _device_empty_cache(device)

                # 汇总统计量（float32 归约，规避 MCCL float64 缺陷）
                denom = float(max(valid_mb, 1))
                stat_vec = torch.tensor(
                    [loss_acc / denom, pg_acc / denom, kl_acc / denom, clip_acc / denom, float(valid_mb > 0)],
                    dtype=torch.float32,
                    device=device,
                )
                if dist.is_initialized():
                    dist.all_reduce(stat_vec, op=dist.ReduceOp.SUM)
                active_ranks = max(float(stat_vec[4].item()), 1.0)
                local_p99_is_ratio = (local_p99_weighted / local_valid_tokens) if local_valid_tokens > 0.0 else 1.0
                resp_q.put(
                    {
                        "status": "ok",
                        "trainer_rank": trainer_rank,
                        "result": {
                            "trainer_rank": trainer_rank,
                            "gpu_id": my_gpu_id,
                            "train_ms": train_ms,
                            "loss": float(stat_vec[0].item()) / active_ranks,
                            "pg_loss": float(stat_vec[1].item()) / active_ranks,
                            "kl_div": float(stat_vec[2].item()) / active_ranks,
                            "clip_frac": float(stat_vec[3].item()) / active_ranks,
                            "grad_norm": grad_norm,
                            "local_max_is_ratio": local_max_is_ratio,
                            "local_p99_is_ratio": local_p99_is_ratio,
                            "local_is_capped_tokens": local_is_capped_tokens,
                            "local_valid_tokens": local_valid_tokens,
                            "l2_imbalance_ratio": bal.l2_imbalance_ratio,
                            "token_imbalance_ratio": bal.token_imbalance_ratio,
                            "peak_mem_gb": peak_gb,
                            "num_microbatches": len(microbatches),
                            "t_start_us": t_train0_us,
                            "t_end_us": t_train1_us,
                            "fwd_bwd_start_us": fwd_bwd_start_us,
                            "fwd_bwd_end_us": fwd_bwd_end_us,
                            "grad_clip_start_us": grad_clip_start_us,
                            "grad_clip_end_us": grad_clip_end_us,
                            "opt_start_us": opt_start_us,
                            "opt_end_us": opt_end_us,
                        },
                    }
                )
            else:
                raise ValueError(f"Trainer worker 未知指令: {cmd!r}")
    except Exception:
        resp_q.put({"status": "error", "trainer_rank": trainer_rank, "traceback": traceback.format_exc()})


# ---------------------------------------------------------------------------
# 双引擎编排总控器（进程安全生命周期管理 + 并发跨引擎 RPC 同步）
# ---------------------------------------------------------------------------


@dataclass
class DualEngineConfig:
    rollout_gpu_ids: tuple[int, ...]
    train_gpu_ids: tuple[int, ...]
    backend: str = "vllm"  # "vllm" | "mock"
    model_dir: str | None = "/dev/shm/models/Qwen3-8B"
    model_cfg: Qwen3GRPOConfig = field(default_factory=Qwen3GRPOConfig)
    gpu_memory_utilization: float = 0.70
    max_model_len: int = 2048
    master_dtype: str = "auto"  # "auto" | "fp32" | "bf16"
    lr: float = 1e-6
    use_ref_model: bool = True
    activation_checkpointing: bool = True
    seed: int = 2026


class DisaggDualEngineCluster:
    """管理 `P` 个活体 vLLM Rollout 进程与 `T` 个 FSDP2 Trainer 进程的生命周期与协同通信。"""

    def __init__(self, config: DualEngineConfig) -> None:
        self.config = config
        self._ctx = mp.get_context("spawn")
        self._rollout_procs: list[Any] = []
        self._rollout_cmds: list[Any] = []
        self._rollout_resps: list[Any] = []
        self._trainer_procs: list[Any] = []
        self._trainer_cmds: list[Any] = []
        self._trainer_resps: list[Any] = []
        self.rollout_meta: list[dict[str, Any]] = []
        self.trainer_meta: list[dict[str, Any]] = []
        self.refit_init_meta: dict[str, Any] = {}
        self._started = False

    @property
    def num_rollout(self) -> int:
        return len(self.config.rollout_gpu_ids)

    @property
    def num_trainer(self) -> int:
        return len(self.config.train_gpu_ids)

    @staticmethod
    def _checked_get(q: Any, label: str, timeout: float = 600.0) -> dict[str, Any]:
        res = q.get(timeout=timeout)
        if res.get("status") == "error":
            raise RuntimeError(f"[{label}] 子进程异常:\n{res.get('traceback', '')}")
        return res

    def start(self) -> None:
        ensure_src_in_pythonpath()
        _set_mccl_env_defaults()

        cfg_dict = {
            "hidden_size": self.config.model_cfg.hidden_size,
            "intermediate_size": self.config.model_cfg.intermediate_size,
            "num_hidden_layers": self.config.model_cfg.num_hidden_layers,
            "num_attention_heads": self.config.model_cfg.num_attention_heads,
            "num_key_value_heads": self.config.model_cfg.num_key_value_heads,
            "head_dim": self.config.model_cfg.head_dim,
            "rms_norm_eps": self.config.model_cfg.rms_norm_eps,
            "rope_theta": self.config.model_cfg.rope_theta,
            "vocab_size": self.config.model_cfg.vocab_size,
            "lm_head_vocab_chunk": self.config.model_cfg.lm_head_vocab_chunk,
        }

        train_port = find_free_tcp_port()
        refit_port = find_free_tcp_port()
        while refit_port == train_port:
            refit_port = find_free_tcp_port()

        try:
            # 1. 启动 P 个 Rollout Worker 进程（必须在 proc.start() 前锁定 MUSA_VISIBLE_DEVICES，
            #    防止 spawn 子进程在顶层 import torch_musa 时默认绑定到物理 GPU 0！）
            for p_idx, gpu_id in enumerate(self.config.rollout_gpu_ids):
                cq = self._ctx.Queue()
                rq = self._ctx.Queue()
                proc = self._ctx.Process(
                    target=_rollout_worker_main,
                    args=(
                        p_idx,
                        gpu_id,
                        self.config.backend,
                        self.config.model_dir,
                        cfg_dict,
                        self.config.gpu_memory_utilization,
                        self.config.max_model_len,
                        self.config.seed + 777,  # Mock 下故意使用不同初值以验证真实覆写
                        cq,
                        rq,
                    ),
                    name=f"rollout_p{p_idx}_gpu{gpu_id}",
                )
                if self.config.backend == "vllm":
                    with _scoped_env(
                        {
                            "MUSA_VISIBLE_DEVICES": str(gpu_id),
                            "CUDA_VISIBLE_DEVICES": str(gpu_id),
                            "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
                        }
                    ):
                        proc.start()
                else:
                    proc.start()
                self._rollout_procs.append(proc)
                self._rollout_cmds.append(cq)
                self._rollout_resps.append(rq)

            # 1.5 等待全部 Rollout 引擎初始化就绪后再启动 Trainer，避免共享 PCIe Switch 时 MUSA 驱动初始化竞态
            self._started = True
            self.rollout_meta = [
                self._checked_get(rq, f"rollout_{i}", timeout=600.0)
                for i, rq in enumerate(self._rollout_resps)
            ]

            # 2. 启动 T 个 FSDP2 Trainer 进程（同样在 spawn 前锁定 train_gpu_ids）
            train_vis = ",".join(str(g) for g in self.config.train_gpu_ids)
            for t_idx in range(self.num_trainer):
                cq = self._ctx.Queue()
                rq = self._ctx.Queue()
                proc = self._ctx.Process(
                    target=_trainer_worker_main,
                    args=(
                        t_idx,
                        self.num_trainer,
                        list(self.config.train_gpu_ids),
                        train_port,
                        self.config.backend,
                        self.config.model_dir,
                        cfg_dict,
                        self.config.master_dtype,
                        self.config.lr,
                        self.config.use_ref_model,
                        self.config.activation_checkpointing,
                        self.config.seed,
                        cq,
                        rq,
                    ),
                    name=f"trainer_t{t_idx}",
                )
                if self.config.backend != "mock":
                    with _scoped_env(
                        {
                            "MUSA_VISIBLE_DEVICES": train_vis,
                            "CUDA_VISIBLE_DEVICES": train_vis,
                            "MASTER_ADDR": "127.0.0.1",
                            "MASTER_PORT": str(train_port),
                            "RANK": str(t_idx),
                            "WORLD_SIZE": str(self.num_trainer),
                            "LOCAL_RANK": str(t_idx),
                        }
                    ):
                        proc.start()
                else:
                    proc.start()
                self._trainer_procs.append(proc)
                self._trainer_cmds.append(cq)
                self._trainer_resps.append(rq)

            # 3. 等待全部 Trainer 引擎就绪
            self.trainer_meta = [
                self._checked_get(rq, f"trainer_{i}", timeout=600.0)
                for i, rq in enumerate(self._trainer_resps)
            ]

            # 4. 并发建立跨引擎 StatelessProcessGroup + PyNcclCommunicator（绝不串行阻塞！）
            refit_world = 1 + self.num_rollout
            for p_idx, cq in enumerate(self._rollout_cmds):
                cq.put(
                    {
                        "cmd": "init_refit",
                        "master_address": "127.0.0.1",
                        "master_port": refit_port,
                        "rank_offset": 1 + p_idx,
                        "world_size": refit_world,
                    }
                )
            for cq in self._trainer_cmds:
                cq.put(
                    {
                        "cmd": "init_refit",
                        "master_address": "127.0.0.1",
                        "master_port": refit_port,
                        "world_size": refit_world,
                    }
                )
            roll_init = [
                self._checked_get(rq, f"rollout_init_refit_{i}", timeout=300.0)["result"]
                for i, rq in enumerate(self._rollout_resps)
            ]
            train_init = [
                self._checked_get(rq, f"trainer_init_refit_{i}", timeout=300.0)["result"]
                for i, rq in enumerate(self._trainer_resps)
            ]
            self.refit_init_meta = {
                "refit_world_size": refit_world,
                "trainer_rank0": train_init[0],
                "rollout_workers": roll_init,
                "is_sleep_mode_available": any(bool(r.get("is_sleep_mode_available", False)) for r in roll_init),
            }
        except Exception:
            self.shutdown()
            raise

    def start_trainer_profiler(self, record_shapes: bool = True) -> dict[str, Any]:
        """在 Trainer Rank 0 启动 Kineto Profiler（CPU + MUSA/CUDA）并返回主机单调时钟对齐锚点。"""
        for cq in self._trainer_cmds:
            cq.put({"cmd": "start_profiler", "record_shapes": record_shapes})
        res = [
            self._checked_get(rq, f"trainer_start_profiler_{i}", timeout=300.0)["result"]
            for i, rq in enumerate(self._trainer_resps)
        ]
        return res[0]

    def stop_trainer_profiler(self, raw_trace_path: str) -> dict[str, Any]:
        """停止 Trainer Rank 0 Kineto Profiler 并导出原生 Chrome Trace JSON。"""
        for cq in self._trainer_cmds:
            cq.put({"cmd": "stop_profiler", "raw_trace_path": raw_trace_path})
        res = [
            self._checked_get(rq, f"trainer_stop_profiler_{i}", timeout=600.0)["result"]
            for i, rq in enumerate(self._trainer_resps)
        ]
        return res[0]

    def get_actor_digest(self, sample_names: list[str] | None = None, full_digest: bool = True) -> dict[str, Any]:
        for cq in self._trainer_cmds:
            cq.put({"cmd": "actor_digest", "sample_names": sample_names, "full_digest": full_digest})
        res = [self._checked_get(rq, f"trainer_digest_{i}")["result"] for i, rq in enumerate(self._trainer_resps)]
        return res[0]

    def get_rollout_digests(self, sample_names: list[str] | None = None, full_digest: bool = True) -> list[dict[str, Any]]:
        for cq in self._rollout_cmds:
            cq.put({"cmd": "digest", "sample_names": sample_names, "full_digest": full_digest})
        return [self._checked_get(rq, f"rollout_digest_{i}")["result"] for i, rq in enumerate(self._rollout_resps)]

    def refit_weights(
        self,
        mode: str = "bucketed",
        bucket_mb: float = 256.0,
        staging_dir: str | None = None,
    ) -> dict[str, Any]:
        """执行跨引擎权重热同步（支持 `bucketed` / `per_tensor` / `disk_reload`）。"""
        t0 = time.perf_counter()
        if mode == "bucketed":
            # 先从 Trainer Rank 0 获取精确桶计划，再并发下发至全部 P 个 vLLM Worker 与 T 个 Trainer！
            t_plan0_us = _now_mono_us()
            self._trainer_cmds[0].put({"cmd": "get_refit_plans", "bucket_mb": bucket_mb})
            plan_msg = self._checked_get(self._trainer_resps[0], "trainer_get_plans")
            t_plan1_us = _now_mono_us()
            bucket_jobs = plan_msg["bucket_jobs"]

            t_exec0_us = _now_mono_us()
            if self.config.backend == "mock":
                for cq in self._trainer_cmds:
                    cq.put({"cmd": "refit_bucketed", "bucket_mb": bucket_mb})
                t_res = [self._checked_get(rq, f"trainer_refit_{i}")["result"] for i, rq in enumerate(self._trainer_resps)]
                packed_buckets = t_res[0]["mock_packed_buckets"]
                for cq in self._rollout_cmds:
                    cq.put({"cmd": "mock_apply_buckets", "packed_buckets": packed_buckets})
                r_res = [self._checked_get(rq, f"rollout_refit_{i}")["result"] for i, rq in enumerate(self._rollout_resps)]
            else:
                for cq in self._rollout_cmds:
                    cq.put({"cmd": "recv_buckets", "bucket_jobs": bucket_jobs, "src_rank": 0})
                for cq in self._trainer_cmds:
                    cq.put({"cmd": "refit_bucketed", "bucket_mb": bucket_mb})
                t_res = [self._checked_get(rq, f"trainer_refit_{i}")["result"] for i, rq in enumerate(self._trainer_resps)]
                r_res = [self._checked_get(rq, f"rollout_refit_{i}")["result"] for i, rq in enumerate(self._rollout_resps)]
            t_exec1_us = _now_mono_us()

            wall_ms = (time.perf_counter() - t0) * 1e3
            total_bytes = int(t_res[0]["total_bytes"])
            total_gb = total_bytes / (1024.0**3)
            return {
                "mode": f"bucketed_{int(round(bucket_mb))}m_mccl",
                "bucket_mb": bucket_mb,
                "num_buckets": int(t_res[0]["num_buckets"]),
                "total_bytes": total_bytes,
                "total_gb": round(total_gb, 4),
                "pack_ms": round(float(t_res[0]["pack_ms"]), 3),
                "comm_ms": round(max(float(r["comm_ms"]) for r in r_res), 3),
                "load_ms": round(max(float(r["load_ms"]) for r in r_res), 3),
                "total_refit_ms": round(wall_ms, 3),
                "effective_bw_gbps": round(total_gb / max(wall_ms / 1e3, 1e-9), 3),
                "peak_staging_mb": round(float(t_res[0]["peak_staging_mb"]), 2),
                "timeline_spans": {
                    "plan_start_us": t_plan0_us,
                    "plan_end_us": t_plan1_us,
                    "exec_start_us": t_exec0_us,
                    "exec_end_us": t_exec1_us,
                    "trainer_spans": [
                        {
                            "trainer_rank": int(r.get("trainer_rank", idx)),
                            "gpu_id": int(r.get("gpu_id", self.config.train_gpu_ids[idx])),
                            "t_start_us": float(r.get("t_start_us", t_exec0_us)),
                            "t_end_us": float(r.get("t_end_us", t_exec1_us)),
                            "pack_ms": float(r.get("pack_ms", 0.0)),
                            "comm_ms": float(r.get("comm_ms", 0.0)),
                        }
                        for idx, r in enumerate(t_res)
                    ],
                    "bucket_spans": list(t_res[0].get("bucket_spans") or []),
                    "rollout_spans": [
                        {
                            "worker_idx": int(r.get("worker_idx", idx)),
                            "gpu_id": int(r.get("gpu_id", self.config.rollout_gpu_ids[idx])),
                            "t_start_us": float(r.get("t_start_us", t_exec0_us)),
                            "t_end_us": float(r.get("t_end_us", t_exec1_us)),
                            "comm_ms": float(r.get("comm_ms", 0.0)),
                            "load_ms": float(r.get("load_ms", 0.0)),
                            "num_buckets": int(r.get("num_buckets", len(bucket_jobs))),
                            "total_bytes": int(r.get("total_bytes", total_bytes)),
                        }
                        for idx, r in enumerate(r_res)
                    ],
                },
            }

        if mode == "per_tensor":
            self._trainer_cmds[0].put({"cmd": "get_refit_plans", "bucket_mb": 256.0})
            plan_msg = self._checked_get(self._trainer_resps[0], "trainer_get_plans")
            tensor_specs = plan_msg["tensor_specs"]

            if self.config.backend == "mock":
                # Mock 模式下通过单张量打包验证完整流程
                for cq in self._trainer_cmds:
                    cq.put({"cmd": "refit_bucketed", "bucket_mb": 0.0001})
                t_res = [self._checked_get(rq, f"trainer_refit_{i}")["result"] for i, rq in enumerate(self._trainer_resps)]
                packed_buckets = t_res[0]["mock_packed_buckets"]
                for cq in self._rollout_cmds:
                    cq.put({"cmd": "mock_apply_buckets", "packed_buckets": packed_buckets})
                r_res = [self._checked_get(rq, f"rollout_refit_{i}")["result"] for i, rq in enumerate(self._rollout_resps)]
            else:
                for cq in self._rollout_cmds:
                    cq.put({"cmd": "recv_single_batch", "tensor_specs": tensor_specs, "src_rank": 0})
                for cq in self._trainer_cmds:
                    cq.put({"cmd": "refit_per_tensor"})
                t_res = [self._checked_get(rq, f"trainer_refit_{i}")["result"] for i, rq in enumerate(self._trainer_resps)]
                r_res = [self._checked_get(rq, f"rollout_refit_{i}")["result"] for i, rq in enumerate(self._rollout_resps)]

            wall_ms = (time.perf_counter() - t0) * 1e3
            total_bytes = int(t_res[0]["total_bytes"])
            total_gb = total_bytes / (1024.0**3)
            return {
                "mode": "per_tensor_mccl",
                "bucket_mb": 0.0,
                "num_buckets": len(tensor_specs),
                "total_bytes": total_bytes,
                "total_gb": round(total_gb, 4),
                "pack_ms": round(float(t_res[0]["pack_ms"]), 3),
                "comm_ms": round(max(float(r["comm_ms"]) for r in r_res), 3),
                "load_ms": round(max(float(r["load_ms"]) for r in r_res), 3),
                "total_refit_ms": round(wall_ms, 3),
                "effective_bw_gbps": round(total_gb / max(wall_ms / 1e3, 1e-9), 3),
                "peak_staging_mb": round(float(t_res[0]["peak_staging_mb"]), 2),
            }

        if mode == "disk_reload":
            base_dir = staging_dir or ("/dev/shm/grpo_vllm_disk_refit" if os.path.isdir("/dev/shm") else tempfile.mkdtemp(prefix="grpo_disk_refit_"))
            os.makedirs(base_dir, exist_ok=True)
            ext = ".pt" if self.config.backend == "mock" else ".safetensors"
            w_path = os.path.join(base_dir, f"actor_refit_{os.getpid()}{ext}")
            try:
                for cq in self._trainer_cmds:
                    cq.put({"cmd": "refit_disk", "weights_path": w_path})
                t_res = [self._checked_get(rq, f"trainer_disk_{i}")["result"] for i, rq in enumerate(self._trainer_resps)]

                for cq in self._rollout_cmds:
                    cq.put({"cmd": "reload_disk", "weights_path": w_path})
                r_res = [self._checked_get(rq, f"rollout_disk_{i}")["result"] for i, rq in enumerate(self._rollout_resps)]

                wall_ms = (time.perf_counter() - t0) * 1e3
                total_bytes = int(t_res[0]["total_bytes"])
                total_gb = total_bytes / (1024.0**3)
                return {
                    "mode": "disk_reload",
                    "bucket_mb": 0.0,
                    "num_buckets": 1,
                    "total_bytes": total_bytes,
                    "total_gb": round(total_gb, 4),
                    "pack_ms": round(float(t_res[0]["save_ms"]), 3),
                    "comm_ms": round(max(float(r["io_ms"]) for r in r_res), 3),
                    "load_ms": round(max(float(r["load_ms"]) for r in r_res), 3),
                    "total_refit_ms": round(wall_ms, 3),
                    "effective_bw_gbps": round(total_gb / max(wall_ms / 1e3, 1e-9), 3),
                    "peak_staging_mb": round(float(t_res[0]["peak_staging_mb"]), 2),
                }
            finally:
                if os.path.isfile(w_path):
                    try:
                        os.remove(w_path)
                    except OSError:
                        pass

        raise ValueError(f"未知 refit 模式: {mode!r}")

    def verify_refit_non_noop(
        self,
        vllm_pre_digests: list[dict[str, Any]],
        actor_post_digest: dict[str, Any],
        vllm_post_digests: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """铁证校验：更新前活体 vLLM 权重确实陈旧（diff > 0），热同步后与 Actor 位级完全一致（MaxAbsDiff == 0.0）。"""
        pre_diffs = [compare_canonical_digests(actor_post_digest, d) for d in vllm_pre_digests]
        post_diffs = [compare_canonical_digests(actor_post_digest, d) for d in vllm_post_digests]
        changed_checks = [
            compare_canonical_digests(pre_d, post_d)
            for pre_d, post_d in zip(vllm_pre_digests, vllm_post_digests)
        ]

        pre_max_diff = max(d["max_abs_diff"] for d in pre_diffs)
        post_max_diff = max(d["max_abs_diff"] for d in post_diffs)
        all_bitwise_exact = all(d["bitwise_exact"] for d in post_diffs)
        all_vllm_mutated = all(not c["full_sha256_match"] for c in changed_checks)
        vllm_mutation_max_diff = max(c["max_abs_diff"] for c in changed_checks)

        return {
            "pre_refit_actor_vs_vllm_max_diff": pre_max_diff,
            "post_refit_actor_vs_vllm_max_diff": post_max_diff,
            "all_workers_bitwise_exact": all_bitwise_exact,
            "all_workers_weights_mutated_from_pre": all_vllm_mutated,
            "vllm_pre_vs_post_max_diff": vllm_mutation_max_diff,
            "actor_sha256_prefix": actor_post_digest.get("full_sha256", "")[:16],
            "vllm_pre_sha256_prefixes": [d.get("full_sha256", "")[:16] for d in vllm_pre_digests],
            "vllm_post_sha256_prefixes": [d.get("full_sha256", "")[:16] for d in vllm_post_digests],
            "actor_num_params": int(actor_post_digest.get("num_canonical_params", 0)),
            "vllm_num_params": [int(d.get("num_canonical_params", 0)) for d in vllm_post_digests],
        }

    def generate_distributed(
        self,
        *,
        prompts: list[str] | None = None,
        prompt_token_ids: list[list[int]] | None = None,
        max_tokens: int = 512,
        temperature: float = 0.7,
        top_p: float = 0.95,
        stop_token_ids: list[int] | None = None,
        mock_gold_answers: list[str] | None = None,
        policy_version: int = 0,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        """将一批请求均匀分发到全部 `P` 个活体 vLLM Worker 并发生成，并按原序汇总。"""
        n_total = len(prompt_token_ids) if prompt_token_ids is not None else len(prompts or [])
        if n_total == 0:
            return [], {"wall_ms": 0.0, "worker_wall_ms": [], "inter_worker_bubble_ratio": 0.0}

        buckets_idx: list[list[int]] = [[] for _ in range(self.num_rollout)]
        for i in range(n_total):
            buckets_idx[i % self.num_rollout].append(i)

        t0 = time.perf_counter()
        active_workers: list[int] = []
        for p_idx, idxs in enumerate(buckets_idx):
            if not idxs:
                continue
            active_workers.append(p_idx)
            payload: dict[str, Any] = {
                "cmd": "generate",
                "max_tokens": max_tokens,
                "temperature": temperature,
                "top_p": top_p,
                "stop_token_ids": stop_token_ids,
                "policy_version": policy_version,
            }
            if prompt_token_ids is not None:
                payload["prompt_token_ids"] = [prompt_token_ids[i] for i in idxs]
            else:
                assert prompts is not None
                payload["prompts"] = [prompts[i] for i in idxs]
            if mock_gold_answers is not None:
                payload["mock_gold_answers"] = [mock_gold_answers[i] for i in idxs]
            self._rollout_cmds[p_idx].put(payload)

        merged: list[dict[str, Any] | None] = [None] * n_total
        worker_ms: list[float] = []
        worker_spans: list[dict[str, Any]] = []
        for p_idx in active_workers:
            res = self._checked_get(self._rollout_resps[p_idx], f"rollout_gen_{p_idx}", timeout=600.0)
            worker_ms.append(float(res["wall_ms"]))
            worker_spans.append(
                {
                    "worker_idx": int(res.get("worker_idx", p_idx)),
                    "gpu_id": int(res.get("gpu_id", self.config.rollout_gpu_ids[p_idx])),
                    "t_start_us": float(res.get("t_start_us", 0.0)),
                    "t_end_us": float(res.get("t_end_us", 0.0)),
                    "wall_ms": float(res["wall_ms"]),
                    "num_seqs": int(res.get("num_seqs", len(buckets_idx[p_idx]))),
                    "gen_tokens": int(res.get("gen_tokens", 0)),
                    "policy_version": int(policy_version),
                }
            )
            for orig_i, out_item in zip(buckets_idx[p_idx], res["outputs"]):
                merged[orig_i] = out_item
        wall_ms = (time.perf_counter() - t0) * 1e3

        max_w = max(worker_ms) if worker_ms else 1.0
        mean_w = sum(worker_ms) / max(len(worker_ms), 1)
        inter_bubble = max(0.0, 1.0 - mean_w / max(max_w, 1e-9))
        return [m for m in merged if m is not None], {
            "wall_ms": wall_ms,
            "worker_wall_ms": worker_ms,
            "inter_worker_bubble_ratio": inter_bubble,
            "worker_spans": worker_spans,
        }

    def train_step(
        self,
        items: list[dict[str, Any]],
        *,
        pack_strategy: str = "hybrid_cost",
        alpha: float | None = None,
        beta: float | None = None,
        clip_eps: float = 0.2,
        is_clip_max: float | None = 2.0,
        beta_kl: float = 0.01,
        grad_clip: float = 1.0,
        max_tokens_per_pack: int = 6144,
        override_lr: float | None = None,
    ) -> dict[str, Any]:
        """在全部 `T` 张 FSDP2 Trainer 卡上执行 1 步 GRPO 反向传播与优化器更新。"""
        payload = {
            "cmd": "train_step",
            "items": items,
            "pack_strategy": pack_strategy,
            "alpha": alpha,
            "beta": beta,
            "clip_eps": clip_eps,
            "is_clip_max": is_clip_max,
            "beta_kl": beta_kl,
            "grad_clip": grad_clip,
            "max_tokens_per_pack": max_tokens_per_pack,
            "override_lr": override_lr,
        }
        t_wall0_us = _now_mono_us()
        for cq in self._trainer_cmds:
            cq.put(payload)
        res_list = [
            self._checked_get(rq, f"trainer_step_{i}", timeout=600.0)["result"]
            for i, rq in enumerate(self._trainer_resps)
        ]
        t_wall1_us = _now_mono_us()
        r0 = dict(res_list[0])
        r0["max_train_ms"] = max(float(r["train_ms"]) for r in res_list)
        r0["max_peak_mem_gb"] = max(float(r["peak_mem_gb"]) for r in res_list)

        # 精确聚合跨卡 Off-Policy IS 比率统计（免额外 MCCL float64 归约）
        tot_valid_toks = sum(float(r.get("local_valid_tokens", 0.0)) for r in res_list)
        tot_capped_toks = sum(float(r.get("local_is_capped_tokens", 0.0)) for r in res_list)
        r0["max_is_ratio"] = max((float(r.get("local_max_is_ratio", 1.0)) for r in res_list), default=1.0)
        if tot_valid_toks > 0.0:
            r0["p99_is_ratio"] = (
                sum(float(r.get("local_p99_is_ratio", 1.0)) * float(r.get("local_valid_tokens", 0.0)) for r in res_list)
                / tot_valid_toks
            )
            r0["is_capped_frac"] = tot_capped_toks / tot_valid_toks
        else:
            r0["p99_is_ratio"] = 1.0
            r0["is_capped_frac"] = 0.0

        r0["t_wall_start_us"] = t_wall0_us
        r0["t_wall_end_us"] = t_wall1_us
        r0["trainer_spans"] = [
            {
                "trainer_rank": int(r.get("trainer_rank", idx)),
                "gpu_id": int(r.get("gpu_id", self.config.train_gpu_ids[idx])),
                "t_start_us": float(r.get("t_start_us", t_wall0_us)),
                "t_end_us": float(r.get("t_end_us", t_wall1_us)),
                "fwd_bwd_start_us": float(r.get("fwd_bwd_start_us", t_wall0_us)),
                "fwd_bwd_end_us": float(r.get("fwd_bwd_end_us", t_wall1_us)),
                "grad_clip_start_us": float(r.get("grad_clip_start_us", t_wall0_us)),
                "grad_clip_end_us": float(r.get("grad_clip_end_us", t_wall1_us)),
                "opt_start_us": float(r.get("opt_start_us", t_wall0_us)),
                "opt_end_us": float(r.get("opt_end_us", t_wall1_us)),
                "train_ms": float(r.get("train_ms", 0.0)),
                "num_microbatches": int(r.get("num_microbatches", 0)),
                "peak_mem_gb": float(r.get("peak_mem_gb", 0.0)),
            }
            for idx, r in enumerate(res_list)
        ]
        return r0

    def shutdown(self) -> None:
        """优雅关闭所有 Rollout 与 Trainer 子进程，超时自动强杀避免残留僵尸 vLLM 显存占用。"""
        if not self._started and not self._rollout_procs and not self._trainer_procs:
            return
        for cq in self._rollout_cmds:
            try:
                cq.put_nowait({"cmd": "shutdown"})
            except Exception:
                pass
        for cq in self._trainer_cmds:
            try:
                cq.put_nowait({"cmd": "shutdown"})
            except Exception:
                pass

        for rq in self._rollout_resps + self._trainer_resps:
            try:
                rq.get(timeout=20.0)
            except Exception:
                pass

        all_procs = self._rollout_procs + self._trainer_procs
        # 提前采集 Linux 子孙进程 PID（例如 vLLM V1 衍生的 EngineCore），防止父进程强杀后显存泄漏
        descendant_pids: list[int] = []
        if os.path.isdir("/proc"):
            def _collect_children(root_pid: int) -> None:
                task_dir = f"/proc/{root_pid}/task"
                if not os.path.isdir(task_dir):
                    return
                for tid in os.listdir(task_dir):
                    c_path = os.path.join(task_dir, tid, "children")
                    try:
                        with open(c_path, "r", encoding="utf-8") as cf:
                            for tok in cf.read().split():
                                cpid = int(tok)
                                if cpid not in descendant_pids:
                                    descendant_pids.append(cpid)
                                    _collect_children(cpid)
                    except OSError:
                        continue
            for p in all_procs:
                if p.pid is not None:
                    _collect_children(int(p.pid))

        for p in all_procs:
            p.join(timeout=15.0)
        for p in all_procs:
            if p.is_alive():
                try:
                    p.terminate()
                except Exception:
                    pass
        for p in all_procs:
            p.join(timeout=5.0)
            if p.is_alive():
                try:
                    p.kill()
                except Exception:
                    pass
        # 确保可能残留的 EngineCore 子孙进程也彻底退出释放显存
        import signal as _sig
        for cpid in reversed(descendant_pids):
            try:
                os.kill(cpid, _sig.SIGTERM)
            except OSError:
                pass
        if descendant_pids:
            time.sleep(1.0)
            for cpid in reversed(descendant_pids):
                try:
                    os.kill(cpid, _sig.SIGKILL)
                except OSError:
                    pass

        self._rollout_procs.clear()
        self._trainer_procs.clear()
        self._rollout_cmds.clear()
        self._rollout_resps.clear()
        self._trainer_cmds.clear()
        self._trainer_resps.clear()
        self._started = False
        # 清理可能残留的共享内存临时目录
        shm_tmp = "/dev/shm/grpo_vllm_disk_refit"
        if os.path.isdir(shm_tmp):
            shutil.rmtree(shm_tmp, ignore_errors=True)

    def __enter__(self) -> DisaggDualEngineCluster:
        self.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.shutdown()


# 兼容别名（便于上层基准与 Trace 采集脚本统一引用）
DualEngineGrpoSystem = DisaggDualEngineCluster
