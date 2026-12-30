# SPDX-License-Identifier: Apache-2.0
"""vLLM 0.29.1.musa V1 引擎跨进程 MCCL 权重热同步 Worker Extension 与分桶工具。

设计要点：
1. `DisaggGrpoVllmWorkerExtension` 通过 `worker_extension_cls` 动态混入 vLLM V1 `Worker`；
   所有方法与实例属性均严格使用 `grpo_` / `_grpo_` 前缀，绝不与 `vllm.v1.worker.gpu_worker.Worker`
   冲突，且不覆写 `__init__`。
2. 跨引擎权重同步通道采用 `vllm.distributed.utils.StatelessProcessGroup` +
   `vllm.distributed.device_communicators.pynccl.PyNcclCommunicator`，在 MTT S4000 上原生自动
   加载 `/usr/local/musa/lib/libmccl.so`（`mcclGetVersion 2.11.4`），与 PyTorch FSDP2 训练通信组
   完全解耦。
3. 接收端复用 `<= 512 MiB` 固定设备缓冲区；超过单桶上限的超大参数（如 Qwen3-8B 的
   `model.embed_tokens.weight` 与 `lm_head.weight`，单张量约 1.16 GiB BF16）自动沿一维元素流
   分片传输、拼装后交由 `self.model_runner.model.load_weights(weights)` 原位加载（原生处理
   Qwen3 `qkv_proj` / `gate_up_proj` 融合）。
4. `grpo_compute_weight_digest` 将 vLLM 内部融合参数 `qkv_proj` / `gate_up_proj` 无损拆回
   标准 HuggingFace 规范名后计算全参逐字节 SHA-256 与探针张量校验，支持在真实活体 vLLM 引擎上
   验证全模型 399 个参数 `MaxAbsDiff == 0.0` / `bitwise_exact == True`。
"""

from __future__ import annotations

import hashlib
import time
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any

import torch


_STR_TO_DTYPE: dict[str, torch.dtype] = {
    "bfloat16": torch.bfloat16,
    "torch.bfloat16": torch.bfloat16,
    "bf16": torch.bfloat16,
    "float16": torch.float16,
    "torch.float16": torch.float16,
    "fp16": torch.float16,
    "float32": torch.float32,
    "torch.float32": torch.float32,
    "fp32": torch.float32,
    "float64": torch.float64,
    "torch.float64": torch.float64,
    "uint8": torch.uint8,
    "torch.uint8": torch.uint8,
    "int8": torch.int8,
    "torch.int8": torch.int8,
}


def dtype_to_str(dt: torch.dtype) -> str:
    return str(dt).replace("torch.", "")


def str_to_dtype(s: str) -> torch.dtype:
    key = s.strip().lower()
    if key not in _STR_TO_DTYPE:
        raise ValueError(f"不支持的 dtype_str: {s!r}")
    return _STR_TO_DTYPE[key]


def local_to_hf_param_name(local_name: str) -> str:
    """将本地 `Qwen3GRPOModel` 参数名映射为 HuggingFace / vLLM `load_weights` 规范名。"""
    if local_name.startswith("model.") or local_name == "lm_head.weight":
        return local_name
    return f"model.{local_name}"


def _sync_device(device: torch.device) -> None:
    if device.type == "musa" and hasattr(torch, "musa"):
        torch.musa.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


def _current_device_stream(device: torch.device) -> Any:
    if device.type == "musa" and hasattr(torch, "musa"):
        s = torch.musa.current_stream(device)
        return s if hasattr(s, "cuda_stream") else None
    if device.type == "cuda":
        return torch.cuda.current_stream(device)
    return None


# ---------------------------------------------------------------------------
# 纯 PyTorch 桶打包 / 解包与规范指纹校验（CPU 可直接单测，GPU/MUSA 零拷贝复用）
# ---------------------------------------------------------------------------

# param_spec 元组格式（全为纯 Python 基础类型，确保 vLLM V1 collective_rpc 零开销序列化）：
# - 完整参数（4 元组）：(name, shape_tuple, offset_elems, numel)
# - 超大参数分片（7 元组）：(name, shape_tuple, offset_elems, chunk_numel, param_elem_start, param_elem_end, is_final)
ParamBucketSpec = tuple[Any, ...]


@dataclass(frozen=True)
class RefitBucketPlan:
    """单个通信桶的纯元信息描述（发送端与接收端共用）。"""

    bucket_idx: int
    dtype_str: str
    bucket_numel: int
    used_bytes: int
    param_specs: tuple[ParamBucketSpec, ...]


def build_refit_bucket_plans(
    param_meta_list: Sequence[tuple[str, tuple[int, ...], torch.dtype]],
    bucket_mb: float = 256.0,
) -> list[RefitBucketPlan]:
    """根据 `(name, shape, dtype)` 列表规划通信桶，严格约束每桶体积 `<= bucket_mb`。

    同一桶内所有参数共享同一 `dtype`（Qwen3-8B 全参数均为 BF16，无需额外切分）；
    单张量超过 `bucket_mb` 时（如 1.16 GiB 词表权重），自动切分为连续元素分片流式广播。
    """
    bucket_bytes_cap = max(int(float(bucket_mb) * 1024.0 * 1024.0), 64)
    plans: list[RefitBucketPlan] = []
    cur_specs: list[ParamBucketSpec] = []
    cur_dtype: torch.dtype | None = None
    cur_offset = 0

    def _flush() -> None:
        nonlocal cur_specs, cur_dtype, cur_offset
        if cur_specs and cur_dtype is not None:
            esize = torch.empty((), dtype=cur_dtype).element_size()
            plans.append(
                RefitBucketPlan(
                    bucket_idx=len(plans),
                    dtype_str=dtype_to_str(cur_dtype),
                    bucket_numel=cur_offset,
                    used_bytes=cur_offset * esize,
                    param_specs=tuple(cur_specs),
                )
            )
            cur_specs = []
            cur_dtype = None
            cur_offset = 0

    for name, shape, dt in param_meta_list:
        shape_t = tuple(int(d) for d in shape)
        numel = 1
        for d in shape_t:
            numel *= d
        if numel == 0:
            continue
        esize = torch.empty((), dtype=dt).element_size()
        cap_elems = max(bucket_bytes_cap // esize, 1)

        if numel > cap_elems:
            _flush()
            pos = 0
            while pos < numel:
                chunk = min(cap_elems, numel - pos)
                end = pos + chunk
                is_final = end >= numel
                plans.append(
                    RefitBucketPlan(
                        bucket_idx=len(plans),
                        dtype_str=dtype_to_str(dt),
                        bucket_numel=chunk,
                        used_bytes=chunk * esize,
                        param_specs=(
                            (name, shape_t, 0, chunk, pos, end, is_final),
                        ),
                    )
                )
                pos = end
            continue

        if cur_dtype is not None and (cur_dtype != dt or cur_offset + numel > cap_elems):
            _flush()

        cur_dtype = dt
        cur_specs.append((name, shape_t, cur_offset, numel))
        cur_offset += numel

    _flush()
    return plans


def pack_state_dict_to_buckets(
    named_params: Iterable[tuple[str, torch.Tensor]],
    bucket_mb: float = 256.0,
) -> list[tuple[torch.Tensor, list[ParamBucketSpec], str]]:
    """将模型参数字典无损打包为固定上限 `<= bucket_mb` 的连续张量桶列表。

    返回列表元素为 `(bucket_tensor_1d, param_specs, dtype_str)`，可直接用于广播或本地单测校验。
    """
    params_list = [(name, t.detach().contiguous()) for name, t in named_params]
    metas = [(name, tuple(t.shape), t.dtype) for name, t in params_list]
    plans = build_refit_bucket_plans(metas, bucket_mb=bucket_mb)
    lookup = dict(params_list)

    packed: list[tuple[torch.Tensor, list[ParamBucketSpec], str]] = []
    for plan in plans:
        dt = str_to_dtype(plan.dtype_str)
        first_name = plan.param_specs[0][0]
        dev = lookup[first_name].device
        buf = torch.empty(plan.bucket_numel, dtype=dt, device=dev)
        for spec in plan.param_specs:
            if len(spec) == 4:
                name, _, off, numel = spec
                flat = lookup[name].reshape(-1)
                buf[off : off + numel].copy_(flat)
            else:
                name, _, off, chunk_n, p_start, p_end, _ = spec
                flat = lookup[name].reshape(-1)
                buf[off : off + chunk_n].copy_(flat[p_start:p_end])
        packed.append((buf, list(plan.param_specs), plan.dtype_str))
    return packed


def unpack_bucket_to_named_tensors(
    buf: torch.Tensor,
    specs: Sequence[ParamBucketSpec],
    partial_staging: dict[str, torch.Tensor] | None = None,
) -> list[tuple[str, torch.Tensor]]:
    """将单个通信桶切片还原为 `(name, tensor)` 列表（超大参数分片拼装完成后输出完整张量）。"""
    staging = partial_staging if partial_staging is not None else {}
    ready: list[tuple[str, torch.Tensor]] = []
    for spec in specs:
        if len(spec) == 4:
            name, shape, off, numel = spec
            view_t = buf[off : off + numel].view(tuple(shape))
            ready.append((name, view_t))
        elif len(spec) == 7:
            name, shape, off, chunk_n, p_start, p_end, is_final = spec
            total_elems = 1
            for d in shape:
                total_elems *= int(d)
            acc = staging.get(name)
            if acc is None or int(acc.numel()) != total_elems or acc.dtype != buf.dtype:
                acc = torch.empty(total_elems, dtype=buf.dtype, device=buf.device)
                staging[name] = acc
            acc[p_start:p_end].copy_(buf[off : off + chunk_n])
            if is_final:
                staging.pop(name, None)
                ready.append((name, acc.view(tuple(shape))))
        else:
            raise ValueError(f"非法的 param_spec 长度 ({len(spec)}): {spec!r}")
    return ready


def unfuse_vllm_named_parameters(
    named_params: Iterable[tuple[str, torch.Tensor]],
    num_heads: int | None = None,
    num_kv_heads: int | None = None,
    head_dim: int | None = None,
) -> list[tuple[str, torch.Tensor]]:
    """将 vLLM 内部融合的 `qkv_proj` / `gate_up_proj` 拆回标准 HuggingFace 参数名序列。

    - `*.self_attn.qkv_proj.weight` -> 拆分为 `q_proj`、`k_proj`、`v_proj`（按 `[q_dim, kv_dim, kv_dim]`）；
    - `*.mlp.gate_up_proj.weight` -> 对半拆分为 `gate_proj`、`up_proj`；
    - 其余参数原样保留。
    """
    q_dim = (int(num_heads) * int(head_dim)) if (num_heads and head_dim) else None
    kv_dim = (int(num_kv_heads) * int(head_dim)) if (num_kv_heads and head_dim) else None

    out: list[tuple[str, torch.Tensor]] = []
    for name, param in named_params:
        t = param.detach()
        if name.endswith(".self_attn.qkv_proj.weight") and q_dim and kv_dim and t.shape[0] == q_dim + 2 * kv_dim:
            prefix = name[: -len("qkv_proj.weight")]
            q_w, k_w, v_w = t.split([q_dim, kv_dim, kv_dim], dim=0)
            out.append((f"{prefix}q_proj.weight", q_w))
            out.append((f"{prefix}k_proj.weight", k_w))
            out.append((f"{prefix}v_proj.weight", v_w))
        elif name.endswith(".mlp.gate_up_proj.weight") and t.shape[0] % 2 == 0:
            prefix = name[: -len("gate_up_proj.weight")]
            gate_w, up_w = t.chunk(2, dim=0)
            out.append((f"{prefix}gate_proj.weight", gate_w))
            out.append((f"{prefix}up_proj.weight", up_w))
        else:
            out.append((name, t))
    return out


def compute_canonical_weight_digest(
    named_params: Iterable[tuple[str, torch.Tensor]],
    *,
    num_heads: int | None = None,
    num_kv_heads: int | None = None,
    head_dim: int | None = None,
    target_dtype: torch.dtype | None = None,
    sample_names: Sequence[str] | None = None,
    full_digest: bool = True,
    probe_elems: int = 256,
) -> dict[str, Any]:
    """计算融合无关的规范参数指纹（全模型逐字节 SHA-256 + FP64 校验和 + 探针精确值）。"""
    canonical = unfuse_vllm_named_parameters(
        named_params, num_heads=num_heads, num_kv_heads=num_kv_heads, head_dim=head_dim
    )
    canonical.sort(key=lambda kv: kv[0])

    default_probes = (
        "model.embed_tokens.weight",
        "model.layers.0.self_attn.q_proj.weight",
        "model.layers.0.mlp.gate_proj.weight",
        "lm_head.weight",
    )
    probe_set = set(sample_names) if sample_names is not None else set(default_probes)

    hasher = hashlib.sha256()
    total_sum = 0.0
    total_l2_sq = 0.0
    total_bytes = 0
    probes: dict[str, list[float]] = {}
    per_probe_sha: dict[str, str] = {}

    for name, raw_t in canonical:
        t = raw_t.detach()
        if target_dtype is not None and t.dtype != target_dtype:
            t = t.to(dtype=target_dtype)
        t_contig = t.contiguous()
        nbytes = int(t_contig.numel()) * int(t_contig.element_size())
        total_bytes += nbytes

        if full_digest:
            if t_contig.device.type in ("musa", "cuda"):
                # 设备端分块 FP32 归约（单块 <=128 MiB，规避 muDNN FLOAT->DOUBLE 报错且避免 EngineCore 单线程 CPU 慢速）
                flat_dev = t_contig.reshape(-1)
                chunk_elems = 32 * 1024 * 1024
                for start in range(0, int(flat_dev.numel()), chunk_elems):
                    seg = flat_dev[start : start + chunk_elems].float()
                    total_sum += float(seg.sum().item())
                    total_l2_sq += float((seg * seg).sum().item())
                    del seg
                t_cpu = t_contig.cpu()
                raw_bytes = t_cpu.view(-1).view(torch.uint8).numpy().tobytes()
                hasher.update(name.encode("utf-8"))
                hasher.update(raw_bytes)
            else:
                t_cpu = t_contig
                raw_bytes = t_cpu.view(-1).view(torch.uint8).numpy().tobytes()
                hasher.update(name.encode("utf-8"))
                hasher.update(raw_bytes)
                f_cpu = t_cpu.float()
                total_sum += float(f_cpu.sum(dtype=torch.float64).item())
                total_l2_sq += float((f_cpu * f_cpu).sum(dtype=torch.float64).item())
            if name in probe_set:
                per_probe_sha[name] = hashlib.sha256(raw_bytes).hexdigest()

        if name in probe_set:
            flat = t_contig.reshape(-1)
            k = min(int(probe_elems), int(flat.numel()))
            probes[name] = flat[:k].float().cpu().tolist()
            if not full_digest:
                cpu_u8 = t_contig.view(-1).view(torch.uint8).cpu()
                per_probe_sha[name] = hashlib.sha256(cpu_u8.numpy().tobytes()).hexdigest()

    return {
        "num_canonical_params": len(canonical),
        "total_bytes": total_bytes,
        "full_sha256": hasher.hexdigest() if full_digest else "",
        "fp64_sum": total_sum,
        "fp64_l2_norm": total_l2_sq ** 0.5,
        "probes": probes,
        "probe_sha256": per_probe_sha,
    }


def compare_canonical_digests(
    actor_digest: dict[str, Any],
    vllm_digest: dict[str, Any],
) -> dict[str, Any]:
    """比对 Actor 与活体 vLLM Worker 的规范权重指纹，返回精确误差与位级一致性结论。"""
    max_abs_diff = 0.0
    common_probes = sorted(set(actor_digest.get("probes", {}).keys()) & set(vllm_digest.get("probes", {}).keys()))
    for name in common_probes:
        a_vals = actor_digest["probes"][name]
        b_vals = vllm_digest["probes"][name]
        if len(a_vals) != len(b_vals):
            max_abs_diff = float("inf")
            break
        for x, y in zip(a_vals, b_vals):
            d = abs(float(x) - float(y))
            if d > max_abs_diff:
                max_abs_diff = d

    a_sha = str(actor_digest.get("full_sha256", ""))
    b_sha = str(vllm_digest.get("full_sha256", ""))
    full_sha_match = bool(a_sha and b_sha and (a_sha == b_sha))
    sum_abs_diff = abs(float(actor_digest.get("fp64_sum", 0.0)) - float(vllm_digest.get("fp64_sum", 0.0)))
    if not full_sha_match and a_sha and b_sha and max_abs_diff == 0.0:
        # 探针相等但全参指纹不一致时，绝不能谎报 0 误差
        max_abs_diff = max(sum_abs_diff, 1e-3)

    return {
        "bitwise_exact": full_sha_match and (max_abs_diff == 0.0),
        "full_sha256_match": full_sha_match,
        "max_abs_diff": max_abs_diff,
        "fp64_sum_abs_diff": sum_abs_diff,
        "actor_num_params": int(actor_digest.get("num_canonical_params", 0)),
        "vllm_num_params": int(vllm_digest.get("num_canonical_params", 0)),
        "actor_sha256_prefix": a_sha[:16],
        "vllm_sha256_prefix": b_sha[:16],
    }


# ---------------------------------------------------------------------------
# vLLM V1 Worker Extension（严格 grpo_ 前缀，零属性冲突）
# ---------------------------------------------------------------------------


class DisaggGrpoVllmWorkerExtension:
    """混入 `vllm.v1.worker.gpu_worker.Worker` 的跨引擎 MCCL 权重热更新扩展。

    使用方式：
        `LLM(..., worker_extension_cls="disagg_grpo.vllm_refit_worker.DisaggGrpoVllmWorkerExtension")`
    """

    def _grpo_resolve_device(self) -> torch.device:
        dev = getattr(self, "device", None)
        if isinstance(dev, torch.device):
            return dev
        if isinstance(dev, str):
            return torch.device(dev)
        model = self.model_runner.model
        return next(model.parameters()).device

    def _grpo_get_or_alloc_recv_buf(self, numel: int, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
        """复用固定 `<= 512 MiB` 设备接收缓冲区，避免热更新期间反复 cuda/musaMalloc。"""
        max_bytes = 512 * 1024 * 1024
        need_bytes = int(numel) * torch.empty((), dtype=dtype).element_size()
        if need_bytes > max_bytes:
            raise ValueError(
                f"单桶接收缓冲需求 {need_bytes / (1024**2):.1f} MiB 超过硬上限 512 MiB，请切分超大参数"
            )

        cache: dict[str, torch.Tensor] = getattr(self, "_grpo_recv_buffers", None)  # type: ignore[assignment]
        if cache is None:
            cache = {}
            self._grpo_recv_buffers = cache

        key = dtype_to_str(dtype)
        buf = cache.get(key)
        if buf is None or int(buf.numel()) < int(numel) or buf.device != device:
            buf = torch.empty(int(numel), dtype=dtype, device=device)
            cache[key] = buf
        return buf[: int(numel)]

    def grpo_init_weight_sync_group(
        self,
        master_address: str,
        master_port: int,
        rank_offset: int,
        world_size: int,
    ) -> dict[str, Any]:
        """创建独立的 `StatelessProcessGroup` + `PyNcclCommunicator`（自动加载 `libmccl.so`）。"""
        from vllm.distributed.device_communicators.pynccl import PyNcclCommunicator
        from vllm.distributed.utils import StatelessProcessGroup

        sleep_avail = False
        platform_name = "unknown"
        try:
            from vllm.platforms import current_platform

            sleep_avail = bool(current_platform.is_sleep_mode_available())
            platform_name = str(getattr(current_platform, "device_name", type(current_platform).__name__))
        except Exception:
            pass

        local_tp_rank = int(getattr(self, "rank", 0))
        refit_rank = int(rank_offset) + local_tp_rank
        dev = self._grpo_resolve_device()

        pg = StatelessProcessGroup.create(
            host=str(master_address),
            port=int(master_port),
            rank=refit_rank,
            world_size=int(world_size),
        )
        comm = PyNcclCommunicator(pg, device=dev)

        self._grpo_weight_sync_pg = pg
        self._grpo_weight_sync_comm = comm
        self._grpo_weight_sync_rank = refit_rank
        self._grpo_weight_sync_world_size = int(world_size)
        self._grpo_partial_staging = {}
        self._grpo_recv_buffers = {}
        self._grpo_sleep_mode_available = sleep_avail

        return {
            "refit_rank": refit_rank,
            "world_size": int(world_size),
            "device": str(dev),
            "platform": platform_name,
            "is_sleep_mode_available": sleep_avail,
        }

    def grpo_receive_weight_bucket(
        self,
        param_specs: Sequence[ParamBucketSpec],
        bucket_numel: int,
        dtype_str: str,
        src_rank: int = 0,
    ) -> dict[str, Any]:
        """通过 `PyNcclCommunicator.broadcast` 接收单个权重桶并原位加载至活体 vLLM 模型。"""
        comm = getattr(self, "_grpo_weight_sync_comm", None)
        if comm is None:
            raise RuntimeError("尚未调用 grpo_init_weight_sync_group 初始化跨引擎通信组")

        dev = self._grpo_resolve_device()
        dt = str_to_dtype(dtype_str)
        buf = self._grpo_get_or_alloc_recv_buf(int(bucket_numel), dt, dev)
        stream = _current_device_stream(dev)

        _sync_device(dev)
        t0 = time.perf_counter()
        if stream is not None:
            comm.broadcast(buf, src=int(src_rank), stream=stream)
        else:
            comm.broadcast(buf, src=int(src_rank))
        _sync_device(dev)
        t1 = time.perf_counter()

        partial_staging: dict[str, torch.Tensor] = getattr(self, "_grpo_partial_staging", None)  # type: ignore[assignment]
        if partial_staging is None:
            partial_staging = {}
            self._grpo_partial_staging = partial_staging

        weights = unpack_bucket_to_named_tensors(buf, param_specs, partial_staging=partial_staging)
        if weights:
            self.model_runner.model.load_weights(weights=weights)
        _sync_device(dev)
        t2 = time.perf_counter()

        return {
            "comm_ms": (t1 - t0) * 1e3,
            "load_ms": (t2 - t1) * 1e3,
            "n_tensors": len(weights),
            "bucket_bytes": int(bucket_numel) * buf.element_size(),
        }

    def grpo_receive_weight_buckets(
        self,
        bucket_jobs: Sequence[tuple[Sequence[ParamBucketSpec], int, str]],
        src_rank: int = 0,
    ) -> dict[str, Any]:
        """单次 RPC 内连续接收整批权重桶，消除桶间 ZMQ 往返抖动。"""
        total_comm = 0.0
        total_load = 0.0
        total_tensors = 0
        total_bytes = 0
        for specs, numel, dt_str in bucket_jobs:
            res = self.grpo_receive_weight_bucket(specs, numel, dt_str, src_rank=src_rank)
            total_comm += float(res["comm_ms"])
            total_load += float(res["load_ms"])
            total_tensors += int(res["n_tensors"])
            total_bytes += int(res["bucket_bytes"])
        return {
            "comm_ms": total_comm,
            "load_ms": total_load,
            "n_tensors": total_tensors,
            "num_buckets": len(bucket_jobs),
            "total_bytes": total_bytes,
        }

    def grpo_receive_single_weight(
        self,
        name: str,
        shape: Sequence[int],
        dtype_str: str,
        src_rank: int = 0,
    ) -> dict[str, Any]:
        """逐张量 MCCL 广播接收（用于 `per_tensor` 性能对照基准）。"""
        comm = getattr(self, "_grpo_weight_sync_comm", None)
        if comm is None:
            raise RuntimeError("尚未调用 grpo_init_weight_sync_group 初始化跨引擎通信组")

        dev = self._grpo_resolve_device()
        dt = str_to_dtype(dtype_str)
        shape_t = tuple(int(d) for d in shape)
        tensor = torch.empty(shape_t, dtype=dt, device=dev)
        stream = _current_device_stream(dev)

        _sync_device(dev)
        t0 = time.perf_counter()
        if stream is not None:
            comm.broadcast(tensor, src=int(src_rank), stream=stream)
        else:
            comm.broadcast(tensor, src=int(src_rank))
        _sync_device(dev)
        t1 = time.perf_counter()

        self.model_runner.model.load_weights(weights=[(str(name), tensor)])
        _sync_device(dev)
        t2 = time.perf_counter()
        return {
            "comm_ms": (t1 - t0) * 1e3,
            "load_ms": (t2 - t1) * 1e3,
            "n_tensors": 1,
            "bytes": int(tensor.numel()) * tensor.element_size(),
        }

    def grpo_receive_single_weights_batch(
        self,
        tensor_specs: Sequence[tuple[str, Sequence[int], str]],
        src_rank: int = 0,
    ) -> dict[str, Any]:
        """逐张量接收整模型参数（每次仍真实发起独立 `pynccl.broadcast` + `load_weights`）。"""
        total_comm = 0.0
        total_load = 0.0
        total_bytes = 0
        for name, shape, dt_str in tensor_specs:
            res = self.grpo_receive_single_weight(name, shape, dt_str, src_rank=src_rank)
            total_comm += float(res["comm_ms"])
            total_load += float(res["load_ms"])
            total_bytes += int(res["bytes"])
        return {
            "comm_ms": total_comm,
            "load_ms": total_load,
            "n_tensors": len(tensor_specs),
            "total_bytes": total_bytes,
        }

    def grpo_reload_weights_from_disk(self, weights_path: str) -> dict[str, Any]:
        """磁盘/共享内存落盘中转重载基线（支持 `.safetensors` 或 `.pt`）。"""
        dev = self._grpo_resolve_device()
        _sync_device(dev)
        t0 = time.perf_counter()
        weights: list[tuple[str, torch.Tensor]] = []
        total_bytes = 0
        if weights_path.endswith(".safetensors"):
            from safetensors import safe_open

            with safe_open(weights_path, framework="pt", device="cpu") as sf:
                for key in sf.keys():
                    t = sf.get_tensor(key)
                    total_bytes += int(t.numel()) * int(t.element_size())
                    weights.append((key, t))
        else:
            sd = torch.load(weights_path, map_location="cpu", weights_only=True)
            for key, t in sd.items():
                total_bytes += int(t.numel()) * int(t.element_size())
                weights.append((str(key), t))
        t1 = time.perf_counter()

        self.model_runner.model.load_weights(weights=weights)
        _sync_device(dev)
        t2 = time.perf_counter()
        return {
            "io_ms": (t1 - t0) * 1e3,
            "load_ms": (t2 - t1) * 1e3,
            "n_tensors": len(weights),
            "total_bytes": total_bytes,
        }

    def grpo_compute_weight_digest(
        self,
        sample_names: Sequence[str] | None = None,
        full_digest: bool = True,
    ) -> dict[str, Any]:
        """对当前活体 vLLM 模型权重计算融合无关的规范 SHA-256 指纹与探针精确值。"""
        model = self.model_runner.model
        hf_cfg = getattr(getattr(self, "model_config", None), "hf_config", None) or getattr(model, "config", None)
        num_heads = getattr(hf_cfg, "num_attention_heads", None)
        num_kv_heads = getattr(hf_cfg, "num_key_value_heads", None)
        head_dim = getattr(hf_cfg, "head_dim", None)
        if head_dim is None and num_heads and getattr(hf_cfg, "hidden_size", None):
            head_dim = int(hf_cfg.hidden_size) // int(num_heads)

        return compute_canonical_weight_digest(
            model.named_parameters(),
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            sample_names=sample_names,
            full_digest=full_digest,
        )

    def grpo_destroy_weight_sync_group(self) -> bool:
        """安全释放跨引擎通信组与暂存显存缓冲。"""
        self._grpo_partial_staging = {}
        self._grpo_recv_buffers = {}
        comm = getattr(self, "_grpo_weight_sync_comm", None)
        if comm is not None:
            self._grpo_weight_sync_comm = None
            del comm
        pg = getattr(self, "_grpo_weight_sync_pg", None)
        if pg is not None:
            self._grpo_weight_sync_pg = None
            del pg
        return True
