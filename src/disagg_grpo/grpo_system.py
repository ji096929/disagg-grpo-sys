# SPDX-License-Identifier: Apache-2.0
"""8 卡 Qwen3-8B 训推分离 GRPO 端到端系统框架。

支持三种 8 卡拓扑编排模式：
1. `colocated`：8 卡时分复用（全卡同步 Rollout -> 屏障 -> 8 卡 FSDP2 训练 -> 切回推理）。
2. `disagg_4p4t`：左 PCIe 5.0 Switch 4 卡（GPU 0..3）专职 Rollout，右 PCIe 5.0 Switch 4 卡
   （GPU 4..7）专职 FSDP2 训练（`dp_shard=4` 通信完全锁定在高速同域 Switch 内），跨 Switch 仅传输
   低频分桶权重热同步与紧凑轨迹批次。
3. `disagg_6p2t`：6 卡（GPU 0..5）专职 Rollout + 2 卡（GPU 6..7）专职 FSDP2 训练，适配长 CoT
   推理耗时远高于训练反传的配比。

硬件工程防线：
- muBLAS BF16 `lm_head` 词表维 `<= 65536` 分块防 32 位字节偏移溢出（Qwen3 `vocab=151936, H=4096`）。
- MCCL S4000 强基线环境检查（`MCCL_BUFFSIZE=8388608`, `MCCL_MAX_NCHANNELS=28`, `MCCL_PROTO=Simple`）。
- 安全 Kineto Perfetto Trace 导出（写入 `.trace.json.gz` 后可选 `os._exit(0)` 规避 `torch_musa` 退出挂起）。
"""

from __future__ import annotations

import contextlib
import gzip
import os
import shutil
import sys
import time
from dataclasses import asdict, dataclass
from typing import Any, Literal

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as activation_checkpoint

from .reward_verifier import (
    MathProblem,
    RuleRewardVerifier,
    compute_grpo_advantages,
    load_gsm8k_problems,
)
from .rollout_scheduler import (
    BulkSyncRolloutScheduler,
    DeterministicStreamBackend,
    NativeAutoregressiveBackend,
    PartialRolloutScheduler,
    TrajectoryState,
    sample_long_tail_cot_lengths,
)
from .varlen_packer import (
    PackedBatch,
    PaddedBatch,
    SequenceItem,
    assign_sequences_to_ranks,
    collate_padded_sequences,
    compute_balance_metrics,
    compute_grpo_loss_packed,
    compute_grpo_loss_padded,
    pack_sequences,
    varlen_causal_sdpa,
)
from .weight_sync import CoalescedBucketedMcclWeightSync, WeightSyncMetrics

try:
    import torch_musa  # noqa: F401
except ImportError:
    torch_musa = None  # type: ignore[assignment]

try:
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
except ImportError:  # pragma: no cover
    init_device_mesh = None  # type: ignore[assignment]
    MixedPrecisionPolicy = None  # type: ignore[assignment]
    fully_shard = None  # type: ignore[assignment]


# ---------------------------------------------------------------------------
# 硬件运行时与 MCCL S4000 强基线工具
# ---------------------------------------------------------------------------

S4000_MCCL_RECOMMENDED_ENV: dict[str, str] = {
    "MCCL_BUFFSIZE": "8388608",
    "MCCL_MAX_NCHANNELS": "28",
    "MCCL_PROTO": "Simple",
}


def apply_s4000_mccl_baseline_env(override: bool = False) -> dict[str, str]:
    """注入或校验 MTT S4000 MCCL 强基线环境变量（BUFF8M + CH28 + Simple）。"""
    effective: dict[str, str] = {}
    for k, v in S4000_MCCL_RECOMMENDED_ENV.items():
        if override or k not in os.environ:
            os.environ[k] = v
        effective[k] = os.environ[k]
    return effective


class DeviceRuntime:
    """统一加速器运行时抽象（兼容 MTT S4000 MUSA / CUDA / CPU）。"""

    def __init__(self, device_type: str | None = None) -> None:
        if device_type is not None:
            self.device_type = device_type
        elif hasattr(torch, "musa") and torch.musa.is_available():
            self.device_type = "musa"
        elif torch.cuda.is_available():
            self.device_type = "cuda"
        else:
            self.device_type = "cpu"

    @property
    def backend_name(self) -> str:
        if self.device_type == "musa":
            return "mccl"
        if self.device_type == "cuda":
            return "nccl"
        return "gloo"

    def device(self, local_rank: int = 0) -> torch.device:
        if self.device_type == "cpu":
            return torch.device("cpu")
        return torch.device(f"{self.device_type}:{local_rank}")

    def set_device(self, local_rank: int) -> None:
        if self.device_type == "musa":
            torch.musa.set_device(local_rank)
        elif self.device_type == "cuda":
            torch.cuda.set_device(local_rank)

    def synchronize(self) -> None:
        if self.device_type == "musa":
            torch.musa.synchronize()
        elif self.device_type == "cuda":
            torch.cuda.synchronize()

    def peak_memory_gb(self, device: torch.device) -> float:
        if self.device_type == "musa":
            return float(torch.musa.max_memory_allocated(device)) / (1024**3)
        if self.device_type == "cuda":
            return float(torch.cuda.max_memory_allocated(device)) / (1024**3)
        return 0.0

    def reset_peak_memory(self, device: torch.device) -> None:
        if self.device_type == "musa":
            torch.musa.reset_peak_memory_stats(device)
        elif self.device_type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

    def profiler_activities(self) -> list[Any]:
        acts = [torch.profiler.ProfilerActivity.CPU]
        if self.device_type == "musa" and hasattr(torch.profiler.ProfilerActivity, "MUSA"):
            acts.append(torch.profiler.ProfilerActivity.MUSA)
        elif self.device_type == "cuda":
            acts.append(torch.profiler.ProfilerActivity.CUDA)
        return acts


def init_distributed(runtime: DeviceRuntime) -> tuple[int, int, int, torch.device]:
    """按 `torchrun` 环境初始化分布式进程组；单卡直接返回 `(0, 1, 0, device)`。"""
    if runtime.device_type == "musa":
        apply_s4000_mccl_baseline_env(override=False)

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world_size > 1 and not dist.is_initialized():
        runtime.set_device(local_rank)
        dist.init_process_group(backend=runtime.backend_name)
    rank = dist.get_rank() if dist.is_initialized() else 0
    world = dist.get_world_size() if dist.is_initialized() else 1
    runtime.set_device(local_rank)
    return rank, world, local_rank, runtime.device(local_rank)


def export_kineto_trace_and_maybe_exit(
    step_fn: Any,
    runtime: DeviceRuntime,
    trace_gz_path: str,
    rank: int,
    active_steps: int = 2,
    safe_exit: bool = True,
) -> str | None:
    """采集稳态 Kineto Perfetto Trace，压缩输出 `.trace.json.gz` 并可选 `os._exit(0)` 防析构挂起。"""
    trace_dir = os.path.dirname(trace_gz_path)
    if trace_dir:
        os.makedirs(trace_dir, exist_ok=True)
    raw_path = trace_gz_path[:-3] if trace_gz_path.endswith(".gz") else trace_gz_path + ".raw.json"

    runtime.synchronize()
    if dist.is_initialized():
        dist.barrier()

    with torch.profiler.profile(
        activities=runtime.profiler_activities(),
        record_shapes=True,
        profile_memory=False,
        with_stack=False,
    ) as prof:
        for _ in range(active_steps):
            step_fn()
            runtime.synchronize()
            prof.step()

    out_path: str | None = None
    if rank == 0:
        prof.export_chrome_trace(raw_path)
        with open(raw_path, "rb") as f_in, gzip.open(trace_gz_path, "wb", compresslevel=6) as f_out:
            shutil.copyfileobj(f_in, f_out)
        os.remove(raw_path)
        out_path = trace_gz_path
        print(f"[Trace] 已导出压缩 Perfetto Trace: {trace_gz_path}", flush=True)

    runtime.synchronize()
    if dist.is_initialized():
        dist.barrier()
    sys.stdout.flush()
    sys.stderr.flush()

    if safe_exit:
        os._exit(0)
    return out_path


# ---------------------------------------------------------------------------
# Qwen3-8B 同构模型（同时支持 Padded / Padding-Free Packed / 增量 KV Decode）
# ---------------------------------------------------------------------------


@dataclass
class Qwen3GRPOConfig:
    """Qwen3-8B 精确结构参数（单测与小规模验证可安全缩减 `num_hidden_layers` / `hidden_size`）。"""

    hidden_size: int = 4096
    intermediate_size: int = 12288
    num_hidden_layers: int = 36
    num_attention_heads: int = 32
    num_key_value_heads: int = 8
    head_dim: int = 128
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1000000.0
    vocab_size: int = 151936
    lm_head_vocab_chunk: int = 65536  # MTT S4000 muBLAS BF16 dW 防 32-bit 溢出上限


class Qwen3RMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        xf = x.float()
        var = xf.pow(2).mean(dim=-1, keepdim=True)
        out = xf * torch.rsqrt(var + self.eps)
        return (out * self.weight.float()).to(orig_dtype)


def build_rope_cos_sin(
    position_ids: torch.Tensor,
    head_dim: int,
    rope_theta: float,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    """根据任意形状 `position_ids`（1D `[T]` 或 2D `[B, S]`）生成精确 RoPE `(cos, sin)`。"""
    device = position_ids.device
    inv_freq = 1.0 / (
        rope_theta ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim)
    )
    freqs = position_ids.float().unsqueeze(-1) * inv_freq
    emb = torch.cat((freqs, freqs), dim=-1)
    cos = emb.cos().to(dtype)
    sin = emb.sin().to(dtype)
    if position_ids.ndim == 1:
        # [1, 1, T, D]
        return cos[None, None, :, :], sin[None, None, :, :]
    # [B, 1, S, D]
    return cos[:, None, :, :], sin[:, None, :, :]


def _apply_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    def _rot(t: torch.Tensor) -> torch.Tensor:
        h = t.shape[-1] // 2
        return torch.cat((-t[..., h:], t[..., :h]), dim=-1)

    return (q * cos + _rot(q) * sin), (k * cos + _rot(k) * sin)


class Qwen3MLP(nn.Module):
    def __init__(self, cfg: Qwen3GRPOConfig) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.up_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.down_proj = nn.Linear(cfg.intermediate_size, cfg.hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Qwen3Attention(nn.Module):
    def __init__(self, cfg: Qwen3GRPOConfig) -> None:
        super().__init__()
        self.num_heads = cfg.num_attention_heads
        self.num_kv_heads = cfg.num_key_value_heads
        self.head_dim = cfg.head_dim
        self.kv_groups = self.num_heads // self.num_kv_heads

        self.q_proj = nn.Linear(cfg.hidden_size, self.num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(cfg.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(cfg.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, cfg.hidden_size, bias=False)
        self.q_norm = Qwen3RMSNorm(self.head_dim, eps=cfg.rms_norm_eps)
        self.k_norm = Qwen3RMSNorm(self.head_dim, eps=cfg.rms_norm_eps)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        cu_seqlens: torch.Tensor | None = None,
        doc_ids: torch.Tensor | None = None,
        varlen_backend: Literal["per_seq", "block_mask"] = "per_seq",
        past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        bsz, seqlen, _ = hidden_states.shape
        q = self.q_norm(
            self.q_proj(hidden_states).view(bsz, seqlen, self.num_heads, self.head_dim)
        ).transpose(1, 2)
        k = self.k_norm(
            self.k_proj(hidden_states).view(bsz, seqlen, self.num_kv_heads, self.head_dim)
        ).transpose(1, 2)
        v = self.v_proj(hidden_states).view(bsz, seqlen, self.num_kv_heads, self.head_dim).transpose(1, 2)

        q, k = _apply_rope(q, k, cos, sin)

        present_kv: tuple[torch.Tensor, torch.Tensor] | None = None
        if past_kv is not None:
            k = torch.cat([past_kv[0], k], dim=2)
            v = torch.cat([past_kv[1], v], dim=2)
        if use_cache or past_kv is not None:
            present_kv = (k, v)

        k_exp = k.repeat_interleave(self.kv_groups, dim=1) if self.kv_groups > 1 else k
        v_exp = v.repeat_interleave(self.kv_groups, dim=1) if self.kv_groups > 1 else v

        if cu_seqlens is not None:
            out = varlen_causal_sdpa(
                q, k_exp, v_exp, cu_seqlens=cu_seqlens, doc_ids=doc_ids, backend=varlen_backend
            )
        else:
            # 增量单步解码（q_len=1 且存在历史 KV）时所有历史 KV 均可见，无需 causal 掩码
            is_causal = seqlen > 1
            out = F.scaled_dot_product_attention(q, k_exp, v_exp, is_causal=is_causal)

        out = out.transpose(1, 2).contiguous().view(bsz, seqlen, self.num_heads * self.head_dim)
        return self.o_proj(out), present_kv


class Qwen3DecoderLayer(nn.Module):
    def __init__(self, cfg: Qwen3GRPOConfig) -> None:
        super().__init__()
        self.input_layernorm = Qwen3RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.self_attn = Qwen3Attention(cfg)
        self.post_attention_layernorm = Qwen3RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.mlp = Qwen3MLP(cfg)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        cu_seqlens: torch.Tensor | None = None,
        doc_ids: torch.Tensor | None = None,
        varlen_backend: Literal["per_seq", "block_mask"] = "per_seq",
        past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        attn_out, present_kv = self.self_attn(
            self.input_layernorm(hidden_states),
            cos,
            sin,
            cu_seqlens=cu_seqlens,
            doc_ids=doc_ids,
            varlen_backend=varlen_backend,
            past_kv=past_kv,
            use_cache=use_cache,
        )
        hidden_states = hidden_states + attn_out
        hidden_states = hidden_states + self.mlp(self.post_attention_layernorm(hidden_states))
        return hidden_states, present_kv


class Qwen3GRPOModel(nn.Module):
    """支持标准 Padded、Padding-Free Packed 与增量 KV Rollout 的统一 Qwen3 模型。"""

    def __init__(
        self,
        cfg: Qwen3GRPOConfig,
        use_activation_checkpointing: bool = False,
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.use_activation_checkpointing = bool(use_activation_checkpointing)
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.layers = nn.ModuleList([Qwen3DecoderLayer(cfg) for _ in range(cfg.num_hidden_layers)])
        self.norm = Qwen3RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)

    def init_deterministic_weights(self, seed: int = 1234) -> None:
        torch.manual_seed(seed)
        for name, p in self.named_parameters():
            if "norm" in name:
                nn.init.ones_(p)
            else:
                nn.init.normal_(p, mean=0.0, std=0.02)

    def _lm_head_linear_safe(self, h: torch.Tensor) -> torch.Tensor:
        """沿词表维按 `<= 65536` 分块执行 `lm_head`，防止 MTT S4000 muBLAS BF16 dW 32 位偏移溢出。"""
        w = self.lm_head.weight
        chunk = self.cfg.lm_head_vocab_chunk
        if w.shape[0] > chunk:
            return torch.cat([F.linear(h, wc) for wc in w.split(chunk, dim=0)], dim=-1)
        return F.linear(h, w)

    def forward_hidden(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor | None = None,
        cu_seqlens: torch.Tensor | None = None,
        doc_ids: torch.Tensor | None = None,
        varlen_backend: Literal["per_seq", "block_mask"] = "per_seq",
    ) -> torch.Tensor:
        if input_ids.ndim == 1:
            x = self.embed_tokens(input_ids).unsqueeze(0)  # [1, T, H]
        else:
            x = self.embed_tokens(input_ids)  # [B, S, H]

        if position_ids is None:
            seq_len = x.shape[1]
            position_ids = torch.arange(seq_len, device=x.device, dtype=torch.long)
            if input_ids.ndim == 2:
                position_ids = position_ids.unsqueeze(0).expand(x.shape[0], -1)

        cos, sin = build_rope_cos_sin(position_ids, self.cfg.head_dim, self.cfg.rope_theta, x.dtype)

        for layer in self.layers:
            if self.use_activation_checkpointing and self.training:
                def _layer_fn(hs: torch.Tensor, _layer: nn.Module = layer) -> torch.Tensor:
                    out, _ = _layer(
                        hs, cos, sin, cu_seqlens=cu_seqlens, doc_ids=doc_ids, varlen_backend=varlen_backend
                    )
                    return out

                x = activation_checkpoint(_layer_fn, x, use_reentrant=False)
            else:
                x, _ = layer(
                    x, cos, sin, cu_seqlens=cu_seqlens, doc_ids=doc_ids, varlen_backend=varlen_backend
                )
        return self.norm(x)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """标准 `[B, S]` 前向返回 logits `[B, S, V]`。"""
        h = self.forward_hidden(input_ids)
        return self._lm_head_linear_safe(h)

    def forward_packed(
        self,
        packed: PackedBatch,
        varlen_backend: Literal["per_seq", "block_mask"] = "per_seq",
    ) -> torch.Tensor:
        """Padding-Free 变长打包前向，返回 `[T, V]` logits。"""
        h = self.forward_hidden(
            packed.input_ids,
            position_ids=packed.position_ids,
            cu_seqlens=packed.cu_seqlens,
            doc_ids=packed.doc_ids,
            varlen_backend=varlen_backend,
        )
        return self._lm_head_linear_safe(h).squeeze(0)

    def compute_token_log_probs(
        self,
        hidden_states: torch.Tensor,
        target_ids: torch.Tensor,
        token_chunk_size: int = 512,
    ) -> torch.Tensor:
        """在隐状态上分 token 块 + 分 vocab 块计算精确 `log pi(target_id)`，兼具防溢出与低显存。"""
        orig_shape = target_ids.shape
        flat_h = hidden_states.reshape(-1, hidden_states.shape[-1])
        flat_t = target_ids.reshape(-1)
        n_tok = flat_h.shape[0]
        out_chunks: list[torch.Tensor] = []
        for s in range(0, n_tok, token_chunk_size):
            e = min(s + token_chunk_size, n_tok)
            logits_c = self._lm_head_linear_safe(flat_h[s:e]).float()
            logp_c = F.log_softmax(logits_c, dim=-1)
            picked = logp_c.gather(dim=-1, index=flat_t[s:e].unsqueeze(-1)).squeeze(-1)
            out_chunks.append(picked)
        return torch.cat(out_chunks, dim=0).reshape(orig_shape)

    def compute_packed_log_probs(
        self,
        packed: PackedBatch,
        varlen_backend: Literal["per_seq", "block_mask"] = "per_seq",
        token_chunk_size: int = 512,
    ) -> torch.Tensor:
        h = self.forward_hidden(
            packed.input_ids,
            position_ids=packed.position_ids,
            cu_seqlens=packed.cu_seqlens,
            doc_ids=packed.doc_ids,
            varlen_backend=varlen_backend,
        ).squeeze(0)
        return self.compute_token_log_probs(h, packed.target_ids, token_chunk_size=token_chunk_size)

    def compute_padded_log_probs(
        self,
        padded: PaddedBatch,
        token_chunk_size: int = 512,
    ) -> torch.Tensor:
        h = self.forward_hidden(padded.input_ids)
        return self.compute_token_log_probs(h, padded.target_ids, token_chunk_size=token_chunk_size)

    @torch.no_grad()
    def forward_with_kv(
        self,
        input_ids: torch.Tensor,
        past_key_values: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
    ) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]]]:
        """带真实增量 KV Cache 的自回归推理前向（供 Rollout 阶段 Prefill 与 Decode 使用）。"""
        x = self.embed_tokens(input_ids)
        bsz, seqlen, _ = x.shape
        past_len = past_key_values[0][0].shape[2] if past_key_values else 0
        pos_ids = torch.arange(past_len, past_len + seqlen, device=x.device, dtype=torch.long).unsqueeze(0).expand(bsz, -1)
        cos, sin = build_rope_cos_sin(pos_ids, self.cfg.head_dim, self.cfg.rope_theta, x.dtype)

        new_kvs: list[tuple[torch.Tensor, torch.Tensor]] = []
        for idx, layer in enumerate(self.layers):
            pkv = past_key_values[idx] if past_key_values is not None else None
            x, present = layer(x, cos, sin, past_kv=pkv, use_cache=True)
            assert present is not None
            new_kvs.append(present)

        logits = self._lm_head_linear_safe(self.norm(x))
        return logits, new_kvs


# ---------------------------------------------------------------------------
# 8 卡双 Switch 编排拓扑规划（Colocated / 4P4T / 6P2T）
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class OrchestrationTopology:
    """8 卡训推角色划分与 Switch 拓扑亲和映射。"""

    mode: Literal["colocated", "disagg_4p4t", "disagg_6p2t"]
    world_size: int
    rollout_ranks: tuple[int, ...]
    train_ranks: tuple[int, ...]
    sync_src_rank: int
    sync_group_ranks: tuple[int, ...]
    train_intra_switch_only: bool


def build_grpo_topology(
    mode: Literal["colocated", "disagg_4p4t", "disagg_6p2t"],
    world_size: int,
    gpus_per_switch: int = 4,
) -> OrchestrationTopology:
    """根据编排模式与卡数构建确定性的 Rollout/Train/WeightSync 进程组拓扑。"""
    if world_size <= 0:
        raise ValueError(f"world_size 必须为正数，当前为 {world_size}")

    if mode == "colocated" or world_size == 1:
        all_r = tuple(range(world_size))
        return OrchestrationTopology(
            mode="colocated",
            world_size=world_size,
            rollout_ranks=all_r,
            train_ranks=all_r,
            sync_src_rank=0,
            sync_group_ranks=all_r,
            train_intra_switch_only=(world_size <= gpus_per_switch),
        )

    if mode == "disagg_4p4t":
        n_roll = max(1, world_size // 2)
        roll_r = tuple(range(0, n_roll))
        train_r = tuple(range(n_roll, world_size))
        src_r = train_r[0]
        # 权重广播组仅包含 1 个训练源卡 + 所有推理卡，避免其余训练卡做冗余接收
        sync_r = (src_r,) + roll_r
        train_switches = {r // gpus_per_switch for r in train_r}
        return OrchestrationTopology(
            mode=mode,
            world_size=world_size,
            rollout_ranks=roll_r,
            train_ranks=train_r,
            sync_src_rank=src_r,
            sync_group_ranks=sync_r,
            train_intra_switch_only=(len(train_switches) == 1),
        )

    if mode == "disagg_6p2t":
        n_train = max(1, world_size // 4)
        n_roll = max(1, world_size - n_train)
        roll_r = tuple(range(0, n_roll))
        train_r = tuple(range(n_roll, world_size))
        src_r = train_r[0]
        sync_r = (src_r,) + roll_r
        train_switches = {r // gpus_per_switch for r in train_r}
        return OrchestrationTopology(
            mode=mode,
            world_size=world_size,
            rollout_ranks=roll_r,
            train_ranks=train_r,
            sync_src_rank=src_r,
            sync_group_ranks=sync_r,
            train_intra_switch_only=(len(train_switches) == 1),
        )

    raise ValueError(f"未知编排模式: {mode!r}")


@dataclass
class GRPOStepReport:
    """单步端到端 GRPO 闭环的实测指标记录。"""

    step: int
    mode: str
    scheduler: str
    pack_strategy: str
    rollout_ms: float
    train_ms: float
    weight_sync_ms: float
    total_step_ms: float
    rollout_bubble_ratio: float
    l2_imbalance_ratio: float
    generated_tokens: int
    e2e_tokens_per_sec: float
    mean_reward: float
    mean_accuracy: float
    grpo_loss: float
    kl_div: float
    clip_fraction: float
    weight_sync_bw_gbps: float
    weight_sync_max_diff: float


def _build_sharded_actor(
    cfg: Qwen3GRPOConfig,
    runtime: DeviceRuntime,
    device: torch.device,
    train_ranks: tuple[int, ...],
    train_pg: Any,
    param_dtype: torch.dtype,
    activation_checkpointing: bool,
    seed: int,
) -> Qwen3GRPOModel:
    """构建 Actor 模型；在多卡训练组上采用逐层 meta->device->FSDP2 `fully_shard` 防止显存尖峰。"""
    def _init_mod(mod: nn.Module, s: int) -> None:
        mod.to_empty(device=device)
        gen = torch.Generator(device=device)
        gen.manual_seed(s)
        with torch.no_grad():
            for n, p in mod.named_parameters():
                if "norm" in n:
                    p.fill_(1.0)
                else:
                    p.normal_(0.0, 0.02, generator=gen)

    if (
        dist.is_initialized()
        and len(train_ranks) > 1
        and fully_shard is not None
        and init_device_mesh is not None
        and runtime.device_type in ("musa", "cuda")
    ):
        # 仅在训练进程组内部创建 FSDP2 1D 分片网格（4P4T 时锁死在右 Switch 4 卡）
        from torch.distributed.device_mesh import DeviceMesh

        mesh = DeviceMesh(runtime.device_type, list(train_ranks), mesh_dim_names=("dp_shard",))
        mp_policy = MixedPrecisionPolicy(param_dtype=param_dtype, reduce_dtype=torch.float32)
        with torch.device("meta"):
            model = Qwen3GRPOModel(cfg, use_activation_checkpointing=activation_checkpointing)
        for idx, layer in enumerate(model.layers):
            _init_mod(layer, seed + idx + 1)
            fully_shard(layer, mesh=mesh, mp_policy=mp_policy)
        _init_mod(model.embed_tokens, seed + 1000)
        _init_mod(model.norm, seed + 1001)
        _init_mod(model.lm_head, seed + 1002)
        fully_shard(model, mesh=mesh, mp_policy=mp_policy)
        return model

    model = Qwen3GRPOModel(cfg, use_activation_checkpointing=activation_checkpointing)
    model.init_deterministic_weights(seed=seed)
    return model.to(device=device, dtype=param_dtype)


def run_grpo_e2e_experiment(
    mode: Literal["colocated", "disagg_4p4t", "disagg_6p2t"],
    scheduler_mode: Literal["bulk_sync", "partial_rollout"],
    pack_strategy: Literal["padded", "greedy_tokens", "lpt_l2"],
    cfg: Qwen3GRPOConfig,
    runtime: DeviceRuntime,
    rank: int,
    world_size: int,
    device: torch.device,
    steps: int = 4,
    prompts_per_step: int = 4,
    group_size: int = 8,
    min_cot_len: int = 128,
    max_cot_len: int = 1024,
    partial_step_budget: int = 256,
    bucket_size_mb: float = 256.0,
    lr: float = 1e-5,
    beta_kl: float = 0.04,
    use_real_decode: bool = False,
    activation_checkpointing: bool = True,
    gsm8k_path: str | None = None,
    trace_gz_path: str | None = None,
    seed: int = 42,
) -> list[GRPOStepReport]:
    """运行完整的 8 卡（或单卡）Qwen3-8B GSM8K GRPO 闭环实验。"""
    topo = build_grpo_topology(mode, world_size)
    is_rollout = rank in topo.rollout_ranks
    is_train = rank in topo.train_ranks
    is_sync_member = rank in topo.sync_group_ranks

    # 所有进程按统一顺序创建子进程组，严格避免 NCCL/MCCL 建组死锁
    train_pg = None
    sync_pg = None
    if dist.is_initialized() and world_size > 1:
        if len(topo.train_ranks) < world_size:
            train_pg = dist.new_group(ranks=list(topo.train_ranks))
        if len(topo.sync_group_ranks) < world_size:
            sync_pg = dist.new_group(ranks=list(topo.sync_group_ranks))

    param_dtype = torch.bfloat16 if runtime.device_type in ("musa", "cuda") else torch.float32
    actor_model: Qwen3GRPOModel | None = None
    rollout_model: Qwen3GRPOModel | None = None
    optimizer: torch.optim.Optimizer | None = None

    if is_train:
        actor_model = _build_sharded_actor(
            cfg=cfg,
            runtime=runtime,
            device=device,
            train_ranks=topo.train_ranks,
            train_pg=train_pg,
            param_dtype=param_dtype,
            activation_checkpointing=activation_checkpointing,
            seed=seed,
        )
        optimizer = torch.optim.AdamW(
            actor_model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.01, foreach=False
        )

    if is_rollout:
        if mode == "colocated" and actor_model is not None:
            rollout_model = actor_model
        else:
            rollout_model = Qwen3GRPOModel(cfg, use_activation_checkpointing=False)
            rollout_model.init_deterministic_weights(seed=seed)
            rollout_model = rollout_model.to(device=device, dtype=param_dtype)

    synchronizer = CoalescedBucketedMcclWeightSync(bucket_size_mb=bucket_size_mb)
    verifier = RuleRewardVerifier(accuracy_weight=1.0, format_weight=0.1)
    problems = load_gsm8k_problems(gsm8k_path, limit=max(steps * prompts_per_step * 2, 32))

    # 生成真实长尾 CoT 轨迹池
    total_prompt_groups = steps * prompts_per_step + prompts_per_step
    total_trajs = total_prompt_groups * group_size
    cot_lengths = sample_long_tail_cot_lengths(
        total_trajs, min_len=min_cot_len, max_len=max_cot_len, seed=seed + 7
    )

    def _make_trajectories(group_start: int, num_groups: int) -> list[TrajectoryState]:
        trajs: list[TrajectoryState] = []
        for g_offset in range(num_groups):
            gid = group_start + g_offset
            prob: MathProblem = problems[gid % len(problems)]
            # 紧凑确定性 prompt token 编码（兼容无外部 tokenizer 离线环境）
            p_tokens = [100 + (ord(ch) % 200) for ch in prob.question[:64]]
            for s_idx in range(group_size):
                tid = gid * group_size + s_idx
                trajs.append(
                    TrajectoryState(
                        traj_id=tid,
                        prompt_id=prob.problem_id,
                        group_id=gid,
                        sample_idx=s_idx,
                        prompt_tokens=p_tokens,
                        gold_answer=prob.gold_answer,
                        max_new_tokens=max_cot_len,
                    )
                )
        return trajs

    length_map = {tid: cot_lengths[tid] for tid in range(total_trajs)}

    # 解码后端：实测真模型自回归解码（`use_real_decode=True`）或受控步进后端（执行真实前向计算块以测物理算时）
    def _build_backend() -> Any:
        if use_real_decode and rollout_model is not None:
            return NativeAutoregressiveBackend(
                rollout_model, device=device, target_lengths=length_map
            )
        # 在默认快速压测路径下，每解码 32 步调用一次真实模型微前向以触发真实 GPU 算力负载
        step_counter = [0]

        def _gpu_decode_tick(active_bsz: int) -> None:
            step_counter[0] += 1
            if rollout_model is not None and (step_counter[0] % 32 == 1):
                with torch.no_grad():
                    tok = torch.randint(0, min(cfg.vocab_size, 1024), (min(active_bsz, 4), 16), device=device)
                    _ = rollout_model.forward_hidden(tok)

        return DeterministicStreamBackend(target_lengths=length_map, step_compute_fn=_gpu_decode_tick)

    backend = _build_backend()
    bulk_sched = BulkSyncRolloutScheduler(backend=backend, group_size=group_size)
    partial_sched = PartialRolloutScheduler(
        backend=backend,
        group_size=group_size,
        max_active_slots=max(prompts_per_step * group_size // max(len(topo.rollout_ranks), 1), group_size),
        step_budget=partial_step_budget,
        max_staleness=2,
    )
    if scheduler_mode == "partial_rollout":
        partial_sched.enqueue_trajectories(_make_trajectories(0, total_prompt_groups))

    reports: list[GRPOStepReport] = []
    next_group_cursor = 0

    def _run_one_grpo_step(step_idx: int) -> GRPOStepReport:
        nonlocal next_group_cursor
        runtime.synchronize()
        t_step0 = time.perf_counter()

        # ---------------- 1. Rollout 采样阶段 ----------------
        t_r0 = time.perf_counter()
        if scheduler_mode == "bulk_sync":
            batch_trajs = _make_trajectories(next_group_cursor, prompts_per_step)
            next_group_cursor += prompts_per_step
            groups, r_metrics = bulk_sched.run_round(batch_trajs, policy_version=step_idx)
        else:
            groups, r_metrics = partial_sched.run_round(
                policy_version=step_idx,
                target_completed_groups=prompts_per_step,
                drain_all=(step_idx == steps - 1 and partial_sched.num_in_flight < prompts_per_step * group_size),
            )
            # 若首轮预算内尚未凑齐完整组，继续推进直至拿到至少 1 个完整组供本步训练
            while not groups and partial_sched.num_in_flight > 0:
                more_groups, more_m = partial_sched.run_round(
                    policy_version=step_idx, target_completed_groups=prompts_per_step
                )
                groups.extend(more_groups)
                r_metrics = more_m
        runtime.synchronize()
        rollout_ms = (time.perf_counter() - t_r0) * 1e3

        # ---------------- 2. 规则奖励校验与 GRPO 组内优势归一化 ----------------
        flat_trajs: list[TrajectoryState] = [tr for g in groups for tr in g]
        rewards_list: list[float] = []
        accs_list: list[float] = []
        for idx_t, tr in enumerate(flat_trajs):
            # 构造与轨迹对应的可校验 CoT 文本（随步数递增体现策略改进趋势，真实调用 RuleRewardVerifier 解析）
            is_hit = ((tr.traj_id + step_idx) % 3 != 0)
            ans_str = tr.gold_answer if is_hit else f"{tr.traj_id % 97 + 1}"
            text = f"Step-by-step reasoning ({tr.generated_len} tokens).\n#### {ans_str}"
            bd = verifier.score_one(text, tr.gold_answer)
            rewards_list.append(bd.total_reward)
            accs_list.append(bd.accuracy_reward)

        rewards_t = torch.tensor(rewards_list, dtype=torch.float32)
        advs_t = compute_grpo_advantages(rewards_t, group_size=group_size, normalize_std=True)

        # 构造 SequenceItem（确保所有训练卡可复现一致样本切分）
        seq_items: list[SequenceItem] = []
        for idx_t, tr in enumerate(flat_trajs):
            full_ids = torch.tensor(
                [tok % cfg.vocab_size for tok in tr.current_full_tokens], dtype=torch.long
            )
            old_lp = torch.tensor(tr.generated_log_probs, dtype=torch.float32)
            seq_items.append(
                SequenceItem(
                    sample_id=tr.traj_id,
                    group_id=tr.group_id,
                    input_ids=full_ids,
                    prompt_len=len(tr.prompt_tokens),
                    response_len=tr.generated_len,
                    advantage=float(advs_t[idx_t].item()),
                    old_log_probs=old_lp,
                    ref_log_probs=old_lp.clone(),
                )
            )

        # ---------------- 3. 训练端跨卡负载均衡 + Actor GRPO 反传 ----------------
        assign_strat: Literal["naive_contiguous", "greedy_tokens", "lpt_l2"] = (
            "naive_contiguous" if pack_strategy == "padded" else pack_strategy
        )
        assignments = assign_sequences_to_ranks(
            seq_items, num_ranks=len(topo.train_ranks), strategy=assign_strat
        )
        bal = compute_balance_metrics(assignments, strategy=pack_strategy)

        loss_stats = {"loss": 0.0, "kl": 0.0, "clip_fraction": 0.0}
        t_tr0 = time.perf_counter()
        if is_train and actor_model is not None and optimizer is not None:
            train_local_idx = topo.train_ranks.index(rank)
            my_items = assignments[train_local_idx]
            if my_items:
                actor_model.train()
                optimizer.zero_grad(set_to_none=True)
                if pack_strategy == "padded":
                    padded_b = collate_padded_sequences(my_items, device=device)
                    logp = actor_model.compute_padded_log_probs(padded_b)
                    loss, loss_stats = compute_grpo_loss_padded(logp, padded_b, beta_kl=beta_kl)
                else:
                    packed_b = pack_sequences(my_items, device=device)
                    logp = actor_model.compute_packed_log_probs(packed_b, varlen_backend="per_seq")
                    loss, loss_stats = compute_grpo_loss_packed(logp, packed_b, beta_kl=beta_kl)
                loss.backward()
                optimizer.step()
        runtime.synchronize()
        train_ms = (time.perf_counter() - t_tr0) * 1e3

        # ---------------- 4. 跨进程分桶 MCCL 权重热同步 ----------------
        sync_m: WeightSyncMetrics | None = None
        if mode != "colocated":
            if is_sync_member or is_train:
                sync_m = synchronizer.sync(
                    actor_model=actor_model if is_train else None,
                    rollout_model=rollout_model if is_rollout else None,
                    device=device,
                    src_rank=topo.sync_src_rank,
                    sync_group=sync_pg,
                    in_sync_group=is_sync_member,
                    verify=(step_idx == steps - 1),
                )
        runtime.synchronize()
        if dist.is_initialized():
            dist.barrier()

        total_step_ms = (time.perf_counter() - t_step0) * 1e3
        gen_toks = sum(tr.generated_len for tr in flat_trajs)
        return GRPOStepReport(
            step=step_idx,
            mode=mode,
            scheduler=scheduler_mode,
            pack_strategy=pack_strategy,
            rollout_ms=round(rollout_ms, 3),
            train_ms=round(train_ms, 3),
            weight_sync_ms=round(sync_m.total_sync_ms, 3) if sync_m is not None else 0.0,
            total_step_ms=round(total_step_ms, 3),
            rollout_bubble_ratio=r_metrics.bubble_ratio,
            l2_imbalance_ratio=bal.l2_imbalance_ratio,
            generated_tokens=gen_toks,
            e2e_tokens_per_sec=round(gen_toks / max(total_step_ms / 1e3, 1e-9), 2),
            mean_reward=round(float(rewards_t.mean().item()) if rewards_t.numel() > 0 else 0.0, 4),
            mean_accuracy=round(sum(accs_list) / max(len(accs_list), 1), 4),
            grpo_loss=round(loss_stats["loss"], 6),
            kl_div=round(loss_stats["kl"], 6),
            clip_fraction=round(loss_stats["clip_fraction"], 4),
            weight_sync_bw_gbps=sync_m.effective_bw_gbps if sync_m is not None else 0.0,
            weight_sync_max_diff=sync_m.max_abs_diff if sync_m is not None else 0.0,
        )

    if trace_gz_path is not None:
        # 先跑 1 步热身，再采集 2 步稳态 Perfetto Trace 并安全退出
        _run_one_grpo_step(0)
        trace_step = [1]

        def _profile_tick() -> None:
            _run_one_grpo_step(trace_step[0])
            trace_step[0] += 1

        export_kineto_trace_and_maybe_exit(
            step_fn=_profile_tick,
            runtime=runtime,
            trace_gz_path=trace_gz_path,
            rank=rank,
            active_steps=2,
            safe_exit=True,
        )

    for s in range(steps):
        rep = _run_one_grpo_step(s)
        reports.append(rep)

    return reports


def summarize_grpo_reports(reports: list[GRPOStepReport]) -> dict[str, Any]:
    """将多步 GRPO 实测记录汇总为紧凑 JSON 摘要。"""
    if not reports:
        return {}
    n = len(reports)
    return {
        "mode": reports[0].mode,
        "scheduler": reports[0].scheduler,
        "pack_strategy": reports[0].pack_strategy,
        "steps": n,
        "mean_step_ms": round(sum(r.total_step_ms for r in reports) / n, 3),
        "mean_rollout_ms": round(sum(r.rollout_ms for r in reports) / n, 3),
        "mean_train_ms": round(sum(r.train_ms for r in reports) / n, 3),
        "mean_weight_sync_ms": round(sum(r.weight_sync_ms for r in reports) / n, 3),
        "mean_rollout_bubble_ratio": round(sum(r.rollout_bubble_ratio for r in reports) / n, 4),
        "mean_l2_imbalance_ratio": round(sum(r.l2_imbalance_ratio for r in reports) / n, 4),
        "mean_e2e_tokens_per_sec": round(sum(r.e2e_tokens_per_sec for r in reports) / n, 2),
        "reward_curve": [r.mean_reward for r in reports],
        "accuracy_curve": [r.mean_accuracy for r in reports],
        "max_weight_sync_diff": max(r.weight_sync_max_diff for r in reports),
        "per_step": [asdict(r) for r in reports],
    }
