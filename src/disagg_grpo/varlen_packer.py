# SPDX-License-Identifier: Apache-2.0
"""痛点 3 治理：Padding-Free 变长序列打包与基于 sum(L_i^2) 二次代价的 LPT 跨卡均衡调度器。

核心问题：
- 长思维链（CoT）GRPO 训练中，轨迹长度呈严重长尾分布（如 128..2048）。
- 常规右填充（Padded Batch）将大量算力浪费在 PAD token 上；
- 仅按 token 总数 sum(L_i) 做跨卡均衡打包，仍会产生严重慢节点拖尾（Straggler），
  因为自注意力计算与带宽代价按序列长度平方 sum(L_i^2) 增长。

本模块实现：
1. 三种跨卡分配策略：`naive_contiguous` / `greedy_tokens`（仅平衡 sum(L)）vs `lpt_l2`（按 L^2 LPT 降序分配）。
2. Padding-Free 变长打包（独立 `position_ids`、`cu_seqlens`、零跨文档注意力掩码与零跨文档预测目标隔离）。
3. 精确 per-token GRPO PPO-clip 损失与 Schulman k3 KL 散度重建（同时支持 `token_mean` 与 `seq_mean` 两种口径，
   确保与常规 Padded 基线在数值与反向梯度上严格等价）。
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import torch
import torch.nn.functional as F


@dataclass
class SequenceItem:
    """单条待训练的 GRPO 轨迹样本（Prompt + Response 拼接）。"""

    sample_id: int
    group_id: int
    input_ids: torch.Tensor  # 1D int64, shape [L], L = prompt_len + response_len
    prompt_len: int
    response_len: int
    advantage: float
    old_log_probs: torch.Tensor | None = None  # 1D float, shape [response_len]
    ref_log_probs: torch.Tensor | None = None  # 1D float, shape [response_len]

    def __post_init__(self) -> None:
        if self.input_ids.ndim != 1:
            raise ValueError(f"input_ids 必须是一维张量，当前形状 {tuple(self.input_ids.shape)}")
        if self.prompt_len < 1 or self.response_len < 1:
            raise ValueError(
                f"prompt_len ({self.prompt_len}) 与 response_len ({self.response_len}) 均须 >= 1"
            )
        expected_len = self.prompt_len + self.response_len
        if int(self.input_ids.numel()) != expected_len:
            raise ValueError(
                f"input_ids 长度 ({self.input_ids.numel()}) 与 prompt_len + response_len ({expected_len}) 不一致"
            )
        if self.old_log_probs is not None and int(self.old_log_probs.numel()) != self.response_len:
            raise ValueError("old_log_probs 长度必须等于 response_len")
        if self.ref_log_probs is not None and int(self.ref_log_probs.numel()) != self.response_len:
            raise ValueError("ref_log_probs 长度必须等于 response_len")

    @property
    def total_len(self) -> int:
        return self.prompt_len + self.response_len


@dataclass
class BalanceMetrics:
    """跨卡负载均衡与 Padding 浪费统计指标。"""

    strategy: str
    num_ranks: int
    per_rank_tokens: list[int]
    per_rank_l2_cost: list[int]
    per_rank_num_seqs: list[int]
    token_imbalance_ratio: float  # max(sum L) / mean(sum L)
    l2_imbalance_ratio: float     # max(sum L^2) / mean(sum L^2)
    max_rank_l2: int
    mean_rank_l2: float
    total_valid_tokens: int
    padded_total_tokens: int
    padding_waste_ratio: float    # 1 - valid / padded


@dataclass
class PackedBatch:
    """Padding-Free 变长打包后的单卡紧凑训练批次。"""

    input_ids: torch.Tensor       # [T] int64
    position_ids: torch.Tensor    # [T] int64（每条样本独立从 0 开始，确保 RoPE 完全等价）
    cu_seqlens: torch.Tensor      # [num_seqs + 1] int32
    doc_ids: torch.Tensor         # [T] int32
    target_ids: torch.Tensor      # [T] int64（位置 t 预测 token t+1；样本尾位置被 loss_mask=False 屏蔽）
    loss_mask: torch.Tensor       # [T] bool（仅 response 对应预测位为 True）
    advantages: torch.Tensor      # [T] float32（非 response 位为 0）
    old_log_probs: torch.Tensor   # [T] float32（非 response 位为 0）
    ref_log_probs: torch.Tensor   # [T] float32（非 response 位为 0）
    seq_inv_resp_lens: torch.Tensor  # [T] float32（每条样本的 1 / response_len，用于精确还原 seq_mean）
    seq_lens: list[int]
    response_lens: list[int]
    sample_ids: list[int]
    max_seqlen: int

    def to(self, device: torch.device) -> PackedBatch:
        return PackedBatch(
            input_ids=self.input_ids.to(device, non_blocking=True),
            position_ids=self.position_ids.to(device, non_blocking=True),
            cu_seqlens=self.cu_seqlens.to(device, non_blocking=True),
            doc_ids=self.doc_ids.to(device, non_blocking=True),
            target_ids=self.target_ids.to(device, non_blocking=True),
            loss_mask=self.loss_mask.to(device, non_blocking=True),
            advantages=self.advantages.to(device, non_blocking=True),
            old_log_probs=self.old_log_probs.to(device, non_blocking=True),
            ref_log_probs=self.ref_log_probs.to(device, non_blocking=True),
            seq_inv_resp_lens=self.seq_inv_resp_lens.to(device, non_blocking=True),
            seq_lens=list(self.seq_lens),
            response_lens=list(self.response_lens),
            sample_ids=list(self.sample_ids),
            max_seqlen=self.max_seqlen,
        )


@dataclass
class PaddedBatch:
    """用于基线对照与梯度等价性校验的标准右填充批次。"""

    input_ids: torch.Tensor       # [B, S_max] int64
    attention_mask: torch.Tensor  # [B, S_max] bool
    target_ids: torch.Tensor      # [B, S_max] int64
    loss_mask: torch.Tensor       # [B, S_max] bool
    advantages: torch.Tensor      # [B, S_max] float32
    old_log_probs: torch.Tensor   # [B, S_max] float32
    ref_log_probs: torch.Tensor   # [B, S_max] float32
    seq_inv_resp_lens: torch.Tensor  # [B, S_max] float32
    seq_lens: list[int]
    response_lens: list[int]

    def to(self, device: torch.device) -> PaddedBatch:
        return PaddedBatch(
            input_ids=self.input_ids.to(device, non_blocking=True),
            attention_mask=self.attention_mask.to(device, non_blocking=True),
            target_ids=self.target_ids.to(device, non_blocking=True),
            loss_mask=self.loss_mask.to(device, non_blocking=True),
            advantages=self.advantages.to(device, non_blocking=True),
            old_log_probs=self.old_log_probs.to(device, non_blocking=True),
            ref_log_probs=self.ref_log_probs.to(device, non_blocking=True),
            seq_inv_resp_lens=self.seq_inv_resp_lens.to(device, non_blocking=True),
            seq_lens=list(self.seq_lens),
            response_lens=list(self.response_lens),
        )


def calibrate_hybrid_cost_weights(
    hidden_size: int,
    intermediate_size: int,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    *,
    include_backward: bool = True,
    activation_checkpointing: bool = False,
    causal: bool = True,
    attn_roofline_factor: float = 1.0,
) -> tuple[float, float]:
    """根据 Transformer 单层第一性原理计算量（FLOPs）标定混合代价权重 `(alpha, beta)`。

    代价模型：
        C(L) = alpha * L + beta * L^2

    其中单层（GQA + SwiGLU MLP，如 Qwen3-8B）前向 FLOPs（每次 MAC 计 2 FLOPs）为：
    1. 线性投影与 MLP（按 token 数 L 线性增长）：
       - Q 投影：2 * L * H * H_q
       - K / V 投影：2 * L * H * H_kv * 2
       - O 投影：2 * L * H_q * H
       - SwiGLU MLP（gate / up / down 三矩阵）：3 * 2 * L * H * I
       合计前向线性 FLOPs/token：
         FLOPs_lin_fwd = 2 * (2 * H * H_q + 2 * H * H_kv + 3 * H * I)
       （当 H_q == H，如 Qwen3-8B 中 32 * 128 == 4096 时，退化为 2 * (2 H^2 + 2 H * H_kv + 3 H * I)）

    2. 因果自注意力（按 L^2 二次增长）：
       - QK^T 与 PV 完整矩阵乘各占 2 * L^2 * H_q，非因果共 4 * L^2 * H_q；
       - 因果下三角掩码取 0.5 因子 -> FLOPs_attn_fwd = 2 * H_q * L^2。

    3. 训练步（前向 + 反向）系数：
       - 常规反向：线性层 dX + dW 为 2.0x 前向（合计 3.0x）；
         FlashAttention / SDPA 反向含 5 次矩阵乘约 2.5x 前向（合计 3.5x）。
       - 开启激活重计算（Activation Checkpointing）时，额外重算 1 次前向：
         线性合计 4.0x，注意力合计 4.5x。
       - `attn_roofline_factor`（默认 1.0）用于吸收实测硬件上 SDPA 相对 GEMM 的
         屋顶线效率折损（如 Math SDPA 或低利用率注意力内核相对大 GEMM 的耗时倍率）。

    返回：
        `(alpha, beta)`，单位为单层每 token / 每 token-pair 的等效训练 FLOPs。
    """
    if min(hidden_size, intermediate_size, num_heads, num_kv_heads, head_dim) <= 0:
        raise ValueError("模型维度参数必须全部为正整数")
    if attn_roofline_factor <= 0.0:
        raise ValueError(f"attn_roofline_factor 必须 > 0，当前为 {attn_roofline_factor}")

    h = float(hidden_size)
    inter = float(intermediate_size)
    h_q = float(num_heads * head_dim)
    h_kv = float(num_kv_heads * head_dim)

    fwd_linear_per_tok = 2.0 * (2.0 * h * h_q + 2.0 * h * h_kv + 3.0 * h * inter)
    causal_scale = 0.5 if causal else 1.0
    fwd_attn_per_tok2 = 4.0 * h_q * causal_scale

    if not include_backward:
        lin_mult = 1.0
        attn_mult = 1.0
    elif activation_checkpointing:
        lin_mult = 4.0   # 1 fwd + 1 recompute + 2 bwd
        attn_mult = 4.5  # 1 fwd + 1 recompute + 2.5 bwd
    else:
        lin_mult = 3.0   # 1 fwd + 2 bwd
        attn_mult = 3.5  # 1 fwd + 2.5 bwd

    alpha = lin_mult * fwd_linear_per_tok
    beta = attn_mult * fwd_attn_per_tok2 * float(attn_roofline_factor)
    return float(alpha), float(beta)


# Qwen3-8B 默认解析混合代价权重缓存（H=4096, I=12288, Nh=32, Nkv=8, dh=128）
DEFAULT_QWEN3_8B_HYBRID_WEIGHTS: tuple[float, float] = calibrate_hybrid_cost_weights(
    hidden_size=4096,
    intermediate_size=12288,
    num_heads=32,
    num_kv_heads=8,
    head_dim=128,
)


def compute_sequence_cost(
    seq_len: int,
    cost_mode: Literal["quadratic", "hybrid", "hybrid_cost"] = "quadratic",
    linear_weight: float = 0.0,
    alpha: float | None = None,
    beta: float | None = None,
) -> float:
    """计算单条序列在 Transformer 训练步中的代价模型。

    - `quadratic`：纯二次项 `L^2`；
    - `hybrid`：兼容旧接口 `L^2 + linear_weight * L`；
    - `hybrid_cost`：屋顶线标定混合代价 `alpha * L + beta * L^2`。
    """
    l = float(seq_len)
    l2 = l * l
    if cost_mode == "quadratic":
        return l2
    if cost_mode == "hybrid":
        return l2 + float(linear_weight) * l
    if cost_mode == "hybrid_cost":
        a = DEFAULT_QWEN3_8B_HYBRID_WEIGHTS[0] if alpha is None else float(alpha)
        b = DEFAULT_QWEN3_8B_HYBRID_WEIGHTS[1] if beta is None else float(beta)
        return a * l + b * l2
    raise ValueError(f"未知 cost_mode: {cost_mode!r}")


def assign_sequences_to_ranks(
    items: Sequence[SequenceItem],
    num_ranks: int,
    strategy: Literal["naive_contiguous", "greedy_tokens", "lpt_l2", "hybrid_cost"] = "lpt_l2",
    cost_mode: Literal["quadratic", "hybrid", "hybrid_cost"] = "quadratic",
    linear_weight: float = 0.0,
    max_tokens_per_rank: int | None = None,
    alpha: float | None = None,
    beta: float | None = None,
) -> list[list[SequenceItem]]:
    """将一批变长轨迹分配到 `num_ranks` 张训练卡。

    策略说明：
    - `naive_contiguous`：按输入顺序均分切块（等价于标准 DataLoader 顺序分片）。
    - `greedy_tokens`：仅按当前卡的 token 总数 `sum(L_i)` 贪心分配到最轻卡（忽略注意力二次项）。
    - `lpt_l2`：LPT（Longest Processing Time First）按 `L_i^2` 降序排列，优先分配给当前
      `sum(L_i^2)`（相同则按 `sum(L_i)` 破平）最小的卡；可选 `max_tokens_per_rank` 显存上限约束。
    - `hybrid_cost`：屋顶线自适应混合代价 LPT 装箱，最小化跨卡最大代价
      `max_r sum_{i in r} (alpha * L_i + beta * L_i^2)`，兼顾短序列线性投影与长序列二次注意力。
    """
    if num_ranks <= 0:
        raise ValueError(f"num_ranks 必须 >= 1，当前为 {num_ranks}")

    buckets: list[list[SequenceItem]] = [[] for _ in range(num_ranks)]
    if not items:
        return buckets

    if strategy == "naive_contiguous":
        # 尽量均匀地将样本索引连续切分给各卡
        n = len(items)
        for idx, item in enumerate(items):
            r = (idx * num_ranks) // n
            buckets[r].append(item)
        return buckets

    if strategy == "greedy_tokens":
        rank_toks = [0] * num_ranks
        for item in items:
            # 仅考虑 token 总数 sum(L) 最小的卡
            best_r = min(range(num_ranks), key=lambda r: (rank_toks[r], len(buckets[r]), r))
            buckets[best_r].append(item)
            rank_toks[best_r] += item.total_len
        return buckets

    if strategy in ("lpt_l2", "hybrid_cost"):
        eff_mode: Literal["quadratic", "hybrid", "hybrid_cost"] = (
            "hybrid_cost" if strategy == "hybrid_cost" else cost_mode
        )
        ordered = sorted(
            items,
            key=lambda it: (
                compute_sequence_cost(
                    it.total_len,
                    cost_mode=eff_mode,
                    linear_weight=linear_weight,
                    alpha=alpha,
                    beta=beta,
                ),
                it.total_len,
                -it.sample_id,
            ),
            reverse=True,
        )
        rank_costs = [0.0] * num_ranks
        rank_toks = [0] * num_ranks

        for item in ordered:
            c = compute_sequence_cost(
                item.total_len,
                cost_mode=eff_mode,
                linear_weight=linear_weight,
                alpha=alpha,
                beta=beta,
            )
            candidates = list(range(num_ranks))
            if max_tokens_per_rank is not None:
                feasible = [r for r in candidates if rank_toks[r] + item.total_len <= max_tokens_per_rank]
                if feasible:
                    candidates = feasible
            best_r = min(candidates, key=lambda r: (rank_costs[r], rank_toks[r], len(buckets[r]), r))
            buckets[best_r].append(item)
            rank_costs[best_r] += c
            rank_toks[best_r] += item.total_len
        return buckets

    raise ValueError(f"未知分配策略: {strategy!r}")


def compute_hybrid_cost_metrics(
    rank_assignments: Sequence[Sequence[SequenceItem]],
    alpha: float,
    beta: float,
) -> dict[str, object]:
    """按给定 `(alpha, beta)` 评估跨卡混合代价 `sum(alpha * L + beta * L^2)` 的均衡度。"""
    num_ranks = len(rank_assignments)
    per_rank_cost = [
        sum(alpha * float(it.total_len) + beta * float(it.total_len * it.total_len) for it in bucket)
        for bucket in rank_assignments
    ]
    mean_cost = sum(per_rank_cost) / max(num_ranks, 1)
    max_cost = max(per_rank_cost) if per_rank_cost else 0.0
    imb = (max_cost / mean_cost) if mean_cost > 0.0 else 1.0
    return {
        "alpha": float(alpha),
        "beta": float(beta),
        "per_rank_hybrid_cost": per_rank_cost,
        "max_rank_hybrid_cost": max_cost,
        "mean_rank_hybrid_cost": mean_cost,
        "hybrid_imbalance_ratio": round(imb, 4),
    }


def pack_rank_items_into_microbatches(
    rank_items: Sequence[SequenceItem],
    max_tokens_per_pack: int,
) -> list[list[SequenceItem]]:
    """当单卡总 token 数超过显存上限时，采用 Best-Fit Decreasing (BFD) 装箱为最少个打包微批。"""
    if max_tokens_per_pack <= 0:
        raise ValueError(f"max_tokens_per_pack 必须为正数，当前为 {max_tokens_per_pack}")
    if not rank_items:
        return []

    ordered = sorted(rank_items, key=lambda it: it.total_len, reverse=True)
    bins: list[list[SequenceItem]] = []
    bin_toks: list[int] = []

    for item in ordered:
        best_idx = -1
        best_rem = max_tokens_per_pack + 1
        for i, used in enumerate(bin_toks):
            rem = max_tokens_per_pack - (used + item.total_len)
            if 0 <= rem < best_rem:
                best_rem = rem
                best_idx = i
        if best_idx >= 0:
            bins[best_idx].append(item)
            bin_toks[best_idx] += item.total_len
        else:
            bins.append([item])
            bin_toks.append(item.total_len)
    return bins


def compute_balance_metrics(
    rank_assignments: Sequence[Sequence[SequenceItem]],
    strategy: str = "unknown",
) -> BalanceMetrics:
    """计算跨卡分配结果的 token 均衡度、sum(L^2) 二次代价均衡度与相对 Padded 的节省比例。"""
    num_ranks = len(rank_assignments)
    per_rank_tokens = [sum(it.total_len for it in bucket) for bucket in rank_assignments]
    per_rank_l2 = [sum(it.total_len * it.total_len for it in bucket) for bucket in rank_assignments]
    per_rank_n = [len(bucket) for bucket in rank_assignments]

    mean_toks = sum(per_rank_tokens) / max(num_ranks, 1)
    mean_l2 = sum(per_rank_l2) / max(num_ranks, 1)
    tok_imb = (max(per_rank_tokens) / mean_toks) if mean_toks > 0 else 1.0
    l2_imb = (max(per_rank_l2) / mean_l2) if mean_l2 > 0 else 1.0

    # 计算等效 Padded 总 token 数（每卡按各自最大长度右填充，或全局最大长度）
    total_valid = sum(per_rank_tokens)
    padded_total = 0
    for bucket in rank_assignments:
        if bucket:
            padded_total += len(bucket) * max(it.total_len for it in bucket)
    waste_ratio = (1.0 - total_valid / padded_total) if padded_total > 0 else 0.0

    return BalanceMetrics(
        strategy=strategy,
        num_ranks=num_ranks,
        per_rank_tokens=per_rank_tokens,
        per_rank_l2_cost=per_rank_l2,
        per_rank_num_seqs=per_rank_n,
        token_imbalance_ratio=round(tok_imb, 4),
        l2_imbalance_ratio=round(l2_imb, 4),
        max_rank_l2=max(per_rank_l2) if per_rank_l2 else 0,
        mean_rank_l2=round(mean_l2, 2),
        total_valid_tokens=total_valid,
        padded_total_tokens=padded_total,
        padding_waste_ratio=round(waste_ratio, 4),
    )


def pack_sequences(
    items: Sequence[SequenceItem],
    device: torch.device | None = None,
) -> PackedBatch:
    """将多条变长轨迹紧凑拼接为 Padding-Free `PackedBatch`。

    不变量保证：
    - 每条样本的 `position_ids` 严格从 `0` 到 `L_k - 1` 独立计数，RoPE 旋转角与单条运行完全一致。
    - 样本 $k$ 末尾位置 `offset + L_k - 1` 的 `loss_mask` 恒为 `False`，绝不预测下一条样本首 token。
    - 仅在样本 $k$ 的 response 预测位 `[offset + P_k - 1, offset + L_k - 1)` 激活 `loss_mask=True`，
      其有效数量严格等于 `response_len`。
    """
    if not items:
        raise ValueError("pack_sequences 至少需要 1 条 SequenceItem")

    total_tokens = sum(it.total_len for it in items)
    input_ids = torch.empty(total_tokens, dtype=torch.long)
    position_ids = torch.empty(total_tokens, dtype=torch.long)
    doc_ids = torch.empty(total_tokens, dtype=torch.int32)
    target_ids = torch.zeros(total_tokens, dtype=torch.long)
    loss_mask = torch.zeros(total_tokens, dtype=torch.bool)
    advantages = torch.zeros(total_tokens, dtype=torch.float32)
    old_log_probs = torch.zeros(total_tokens, dtype=torch.float32)
    ref_log_probs = torch.zeros(total_tokens, dtype=torch.float32)
    seq_inv_resp_lens = torch.zeros(total_tokens, dtype=torch.float32)

    cu_seqlens_list = [0]
    seq_lens: list[int] = []
    resp_lens: list[int] = []
    sample_ids: list[int] = []

    offset = 0
    for doc_idx, it in enumerate(items):
        L = it.total_len
        P = it.prompt_len
        R = it.response_len
        ids = it.input_ids.to(dtype=torch.long, device="cpu")

        input_ids[offset : offset + L] = ids
        position_ids[offset : offset + L] = torch.arange(L, dtype=torch.long)
        doc_ids[offset : offset + L] = doc_idx
        # 样本内部移位预测：位置 j 预测 token j+1；末位 L-1 不参与 loss
        target_ids[offset : offset + L - 1] = ids[1:]

        # response token 位于 ids[P : L]，由 logits 位置 [P-1 : L-1] 预测，共 R 个位置
        resp_start = offset + P - 1
        resp_end = offset + L - 1
        loss_mask[resp_start:resp_end] = True
        advantages[resp_start:resp_end] = float(it.advantage)
        seq_inv_resp_lens[resp_start:resp_end] = 1.0 / float(R)
        if it.old_log_probs is not None:
            old_log_probs[resp_start:resp_end] = it.old_log_probs.to(dtype=torch.float32, device="cpu")
        if it.ref_log_probs is not None:
            ref_log_probs[resp_start:resp_end] = it.ref_log_probs.to(dtype=torch.float32, device="cpu")

        offset += L
        cu_seqlens_list.append(offset)
        seq_lens.append(L)
        resp_lens.append(R)
        sample_ids.append(it.sample_id)

    batch = PackedBatch(
        input_ids=input_ids,
        position_ids=position_ids,
        cu_seqlens=torch.tensor(cu_seqlens_list, dtype=torch.int32),
        doc_ids=doc_ids,
        target_ids=target_ids,
        loss_mask=loss_mask,
        advantages=advantages,
        old_log_probs=old_log_probs,
        ref_log_probs=ref_log_probs,
        seq_inv_resp_lens=seq_inv_resp_lens,
        seq_lens=seq_lens,
        response_lens=resp_lens,
        sample_ids=sample_ids,
        max_seqlen=max(seq_lens),
    )
    return batch.to(device) if device is not None else batch


def collate_padded_sequences(
    items: Sequence[SequenceItem],
    pad_token_id: int = 0,
    device: torch.device | None = None,
) -> PaddedBatch:
    """构造与 `pack_sequences` 严格语义对齐的标准右填充 `PaddedBatch`（用于对照基准与梯度等价测试）。"""
    if not items:
        raise ValueError("collate_padded_sequences 至少需要 1 条 SequenceItem")

    bsz = len(items)
    max_len = max(it.total_len for it in items)

    input_ids = torch.full((bsz, max_len), pad_token_id, dtype=torch.long)
    attention_mask = torch.zeros((bsz, max_len), dtype=torch.bool)
    target_ids = torch.zeros((bsz, max_len), dtype=torch.long)
    loss_mask = torch.zeros((bsz, max_len), dtype=torch.bool)
    advantages = torch.zeros((bsz, max_len), dtype=torch.float32)
    old_log_probs = torch.zeros((bsz, max_len), dtype=torch.float32)
    ref_log_probs = torch.zeros((bsz, max_len), dtype=torch.float32)
    seq_inv_resp_lens = torch.zeros((bsz, max_len), dtype=torch.float32)

    seq_lens: list[int] = []
    resp_lens: list[int] = []
    for b, it in enumerate(items):
        L = it.total_len
        P = it.prompt_len
        R = it.response_len
        ids = it.input_ids.to(dtype=torch.long, device="cpu")

        input_ids[b, :L] = ids
        attention_mask[b, :L] = True
        target_ids[b, : L - 1] = ids[1:]
        loss_mask[b, P - 1 : L - 1] = True
        advantages[b, P - 1 : L - 1] = float(it.advantage)
        seq_inv_resp_lens[b, P - 1 : L - 1] = 1.0 / float(R)
        if it.old_log_probs is not None:
            old_log_probs[b, P - 1 : L - 1] = it.old_log_probs.to(dtype=torch.float32, device="cpu")
        if it.ref_log_probs is not None:
            ref_log_probs[b, P - 1 : L - 1] = it.ref_log_probs.to(dtype=torch.float32, device="cpu")
        seq_lens.append(L)
        resp_lens.append(R)

    batch = PaddedBatch(
        input_ids=input_ids,
        attention_mask=attention_mask,
        target_ids=target_ids,
        loss_mask=loss_mask,
        advantages=advantages,
        old_log_probs=old_log_probs,
        ref_log_probs=ref_log_probs,
        seq_inv_resp_lens=seq_inv_resp_lens,
        seq_lens=seq_lens,
        response_lens=resp_lens,
    )
    return batch.to(device) if device is not None else batch


def build_packed_causal_mask(doc_ids: torch.Tensor) -> torch.Tensor:
    """构造 `[1, 1, T, T]` 块对角因果注意力布尔掩码，严格杜绝跨样本注意力泄露。"""
    T = int(doc_ids.numel())
    same_doc = doc_ids.unsqueeze(1) == doc_ids.unsqueeze(0)
    causal = torch.tril(torch.ones((T, T), dtype=torch.bool, device=doc_ids.device))
    return (same_doc & causal).unsqueeze(0).unsqueeze(0)


def varlen_causal_sdpa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens: torch.Tensor,
    doc_ids: torch.Tensor | None = None,
    backend: Literal["per_seq", "block_mask"] = "per_seq",
) -> torch.Tensor:
    """Padding-Free 变长因果自注意力前向。

    参数：
        q, k, v: 形状 `[1, H, T, D]`（已按样本局部 `position_ids` 施加 RoPE 且已完成 GQA 头对齐）。
        cu_seqlens: 形状 `[num_seqs + 1]` 累积长度偏移。
        backend:
            - `"per_seq"`：沿 `cu_seqlens` 逐样本无拷贝切片调用硬件 `scaled_dot_product_attention(..., is_causal=True)`，
              不分配 `O(T^2)` 掩码矩阵，适合长序列与大打包批次。
            - `"block_mask"`：构造 `[1, 1, T, T]` 块对角掩码一次调用 SDPA。
    """
    if backend == "block_mask":
        if doc_ids is None:
            lens = (cu_seqlens[1:] - cu_seqlens[:-1]).tolist()
            doc_ids = torch.repeat_interleave(
                torch.arange(len(lens), device=q.device, dtype=torch.int32),
                torch.tensor(lens, device=q.device, dtype=torch.long),
            )
        mask = build_packed_causal_mask(doc_ids)
        return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=False)

    if backend == "per_seq":
        offsets = cu_seqlens.tolist()
        chunks: list[torch.Tensor] = []
        for s, e in zip(offsets[:-1], offsets[1:]):
            if e <= s:
                continue
            out_i = F.scaled_dot_product_attention(
                q[:, :, s:e, :],
                k[:, :, s:e, :],
                v[:, :, s:e, :],
                is_causal=True,
            )
            chunks.append(out_i)
        return torch.cat(chunks, dim=2)

    raise ValueError(f"未知 varlen attention backend: {backend!r}")


def gather_token_log_probs_from_logits(
    logits: torch.Tensor,
    target_ids: torch.Tensor,
    chunk_tokens: int = 1024,
) -> torch.Tensor:
    """分块计算每个位置对应 `target_ids` 的精确对数概率 `log pi(y_t | x_{<=t})`。

    采用 token 维分块，避免在大词表（Qwen3 151936）下整批物化 FP32 `log_softmax` 导致显存尖峰。
    """
    orig_shape = target_ids.shape
    vocab_size = logits.shape[-1]
    flat_logits = logits.reshape(-1, vocab_size)
    flat_targets = target_ids.reshape(-1)
    n_tok = flat_targets.shape[0]

    out_chunks: list[torch.Tensor] = []
    for start in range(0, n_tok, chunk_tokens):
        end = min(start + chunk_tokens, n_tok)
        log_probs_chunk = F.log_softmax(flat_logits[start:end].float(), dim=-1)
        gathered = log_probs_chunk.gather(dim=-1, index=flat_targets[start:end].unsqueeze(-1)).squeeze(-1)
        out_chunks.append(gathered)
    return torch.cat(out_chunks, dim=0).reshape(orig_shape)


def _compute_grpo_loss_core(
    policy_log_probs: torch.Tensor,
    old_log_probs: torch.Tensor,
    ref_log_probs: torch.Tensor,
    advantages: torch.Tensor,
    loss_mask: torch.Tensor,
    seq_inv_resp_lens: torch.Tensor,
    num_seqs: int,
    clip_eps_low: float = 0.2,
    clip_eps_high: float = 0.2,
    beta_kl: float = 0.04,
    reduction: Literal["token_mean", "seq_mean"] = "seq_mean",
    is_clip_max: float | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """GRPO PPO-Clip 代理目标（支持 Off-Policy IS 上界截断）+ 无偏 Schulman k3 KL 散度精确核算核心。

    说明：
    - 当 `is_clip_max` 为正数（如 `2.0`）时，在标准 PPO 裁剪 `[1 - clip_eps_low, 1 + clip_eps_high]` 之外
      额外施加重要性采样上界截断（Dual-Clip / Truncated IS），防止负优势高陈旧度离策略样本
      （`A < 0` 且 `r >> 1`）绕过 `min(r*A, clip(r)*A)` 引发梯度爆炸；
    - 当 `is_clip_max is None` 或 `is_clip_max <= 0.0` 时，关闭额外 IS 上界截断，仅保留标准 PPO-clip。
    """
    mask_f = loss_mask.float()
    valid_tokens = mask_f.sum().clamp_min(1.0)

    # 在屏蔽位置将对数概率差置零，避免 exp 溢出污染反向梯度
    log_ratio = torch.where(loss_mask, policy_log_probs.float() - old_log_probs.float(), torch.zeros_like(mask_f))
    raw_ratio = torch.exp(log_ratio.clamp(min=-10.0, max=10.0))
    # Off-Policy Importance Sampling 上界保护：仅当 is_clip_max > 0 时启用，<= 0 或 None 时彻底关闭
    use_is_cap = (is_clip_max is not None) and (float(is_clip_max) > 0.0)
    ratio = raw_ratio.clamp(max=float(is_clip_max)) if use_is_cap else raw_ratio
    clipped_ratio = torch.clamp(ratio, 1.0 - clip_eps_low, 1.0 + clip_eps_high)

    adv = advantages.float()
    surr1 = ratio * adv
    surr2 = clipped_ratio * adv
    pg_loss_tok = -torch.minimum(surr1, surr2)

    # Schulman 无偏 k3 KL 估计量: exp(log_ref - log_pi) - (log_ref - log_pi) - 1 >= 0
    ref_diff = torch.where(
        loss_mask,
        (ref_log_probs.float() - policy_log_probs.float()).clamp(min=-10.0, max=10.0),
        torch.zeros_like(mask_f),
    )
    kl_tok = torch.exp(ref_diff) - ref_diff - 1.0

    per_tok_total = (pg_loss_tok + beta_kl * kl_tok) * mask_f

    if reduction == "token_mean":
        loss = per_tok_total.sum() / valid_tokens
        mean_kl = (kl_tok * mask_f).sum() / valid_tokens
        mean_pg = (pg_loss_tok * mask_f).sum() / valid_tokens
    elif reduction == "seq_mean":
        # 严格还原：先对每条样本的 response token 求均值，再对批次内所有样本求均值
        weights = seq_inv_resp_lens.float() * mask_f
        denom_seqs = float(max(num_seqs, 1))
        loss = (per_tok_total * weights).sum() / denom_seqs
        mean_kl = (kl_tok * weights).sum() / denom_seqs
        mean_pg = (pg_loss_tok * weights).sum() / denom_seqs
    else:
        raise ValueError(f"未知 reduction 口径: {reduction!r}")

    with torch.no_grad():
        is_clipped = ((raw_ratio < (1.0 - clip_eps_low)) | (raw_ratio > (1.0 + clip_eps_high))) & loss_mask
        clip_frac = float(is_clipped.float().sum().item() / valid_tokens.item())
        valid_raw = raw_ratio[loss_mask]
        if valid_raw.numel() > 0:
            max_is_ratio = float(valid_raw.max().item())
            sorted_raw = torch.sort(valid_raw.float()).values
            p99_idx = min(int(0.99 * (sorted_raw.numel() - 1)), sorted_raw.numel() - 1)
            p99_is_ratio = float(sorted_raw[p99_idx].item())
        else:
            max_is_ratio = 1.0
            p99_is_ratio = 1.0
        if use_is_cap:
            is_capped = (raw_ratio > float(is_clip_max)) & loss_mask
            is_capped_frac = float(is_capped.float().sum().item() / valid_tokens.item())
        else:
            is_capped_frac = 0.0

    stats = {
        "loss": float(loss.detach().item()),
        "pg_loss": float(mean_pg.detach().item()),
        "kl": float(mean_kl.detach().item()),
        "clip_fraction": clip_frac,
        "max_is_ratio": max_is_ratio,
        "p99_is_ratio": p99_is_ratio,
        "is_capped_frac": is_capped_frac,
        "valid_response_tokens": float(valid_tokens.item()),
    }
    return loss, stats


def compute_grpo_loss_packed(
    policy_log_probs: torch.Tensor,
    packed: PackedBatch,
    clip_eps_low: float = 0.2,
    clip_eps_high: float = 0.2,
    beta_kl: float = 0.04,
    reduction: Literal["token_mean", "seq_mean"] = "seq_mean",
    is_clip_max: float | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """对 Padding-Free `PackedBatch` 精确计算 per-token GRPO PPO-clip + k3 KL 损失。"""
    return _compute_grpo_loss_core(
        policy_log_probs=policy_log_probs,
        old_log_probs=packed.old_log_probs,
        ref_log_probs=packed.ref_log_probs,
        advantages=packed.advantages,
        loss_mask=packed.loss_mask,
        seq_inv_resp_lens=packed.seq_inv_resp_lens,
        num_seqs=len(packed.seq_lens),
        clip_eps_low=clip_eps_low,
        clip_eps_high=clip_eps_high,
        beta_kl=beta_kl,
        reduction=reduction,
        is_clip_max=is_clip_max,
    )


def compute_grpo_loss_padded(
    policy_log_probs: torch.Tensor,
    padded: PaddedBatch,
    clip_eps_low: float = 0.2,
    clip_eps_high: float = 0.2,
    beta_kl: float = 0.04,
    reduction: Literal["token_mean", "seq_mean"] = "seq_mean",
    is_clip_max: float | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """对标准右填充 `PaddedBatch` 计算 GRPO PPO-clip + k3 KL 损失（等价性对照基线）。"""
    return _compute_grpo_loss_core(
        policy_log_probs=policy_log_probs,
        old_log_probs=padded.old_log_probs,
        ref_log_probs=padded.ref_log_probs,
        advantages=padded.advantages,
        loss_mask=padded.loss_mask,
        seq_inv_resp_lens=padded.seq_inv_resp_lens,
        num_seqs=len(padded.seq_lens),
        clip_eps_low=clip_eps_low,
        clip_eps_high=clip_eps_high,
        beta_kl=beta_kl,
        reduction=reduction,
        is_clip_max=is_clip_max,
    )
