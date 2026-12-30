# SPDX-License-Identifier: Apache-2.0
"""单元测试：Padding-Free 变长序列打包、sum(L_i^2) LPT 跨卡均衡与梯度数学等价性。"""

from __future__ import annotations

import torch

from disagg_grpo.grpo_system import Qwen3GRPOConfig, Qwen3GRPOModel
from disagg_grpo.rollout_scheduler import sample_long_tail_cot_lengths
from disagg_grpo.varlen_packer import (
    SequenceItem,
    assign_sequences_to_ranks,
    collate_padded_sequences,
    compute_balance_metrics,
    compute_grpo_loss_packed,
    compute_grpo_loss_padded,
    pack_rank_items_into_microbatches,
    pack_sequences,
)


def _make_items_from_lengths(
    lengths: list[int],
    vocab_size: int = 256,
    seed: int = 123,
) -> list[SequenceItem]:
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    items: list[SequenceItem] = []
    for idx, total_len in enumerate(lengths):
        p_len = max(4, total_len // 4)
        r_len = total_len - p_len
        ids = torch.randint(1, vocab_size, (total_len,), generator=gen, dtype=torch.long)
        old_lp = -torch.rand(r_len, generator=gen) - 0.2
        ref_lp = old_lp + 0.05 * torch.randn(r_len, generator=gen)
        adv = float(0.8 if (idx % 2 == 0) else -0.6)
        items.append(
            SequenceItem(
                sample_id=idx,
                group_id=idx // 4,
                input_ids=ids,
                prompt_len=p_len,
                response_len=r_len,
                advantage=adv,
                old_log_probs=old_lp,
                ref_log_probs=ref_lp,
            )
        )
    return items


def test_lpt_l2_exact_counterexample_beats_greedy_tokens() -> None:
    """精确反例：1 条 2048 长序列 + 16 条 512 短序列分配到 2 卡。

    - 按 token 总数 sum(L) 贪心分配会把部分 512 塞给持有 2048 的卡，造成 >1.4x 二次代价拖尾；
    - 按 sum(L^2) LPT 分配恰好把 16 条 512 全部分给另一卡（16 * 512^2 == 2048^2），
      实现完美 1.000x 二次注意力代价均衡！
    """
    lengths = [2048] + [512] * 16
    items = _make_items_from_lengths(lengths)

    assign_greedy = assign_sequences_to_ranks(items, num_ranks=2, strategy="greedy_tokens")
    assign_l2 = assign_sequences_to_ranks(items, num_ranks=2, strategy="lpt_l2")

    m_greedy = compute_balance_metrics(assign_greedy, strategy="greedy_tokens")
    m_l2 = compute_balance_metrics(assign_l2, strategy="lpt_l2")

    assert m_l2.l2_imbalance_ratio == 1.0
    assert m_l2.per_rank_l2_cost == [2048 * 2048, 16 * 512 * 512]
    assert m_greedy.l2_imbalance_ratio > 1.35
    assert m_l2.max_rank_l2 < m_greedy.max_rank_l2


def test_lpt_l2_beats_naive_and_greedy_on_long_tail_8gpu() -> None:
    """8 卡真实长尾 CoT（128..2048）分布下，LPT-L^2 的二次代价均衡度显著优于顺序与仅按 token 分配。"""
    lengths = sample_long_tail_cot_lengths(num_samples=64, min_len=128, max_len=2048, seed=2026)
    items = _make_items_from_lengths(lengths, seed=99)

    m_naive = compute_balance_metrics(
        assign_sequences_to_ranks(items, num_ranks=8, strategy="naive_contiguous"), "naive"
    )
    m_greedy = compute_balance_metrics(
        assign_sequences_to_ranks(items, num_ranks=8, strategy="greedy_tokens"), "greedy_tokens"
    )
    m_l2 = compute_balance_metrics(
        assign_sequences_to_ranks(items, num_ranks=8, strategy="lpt_l2"), "lpt_l2"
    )

    assert m_l2.l2_imbalance_ratio < m_naive.l2_imbalance_ratio
    assert m_l2.l2_imbalance_ratio <= m_greedy.l2_imbalance_ratio
    # 对比信息论下界：单条最长序列的 L^2 / 均值 L^2；LPT-L^2 应紧贴理论最优下界（5% 以内）
    single_seq_lb = max(1.0, max(it.total_len ** 2 for it in items) / m_l2.mean_rank_l2)
    assert m_l2.l2_imbalance_ratio <= single_seq_lb * 1.05
    # Padding 浪费比例在长尾分布下超过 40%
    assert m_naive.padding_waste_ratio > 0.40


def test_packed_vs_padded_exact_forward_loss_and_gradients() -> None:
    """严格数学等价性：Packed 前向、GRPO PPO-clip+k3 KL 损失及全参反向梯度均与 Padded 基线一致 (< 1e-5)。"""
    cfg = Qwen3GRPOConfig(
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        vocab_size=128,
        lm_head_vocab_chunk=64,  # 同时验证词表分块路径的反向梯度完全等价
    )
    items = _make_items_from_lengths([13, 29, 9, 21], vocab_size=128, seed=7)
    padded = collate_padded_sequences(items)
    packed = pack_sequences(items)

    for reduction in ("seq_mean", "token_mean"):
        for backend in ("per_seq", "block_mask"):
            m_pad = Qwen3GRPOModel(cfg)
            m_pad.init_deterministic_weights(seed=321)
            m_pack = Qwen3GRPOModel(cfg)
            m_pack.load_state_dict(m_pad.state_dict())

            lp_pad = m_pad.compute_padded_log_probs(padded, token_chunk_size=16)
            loss_pad, stats_pad = compute_grpo_loss_padded(
                lp_pad, padded, clip_eps_low=0.2, clip_eps_high=0.28, beta_kl=0.04, reduction=reduction
            )
            loss_pad.backward()

            lp_pack = m_pack.compute_packed_log_probs(packed, varlen_backend=backend, token_chunk_size=16)
            loss_pack, stats_pack = compute_grpo_loss_packed(
                lp_pack, packed, clip_eps_low=0.2, clip_eps_high=0.28, beta_kl=0.04, reduction=reduction
            )
            loss_pack.backward()

            assert abs(float(loss_pad.item()) - float(loss_pack.item())) < 1e-5
            assert abs(stats_pad["kl"] - stats_pack["kl"]) < 1e-5
            assert abs(stats_pad["clip_fraction"] - stats_pack["clip_fraction"]) < 1e-6

            max_grad_diff = 0.0
            for (n1, p1), (n2, p2) in zip(m_pad.named_parameters(), m_pack.named_parameters()):
                assert n1 == n2
                assert p1.grad is not None and p2.grad is not None
                diff = float((p1.grad - p2.grad).abs().max().item())
                max_grad_diff = max(max_grad_diff, diff)
            assert max_grad_diff < 1e-5, (
                f"reduction={reduction}, backend={backend} 梯度误差超限: {max_grad_diff}"
            )


def test_zero_cross_document_attention_and_target_leakage() -> None:
    """扰动第 2 条样本的全部 token，绝不应对同一 PackedBatch 中第 1 条样本的输出 logits 产生任何影响。"""
    cfg = Qwen3GRPOConfig(
        hidden_size=48,
        intermediate_size=96,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=12,
        vocab_size=96,
    )
    model = Qwen3GRPOModel(cfg)
    model.init_deterministic_weights(seed=55)
    model.eval()

    items_a = _make_items_from_lengths([14, 18], vocab_size=96, seed=11)
    # 彻底改写第 2 条样本的 token ID
    mod_ids = (items_a[1].input_ids + 17) % 95 + 1
    items_b = [
        items_a[0],
        SequenceItem(
            sample_id=items_a[1].sample_id,
            group_id=items_a[1].group_id,
            input_ids=mod_ids,
            prompt_len=items_a[1].prompt_len,
            response_len=items_a[1].response_len,
            advantage=items_a[1].advantage,
            old_log_probs=items_a[1].old_log_probs,
            ref_log_probs=items_a[1].ref_log_probs,
        ),
    ]

    for backend in ("per_seq", "block_mask"):
        with torch.no_grad():
            out_a = model.forward_packed(pack_sequences(items_a), varlen_backend=backend)
            out_b = model.forward_packed(pack_sequences(items_b), varlen_backend=backend)
        len0 = items_a[0].total_len
        doc0_diff = float((out_a[:len0] - out_b[:len0]).abs().max().item())
        assert doc0_diff < 1e-6, f"backend={backend} 发生跨样本注意力泄露: {doc0_diff}"


def test_microbatch_bfd_packing_respects_token_cap() -> None:
    """BFD 微批装箱必须保留所有样本且每个装箱不超过显存 token 上限。"""
    items = _make_items_from_lengths([900, 700, 600, 450, 300, 250, 200], seed=5)
    bins = pack_rank_items_into_microbatches(items, max_tokens_per_pack=1200)
    assert sum(len(b) for b in bins) == len(items)
    for b in bins:
        assert sum(it.total_len for it in b) <= 1200
    assert len(bins) <= 4
