# SPDX-License-Identifier: Apache-2.0
"""单元测试：GSM8K/MATH 规则奖励解析器、GRPO 组内优势归一化与 Partial Rollout 状态机。"""

from __future__ import annotations

import copy
import time

import torch

from disagg_grpo.grpo_system import Qwen3GRPOConfig, Qwen3GRPOModel
from disagg_grpo.reward_verifier import (
    RuleRewardVerifier,
    compute_format_reward,
    compute_grpo_advantages,
    extract_boxed_answer,
    extract_gsm8k_answer,
    is_math_equivalent,
    load_gsm8k_problems,
)
from disagg_grpo.rollout_scheduler import (
    AsyncProducerConsumerCoordinator,
    BulkSyncRolloutScheduler,
    DeterministicStreamBackend,
    PartialRolloutScheduler,
    TrajectoryState,
    sample_long_tail_cot_lengths,
)


def test_gsm8k_and_math_answer_extraction_and_equivalence() -> None:
    """验证 GSM8K `####` 与嵌套大括号 MATH `\\boxed{}` 抽取及数值等价性。"""
    assert extract_gsm8k_answer("We add 12 + 6 = 18.\n#### 18") == "18"
    assert extract_gsm8k_answer("Intermediate #### 10\nCorrected:\n#### $1,234.50") == "$1,234.50"
    assert extract_boxed_answer(r"Therefore x = \boxed{\frac{\sqrt{2}}{2}}.") == r"\frac{\sqrt{2}}{2}"
    assert extract_boxed_answer(r"First \boxed{1}, final \boxed{-\dfrac{3}{4}}.") == r"-\dfrac{3}{4}"

    assert is_math_equivalent("$1,234.50", "1234.5")
    assert is_math_equivalent(r"-\dfrac{3}{4}", "-0.75")
    assert is_math_equivalent("25%", "0.25")
    assert not is_math_equivalent("25%", "25")
    assert is_math_equivalent("70,000", "70000")
    assert not is_math_equivalent("41", "42")

    assert compute_format_reward("Reasoning...\n#### 18", require_think_tags=False) == 1.0
    assert compute_format_reward("No delimiter 18", require_think_tags=False) == 0.0
    assert compute_format_reward("<think>step 1</think>\n#### 18", require_think_tags=True) == 1.0
    assert compute_format_reward("#### 18 <think>late</think>", require_think_tags=True) == 0.5

    verifier = RuleRewardVerifier(accuracy_weight=1.0, format_weight=0.2)
    b1 = verifier.score_one("2 + 3 = 5\n#### 5", "5")
    b2 = verifier.score_one("2 + 3 = 6\n#### 6", "5")
    assert b1.is_correct and abs(b1.total_reward - 1.2) < 1e-6
    assert (not b2.is_correct) and abs(b2.total_reward - 0.2) < 1e-6

    problems = load_gsm8k_problems(limit=8)
    assert len(problems) == 8


def test_grpo_group_advantage_normalization_and_zero_variance_guard() -> None:
    """验证 GRPO 组内零均值/单位方差归一化、全相等组防 NaN 与 Dr.GRPO 口径。"""
    # 3 个组，每组 4 条：组 0 混合；组 1 全对（零方差）；组 2 全错（零方差）
    rewards = torch.tensor(
        [1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0],
        dtype=torch.float32,
    )
    adv = compute_grpo_advantages(rewards, group_size=4, normalize_std=True)
    assert torch.isfinite(adv).all()
    g0, g1, g2 = adv.view(3, 4)

    # 组 0：均值 0，标准差约 1
    assert abs(float(g0.mean().item())) < 1e-6
    assert abs(float(g0.std(unbiased=False).item()) - 1.0) < 1e-5
    assert torch.allclose(g0, torch.tensor([1.0, -1.0, 1.0, -1.0]), atol=1e-5)

    # 零方差组严格返回精确 0.0
    assert torch.equal(g1, torch.zeros(4))
    assert torch.equal(g2, torch.zeros(4))

    # Dr.GRPO（不除以 std）
    adv_dr = compute_grpo_advantages(rewards.view(3, 4), group_size=4, normalize_std=False)
    assert torch.allclose(adv_dr[0], torch.tensor([0.5, -0.5, 0.5, -0.5]), atol=1e-6)


def test_partial_rollout_prefix_conservation_and_bubble_reduction() -> None:
    """验证 Partial Rollout 预算暂停/前缀续写的逐 token 守恒性、组完整性与气泡率大幅下降。"""
    num_groups = 12
    group_size = 4
    total_trajs = num_groups * group_size
    lengths = sample_long_tail_cot_lengths(
        total_trajs, min_len=40, max_len=600, seed=42, tail_fraction=0.20
    )
    # 故意在每组内安插显著长尾对比，放大 Bulk-Sync 同步等待气泡
    lengths[0] = 600
    lengths[16] = 580
    lengths[32] = 560

    length_map = {i: lengths[i] for i in range(total_trajs)}
    base_trajs = [
        TrajectoryState(
            traj_id=i,
            prompt_id=f"p_{i // group_size}",
            group_id=i // group_size,
            sample_idx=i % group_size,
            prompt_tokens=[10, 20, 30, 40],
            gold_answer="42",
            max_new_tokens=640,
        )
        for i in range(total_trajs)
    ]

    # 1. Bulk-Sync：按每轮 16 槽（4 组）分 3 轮执行
    bulk_backend = DeterministicStreamBackend(target_lengths=length_map)
    bulk_sched = BulkSyncRolloutScheduler(backend=bulk_backend, group_size=group_size)
    bulk_trajs = copy.deepcopy(base_trajs)
    bulk_finished: dict[int, TrajectoryState] = {}
    bulk_active_steps = 0
    bulk_total_slot_steps = 0
    for r in range(3):
        chunk = bulk_trajs[r * 16 : (r + 1) * 16]
        groups, m = bulk_sched.run_round(chunk, policy_version=r)
        assert len(groups) == 4
        bulk_active_steps += m.active_slot_steps
        bulk_total_slot_steps += m.total_slot_steps
        for g in groups:
            for tr in g:
                bulk_finished[tr.traj_id] = tr
    bulk_bubble = 1.0 - bulk_active_steps / bulk_total_slot_steps

    # 2. Partial Rollout：相同 16 并发槽位，每轮 step_budget=120，跨轮保留前缀续写 + 槽位实时回填
    partial_backend = DeterministicStreamBackend(target_lengths=length_map)
    partial_sched = PartialRolloutScheduler(
        backend=partial_backend,
        group_size=group_size,
        max_active_slots=16,
        step_budget=120,
        max_staleness=10,
    )
    partial_sched.enqueue_trajectories(copy.deepcopy(base_trajs))
    partial_finished: dict[int, TrajectoryState] = {}
    partial_active_steps = 0
    partial_total_slot_steps = 0
    saw_paused = False
    p_ver = 0
    while len(partial_finished) < total_trajs:
        groups, m = partial_sched.run_round(policy_version=p_ver)
        if m.paused_trajectories > 0:
            saw_paused = True
        partial_active_steps += m.active_slot_steps
        partial_total_slot_steps += m.total_slot_steps
        for g in groups:
            # 严格组完整性不变量：每交付 1 组必须满 group_size 且同属一个 group_id
            assert len(g) == group_size
            assert len({x.group_id for x in g}) == 1
            assert all(x.is_finished for x in g)
            for tr in g:
                partial_finished[tr.traj_id] = tr
        p_ver += 1
        assert p_ver < 50  # 防止状态机死循环

    partial_bubble = 1.0 - partial_active_steps / partial_total_slot_steps

    assert saw_paused, "长尾样本应当触发至少一次预算暂停与跨轮续写"
    assert set(partial_finished.keys()) == set(bulk_finished.keys())
    # 逐条、逐 token 严格守恒验证
    for tid in range(total_trajs):
        assert partial_finished[tid].generated_tokens == bulk_finished[tid].generated_tokens
        assert partial_finished[tid].generated_len == length_map[tid]

    # 气泡率必须显著低于 Bulk-Sync
    assert bulk_bubble > 0.35
    assert partial_bubble < bulk_bubble * 0.50


def test_partial_rollout_staleness_guard() -> None:
    """验证 `max_staleness` 版本滞后上限生效，防止极长轨迹无限跨版本滞留。"""
    trajs = [
        TrajectoryState(
            traj_id=i,
            prompt_id="p0",
            group_id=0,
            sample_idx=i,
            prompt_tokens=[1, 2, 3],
            gold_answer="7",
            max_new_tokens=500,
        )
        for i in range(2)
    ]
    backend = DeterministicStreamBackend(target_lengths={0: 500, 1: 500})
    sched = PartialRolloutScheduler(
        backend=backend, group_size=2, max_active_slots=2, step_budget=20, max_staleness=1
    )
    sched.enqueue_trajectories(trajs)

    # Round 0 (ver=0, staleness=0) -> pause
    g0, m0 = sched.run_round(policy_version=0)
    assert len(g0) == 0 and m0.paused_trajectories == 2
    # Round 1 (ver=1, staleness=1) -> pause
    g1, m1 = sched.run_round(policy_version=1)
    assert len(g1) == 0 and m1.paused_trajectories == 2
    # Round 2 (ver=2, staleness=2 > max_staleness=1) -> 立即触发 stale_truncated 收尾
    g2, _ = sched.run_round(policy_version=2)
    assert len(g2) == 1
    assert all(tr.finish_reason == "stale_truncated" for tr in g2[0])


def test_async_producer_consumer_overlap_and_native_kv_equivalence() -> None:
    """验证异步生产者-消费者流式队列完整性及原生 KV Cache 增量解码与全量前向等价性。"""
    coord = AsyncProducerConsumerCoordinator(max_queue_batches=2)
    consumed_ids: list[int] = []

    def _produce(b_idx: int, p_ver: int) -> tuple[list[list[TrajectoryState]], int]:
        time.sleep(0.01)
        tr = TrajectoryState(
            traj_id=b_idx, prompt_id=f"p{b_idx}", group_id=b_idx, sample_idx=0,
            prompt_tokens=[1, 2], gold_answer="1", max_new_tokens=16,
            generated_tokens=[3, 4, 5], is_finished=True, finish_reason="eos",
        )
        return [[tr]], 3

    def _consume(b_idx: int, groups: list[list[TrajectoryState]], prod_ver: int) -> None:
        time.sleep(0.01)
        consumed_ids.append(b_idx)

    rep = coord.run_pipeline(num_batches=4, produce_batch_fn=_produce, consume_batch_fn=_consume)
    assert consumed_ids == [0, 1, 2, 3]
    assert rep.num_batches == 4
    assert rep.total_generated_tokens == 12
    assert rep.overlap_efficiency > 0.2

    # 校验原生 KV Cache 增量解码与一次性全量前向 logits 严格等价
    cfg = Qwen3GRPOConfig(
        hidden_size=48, intermediate_size=96, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, head_dim=12, vocab_size=96,
    )
    model = Qwen3GRPOModel(cfg)
    model.init_deterministic_weights(seed=77)
    model.eval()

    ids = torch.tensor([[5, 11, 23, 7, 19, 31]], dtype=torch.long)
    with torch.no_grad():
        full_logits = model(ids)
        prefill_logits, kv = model.forward_with_kv(ids[:, :4], past_key_values=None)
        step1_logits, kv = model.forward_with_kv(ids[:, 4:5], past_key_values=kv)
        step2_logits, _ = model.forward_with_kv(ids[:, 5:6], past_key_values=kv)
        inc_logits = torch.cat([prefill_logits, step1_logits, step2_logits], dim=1)

    max_diff = float((full_logits - inc_logits).abs().max().item())
    assert max_diff < 1e-5, f"增量 KV 解码与全量前向存在偏差: {max_diff}"
