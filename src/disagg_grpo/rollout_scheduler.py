# SPDX-License-Identifier: Apache-2.0
"""痛点 1 治理：长尾 CoT Rollout 气泡调度器（Bulk-Sync vs Partial Rollout + 异步流式队列）。

核心问题：
- GRPO 每条 prompt 需并行采样 G 条长思维链（CoT）轨迹，生成长度跨度可达 128..2048。
- Bulk-Sync 模式下，所有推理槽位必须等待批次内最长单条轨迹结束才能释放，导致严重推理气泡（Bubble）
  并使下游训练卡陷入长时空转。

本模块实现：
1. `BulkSyncRolloutScheduler`：经典批次同步基线，精确记录每解码步活跃槽位、气泡率与有效 token/s。
2. `PartialRolloutScheduler`：预算截断 + 前缀完整保留 + 下一轮续写 + 空闲槽位实时回填调度器，
   严格保证 GRPO 组完整性（凑齐完整 `group_size` 条已完成轨迹才交付训练器）并施加 `max_staleness` 版本滞后上限。
3. `AsyncProducerConsumerCoordinator`：训推分离异步生产者-消费者流式队列，重叠 Rollout 采样与 Actor 反传。
4. 兼容原生 MUSA/PyTorch 自回归模型解码后端、vLLM 推理适配后端与确定性步进测试后端。
"""

from __future__ import annotations

import queue
import threading
import time
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

import numpy as np
import torch


@dataclass
class TrajectoryState:
    """单条 Rollout 采样轨迹的完整生命周期状态（支持预算暂停与前缀无损续写）。"""

    traj_id: int
    prompt_id: str
    group_id: int
    sample_idx: int
    prompt_tokens: list[int]
    gold_answer: str
    max_new_tokens: int
    generated_tokens: list[int] = field(default_factory=list)
    generated_log_probs: list[float] = field(default_factory=list)
    start_policy_version: int = 0
    last_policy_version: int = 0
    num_chunks: int = 0
    is_finished: bool = False
    finish_reason: Literal["pending", "eos", "max_len", "budget_paused", "stale_truncated"] = "pending"
    kv_prefix_len: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def current_full_tokens(self) -> list[int]:
        return self.prompt_tokens + self.generated_tokens

    @property
    def generated_len(self) -> int:
        return len(self.generated_tokens)

    @property
    def remaining_budget(self) -> int:
        return max(0, self.max_new_tokens - len(self.generated_tokens))


@dataclass
class RolloutRoundMetrics:
    """单轮 Rollout 执行的物理与调度统计指标。"""

    scheduler_mode: str
    round_idx: int
    policy_version: int
    num_slots: int
    decode_steps: int
    total_slot_steps: int
    active_slot_steps: int
    bubble_ratio: float           # 1 - active_slot_steps / total_slot_steps
    generated_tokens: int
    completed_trajectories: int
    completed_groups: int
    paused_trajectories: int
    wall_time_s: float
    effective_tokens_per_sec: float
    completed_lengths: list[int]
    max_staleness_observed: int


class RolloutDecodeBackend(Protocol):
    """解码后端统一协议：支持按步或按预算块为活跃轨迹生成新 token。"""

    def decode_one_step(
        self,
        active_trajs: list[TrajectoryState],
        policy_version: int,
    ) -> list[tuple[int, float, bool]]:
        """为每个活跃轨迹推进 1 个解码步，返回 `(token_id, log_prob, reached_eos)` 列表。"""
        ...


class DeterministicStreamBackend:
    """确定性逐 token 解码后端（用于严格状态机验证与长尾分布可控评测）。

    每条轨迹预先绑定目标长度（及可选目标 token 序列），每次 `decode_one_step` 真实推进 1 token，
    确保暂停续写产生的完整序列与一次性生成逐 token 严格一致。
    """

    def __init__(
        self,
        target_lengths: dict[int, int],
        eos_token_id: int = 151645,
        step_compute_fn: Callable[[int], None] | None = None,
    ) -> None:
        self.target_lengths = dict(target_lengths)
        self.eos_token_id = int(eos_token_id)
        self.step_compute_fn = step_compute_fn

    def decode_one_step(
        self,
        active_trajs: list[TrajectoryState],
        policy_version: int,
    ) -> list[tuple[int, float, bool]]:
        if self.step_compute_fn is not None and active_trajs:
            self.step_compute_fn(len(active_trajs))

        results: list[tuple[int, float, bool]] = []
        for traj in active_trajs:
            step_pos = len(traj.generated_tokens)
            target_len = self.target_lengths.get(traj.traj_id, traj.max_new_tokens)
            effective_target = min(target_len, traj.max_new_tokens)
            next_pos = step_pos + 1
            reached_eos = next_pos >= effective_target
            # 确定性 token ID，仅依赖 (traj_id, step_pos)，与是否中途暂停完全无关
            tok_id = self.eos_token_id if reached_eos else (1000 + (traj.traj_id * 131 + step_pos) % 50000)
            logp = -0.5 - 0.001 * (step_pos % 50)
            results.append((tok_id, logp, reached_eos))
        return results


class NativeAutoregressiveBackend:
    """原生 MUSA/CUDA/CPU 自回归推理后端（带按前缀长度分桶的批量增量 KV Cache 与前缀续写能力）。"""

    def __init__(
        self,
        model: torch.nn.Module,
        device: torch.device,
        eos_token_id: int = 151645,
        stop_token_ids: Sequence[int] | None = None,
        temperature: float = 0.8,
        target_lengths: dict[int, int] | None = None,
    ) -> None:
        self.model = model
        self.device = device
        self.eos_token_id = int(eos_token_id)
        self.stop_token_ids = set(int(x) for x in (stop_token_ids or (eos_token_id,)))
        self.temperature = max(float(temperature), 1e-4)
        self.target_lengths = target_lengths or {}
        # 每条轨迹的 KV Cache 按 (traj_id, policy_version) 缓存；权重更新后自动触发前缀重算
        # 缓存格式：(policy_version, kv_len, list[(k[1,H_kv,L,D], v[1,H_kv,L,D])])
        self._kv_cache: dict[int, tuple[int, int, list[tuple[torch.Tensor, torch.Tensor]]]] = {}

    def invalidate_cache(self, traj_id: int | None = None) -> None:
        if traj_id is None:
            self._kv_cache.clear()
        else:
            self._kv_cache.pop(traj_id, None)

    @torch.no_grad()
    def decode_one_step(
        self,
        active_trajs: list[TrajectoryState],
        policy_version: int,
    ) -> list[tuple[int, float, bool]]:
        if not active_trajs:
            return []

        self.model.eval()
        has_kv_api = hasattr(self.model, "forward_with_kv")
        out_map: dict[int, tuple[int, float, bool]] = {}

        if not has_kv_api:
            for traj in active_trajs:
                full_ids = torch.tensor(
                    [traj.current_full_tokens], dtype=torch.long, device=self.device
                )
                logits = self.model(full_ids)
                last_logits = logits[0, -1, :].float()
                out_map[traj.traj_id] = self._sample_one(traj, last_logits)
            return [out_map[tr.traj_id] for tr in active_trajs]

        # 1. 将待 Prefill / 前缀重建轨迹与已命中同版本 KV Cache 的增量解码轨迹分离
        prefill_buckets: dict[tuple[int, ...], list[TrajectoryState]] = {}
        decode_trajs: list[TrajectoryState] = []

        for traj in active_trajs:
            cached = self._kv_cache.get(traj.traj_id)
            if cached is None or cached[0] != policy_version:
                key = tuple(traj.current_full_tokens)
                prefill_buckets.setdefault(key, []).append(traj)
            else:
                decode_trajs.append(traj)

        # 2. 相同前缀的 GRPO 组内多条轨迹仅执行 1 次 Prefill，共享初始 KV Cache（减少 G 倍 Prefill 算力）
        for full_seq, trajs in prefill_buckets.items():
            full_ids = torch.tensor([list(full_seq)], dtype=torch.long, device=self.device)
            logits, past_kv = self.model.forward_with_kv(full_ids, past_key_values=None)
            last_logits = logits[0, -1, :].float()
            kv_len = len(full_seq)
            for traj in trajs:
                traj.kv_prefix_len = kv_len
                self._kv_cache[traj.traj_id] = (policy_version, kv_len, past_kv)
                out_map[traj.traj_id] = self._sample_one(traj, last_logits)

        # 3. 异构长度连续批处理（Continuous Batching）：所有已缓存活跃槽位合并为单次 [B, 1] 权重读取
        if decode_trajs:
            if hasattr(self.model, "forward_with_kv_varlen"):
                last_toks = torch.tensor(
                    [[tr.current_full_tokens[-1]] for tr in decode_trajs],
                    dtype=torch.long,
                    device=self.device,
                )
                per_slot_kvs = [self._kv_cache[tr.traj_id][2] for tr in decode_trajs]
                logits, updated_slots = self.model.forward_with_kv_varlen(last_toks, per_slot_kvs)
                last_logits_b = logits[:, -1, :].float()
                for bi, traj in enumerate(decode_trajs):
                    new_kv_len = self._kv_cache[traj.traj_id][1] + 1
                    traj.kv_prefix_len = new_kv_len
                    self._kv_cache[traj.traj_id] = (policy_version, new_kv_len, updated_slots[bi])
                    out_map[traj.traj_id] = self._sample_one(traj, last_logits_b[bi])
            else:
                decode_buckets: dict[int, list[TrajectoryState]] = {}
                for traj in decode_trajs:
                    decode_buckets.setdefault(self._kv_cache[traj.traj_id][1], []).append(traj)
                for kv_len, trajs in decode_buckets.items():
                    last_toks = torch.tensor(
                        [[tr.current_full_tokens[-1]] for tr in trajs], dtype=torch.long, device=self.device
                    )
                    num_layers = len(self._kv_cache[trajs[0].traj_id][2])
                    batched_past: list[tuple[torch.Tensor, torch.Tensor]] = []
                    for li in range(num_layers):
                        ks = torch.cat([self._kv_cache[tr.traj_id][2][li][0] for tr in trajs], dim=0)
                        vs = torch.cat([self._kv_cache[tr.traj_id][2][li][1] for tr in trajs], dim=0)
                        batched_past.append((ks, vs))

                    logits, new_batched_kv = self.model.forward_with_kv(last_toks, past_key_values=batched_past)
                    new_kv_len = kv_len + 1
                    last_logits_b = logits[:, -1, :].float()
                    for bi, traj in enumerate(trajs):
                        traj.kv_prefix_len = new_kv_len
                        per_traj_kv = [
                            (new_batched_kv[li][0][bi : bi + 1], new_batched_kv[li][1][bi : bi + 1])
                            for li in range(num_layers)
                        ]
                        self._kv_cache[traj.traj_id] = (policy_version, new_kv_len, per_traj_kv)
                        out_map[traj.traj_id] = self._sample_one(traj, last_logits_b[bi])

        return [out_map[tr.traj_id] for tr in active_trajs]

    def _sample_one(self, traj: TrajectoryState, last_logits: torch.Tensor) -> tuple[int, float, bool]:
        scaled = last_logits / self.temperature
        sample_log_probs = torch.log_softmax(scaled, dim=-1)
        probs = torch.exp(sample_log_probs)
        tok_id = int(torch.multinomial(probs, num_samples=1).item())
        # 存储与训练端对齐的未缩放（T=1.0）策略对数概率，避免温标不一致引入虚假 KL 偏移
        raw_log_probs = torch.log_softmax(last_logits, dim=-1)
        tok_logp = float(raw_log_probs[tok_id].item())

        next_len = len(traj.generated_tokens) + 1
        forced_len = self.target_lengths.get(traj.traj_id)
        if forced_len is not None:
            reached_eos = next_len >= min(forced_len, traj.max_new_tokens)
            if reached_eos:
                tok_id = self.eos_token_id
        else:
            reached_eos = (tok_id in self.stop_token_ids) or (next_len >= traj.max_new_tokens)

        if reached_eos:
            self._kv_cache.pop(traj.traj_id, None)
        return tok_id, tok_logp, reached_eos


class VllmRolloutAdapter:
    """vLLM 推理引擎轻量适配器（支持 `generate` 预算分块生成与 `update_weights` 热更新）。"""

    def __init__(self, llm_engine: Any, eos_token_id: int = 151645, temperature: float = 0.8) -> None:
        self.llm = llm_engine
        self.eos_token_id = int(eos_token_id)
        self.temperature = float(temperature)

    def update_weights(self, named_tensors: Sequence[tuple[str, torch.Tensor]]) -> None:
        """透传至 vLLM Worker `load_weights` / `update_weights` 接口。"""
        if hasattr(self.llm, "update_weights"):
            self.llm.update_weights(named_tensors)
        elif hasattr(self.llm, "llm_engine"):
            model_runner = self.llm.llm_engine.model_executor.driver_worker.model_runner
            model_runner.model.load_weights(named_tensors)
        else:
            raise AttributeError("传入的 vLLM 引擎对象未提供 update_weights 或 llm_engine.model_executor")

    def decode_chunk(
        self,
        active_trajs: list[TrajectoryState],
        chunk_tokens: int,
        policy_version: int,
    ) -> int:
        """在真实 vLLM 引擎中按 `chunk_tokens` 预算执行一批前缀续写，返回新生成总 token 数。"""
        from vllm import SamplingParams  # 仅在实际调用 vLLM 时按需导入

        prompt_token_ids = [t.current_full_tokens for t in active_trajs]
        sp = SamplingParams(
            temperature=self.temperature,
            max_tokens=chunk_tokens,
            logprobs=1,
            stop_token_ids=[self.eos_token_id],
        )
        outputs = self.llm.generate(prompt_token_ids=prompt_token_ids, sampling_params=sp, use_tqdm=False)
        gen_total = 0
        for traj, out in zip(active_trajs, outputs):
            seq_out = out.outputs[0]
            new_ids = list(seq_out.token_ids)
            traj.generated_tokens.extend(new_ids)
            traj.generated_log_probs.extend([-0.5] * len(new_ids))
            traj.last_policy_version = policy_version
            traj.num_chunks += 1
            gen_total += len(new_ids)
            hit_eos = (seq_out.finish_reason == "stop") or (len(new_ids) > 0 and new_ids[-1] == self.eos_token_id)
            if hit_eos:
                traj.is_finished = True
                traj.finish_reason = "eos"
            elif traj.generated_len >= traj.max_new_tokens:
                traj.is_finished = True
                traj.finish_reason = "max_len"
            else:
                traj.finish_reason = "budget_paused"
        return gen_total


def sample_long_tail_cot_lengths(
    num_samples: int,
    min_len: int = 128,
    max_len: int = 2048,
    seed: int = 42,
    tail_fraction: float = 0.15,
) -> list[int]:
    """生成符合 GSM8K/MATH 真实分布特征的重尾思维链长度（短中段集中 + 长尾稀疏极端值）。"""
    rng = np.random.default_rng(seed)
    lengths: list[int] = []
    for _ in range(num_samples):
        if rng.random() < tail_fraction:
            # 长尾困难题：集中在 [0.65 * max_len, max_len]
            val = int(rng.uniform(0.65 * max_len, max_len))
        else:
            # 常规推理题：对数正态分布集中在 [min_len, 0.35 * max_len]
            val = int(np.exp(rng.normal(np.log(max(min_len * 2.0, 220.0)), 0.45)))
        lengths.append(max(min_len, min(max_len, val)))
    return lengths


class BulkSyncRolloutScheduler:
    """基线：Bulk-Sync 同步屏障 Rollout 调度器。

    所有 `batch_size * group_size` 条轨迹同步解码直到整批最长轨迹结束，
    完整统计每个解码步的空闲槽位气泡率（Bubble Ratio）。
    """

    def __init__(
        self,
        backend: RolloutDecodeBackend,
        group_size: int = 8,
    ) -> None:
        self.backend = backend
        self.group_size = int(group_size)
        self.round_idx = 0

    def run_round(
        self,
        trajectories: list[TrajectoryState],
        policy_version: int = 0,
    ) -> tuple[list[list[TrajectoryState]], RolloutRoundMetrics]:
        """执行一轮完整的 Bulk-Sync Rollout，返回按组聚合的完成轨迹与详细气泡统计。"""
        t0 = time.perf_counter()
        num_slots = len(trajectories)
        for tr in trajectories:
            if tr.num_chunks == 0:
                tr.start_policy_version = policy_version
            tr.last_policy_version = policy_version
            tr.num_chunks += 1

        decode_steps = 0
        active_slot_steps = 0
        generated_tokens = 0

        while True:
            active = [tr for tr in trajectories if not tr.is_finished]
            if not active:
                break
            decode_steps += 1
            active_slot_steps += len(active)
            step_outs = self.backend.decode_one_step(active, policy_version=policy_version)
            for tr, (tok_id, logp, reached_eos) in zip(active, step_outs):
                tr.generated_tokens.append(tok_id)
                tr.generated_log_probs.append(logp)
                generated_tokens += 1
                if reached_eos:
                    tr.is_finished = True
                    tr.finish_reason = "eos"
                elif tr.generated_len >= tr.max_new_tokens:
                    tr.is_finished = True
                    tr.finish_reason = "max_len"

        wall_s = max(time.perf_counter() - t0, 1e-9)
        total_slot_steps = max(decode_steps * num_slots, 1)
        bubble_ratio = 1.0 - (active_slot_steps / total_slot_steps)

        # 按 group_id 组装完整 GRPO 组
        grouped: dict[int, list[TrajectoryState]] = {}
        for tr in trajectories:
            grouped.setdefault(tr.group_id, []).append(tr)
        complete_groups = [
            sorted(g, key=lambda x: x.sample_idx)
            for _, g in sorted(grouped.items())
            if len(g) == self.group_size and all(x.is_finished for x in g)
        ]

        metrics = RolloutRoundMetrics(
            scheduler_mode="bulk_sync",
            round_idx=self.round_idx,
            policy_version=policy_version,
            num_slots=num_slots,
            decode_steps=decode_steps,
            total_slot_steps=total_slot_steps,
            active_slot_steps=active_slot_steps,
            bubble_ratio=round(bubble_ratio, 4),
            generated_tokens=generated_tokens,
            completed_trajectories=sum(1 for tr in trajectories if tr.is_finished),
            completed_groups=len(complete_groups),
            paused_trajectories=0,
            wall_time_s=round(wall_s, 6),
            effective_tokens_per_sec=round(generated_tokens / wall_s, 2),
            completed_lengths=[tr.generated_len for tr in trajectories if tr.is_finished],
            max_staleness_observed=0,
        )
        self.round_idx += 1
        return complete_groups, metrics


class PartialRolloutScheduler:
    """Partial Rollout 调度器：预算截断 + 前缀无损保留 + 跨轮续写 + 空闲槽位实时回填。

    工作机制：
    1. 维护固定并发槽位 `max_active_slots`（与 Bulk-Sync 相同显存并发度）和待采样轨迹队列 `pending_queue`。
    2. 每一轮最多推进 `step_budget` 个解码步（或达到 `target_completed_groups` 后提前结束）。
    3. 任一槽位一旦完成（EOS/max_len），立即从 `pending_queue` 回填新轨迹，消除空闲槽位气泡！
    4. 本轮预算用尽时，尚未结束的长尾轨迹保留已生成的 `generated_tokens` 前缀，以 `budget_paused`
       状态保留在下一轮续写队列头部（受 `max_staleness` 版本差约束，防止过旧离策略漂移）。
    5. 严格按 `group_id` 缓冲已完成轨迹，仅当同一 prompt 的全部 `group_size` 条轨迹均完成后
       才作为一个完整 GRPO 组交付训练器，确保优势归一化无偏差。
    """

    def __init__(
        self,
        backend: RolloutDecodeBackend,
        group_size: int = 8,
        max_active_slots: int = 32,
        step_budget: int = 256,
        max_staleness: int = 2,
    ) -> None:
        if max_active_slots <= 0 or step_budget <= 0:
            raise ValueError("max_active_slots 与 step_budget 均须为正整数")
        self.backend = backend
        self.group_size = int(group_size)
        self.max_active_slots = int(max_active_slots)
        self.step_budget = int(step_budget)
        self.max_staleness = int(max_staleness)

        self._pending: deque[TrajectoryState] = deque()
        self._paused: deque[TrajectoryState] = deque()
        self._completed_by_group: dict[int, list[TrajectoryState]] = {}
        self._ready_groups: deque[list[TrajectoryState]] = deque()
        self.round_idx = 0

    def enqueue_trajectories(self, trajectories: Sequence[TrajectoryState]) -> None:
        """向调度器提交新一批待采样轨迹（通常为多个完整 GRPO 组）。"""
        for tr in trajectories:
            self._pending.append(tr)

    @property
    def num_in_flight(self) -> int:
        return len(self._pending) + len(self._paused)

    @property
    def num_paused(self) -> int:
        return len(self._paused)

    def _refill_slots(self, active: list[TrajectoryState], policy_version: int) -> None:
        """优先从暂停队列恢复长尾轨迹，其次从待采样队列回填新轨迹，直至填满并发槽位。"""
        while len(active) < self.max_active_slots:
            if self._paused:
                tr = self._paused.popleft()
            elif self._pending:
                tr = self._pending.popleft()
                tr.start_policy_version = policy_version
            else:
                break
            tr.last_policy_version = policy_version
            tr.num_chunks += 1
            active.append(tr)

    def run_round(
        self,
        policy_version: int = 0,
        target_completed_groups: int | None = None,
        drain_all: bool = False,
    ) -> tuple[list[list[TrajectoryState]], RolloutRoundMetrics]:
        """执行一轮带预算截断与槽位回填的 Partial Rollout。

        参数：
            policy_version: 当前推理权重版本号（用于记录轨迹滞后度 `staleness`）。
            target_completed_groups: 若设置，则本轮一旦凑齐足够完整组即可提前结束交付训练器。
            drain_all: 为 True 时不受 `step_budget` 限制，持续运行直到所有在途轨迹全部清空。
        """
        t0 = time.perf_counter()
        active: list[TrajectoryState] = []
        self._refill_slots(active, policy_version)

        decode_steps = 0
        active_slot_steps = 0
        generated_tokens = 0
        completed_this_round: list[TrajectoryState] = []
        emitted_groups: list[list[TrajectoryState]] = []
        max_staleness_obs = 0

        # 先取出上一轮可能残留的就绪组
        while self._ready_groups and (
            target_completed_groups is None or len(emitted_groups) < target_completed_groups
        ):
            emitted_groups.append(self._ready_groups.popleft())

        max_steps = None if drain_all else self.step_budget
        while active and (max_steps is None or decode_steps < max_steps):
            if target_completed_groups is not None and len(emitted_groups) >= target_completed_groups:
                break

            decode_steps += 1
            active_slot_steps += len(active)
            step_outs = self.backend.decode_one_step(active, policy_version=policy_version)

            still_running: list[TrajectoryState] = []
            for tr, (tok_id, logp, reached_eos) in zip(active, step_outs):
                tr.generated_tokens.append(tok_id)
                tr.generated_log_probs.append(logp)
                tr.last_policy_version = policy_version
                generated_tokens += 1

                staleness = policy_version - tr.start_policy_version
                if staleness > max_staleness_obs:
                    max_staleness_obs = staleness

                if reached_eos:
                    tr.is_finished = True
                    tr.finish_reason = "eos"
                elif tr.generated_len >= tr.max_new_tokens:
                    tr.is_finished = True
                    tr.finish_reason = "max_len"
                elif staleness > self.max_staleness:
                    # 超过离策略版本滞后上限时强制截断收尾，防止严重策略偏移
                    tr.is_finished = True
                    tr.finish_reason = "stale_truncated"

                if tr.is_finished:
                    completed_this_round.append(tr)
                    grp = self._completed_by_group.setdefault(tr.group_id, [])
                    grp.append(tr)
                    if len(grp) == self.group_size:
                        ready = sorted(self._completed_by_group.pop(tr.group_id), key=lambda x: x.sample_idx)
                        if target_completed_groups is None or len(emitted_groups) < target_completed_groups:
                            emitted_groups.append(ready)
                        else:
                            self._ready_groups.append(ready)
                else:
                    still_running.append(tr)

            active = still_running
            # 空闲槽位立即回填新轨迹（核心消气泡机制）
            self._refill_slots(active, policy_version)

        # 本轮预算到达后，尚未完成的活跃长尾轨迹无损暂停，保留全部生成前缀供下一轮续写
        paused_count = len(active)
        for tr in reversed(active):
            tr.finish_reason = "budget_paused"
            self._paused.appendleft(tr)

        wall_s = max(time.perf_counter() - t0, 1e-9)
        total_slot_steps = max(decode_steps * self.max_active_slots, 1)
        bubble_ratio = 1.0 - (active_slot_steps / total_slot_steps) if decode_steps > 0 else 0.0

        metrics = RolloutRoundMetrics(
            scheduler_mode="partial_rollout",
            round_idx=self.round_idx,
            policy_version=policy_version,
            num_slots=self.max_active_slots,
            decode_steps=decode_steps,
            total_slot_steps=total_slot_steps,
            active_slot_steps=active_slot_steps,
            bubble_ratio=round(bubble_ratio, 4),
            generated_tokens=generated_tokens,
            completed_trajectories=len(completed_this_round),
            completed_groups=len(emitted_groups),
            paused_trajectories=paused_count,
            wall_time_s=round(wall_s, 6),
            effective_tokens_per_sec=round(generated_tokens / wall_s, 2),
            completed_lengths=[tr.generated_len for tr in completed_this_round],
            max_staleness_observed=max_staleness_obs,
        )
        self.round_idx += 1
        return emitted_groups, metrics


@dataclass
class AsyncPipelineReport:
    """异步生产者-消费者流式训推重叠报告。"""

    num_batches: int
    total_wall_time_s: float
    producer_active_s: float
    consumer_active_s: float
    trainer_wait_bubble_s: float
    producer_backpressure_s: float
    overlap_efficiency: float
    staleness_values: list[int]
    total_generated_tokens: int
    effective_e2e_tokens_per_sec: float


class AsyncProducerConsumerCoordinator:
    """训推分离异步生产者-消费者流式协调器。

    Rollout 生产者持续将已凑齐的完整 GRPO 组推入有界队列 `queue.Queue(maxsize=max_queue_batches)`，
    Actor 训练消费者并行取出批次完成反传并推进 `policy_version`，精确统计双方等待气泡与重叠效率。
    """

    def __init__(self, max_queue_batches: int = 2) -> None:
        self.max_queue_batches = max(int(max_queue_batches), 1)
        self._queue: queue.Queue[tuple[int, list[list[TrajectoryState]], int] | None] = queue.Queue(
            maxsize=self.max_queue_batches
        )
        self._version_lock = threading.Lock()
        self._policy_version = 0

    def get_policy_version(self) -> int:
        with self._version_lock:
            return self._policy_version

    def increment_policy_version(self) -> int:
        with self._version_lock:
            self._policy_version += 1
            return self._policy_version

    def run_pipeline(
        self,
        num_batches: int,
        produce_batch_fn: Callable[[int, int], tuple[list[list[TrajectoryState]], int]],
        consume_batch_fn: Callable[[int, list[list[TrajectoryState]], int], None],
    ) -> AsyncPipelineReport:
        """并发运行 Rollout 生产者线程与 Actor 消费者线程（真实并发重叠执行）。"""
        producer_active_s = 0.0
        producer_backpressure_s = 0.0
        consumer_active_s = 0.0
        trainer_wait_bubble_s = 0.0
        total_gen_tokens = 0
        staleness_values: list[int] = []
        errors: list[BaseException] = []

        def _producer() -> None:
            nonlocal producer_active_s, producer_backpressure_s, total_gen_tokens
            try:
                for b_idx in range(num_batches):
                    p_ver = self.get_policy_version()
                    t0 = time.perf_counter()
                    groups, gen_toks = produce_batch_fn(b_idx, p_ver)
                    producer_active_s += time.perf_counter() - t0
                    total_gen_tokens += gen_toks

                    tq0 = time.perf_counter()
                    self._queue.put((b_idx, groups, p_ver))
                    producer_backpressure_s += time.perf_counter() - tq0
            except BaseException as exc:  # pragma: no cover
                errors.append(exc)
            finally:
                self._queue.put(None)

        t_wall0 = time.perf_counter()
        prod_thread = threading.Thread(target=_producer, name="grpo_rollout_producer", daemon=True)
        prod_thread.start()

        consumed = 0
        while True:
            tw0 = time.perf_counter()
            item = self._queue.get()
            trainer_wait_bubble_s += time.perf_counter() - tw0
            if item is None:
                break
            b_idx, groups, prod_ver = item
            cur_ver = self.get_policy_version()
            staleness_values.append(max(0, cur_ver - prod_ver))

            tc0 = time.perf_counter()
            consume_batch_fn(b_idx, groups, prod_ver)
            consumer_active_s += time.perf_counter() - tc0
            self.increment_policy_version()
            consumed += 1

        prod_thread.join()
        if errors:
            raise errors[0]

        total_wall = max(time.perf_counter() - t_wall0, 1e-9)
        serial_sum = producer_active_s + consumer_active_s
        overlap_eff = max(0.0, min(1.0, (serial_sum - total_wall) / max(min(producer_active_s, consumer_active_s), 1e-9)))

        return AsyncPipelineReport(
            num_batches=consumed,
            total_wall_time_s=round(total_wall, 6),
            producer_active_s=round(producer_active_s, 6),
            consumer_active_s=round(consumer_active_s, 6),
            trainer_wait_bubble_s=round(trainer_wait_bubble_s, 6),
            producer_backpressure_s=round(producer_backpressure_s, 6),
            overlap_efficiency=round(overlap_eff, 4),
            staleness_values=staleness_values,
            total_generated_tokens=total_gen_tokens,
            effective_e2e_tokens_per_sec=round(total_gen_tokens / total_wall, 2),
        )
