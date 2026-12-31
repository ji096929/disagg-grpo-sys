#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""端到端基准 5：40 步真实 GRPO 策略收敛闭环（主任务：真实竞赛数学 MATH Level 3–5 + 留出验证集）。

核心设计：
1. **默认主任务 `--task math`（100% 真实生产竞赛数学数据集）**：
   - 优先加载独立训练集（如 `/root/autodl-tmp/phase4_project/datasets/math_train.jsonl`）与留出验证集
     `/root/autodl-tmp/phase4_project/datasets/math500/test.jsonl`；若仅存在 `MATH-500`，则按 `(level, subject)`
     严格分层划为 **350 训 / 150 独立留出验证集**（零重叠），并默认以 Level 3–5 难题为主训练池，
     自然呈现短题 ~150 tok vs 难题 1024–1536 tok 的真实长尾 CoT 方差与非饱和学习空间！
   - 同时保留可选 `--task countdown`（Countdown-4 算术目标推理）供附加对照或轻量验证。
2. **严格对照 `bulk_sync` vs `partial_rollout`（含 Off-Policy IS Clip + `--max-staleness`）**：
   - `bulk_sync`：每步同步等待全部 `prompts_per_step * group_size` 条轨迹一次性生成完毕（`staleness=0`，
     但长尾难题拖慢整批释放，诱发显著槽位尾部气泡）；
   - `partial_rollout`：固定分块预算（如 `--partial-budget 256`）滚动生成，已完结短轨迹立即释放槽位
     回填新题组，超长未完结轨迹完整保留前缀与行为对数概率 `old_log_probs`，待权重热更新后在新策略版本
     `v+1` 续写（受 `--max-staleness` 上限保护），训练端施加 Off-Policy 重要性采样裁剪
     `ratio = exp(logp_new - logp_old).clamp(1 - eps, 1 + eps)` 与 Schulman k3 KL 约束！
3. **双引擎真机加速**：
   - 默认在 `disagg_4p4t`（4×活体 `vLLM 0.29.1.musa` V1 Rollout + 4×`FSDP2` FP32 主权重 Actor）上运行，
     40 步全程采集 `steps.csv`、留出验证集 `eval.csv`（含整体与 Level 1–2 / Level 3–5 分层准确率）及 `summary.json`。
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from disagg_grpo.dual_engine import (
    DisaggDualEngineCluster,
    DualEngineConfig,
    ensure_src_in_pythonpath,
)
from disagg_grpo.grpo_system import Qwen3GRPOConfig
from disagg_grpo.reward_verifier import (
    CountdownDataset,
    CountdownProblem,
    CountdownVerifier,
    Math500Dataset,
    Math500Problem,
    Math500Verifier,
    compute_grpo_advantages,
)
from disagg_grpo.varlen_packer import calibrate_hybrid_cost_weights


TOPOLOGY_PRESETS: dict[str, tuple[tuple[int, ...], tuple[int, ...]]] = {
    "disagg_4p4t": ((0, 1, 2, 3), (4, 5, 6, 7)),
    "disagg_6p2t": ((0, 1, 2, 3, 4, 5), (6, 7)),
}

# 命名消融实验臂预设：支持长思维链（2048）下 Off-Policy 陈旧度与 IS 截断因果消融
ABLATION_ARM_PRESETS: dict[str, dict[str, Any]] = {
    "bulk_sync": {
        "scheduler": "bulk_sync",
        "max_staleness": 0,
        "is_clip_max": 2.0,
    },
    "partial_clipped_s2": {
        "scheduler": "partial_rollout",
        "max_staleness": 2,
        "is_clip_max": 2.0,
    },
    "partial_unclipped_s4": {
        "scheduler": "partial_rollout",
        "max_staleness": 4,
        "is_clip_max": 0.0,
    },
    "partial_unclipped_s2": {
        "scheduler": "partial_rollout",
        "max_staleness": 2,
        "is_clip_max": 0.0,
    },
    "partial_clipped_s4": {
        "scheduler": "partial_rollout",
        "max_staleness": 4,
        "is_clip_max": 2.0,
    },
}


def resolve_auto_max_model_len(
    requested_max_model_len: int,
    max_prompt_len: int,
    max_tokens: int,
    eval_max_tokens: int,
    partial_budget: int,
    *,
    is_cpu_smoke: bool = False,
) -> int:
    """自动确保 vLLM `max_model_len >= prompt_max + max_tokens + partial_budget`（`max_tokens>=2048` 时至少 `4096`）。"""
    if is_cpu_smoke:
        return int(requested_max_model_len)
    required_gen = max(int(max_tokens), int(eval_max_tokens))
    safety_tail = max(int(partial_budget), 64)
    min_needed = int(max_prompt_len) + required_gen + safety_tail
    if required_gen >= 2048:
        min_needed = max(min_needed, 4096)
    aligned_min = ((min_needed + 255) // 256) * 256
    return max(int(requested_max_model_len), aligned_min)


@dataclass
class _UnifiedProblem:
    problem_id: str
    prompt_text: str
    prompt_token_ids: list[int]
    gold_answer: str
    level: int = 0
    subject: str = ""
    numbers: tuple[int, ...] = ()
    target: int = 0


@dataclass
class _LiveTrajectory:
    traj_id: int
    group_id: int
    problem: _UnifiedProblem
    generated_ids: list[int] = field(default_factory=list)
    generated_logprobs: list[float] = field(default_factory=list)
    generated_text: str = ""
    start_policy_version: int = 0
    last_policy_version: int = 0
    num_chunks: int = 0
    finished: bool = False
    finish_reason: str = "pending"

    @property
    def current_full_ids(self) -> list[int]:
        return self.problem.prompt_token_ids + self.generated_ids

    @property
    def gen_len(self) -> int:
        return len(self.generated_ids)


def _format_task_prompt(
    task: str,
    raw_problem: Any,
    tokenizer: Any,
    enable_thinking: bool = False,
) -> str:
    if task == "math":
        sys_msg = (
            "You are a competition mathematics assistant. "
            "Solve the problem step by step concisely, and write your final answer inside \\boxed{}."
        )
        user_msg = str(raw_problem.problem)
    else:
        sys_msg = (
            "You are a precise arithmetic reasoning assistant. "
            "Using each given number EXACTLY ONCE with only +, -, *, /, and parentheses, "
            "form an expression that equals the target number. "
            "Keep your reasoning brief inside <think>...</think>, then write ONLY the arithmetic "
            "expression inside <answer>...</answer>.\n\n"
            "Example:\n"
            "Numbers: [3, 5, 8, 2], Target: 46\n"
            "<think>8 * 5 = 40. Remaining 3 and 2 give 3 * 2 = 6. 40 + 6 = 46.</think>\n"
            "<answer>8 * 5 + 3 * 2</answer>"
        )
        user_msg = raw_problem.format_prompt_question()

    if tokenizer is not None and hasattr(tokenizer, "apply_chat_template"):
        msgs = [
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": user_msg},
        ]
        try:
            return str(
                tokenizer.apply_chat_template(
                    msgs, tokenize=False, add_generation_prompt=True, enable_thinking=enable_thinking
                )
            )
        except TypeError:
            return str(tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
    return f"{sys_msg}\n\n{user_msg}\n"


def _encode_prompt(text: str, tokenizer: Any, vocab_size: int) -> list[int]:
    if tokenizer is not None:
        ids = tokenizer.encode(text, add_special_tokens=False)
        if ids:
            return [int(x) for x in ids]
    # 无 tokenizer 时的确定性 CPU 回退编码
    out = [10 + (ord(c) % max(vocab_size - 20, 8)) for c in text[:96]]
    return out if out else [11, 12, 13, 14]


def _decode_tokens(ids: list[int], tokenizer: Any, fallback_text: str) -> str:
    if tokenizer is not None and ids:
        try:
            return str(tokenizer.decode(ids, skip_special_tokens=True))
        except Exception:
            pass
    return fallback_text


def _load_task_datasets(
    args: argparse.Namespace,
    tokenizer: Any,
    vocab_size: int,
) -> tuple[list[_UnifiedProblem], list[_UnifiedProblem], Any, dict[str, Any]]:
    if args.task == "math":
        train_raw, eval_raw, split_meta = Math500Dataset.load_train_eval_split(
            train_jsonl_path=args.math_train_jsonl,
            eval_jsonl_path=args.math_eval_jsonl,
            train_size=args.math_train_size,
            eval_size=args.math_eval_size,
            train_min_level=args.train_min_level,
            eval_min_level=1,
            seed=args.seed,
        )
        verifier: Any = Math500Verifier(accuracy_weight=1.0, format_weight=0.1, strict_boxed=False)

        def _wrap_math(items: list[Math500Problem]) -> list[_UnifiedProblem]:
            out: list[_UnifiedProblem] = []
            for p in items:
                pt = _format_task_prompt("math", p, tokenizer, enable_thinking=args.enable_thinking)
                out.append(
                    _UnifiedProblem(
                        problem_id=p.unique_id,
                        prompt_text=pt,
                        prompt_token_ids=_encode_prompt(pt, tokenizer, vocab_size),
                        gold_answer=p.answer,
                        level=p.level,
                        subject=p.subject,
                    )
                )
            return out

        return _wrap_math(train_raw), _wrap_math(eval_raw), verifier, split_meta

    # 可选 Countdown-4 任务
    ds = CountdownDataset.generate(
        num_train=args.countdown_train_size,
        num_eval=args.countdown_eval_size,
        seed=args.seed,
    )
    verifier = CountdownVerifier(accuracy_weight=1.0, format_weight=0.1, require_all_numbers=True)

    def _wrap_cd(items: list[CountdownProblem]) -> list[_UnifiedProblem]:
        out: list[_UnifiedProblem] = []
        for p in items:
            pt = _format_task_prompt("countdown", p, tokenizer, enable_thinking=args.enable_thinking)
            out.append(
                _UnifiedProblem(
                    problem_id=p.problem_id,
                    prompt_text=pt,
                    prompt_token_ids=_encode_prompt(pt, tokenizer, vocab_size),
                    gold_answer=p.reference_solution,
                    level=4,
                    subject="Countdown-4",
                    numbers=p.numbers,
                    target=p.target,
                )
            )
        return out

    split_meta = {
        "split_source": "countdown4_generated_disjoint",
        "num_train": len(ds.train),
        "num_eval": len(ds.eval),
    }
    return _wrap_cd(ds.train), _wrap_cd(ds.eval), verifier, split_meta


def _score_completion(task: str, verifier: Any, text: str, prob: _UnifiedProblem) -> Any:
    if task == "math":
        return verifier.score_one(text, prob.gold_answer)
    return verifier.score_one(text, prob.numbers, prob.target)


def _evaluate_heldout(
    cluster: DisaggDualEngineCluster,
    eval_probs: list[_UnifiedProblem],
    task: str,
    verifier: Any,
    *,
    max_tokens: int,
    policy_version: int,
    is_mock: bool,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    outs, meta = cluster.generate_distributed(
        prompt_token_ids=[p.prompt_token_ids for p in eval_probs],
        max_tokens=max_tokens,
        temperature=0.0 if not is_mock else 0.7,  # 留出集确定性贪婪解码评测，保证跨步可比性
        top_p=1.0,
        mock_gold_answers=[p.gold_answer for p in eval_probs] if is_mock else None,
        policy_version=policy_version,
    )
    eval_ms = (time.perf_counter() - t0) * 1e3

    correct_all = 0
    fmt_sum = 0.0
    l12_tot = 0
    l12_cor = 0
    l35_tot = 0
    l35_cor = 0
    lens: list[int] = []

    for prob, out in zip(eval_probs, outs):
        sc = _score_completion(task, verifier, out["text"], prob)
        lens.append(len(out["token_ids"]))
        fmt_sum += float(sc.format_reward)
        if sc.is_correct:
            correct_all += 1
        if prob.level in (1, 2):
            l12_tot += 1
            if sc.is_correct:
                l12_cor += 1
        elif prob.level >= 3:
            l35_tot += 1
            if sc.is_correct:
                l35_cor += 1

    n = max(len(eval_probs), 1)
    s_lens = sorted(lens) or [0]
    return {
        "num_eval": len(eval_probs),
        "eval_wall_ms": round(eval_ms, 2),
        "overall_acc": round(correct_all / n, 4),
        "level_1_2_acc": round(l12_cor / l12_tot, 4) if l12_tot > 0 else None,
        "level_3_5_acc": round(l35_cor / l35_tot, 4) if l35_tot > 0 else None,
        "format_acc": round(fmt_sum / n, 4),
        "mean_resp_len": round(sum(lens) / n, 1),
        "p95_resp_len": s_lens[min(len(s_lens) - 1, int(0.95 * len(s_lens)))],
        "max_resp_len": max(s_lens),
    }


def _run_convergence_mode(
    sched_mode: str,
    args: argparse.Namespace,
    train_probs: list[_UnifiedProblem],
    eval_probs: list[_UnifiedProblem],
    verifier: Any,
    tokenizer: Any,
    *,
    arm_name: str | None = None,
    max_staleness_override: int | None = None,
    is_clip_max_override: float | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    display_mode = arm_name or sched_mode
    arm_max_staleness = (
        0
        if sched_mode == "bulk_sync"
        else int(args.max_staleness if max_staleness_override is None else max_staleness_override)
    )
    arm_is_clip_max = float(args.is_clip_max if is_clip_max_override is None else is_clip_max_override)

    if args.cpu_smoke:
        rollout_gpus = (0, 1)
        train_gpus = (0,)
        model_cfg = Qwen3GRPOConfig(
            hidden_size=128,
            intermediate_size=256,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=32,
            vocab_size=512,
            lm_head_vocab_chunk=256,
        )
        backend = "mock"
        model_dir = None
    else:
        rollout_gpus, train_gpus = TOPOLOGY_PRESETS[args.topology]
        model_cfg = Qwen3GRPOConfig(
            hidden_size=4096,
            intermediate_size=12288,
            num_hidden_layers=36,
            num_attention_heads=32,
            num_key_value_heads=8,
            head_dim=128,
            vocab_size=151936,
            lm_head_vocab_chunk=65536,
        )
        backend = args.rollout_backend
        model_dir = args.model_dir

    alpha, beta = calibrate_hybrid_cost_weights(
        model_cfg.hidden_size,
        model_cfg.intermediate_size,
        model_cfg.num_attention_heads,
        model_cfg.num_key_value_heads,
        model_cfg.head_dim,
        activation_checkpointing=not args.cpu_smoke,
    )

    cluster_cfg = DualEngineConfig(
        rollout_gpu_ids=rollout_gpus,
        train_gpu_ids=train_gpus,
        backend=backend,
        model_dir=model_dir,
        model_cfg=model_cfg,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.max_model_len,
        master_dtype=args.master_dtype,
        lr=args.lr,
        use_ref_model=(not args.disable_ref_model),
        activation_checkpointing=(not args.cpu_smoke),
        seed=args.seed,
    )

    print(
        f"\n================ [GRPO 收敛 | task={args.task} | arm={display_mode} (sched={sched_mode}) | {args.topology}] "
        f"steps={args.steps}, prompts/step={args.prompts_per_step}, G={args.group_size}, "
        f"max_tok={args.max_tokens}, max_model_len={args.max_model_len}, "
        f"max_stale={arm_max_staleness}, is_clip_max={arm_is_clip_max} ================",
        flush=True,
    )

    step_rows: list[dict[str, Any]] = []
    eval_rows: list[dict[str, Any]] = []

    with DisaggDualEngineCluster(cluster_cfg) as cluster:
        t_run_start = time.perf_counter()

        # Step 0 基线留出集评测（零微调基线）
        ev0 = _evaluate_heldout(
            cluster,
            eval_probs,
            args.task,
            verifier,
            max_tokens=args.eval_max_tokens if not args.cpu_smoke else 32,
            policy_version=0,
            is_mock=args.cpu_smoke,
        )
        ev0_row = {"step": 0, "task": args.task, "mode": display_mode, "elapsed_s": round(time.perf_counter() - t_run_start, 2), **ev0}
        eval_rows.append(ev0_row)
        print(
            f"[EVAL step= 0 | {display_mode:<20}] OverallAcc={ev0['overall_acc']*100:5.1f}% | "
            f"L1-2={ev0['level_1_2_acc']} L3-5={ev0['level_3_5_acc']} | "
            f"Fmt={ev0['format_acc']*100:5.1f}% | MeanLen={ev0['mean_resp_len']} P95={ev0['p95_resp_len']}",
            flush=True,
        )

        # Partial Rollout 持久状态池（支持跨策略版本前缀接续 + 空闲槽位回填）
        next_prompt_cursor = 0
        next_group_id = 0
        next_traj_id = 0
        pending_queue: deque[_LiveTrajectory] = deque()
        active_pool: list[_LiveTrajectory] = []
        completed_by_group: dict[int, list[_LiveTrajectory]] = {}
        target_slots = args.prompts_per_step * args.group_size

        def _enqueue_new_groups(num_groups: int, policy_ver: int) -> None:
            nonlocal next_prompt_cursor, next_group_id, next_traj_id
            for _ in range(num_groups):
                prob = train_probs[next_prompt_cursor % len(train_probs)]
                next_prompt_cursor += 1
                gid = next_group_id
                next_group_id += 1
                for _ in range(args.group_size):
                    pending_queue.append(
                        _LiveTrajectory(
                            traj_id=next_traj_id,
                            group_id=gid,
                            problem=prob,
                            start_policy_version=policy_ver,
                            last_policy_version=policy_ver,
                        )
                    )
                    next_traj_id += 1

        max_gen_tokens = args.max_tokens if not args.cpu_smoke else 32
        chunk_budget = args.partial_budget if not args.cpu_smoke else 16

        for step_idx in range(1, args.steps + 1):
            policy_ver = step_idx - 1
            t_roll0 = time.perf_counter()
            delivered_groups: list[list[_LiveTrajectory]] = []
            slot_bubble_ratio = 0.0

            if sched_mode == "bulk_sync":
                # 同步批次模式：整批下发并等待最长 CoT 轨迹结束（staleness 恒为 0）
                batch_trajs: list[_LiveTrajectory] = []
                for _ in range(args.prompts_per_step):
                    prob = train_probs[next_prompt_cursor % len(train_probs)]
                    next_prompt_cursor += 1
                    gid = next_group_id
                    next_group_id += 1
                    for _ in range(args.group_size):
                        batch_trajs.append(
                            _LiveTrajectory(
                                traj_id=next_traj_id,
                                group_id=gid,
                                problem=prob,
                                start_policy_version=policy_ver,
                                last_policy_version=policy_ver,
                            )
                        )
                        next_traj_id += 1

                outs, r_meta = cluster.generate_distributed(
                    prompt_token_ids=[t.current_full_ids for t in batch_trajs],
                    max_tokens=max_gen_tokens,
                    temperature=args.temperature,
                    top_p=args.top_p,
                    mock_gold_answers=[t.problem.gold_answer for t in batch_trajs] if args.cpu_smoke else None,
                    policy_version=policy_ver,
                )
                for tr, o in zip(batch_trajs, outs):
                    tr.generated_ids = list(o["token_ids"])
                    tr.generated_logprobs = list(o["logprobs"])
                    tr.generated_text = str(o["text"])
                    tr.last_policy_version = policy_ver
                    tr.num_chunks = 1
                    tr.finished = True
                    tr.finish_reason = str(o.get("finish_reason") or "stop")

                # Bulk-Sync 槽位尾部等待气泡：整批必须等待本轮最长轨迹完成
                lens = [max(tr.gen_len, 1) for tr in batch_trajs]
                max_l = max(lens) if lens else 1
                slot_bubble_ratio = max(0.0, 1.0 - sum(lens) / max(len(lens) * max_l, 1))
                for g_i in range(args.prompts_per_step):
                    delivered_groups.append(batch_trajs[g_i * args.group_size : (g_i + 1) * args.group_size])
            else:
                # Partial Rollout：分块预算生成 + 完结槽位即时回填 + 跨版本前缀接续 + max_staleness 护栏
                total_chunk_slot_steps = 0
                active_chunk_token_steps = 0
                max_rounds = max(1, (max_gen_tokens + chunk_budget - 1) // chunk_budget + 2)
                for _ in range(max_rounds):
                    # 若待填充队列不足，补充新题组以维持高槽位利用率
                    while len(active_pool) + len(pending_queue) < target_slots * 2:
                        _enqueue_new_groups(args.prompts_per_step, policy_ver)
                    while len(active_pool) < target_slots and pending_queue:
                        tr_new = pending_queue.popleft()
                        tr_new.start_policy_version = policy_ver
                        tr_new.last_policy_version = policy_ver
                        active_pool.append(tr_new)

                    if not active_pool:
                        break

                    # 严格维持 chunk_budget 固定小块预算以压缩尾部气泡；到达 max_staleness 的轨迹本块后截断收尾
                    step_max_tok = chunk_budget
                    outs, _ = cluster.generate_distributed(
                        prompt_token_ids=[tr.current_full_ids for tr in active_pool],
                        max_tokens=step_max_tok,
                        temperature=args.temperature,
                        top_p=args.top_p,
                        mock_gold_answers=[tr.problem.gold_answer for tr in active_pool] if args.cpu_smoke else None,
                        policy_version=policy_ver,
                    )

                    still_active: list[_LiveTrajectory] = []
                    chunk_lens: list[int] = []
                    for tr, o in zip(active_pool, outs):
                        new_ids = list(o["token_ids"])
                        new_lps = list(o["logprobs"])
                        # 防止总生成长度超过 max_gen_tokens
                        rem = max(0, max_gen_tokens - tr.gen_len)
                        if len(new_ids) > rem:
                            new_ids = new_ids[:rem]
                            new_lps = new_lps[:rem]
                        tr.generated_ids.extend(new_ids)
                        tr.generated_logprobs.extend(new_lps)
                        tr.generated_text = _decode_tokens(tr.generated_ids, tokenizer, tr.generated_text + str(o["text"]))
                        tr.last_policy_version = policy_ver
                        tr.num_chunks += 1
                        chunk_lens.append(max(len(new_ids), 1))

                        hit_stop = (str(o.get("finish_reason", "")) == "stop") or (len(new_ids) < step_max_tok)
                        hit_len = tr.gen_len >= max_gen_tokens
                        hit_stale = (policy_ver - tr.start_policy_version) >= arm_max_staleness
                        if hit_stop or hit_len or hit_stale:
                            tr.finished = True
                            tr.finish_reason = "eos" if hit_stop else ("max_len" if hit_len else "stale_truncated")
                            completed_by_group.setdefault(tr.group_id, []).append(tr)
                        else:
                            tr.finish_reason = "budget_paused"
                            still_active.append(tr)

                    if chunk_lens:
                        active_chunk_token_steps += sum(chunk_lens)
                        total_chunk_slot_steps += len(chunk_lens) * max(chunk_lens)

                    active_pool = still_active
                    # 收集已凑齐完整 group_size 的题组
                    ready_gids = [
                        gid for gid, lst in completed_by_group.items() if len(lst) >= args.group_size
                    ]
                    for gid in sorted(ready_gids):
                        delivered_groups.append(completed_by_group.pop(gid)[: args.group_size])
                        if len(delivered_groups) >= args.prompts_per_step:
                            break
                    if len(delivered_groups) >= args.prompts_per_step:
                        break

                slot_bubble_ratio = max(
                    0.0, 1.0 - active_chunk_token_steps / max(total_chunk_slot_steps, 1)
                )

            rollout_ms = (time.perf_counter() - t_roll0) * 1e3

            # ---------------- 奖励校验与组内优势归一化 ----------------
            flat_trajs = [tr for grp in delivered_groups for tr in grp]
            breakdowns = [_score_completion(args.task, verifier, tr.generated_text, tr.problem) for tr in flat_trajs]
            rewards_list = [float(b.total_reward) for b in breakdowns]
            adv_tensor = compute_grpo_advantages(
                torch.tensor(rewards_list, dtype=torch.float32),
                group_size=args.group_size,
                normalize_std=True,
                eps=1e-6,
            )

            train_payload: list[dict[str, Any]] = []
            staleness_vals: list[int] = []
            resp_lens: list[int] = []
            for idx, (tr, adv_v) in enumerate(zip(flat_trajs, adv_tensor.tolist())):
                staleness = max(0, policy_ver - tr.start_policy_version)
                staleness_vals.append(staleness)
                resp_lens.append(tr.gen_len)
                if tr.gen_len <= 0:
                    continue
                lps = tr.generated_logprobs if len(tr.generated_logprobs) == tr.gen_len else [-0.5] * tr.gen_len
                train_payload.append(
                    {
                        "sample_id": tr.traj_id,
                        "group_id": tr.group_id,
                        "prompt_ids": tr.problem.prompt_token_ids,
                        "response_ids": tr.generated_ids,
                        "old_log_probs": lps,
                        "advantage": float(adv_v),
                    }
                )

            # ---------------- FSDP2 GRPO 更新（含 Off-Policy IS Clip + KL） ----------------
            train_res = cluster.train_step(
                train_payload,
                pack_strategy=args.pack_strategy,
                alpha=alpha,
                beta=beta,
                clip_eps=args.clip_eps,
                is_clip_max=arm_is_clip_max,
                beta_kl=args.beta_kl,
                grad_clip=args.grad_clip,
                max_tokens_per_pack=args.max_tokens_per_pack,
            )

            # ---------------- 跨引擎 MCCL 分桶热同步到活体 vLLM ----------------
            refit_res = cluster.refit_weights(
                mode="bucketed",
                bucket_mb=args.bucket_mb if not args.cpu_smoke else 0.1,
            )

            s_lens = sorted(resp_lens) or [0]
            n_samp = max(len(breakdowns), 1)
            mean_rew = sum(rewards_list) / n_samp
            fmt_acc = sum(float(b.format_reward) for b in breakdowns) / n_samp
            exact_acc = sum(1 for b in breakdowns if b.is_correct) / n_samp
            mean_stale = sum(staleness_vals) / max(len(staleness_vals), 1)
            max_stale = max(staleness_vals) if staleness_vals else 0

            train_ms_val = float(train_res["max_train_ms"])
            refit_ms_val = float(refit_res["total_refit_ms"])
            serial_step_ms = rollout_ms + train_ms_val + refit_ms_val
            overlapped_step_ms = max(rollout_ms, train_ms_val) + refit_ms_val
            rollout_share_pct = 100.0 * rollout_ms / max(serial_step_ms, 1e-9)
            effective_step_speedup = serial_step_ms / max(overlapped_step_ms, 1e-9)
            max_is_ratio = float(train_res.get("max_is_ratio", 1.0))
            p99_is_ratio = float(train_res.get("p99_is_ratio", 1.0))
            is_capped_frac = float(train_res.get("is_capped_frac", 0.0))

            row = {
                "step": step_idx,
                "task": args.task,
                "mode": display_mode,
                "scheduler": sched_mode,
                "configured_max_staleness": arm_max_staleness,
                "configured_is_clip_max": arm_is_clip_max,
                "elapsed_s": round(time.perf_counter() - t_run_start, 2),
                "rollout_ms": round(rollout_ms, 2),
                "train_ms": round(train_ms_val, 2),
                "refit_ms": round(refit_ms_val, 2),
                "rollout_share_pct": round(rollout_share_pct, 2),
                "effective_step_speedup": round(effective_step_speedup, 4),
                "bubble_ratio": round(slot_bubble_ratio, 4),
                "mean_reward": round(mean_rew, 4),
                "format_acc": round(fmt_acc, 4),
                "exact_acc": round(exact_acc, 4),
                "mean_resp_len": round(sum(resp_lens) / max(len(resp_lens), 1), 1),
                "p95_resp_len": s_lens[min(len(s_lens) - 1, int(0.95 * len(s_lens)))],
                "max_resp_len": max(s_lens),
                "kl_div": round(float(train_res["kl_div"]), 5),
                "clip_frac": round(float(train_res["clip_frac"]), 4),
                "max_is_ratio": round(max_is_ratio, 5),
                "p99_is_ratio": round(p99_is_ratio, 5),
                "is_capped_frac": round(is_capped_frac, 5),
                "max_staleness": max_stale,
                "mean_staleness": round(mean_stale, 3),
                "grad_norm": round(float(train_res["grad_norm"]), 4),
                "loss": round(float(train_res["loss"]), 5),
            }
            step_rows.append(row)
            print(
                f"[STEP {step_idx:2d}/{args.steps} | {display_mode:<20}] "
                f"Roll={row['rollout_ms']:7.1f}ms({row['rollout_share_pct']:4.1f}%) "
                f"Train={row['train_ms']:6.1f}ms Refit={row['refit_ms']:5.1f}ms "
                f"OvSpd={row['effective_step_speedup']:.2f}x | "
                f"Bubble={row['bubble_ratio']*100:4.1f}% | Rew={row['mean_reward']:.3f} Acc={row['exact_acc']*100:5.1f}% | "
                f"Len={row['mean_resp_len']:.0f}(p95={row['p95_resp_len']}) | "
                f"KL={row['kl_div']:.4f} Clip={row['clip_frac']*100:4.1f}% "
                f"ISmax={row['max_is_ratio']:.2f}(p99={row['p99_is_ratio']:.2f},cap={row['is_capped_frac']*100:4.1f}%) "
                f"Stale={row['mean_staleness']:.2f}(max={max_stale}) | GNorm={row['grad_norm']:.2f}",
                flush=True,
            )

            # 周期性独立留出集评测
            if (step_idx % args.eval_every == 0) or (step_idx == args.steps):
                ev = _evaluate_heldout(
                    cluster,
                    eval_probs,
                    args.task,
                    verifier,
                    max_tokens=args.eval_max_tokens if not args.cpu_smoke else 32,
                    policy_version=step_idx,
                    is_mock=args.cpu_smoke,
                )
                ev_row = {
                    "step": step_idx,
                    "task": args.task,
                    "mode": display_mode,
                    "elapsed_s": round(time.perf_counter() - t_run_start, 2),
                    **ev,
                }
                eval_rows.append(ev_row)
                print(
                    f"[EVAL step={step_idx:2d} | {display_mode:<20}] OverallAcc={ev['overall_acc']*100:5.1f}% | "
                    f"L1-2={ev['level_1_2_acc']} L3-5={ev['level_3_5_acc']} | "
                    f"Fmt={ev['format_acc']*100:5.1f}% | MeanLen={ev['mean_resp_len']} P95={ev['p95_resp_len']}",
                    flush=True,
                )

    summary = {
        "mode": display_mode,
        "scheduler": sched_mode,
        "configured_max_staleness": arm_max_staleness,
        "configured_is_clip_max": arm_is_clip_max,
        "task": args.task,
        "topology": args.topology,
        "steps": len(step_rows),
        "total_elapsed_s": step_rows[-1]["elapsed_s"] if step_rows else 0.0,
        "mean_rollout_ms": round(sum(r["rollout_ms"] for r in step_rows) / max(len(step_rows), 1), 2),
        "mean_train_ms": round(sum(r["train_ms"] for r in step_rows) / max(len(step_rows), 1), 2),
        "mean_refit_ms": round(sum(r["refit_ms"] for r in step_rows) / max(len(step_rows), 1), 2),
        "mean_rollout_share_pct": round(sum(r["rollout_share_pct"] for r in step_rows) / max(len(step_rows), 1), 2),
        "mean_effective_step_speedup": round(
            sum(r["effective_step_speedup"] for r in step_rows) / max(len(step_rows), 1), 4
        ),
        "mean_bubble_ratio": round(sum(r["bubble_ratio"] for r in step_rows) / max(len(step_rows), 1), 4),
        "mean_kl_div": round(sum(r["kl_div"] for r in step_rows) / max(len(step_rows), 1), 5),
        "mean_clip_frac": round(sum(r["clip_frac"] for r in step_rows) / max(len(step_rows), 1), 4),
        "mean_max_is_ratio": round(sum(r["max_is_ratio"] for r in step_rows) / max(len(step_rows), 1), 5),
        "global_max_is_ratio": round(max((r["max_is_ratio"] for r in step_rows), default=1.0), 5),
        "mean_p99_is_ratio": round(sum(r["p99_is_ratio"] for r in step_rows) / max(len(step_rows), 1), 5),
        "mean_is_capped_frac": round(sum(r["is_capped_frac"] for r in step_rows) / max(len(step_rows), 1), 5),
        "mean_grad_norm": round(sum(r["grad_norm"] for r in step_rows) / max(len(step_rows), 1), 4),
        "max_grad_norm": round(max((r["grad_norm"] for r in step_rows), default=0.0), 4),
        "max_staleness_observed": max((r["max_staleness"] for r in step_rows), default=0),
        "mean_staleness_observed": round(sum(r["mean_staleness"] for r in step_rows) / max(len(step_rows), 1), 3),
        "step0_eval_acc": eval_rows[0]["overall_acc"] if eval_rows else 0.0,
        "final_eval_acc": eval_rows[-1]["overall_acc"] if eval_rows else 0.0,
        "eval_acc_delta": round((eval_rows[-1]["overall_acc"] - eval_rows[0]["overall_acc"]), 4) if len(eval_rows) >= 2 else 0.0,
        "step0_level_3_5_acc": eval_rows[0]["level_3_5_acc"] if eval_rows else None,
        "final_level_3_5_acc": eval_rows[-1]["level_3_5_acc"] if eval_rows else None,
    }
    return step_rows, eval_rows, summary


def main() -> None:
    ensure_src_in_pythonpath()
    parser = argparse.ArgumentParser(description="40 步真实竞赛数学 MATH GRPO 收敛闭环（Bulk-Sync vs Partial Rollout + IS Clip）")
    parser.add_argument("--task", choices=["math", "countdown"], default="math", help="默认主任务为真实竞赛数学 MATH")
    parser.add_argument("--modes", nargs="+", default=["bulk_sync", "partial_rollout"], choices=["bulk_sync", "partial_rollout"])
    parser.add_argument(
        "--ablation-arms",
        nargs="+",
        default=None,
        choices=list(ABLATION_ARM_PRESETS.keys()),
        help="命名因果消融实验臂（如 bulk_sync partial_clipped_s2 partial_unclipped_s4）；设置后优先于 --modes",
    )
    parser.add_argument("--topology", choices=list(TOPOLOGY_PRESETS.keys()), default="disagg_4p4t")
    parser.add_argument("--rollout-backend", choices=["vllm", "mock"], default="vllm")
    parser.add_argument("--pack-strategy", choices=["hybrid_cost", "lpt_l2", "greedy_tokens"], default="hybrid_cost")
    parser.add_argument("--model-dir", default="/dev/shm/models/Qwen3-8B")
    parser.add_argument("--math-train-jsonl", default="/root/autodl-tmp/phase4_project/datasets/math_train.jsonl")
    parser.add_argument("--math-eval-jsonl", default="/root/autodl-tmp/phase4_project/datasets/math500/test.jsonl")
    parser.add_argument("--math-train-size", type=int, default=350)
    parser.add_argument("--math-eval-size", type=int, default=150)
    parser.add_argument("--train-min-level", type=int, default=3, help="默认训练集聚焦 Level 3–5 难题保证长尾 CoT 与收敛空间")
    parser.add_argument("--countdown-train-size", type=int, default=2000)
    parser.add_argument("--countdown-eval-size", type=int, default=128)
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--eval-every", type=int, default=10)
    parser.add_argument("--prompts-per-step", type=int, default=16)
    parser.add_argument("--group-size", type=int, default=8)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--eval-max-tokens", type=int, default=None, help="留出集评测最大生成长度（默认与 --max-tokens 一致）")
    parser.add_argument("--partial-budget", type=int, default=256)
    parser.add_argument("--max-staleness", type=int, default=2)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--clip-eps", type=float, default=0.2)
    parser.add_argument("--is-clip-max", type=float, default=2.0, help="Off-Policy IS 上界截断（<=0 表示关闭额外 IS 上界）")
    parser.add_argument("--beta-kl", type=float, default=0.01)
    parser.add_argument("--lr", type=float, default=1e-6)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--bucket-mb", type=float, default=256.0)
    parser.add_argument("--max-tokens-per-pack", type=int, default=3072)
    parser.add_argument("--max-model-len", type=int, default=3072)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.70)
    parser.add_argument("--master-dtype", choices=["auto", "fp32", "bf16"], default="auto")
    parser.add_argument("--enable-thinking", action="store_true")
    parser.add_argument("--disable-ref-model", action="store_true")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--cpu-smoke", action="store_true", help="本地 CPU 快速端到端冒烟验证")
    parser.add_argument("--out-dir", default="results/s4000_8gpu")
    parser.add_argument("--out-prefix", default="05_grpo_convergence", help="输出文件名前缀（默认 05_grpo_convergence）")
    args = parser.parse_args()

    if args.eval_max_tokens is None:
        args.eval_max_tokens = args.max_tokens

    if args.cpu_smoke:
        args.rollout_backend = "mock"
        args.steps = 3
        args.eval_every = 3
        args.prompts_per_step = 2
        args.group_size = 4
        args.math_train_size = 16
        args.math_eval_size = 4
        args.countdown_train_size = 32
        args.countdown_eval_size = 8
        args.max_tokens = 32
        args.eval_max_tokens = 32
        args.partial_budget = 16

    tokenizer = None
    if not args.cpu_smoke and args.model_dir and os.path.isdir(args.model_dir):
        try:
            from transformers import AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(args.model_dir, trust_remote_code=True)
        except Exception as exc:
            print(f"[警告] 加载 tokenizer 失败，回退默认编码: {exc}", flush=True)

    vocab_size = 512 if args.cpu_smoke else 151936
    train_probs, eval_probs, verifier, split_meta = _load_task_datasets(args, tokenizer, vocab_size)
    max_prompt_len = max((len(p.prompt_token_ids) for p in (train_probs + eval_probs)), default=256)
    adjusted_model_len = resolve_auto_max_model_len(
        args.max_model_len,
        max_prompt_len,
        args.max_tokens,
        args.eval_max_tokens,
        args.partial_budget,
        is_cpu_smoke=args.cpu_smoke,
    )
    if adjusted_model_len != args.max_model_len:
        print(
            f"[自动上下文扩容] max_prompt_len={max_prompt_len}, max_tokens={args.max_tokens}, "
            f"eval_max_tokens={args.eval_max_tokens}, partial_budget={args.partial_budget} -> "
            f"max_model_len: {args.max_model_len} -> {adjusted_model_len}",
            flush=True,
        )
        args.max_model_len = adjusted_model_len
    print(f"[数据集就绪] task={args.task} | max_prompt_len={max_prompt_len} | max_model_len={args.max_model_len} | split={split_meta}", flush=True)

    # 构造待运行实验臂列表（支持 --ablation-arms 命名预设，同时 100% 兼容原有 --modes）
    arm_specs: list[dict[str, Any]] = []
    if args.ablation_arms:
        for arm_key in args.ablation_arms:
            preset = ABLATION_ARM_PRESETS[arm_key]
            arm_specs.append(
                {
                    "arm_name": arm_key,
                    "scheduler": str(preset["scheduler"]),
                    "max_staleness": int(preset["max_staleness"]),
                    "is_clip_max": float(preset["is_clip_max"]),
                }
            )
    else:
        for sched_mode in args.modes:
            arm_specs.append(
                {
                    "arm_name": sched_mode,
                    "scheduler": sched_mode,
                    "max_staleness": 0 if sched_mode == "bulk_sync" else int(args.max_staleness),
                    "is_clip_max": float(args.is_clip_max),
                }
            )

    all_step_rows: list[dict[str, Any]] = []
    all_eval_rows: list[dict[str, Any]] = []
    summaries: list[dict[str, Any]] = []

    os.makedirs(args.out_dir, exist_ok=True)
    steps_csv = os.path.join(args.out_dir, f"{args.out_prefix}_steps.csv")
    eval_csv = os.path.join(args.out_dir, f"{args.out_prefix}_eval.csv")
    summary_json = os.path.join(args.out_dir, f"{args.out_prefix}_summary.json")

    step_fields = [
        "step", "task", "mode", "scheduler", "configured_max_staleness", "configured_is_clip_max",
        "elapsed_s", "rollout_ms", "train_ms", "refit_ms",
        "rollout_share_pct", "effective_step_speedup",
        "bubble_ratio", "mean_reward", "format_acc", "exact_acc",
        "mean_resp_len", "p95_resp_len", "max_resp_len",
        "kl_div", "clip_frac", "max_is_ratio", "p99_is_ratio", "is_capped_frac",
        "max_staleness", "mean_staleness", "grad_norm", "loss",
    ]
    eval_fields = [
        "step", "task", "mode", "elapsed_s", "num_eval", "eval_wall_ms",
        "overall_acc", "level_1_2_acc", "level_3_5_acc", "format_acc",
        "mean_resp_len", "p95_resp_len", "max_resp_len",
    ]

    def _flush_outputs() -> None:
        # 若存在 bulk_sync 基线臂，补充跨臂 Rollout 与串行步时加速比
        bulk_ref = next((s for s in summaries if s.get("scheduler") == "bulk_sync"), None)
        if bulk_ref is not None:
            base_roll = float(bulk_ref["mean_rollout_ms"])
            base_step = float(bulk_ref["mean_rollout_ms"]) + float(bulk_ref["mean_train_ms"]) + float(bulk_ref["mean_refit_ms"])
            for s in summaries:
                s_step = float(s["mean_rollout_ms"]) + float(s["mean_train_ms"]) + float(s["mean_refit_ms"])
                s["rollout_speedup_vs_bulk_sync"] = round(base_roll / max(float(s["mean_rollout_ms"]), 1e-9), 4)
                s["serial_step_speedup_vs_bulk_sync"] = round(base_step / max(s_step, 1e-9), 4)

        with open(steps_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=step_fields)
            w.writeheader()
            for r in all_step_rows:
                w.writerow({k: r.get(k) for k in step_fields})
        with open(eval_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=eval_fields)
            w.writeheader()
            for r in all_eval_rows:
                w.writerow({k: r.get(k) for k in eval_fields})
        payload = {
            "config": {
                "task": args.task,
                "modes": [a["arm_name"] for a in arm_specs],
                "ablation_arms": args.ablation_arms,
                "arms": arm_specs,
                "out_prefix": args.out_prefix,
                "topology": args.topology,
                "rollout_backend": args.rollout_backend,
                "pack_strategy": args.pack_strategy,
                "steps": args.steps,
                "prompts_per_step": args.prompts_per_step,
                "group_size": args.group_size,
                "max_tokens": args.max_tokens,
                "eval_max_tokens": args.eval_max_tokens,
                "max_model_len": args.max_model_len,
                "max_tokens_per_pack": args.max_tokens_per_pack,
                "partial_budget": args.partial_budget,
                "max_staleness": args.max_staleness,
                "clip_eps": args.clip_eps,
                "is_clip_max": args.is_clip_max,
                "beta_kl": args.beta_kl,
                "lr": args.lr,
            },
            "dataset_split": split_meta,
            "summaries": summaries,
        }
        with open(summary_json, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

    for idx_m, arm in enumerate(arm_specs):
        if idx_m > 0 and not args.cpu_smoke:
            time.sleep(8.0)
        s_rows, e_rows, summ = _run_convergence_mode(
            arm["scheduler"],
            args,
            train_probs,
            eval_probs,
            verifier,
            tokenizer,
            arm_name=arm["arm_name"],
            max_staleness_override=arm["max_staleness"],
            is_clip_max_override=arm["is_clip_max"],
        )
        all_step_rows.extend(s_rows)
        all_eval_rows.extend(e_rows)
        summaries.append(summ)
        _flush_outputs()

    print(
        f"\n已保存 {args.steps} 步 GRPO 收敛/消融报告 -> {steps_csv}, {eval_csv}, {summary_json}",
        flush=True,
    )


if __name__ == "__main__":
    main()
