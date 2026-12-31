#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""端到端双引擎 Perfetto Trace 采集脚本（4b）：活体 `vLLM 0.29.1.musa` V1 (`block_size=32`) + `FSDP2` (`_CPUOffloadAdamW`) + `StatelessProcessGroup MCCL` 热同步。

核心能力（单文件同屏同时呈现宏观跨引擎流水线重叠 + 微观 MUSA GPU Kernel）：
1. **真实 GPU Kineto Kernel Trace（Trainer Rank 0）**：
   - 在 Trainer Rank 0 上通过 `torch.profiler.profile(activities=[CPU, MUSA/CUDA])` 连续包裹
     1 整步 `FSDP2 train_step`（Padding-Free `hybrid_cost` 前反传 + FP32 梯度裁剪 + `_CPUOffloadAdamW` CPU 卸载优化器步）
     与 1 整次 `256 MB` 分桶 `StatelessProcessGroup MCCL` 权重热同步（`PyNcclCommunicator.broadcast`）。
2. **统一跨引擎系统时间轴叠加（Unified Cross-Engine System Timeline Overlay）**：
   - 通过主机跨进程单调时钟锚点 `__disagg_grpo_clock_anchor__` 将全部引擎实测墙钟区间亚毫秒级对齐到 Kineto 时钟坐标系；
   - 合并输出单一 Perfetto Trace（`.trace.json.gz`），顶部轨道依次展示：
     - `DualEngine_Orchestrator`（宏步骤、并发重叠窗口、奖励校验、分派边界）；
     - `vLLM_Rollout_GPU0..3`（每张活体 vLLM 卡的 Partial Rollout 分块生成与 MCCL 权重接收加载）；
     - `FSDP2_Trainer_GPU4..7`（每张 FSDP2 训练卡的前反传、梯度裁剪、`_CPUOffloadAdamW` 与 Refit AllGather）；
     - `MCCL_Weight_Refit`（逐 256 MB 桶 Pack / `PyNcclCommunicator.broadcast` / Worker Load 细粒度瀑布图）；
     下方紧接 Trainer Rank 0 原生 Kineto CPU + MUSA/CUDA GPU Kernel 轨道。
3. **`torch_musa 2.11` 退出安全保障**：
   - 严格先关闭并回读校验 `.trace.json.gz` 完整性、写出伴随摘要 JSON、刷新日志并安全关闭所有子进程（`cluster.shutdown()`），
     仅在确认文件可读且子进程清理完毕后于 MUSA/真机路径调用 `os._exit(0)`，杜绝 Kineto 析构挂起（`rc=124`）。
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import sys
import tempfile
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from disagg_grpo.dual_engine import (
    DualEngineConfig,
    DualEngineGrpoSystem,
    _now_mono_us,
    ensure_src_in_pythonpath,
)
from disagg_grpo.grpo_system import Qwen3GRPOConfig
from disagg_grpo.reward_verifier import (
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


@dataclass
class _TracePrompt:
    problem_id: str
    prompt_token_ids: list[int]
    gold_answer: str


@dataclass
class _PartialTraj:
    traj_id: int
    group_id: int
    prompt: _TracePrompt
    generated_ids: list[int] = field(default_factory=list)
    generated_logprobs: list[float] = field(default_factory=list)
    generated_text: str = ""
    finished: bool = False

    @property
    def current_full_ids(self) -> list[int]:
        return self.prompt.prompt_token_ids + self.generated_ids

    @property
    def gen_len(self) -> int:
        return len(self.generated_ids)


def _format_math_prompt(problem: Math500Problem, tokenizer: Any) -> str:
    sys_msg = (
        "You are a competition mathematics assistant. "
        "Solve the problem step by step concisely, and write your final answer inside \\boxed{}."
    )
    if tokenizer is not None and hasattr(tokenizer, "apply_chat_template"):
        msgs = [
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": str(problem.problem)},
        ]
        try:
            return str(
                tokenizer.apply_chat_template(
                    msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
                )
            )
        except TypeError:
            return str(tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
    return f"{sys_msg}\n\nProblem: {problem.problem}\nSolution:\n"


def _encode_prompt(text: str, tokenizer: Any, vocab_size: int) -> list[int]:
    if tokenizer is not None:
        ids = tokenizer.encode(text, add_special_tokens=False)
        if ids:
            return [int(x) for x in ids]
    out = [10 + (ord(c) % max(vocab_size - 20, 8)) for c in text[:96]]
    return out if out else [11, 12, 13, 14]


def _decode_tokens(ids: list[int], tokenizer: Any, fallback_text: str) -> str:
    if tokenizer is not None and ids:
        try:
            return str(tokenizer.decode(ids, skip_special_tokens=True))
        except Exception:
            pass
    return fallback_text


def _run_partial_rollout_chunks(
    cluster: DualEngineGrpoSystem,
    prompts: list[_TracePrompt],
    *,
    num_prompts: int,
    group_size: int,
    max_tokens: int,
    chunk_budget: int,
    max_chunks: int,
    policy_version: int,
    tokenizer: Any,
    is_mock: bool,
    prompt_offset: int = 0,
) -> tuple[list[_PartialTraj], list[dict[str, Any]]]:
    """执行受控分块 Partial Rollout（短轨迹完结即释放槽位回填新题组），返回轨迹列表与逐块时间轴埋点。"""
    target_slots = num_prompts * group_size
    pending: deque[_PartialTraj] = deque()
    active_pool: list[_PartialTraj] = []
    finished_all: list[_PartialTraj] = []
    chunk_records: list[dict[str, Any]] = []

    cursor = prompt_offset
    next_gid = prompt_offset
    next_tid = prompt_offset * group_size

    def _enqueue_groups(n_groups: int) -> None:
        nonlocal cursor, next_gid, next_tid
        for _ in range(n_groups):
            pr = prompts[cursor % len(prompts)]
            cursor += 1
            gid = next_gid
            next_gid += 1
            for _ in range(group_size):
                pending.append(_PartialTraj(traj_id=next_tid, group_id=gid, prompt=pr))
                next_tid += 1

    for chunk_idx in range(max_chunks):
        while len(active_pool) + len(pending) < target_slots * 2:
            _enqueue_groups(num_prompts)
        while len(active_pool) < target_slots and pending:
            active_pool.append(pending.popleft())
        if not active_pool:
            break

        c_t0_us = _now_mono_us()
        outs, meta = cluster.generate_distributed(
            prompt_token_ids=[tr.current_full_ids for tr in active_pool],
            max_tokens=chunk_budget,
            temperature=0.7,
            top_p=0.95,
            mock_gold_answers=[tr.prompt.gold_answer for tr in active_pool] if is_mock else None,
            policy_version=policy_version,
        )
        c_t1_us = _now_mono_us()

        still_active: list[_PartialTraj] = []
        chunk_gen_toks = 0
        finished_in_chunk = 0
        for tr, o in zip(active_pool, outs):
            new_ids = list(o["token_ids"])
            new_lps = list(o["logprobs"])
            rem = max(0, max_tokens - tr.gen_len)
            if len(new_ids) > rem:
                new_ids = new_ids[:rem]
                new_lps = new_lps[:rem]
            tr.generated_ids.extend(new_ids)
            tr.generated_logprobs.extend(new_lps)
            tr.generated_text = _decode_tokens(tr.generated_ids, tokenizer, tr.generated_text + str(o["text"]))
            chunk_gen_toks += len(new_ids)

            hit_stop = (str(o.get("finish_reason", "")) == "stop") or (len(new_ids) < chunk_budget)
            hit_len = tr.gen_len >= max_tokens
            if hit_stop or hit_len:
                tr.finished = True
                finished_all.append(tr)
                finished_in_chunk += 1
            else:
                still_active.append(tr)

        chunk_records.append(
            {
                "chunk_idx": chunk_idx,
                "policy_version": policy_version,
                "t_start_us": c_t0_us,
                "t_end_us": c_t1_us,
                "wall_ms": float(meta["wall_ms"]),
                "num_active_seqs": len(active_pool),
                "finished_seqs": finished_in_chunk,
                "gen_tokens": chunk_gen_toks,
                "inter_worker_bubble_ratio": float(meta["inter_worker_bubble_ratio"]),
                "worker_spans": list(meta.get("worker_spans") or []),
            }
        )
        active_pool = still_active
        if len(finished_all) >= target_slots and chunk_idx + 1 >= min(2, max_chunks):
            break

    # 将尚未结束但已有前缀的轨迹作为训练样本候选兜底（确保非空）
    delivered = finished_all[:target_slots]
    if len(delivered) < target_slots:
        delivered.extend([tr for tr in active_pool if tr.gen_len > 0][: target_slots - len(delivered)])
    return delivered, chunk_records


def _build_train_payload(
    trajs: list[_PartialTraj],
    verifier: Math500Verifier,
    group_size: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    t0_us = _now_mono_us()
    rewards = [float(verifier.score_one(tr.generated_text, tr.prompt.gold_answer).total_reward) for tr in trajs]
    eff_g = group_size if (len(trajs) >= group_size and len(trajs) % group_size == 0) else max(len(trajs), 1)
    adv_t = compute_grpo_advantages(torch.tensor(rewards, dtype=torch.float32), group_size=eff_g)

    payload: list[dict[str, Any]] = []
    for idx, (tr, adv_v) in enumerate(zip(trajs, adv_t.tolist())):
        if tr.gen_len <= 0:
            continue
        adv_val = float(adv_v)
        if abs(adv_val) < 1e-8:
            adv_val = 1.0 if (idx % 2 == 0) else -1.0
        lps = tr.generated_logprobs if len(tr.generated_logprobs) == tr.gen_len else [-0.5] * tr.gen_len
        payload.append(
            {
                "sample_id": tr.traj_id,
                "group_id": tr.group_id,
                "prompt_ids": tr.prompt.prompt_token_ids,
                "response_ids": tr.generated_ids,
                "old_log_probs": lps,
                "advantage": adv_val,
            }
        )
    t1_us = _now_mono_us()
    return payload, {
        "t_start_us": t0_us,
        "t_end_us": t1_us,
        "num_samples": len(payload),
        "mean_reward": round(sum(rewards) / max(len(rewards), 1), 4),
    }


def _find_kineto_clock_offset_us(
    kineto_events: list[dict[str, Any]],
    anchor_mono_us: float,
    fallback_train_start_mono_us: float,
) -> tuple[float, str]:
    """根据 `__disagg_grpo_clock_anchor__`（或备选 `fsdp2_grpo_train_step`）精确计算单调时钟 -> Kineto 时钟偏移。"""
    for ev in kineto_events:
        if ev.get("ph") == "X" and ev.get("name") == "__disagg_grpo_clock_anchor__" and "ts" in ev:
            return float(ev["ts"]) - float(anchor_mono_us), "clock_anchor"
    for ev in kineto_events:
        if ev.get("ph") == "X" and ev.get("name") == "fsdp2_grpo_train_step" and "ts" in ev:
            return float(ev["ts"]) - float(fallback_train_start_mono_us), "train_step_record_function"
    ts_vals = [float(ev["ts"]) for ev in kineto_events if ev.get("ph") != "M" and "ts" in ev]
    if ts_vals:
        return min(ts_vals) - float(anchor_mono_us), "min_kineto_ts_fallback"
    return 0.0, "zero_fallback"


def _make_meta_events(pid: str, sort_index: int, threads: list[tuple[int, str]]) -> list[dict[str, Any]]:
    evs: list[dict[str, Any]] = [
        {"ph": "M", "name": "process_name", "pid": pid, "tid": 0, "args": {"name": pid}},
        {"ph": "M", "name": "process_sort_index", "pid": pid, "tid": 0, "args": {"sort_index": sort_index}},
    ]
    for tid, tname in threads:
        evs.append({"ph": "M", "name": "thread_name", "pid": pid, "tid": tid, "args": {"name": tname}})
        evs.append({"ph": "M", "name": "thread_sort_index", "pid": pid, "tid": tid, "args": {"sort_index": tid}})
    return evs


def _make_span_event(
    *,
    pid: str,
    tid: int,
    name: str,
    cat: str,
    start_mono_us: float,
    end_mono_us: float,
    clock_offset_us: float,
    args: dict[str, Any] | None = None,
) -> dict[str, Any]:
    ts = round(float(start_mono_us) + float(clock_offset_us), 3)
    dur = round(max(float(end_mono_us) - float(start_mono_us), 1.0), 3)
    return {
        "ph": "X",
        "cat": cat,
        "name": name,
        "pid": pid,
        "tid": tid,
        "ts": ts,
        "dur": dur,
        "args": args or {},
    }


def merge_kineto_and_system_trace(
    raw_kineto_path: str,
    out_trace_gz_path: str,
    *,
    anchor_mono_us: float,
    step_start_us: float,
    step_end_us: float,
    overlap_enabled: bool,
    overlap_window_us: tuple[float, float] | None,
    rollout_chunks: list[dict[str, Any]],
    reward_verify_span: dict[str, Any] | None,
    train_res: dict[str, Any],
    refit_res: dict[str, Any],
    rollout_gpu_ids: tuple[int, ...],
    train_gpu_ids: tuple[int, ...],
    meta_config: dict[str, Any],
) -> dict[str, Any]:
    """将 Trainer Rank 0 Kineto JSON 与全集群跨引擎系统时间轴对齐合并并写出 `.trace.json.gz`。"""
    with open(raw_kineto_path, "r", encoding="utf-8") as f:
        kineto_payload = json.load(f)

    if isinstance(kineto_payload, list):
        kineto_payload = {"traceEvents": kineto_payload, "displayTimeUnit": "ms"}
    kineto_events: list[dict[str, Any]] = list(kineto_payload.get("traceEvents") or [])
    kineto_event_count = len(kineto_events)

    trainer_spans = list(train_res.get("trainer_spans") or [])
    fallback_train_t0 = float(trainer_spans[0]["t_start_us"]) if trainer_spans else step_start_us
    clock_offset_us, align_source = _find_kineto_clock_offset_us(
        kineto_events, anchor_mono_us, fallback_train_t0
    )

    overlay_events: list[dict[str, Any]] = []
    created_pids: list[str] = []

    # 1. DualEngine_Orchestrator 宏观编排轨道
    orch_pid = "DualEngine_Orchestrator"
    created_pids.append(orch_pid)
    overlay_events.extend(
        _make_meta_events(
            orch_pid,
            sort_index=-100,
            threads=[
                (1, "Pipeline_Macro"),
                (2, "vLLM_Rollout_Dispatch"),
                (3, "FSDP2_Trainer_Dispatch"),
                (4, "MCCL_Refit_Dispatch"),
            ],
        )
    )
    overlay_events.append(
        _make_span_event(
            pid=orch_pid,
            tid=1,
            name="Profiled_DualEngine_GRPO_Step",
            cat="orchestrator",
            start_mono_us=step_start_us,
            end_mono_us=step_end_us,
            clock_offset_us=clock_offset_us,
            args={
                "overlap_enabled": overlap_enabled,
                "topology": meta_config.get("topology"),
                "pack_strategy": meta_config.get("pack_strategy"),
                "bucket_mb": meta_config.get("bucket_mb"),
            },
        )
    )
    if overlap_window_us is not None:
        overlay_events.append(
            _make_span_event(
                pid=orch_pid,
                tid=1,
                name="Async_Rollout_Train_Overlap_Window",
                cat="orchestrator",
                start_mono_us=overlap_window_us[0],
                end_mono_us=overlap_window_us[1],
                clock_offset_us=clock_offset_us,
                args={"rollout_gpus": list(rollout_gpu_ids), "train_gpus": list(train_gpu_ids)},
            )
        )
    if reward_verify_span is not None:
        overlay_events.append(
            _make_span_event(
                pid=orch_pid,
                tid=1,
                name="Reward_And_GRPO_Advantage_Verify",
                cat="orchestrator",
                start_mono_us=float(reward_verify_span["t_start_us"]),
                end_mono_us=float(reward_verify_span["t_end_us"]),
                clock_offset_us=clock_offset_us,
                args={
                    "num_samples": reward_verify_span.get("num_samples", 0),
                    "mean_reward": reward_verify_span.get("mean_reward", 0.0),
                },
            )
        )
    for ch in rollout_chunks:
        overlay_events.append(
            _make_span_event(
                pid=orch_pid,
                tid=2,
                name=f"PartialRollout_Chunk_{ch['chunk_idx']}",
                cat="rollout_orchestrator",
                start_mono_us=float(ch["t_start_us"]),
                end_mono_us=float(ch["t_end_us"]),
                clock_offset_us=clock_offset_us,
                args={
                    "active_seqs": ch["num_active_seqs"],
                    "finished_seqs": ch["finished_seqs"],
                    "gen_tokens": ch["gen_tokens"],
                    "policy_version": ch["policy_version"],
                    "inter_worker_bubble": round(float(ch["inter_worker_bubble_ratio"]), 4),
                },
            )
        )
    overlay_events.append(
        _make_span_event(
            pid=orch_pid,
            tid=3,
            name="FSDP2_GRPO_TrainStep_Wall",
            cat="trainer_orchestrator",
            start_mono_us=float(train_res.get("t_wall_start_us", step_start_us)),
            end_mono_us=float(train_res.get("t_wall_end_us", step_end_us)),
            clock_offset_us=clock_offset_us,
            args={
                "max_train_ms": round(float(train_res["max_train_ms"]), 2),
                "loss": round(float(train_res["loss"]), 5),
                "kl_div": round(float(train_res["kl_div"]), 5),
                "grad_norm": round(float(train_res["grad_norm"]), 4),
                "max_is_ratio": round(float(train_res.get("max_is_ratio", 1.0)), 4),
            },
        )
    )
    refit_tl = dict(refit_res.get("timeline_spans") or {})
    if refit_tl:
        overlay_events.append(
            _make_span_event(
                pid=orch_pid,
                tid=4,
                name=f"MCCL_Weight_Refit_{refit_res.get('mode', 'bucketed')}",
                cat="refit_orchestrator",
                start_mono_us=float(refit_tl["plan_start_us"]),
                end_mono_us=float(refit_tl["exec_end_us"]),
                clock_offset_us=clock_offset_us,
                args={
                    "total_refit_ms": refit_res.get("total_refit_ms"),
                    "effective_bw_gbps": refit_res.get("effective_bw_gbps"),
                    "num_buckets": refit_res.get("num_buckets"),
                    "total_gb": refit_res.get("total_gb"),
                },
            )
        )

    # 2. vLLM_Rollout_GPU{g} 轨道（每张活体 vLLM 卡独立进程行）
    rollout_pid_map: dict[int, str] = {}
    dup_rollout_gpus = len(set(rollout_gpu_ids)) != len(rollout_gpu_ids)
    for w_idx, g_id in enumerate(rollout_gpu_ids):
        r_pid = f"vLLM_Rollout_GPU{g_id}_W{w_idx}" if dup_rollout_gpus else f"vLLM_Rollout_GPU{g_id}"
        rollout_pid_map[w_idx] = r_pid
        created_pids.append(r_pid)
        overlay_events.extend(
            _make_meta_events(
                r_pid,
                sort_index=-90 + w_idx,
                threads=[(1, "vLLM_V1_PagedAttn_bs32"), (2, "MCCL_Weight_Recv_Load")],
            )
        )

    for ch in rollout_chunks:
        c_idx = int(ch["chunk_idx"])
        for ws in ch.get("worker_spans") or []:
            w_idx = int(ws["worker_idx"])
            r_pid = rollout_pid_map.get(w_idx, f"vLLM_Rollout_GPU{ws['gpu_id']}")
            dur_s = max((float(ws["t_end_us"]) - float(ws["t_start_us"])) / 1e6, 1e-6)
            overlay_events.append(
                _make_span_event(
                    pid=r_pid,
                    tid=1,
                    name=f"vLLM_PartialRollout_Chunk{c_idx}",
                    cat="vllm_rollout",
                    start_mono_us=float(ws["t_start_us"]),
                    end_mono_us=float(ws["t_end_us"]),
                    clock_offset_us=clock_offset_us,
                    args={
                        "gpu_id": ws["gpu_id"],
                        "worker_idx": w_idx,
                        "chunk_idx": c_idx,
                        "num_seqs": ws["num_seqs"],
                        "gen_tokens": ws["gen_tokens"],
                        "tok_per_s": round(float(ws["gen_tokens"]) / dur_s, 1),
                        "policy_version": ws["policy_version"],
                        "block_size": 32,
                    },
                )
            )

    for rs in refit_tl.get("rollout_spans") or []:
        w_idx = int(rs["worker_idx"])
        r_pid = rollout_pid_map.get(w_idx, f"vLLM_Rollout_GPU{rs['gpu_id']}")
        overlay_events.append(
            _make_span_event(
                pid=r_pid,
                tid=2,
                name="MCCL_Recv_And_Load_Weights",
                cat="mccl_refit",
                start_mono_us=float(rs["t_start_us"]),
                end_mono_us=float(rs["t_end_us"]),
                clock_offset_us=clock_offset_us,
                args={
                    "gpu_id": rs["gpu_id"],
                    "comm_ms": round(float(rs["comm_ms"]), 2),
                    "load_ms": round(float(rs["load_ms"]), 2),
                    "num_buckets": rs["num_buckets"],
                    "total_gb": round(float(rs["total_bytes"]) / (1024.0**3), 4),
                },
            )
        )

    # 3. FSDP2_Trainer_GPU{g} 轨道（每张 FSDP2 训练卡细分前反传 / 梯度裁剪 / CPUOffloadAdamW / Refit AllGather）
    trainer_pid_map: dict[int, str] = {}
    dup_train_gpus = len(set(train_gpu_ids)) != len(train_gpu_ids)
    for t_idx, g_id in enumerate(train_gpu_ids):
        t_pid = f"FSDP2_Trainer_GPU{g_id}_R{t_idx}" if dup_train_gpus else f"FSDP2_Trainer_GPU{g_id}"
        trainer_pid_map[t_idx] = t_pid
        created_pids.append(t_pid)
        overlay_events.extend(
            _make_meta_events(
                t_pid,
                sort_index=-80 + t_idx,
                threads=[(1, "FSDP2_Train_Phases"), (2, "FSDP2_Refit_AllGather")],
            )
        )

    for ts_item in trainer_spans:
        t_idx = int(ts_item["trainer_rank"])
        t_pid = trainer_pid_map.get(t_idx, f"FSDP2_Trainer_GPU{ts_item['gpu_id']}")
        overlay_events.append(
            _make_span_event(
                pid=t_pid,
                tid=1,
                name="FSDP2_FwdBwd_VarlenHybrid",
                cat="fsdp2_train",
                start_mono_us=float(ts_item["fwd_bwd_start_us"]),
                end_mono_us=float(ts_item["fwd_bwd_end_us"]),
                clock_offset_us=clock_offset_us,
                args={
                    "gpu_id": ts_item["gpu_id"],
                    "trainer_rank": t_idx,
                    "num_microbatches": ts_item["num_microbatches"],
                    "peak_mem_gb": round(float(ts_item["peak_mem_gb"]), 3),
                },
            )
        )
        overlay_events.append(
            _make_span_event(
                pid=t_pid,
                tid=1,
                name="FSDP2_GradClip_FP32",
                cat="fsdp2_train",
                start_mono_us=float(ts_item["grad_clip_start_us"]),
                end_mono_us=float(ts_item["grad_clip_end_us"]),
                clock_offset_us=clock_offset_us,
                args={"gpu_id": ts_item["gpu_id"], "grad_norm": round(float(train_res["grad_norm"]), 4)},
            )
        )
        overlay_events.append(
            _make_span_event(
                pid=t_pid,
                tid=1,
                name="CPUOffloadAdamW_Step",
                cat="optimizer",
                start_mono_us=float(ts_item["opt_start_us"]),
                end_mono_us=float(ts_item["opt_end_us"]),
                clock_offset_us=clock_offset_us,
                args={"gpu_id": ts_item["gpu_id"], "trainer_rank": t_idx},
            )
        )

    for tr_ref in refit_tl.get("trainer_spans") or []:
        t_idx = int(tr_ref["trainer_rank"])
        t_pid = trainer_pid_map.get(t_idx, f"FSDP2_Trainer_GPU{tr_ref['gpu_id']}")
        overlay_events.append(
            _make_span_event(
                pid=t_pid,
                tid=2,
                name="FSDP2_Refit_Bucketed_AllGather_And_Send",
                cat="mccl_refit",
                start_mono_us=float(tr_ref["t_start_us"]),
                end_mono_us=float(tr_ref["t_end_us"]),
                clock_offset_us=clock_offset_us,
                args={
                    "gpu_id": tr_ref["gpu_id"],
                    "pack_ms": round(float(tr_ref["pack_ms"]), 2),
                    "comm_ms": round(float(tr_ref["comm_ms"]), 2),
                },
            )
        )

    # 4. MCCL_Weight_Refit 专用跨引擎权重热同步瀑布轨道
    refit_pid = "MCCL_Weight_Refit"
    created_pids.append(refit_pid)
    overlay_events.extend(
        _make_meta_events(
            refit_pid,
            sort_index=-70,
            threads=[
                (1, "Refit_Summary"),
                (2, "FSDP2_Bucket_Pack"),
                (3, "PyNccl_Broadcast_256MB"),
                (4, "vLLM_Workers_RecvLoad"),
            ],
        )
    )
    if refit_tl:
        overlay_events.append(
            _make_span_event(
                pid=refit_pid,
                tid=1,
                name="Refit_BuildBucketPlans",
                cat="mccl_refit",
                start_mono_us=float(refit_tl["plan_start_us"]),
                end_mono_us=float(refit_tl["plan_end_us"]),
                clock_offset_us=clock_offset_us,
                args={"num_buckets": refit_res.get("num_buckets")},
            )
        )
        overlay_events.append(
            _make_span_event(
                pid=refit_pid,
                tid=1,
                name=f"Refit_Total_{refit_res.get('mode', 'bucketed')}",
                cat="mccl_refit",
                start_mono_us=float(refit_tl["exec_start_us"]),
                end_mono_us=float(refit_tl["exec_end_us"]),
                clock_offset_us=clock_offset_us,
                args={
                    "total_gb": refit_res.get("total_gb"),
                    "effective_bw_gbps": refit_res.get("effective_bw_gbps"),
                    "pack_ms": refit_res.get("pack_ms"),
                    "comm_ms": refit_res.get("comm_ms"),
                    "load_ms": refit_res.get("load_ms"),
                },
            )
        )
        for bs in refit_tl.get("bucket_spans") or []:
            b_idx = int(bs["bucket_idx"])
            b_mb = round(float(bs["bucket_bytes"]) / (1024.0 * 1024.0), 2)
            overlay_events.append(
                _make_span_event(
                    pid=refit_pid,
                    tid=2,
                    name=f"Bucket_{b_idx:02d}_Pack",
                    cat="mccl_refit_pack",
                    start_mono_us=float(bs["pack_start_us"]),
                    end_mono_us=float(bs["pack_end_us"]),
                    clock_offset_us=clock_offset_us,
                    args={"bucket_idx": b_idx, "bucket_mb": b_mb, "num_params": bs["num_params"]},
                )
            )
            overlay_events.append(
                _make_span_event(
                    pid=refit_pid,
                    tid=3,
                    name=f"Bucket_{b_idx:02d}_PyNccl_Broadcast",
                    cat="mccl_refit_comm",
                    start_mono_us=float(bs["comm_start_us"]),
                    end_mono_us=float(bs["comm_end_us"]),
                    clock_offset_us=clock_offset_us,
                    args={"bucket_idx": b_idx, "bucket_mb": b_mb},
                )
            )
        for rs in refit_tl.get("rollout_spans") or []:
            overlay_events.append(
                _make_span_event(
                    pid=refit_pid,
                    tid=4,
                    name=f"vLLM_GPU{rs['gpu_id']}_RecvAndLoad",
                    cat="mccl_refit_load",
                    start_mono_us=float(rs["t_start_us"]),
                    end_mono_us=float(rs["t_end_us"]),
                    clock_offset_us=clock_offset_us,
                    args={
                        "gpu_id": rs["gpu_id"],
                        "comm_ms": round(float(rs["comm_ms"]), 2),
                        "load_ms": round(float(rs["load_ms"]), 2),
                    },
                )
            )

    kineto_payload["traceEvents"] = overlay_events + kineto_events
    kineto_payload["displayTimeUnit"] = "ms"

    out_dir = os.path.dirname(out_trace_gz_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with gzip.open(out_trace_gz_path, "wt", encoding="utf-8", compresslevel=6) as gz_f:
        json.dump(kineto_payload, gz_f, separators=(",", ":"))

    # 强制回读校验 gzip 文件已完整刷盘且可被 Perfetto 解析
    with gzip.open(out_trace_gz_path, "rt", encoding="utf-8") as chk_f:
        verified_data = json.load(chk_f)
    verified_events = verified_data.get("traceEvents") or []
    verified_pids = {str(ev.get("pid")) for ev in verified_events if "pid" in ev}
    missing_pids = [p for p in created_pids if p not in verified_pids]
    if missing_pids:
        raise RuntimeError(f"Perfetto Trace 合并校验失败，缺失轨道 PID: {missing_pids}")

    return {
        "out_trace_gz_path": out_trace_gz_path,
        "trace_file_size_bytes": os.path.getsize(out_trace_gz_path),
        "kineto_event_count": kineto_event_count,
        "overlay_event_count": len(overlay_events),
        "total_event_count": len(verified_events),
        "clock_align_source": align_source,
        "clock_offset_us": round(clock_offset_us, 3),
        "overlay_tracks": created_pids,
        "verified_gzip_readable": True,
    }


def main() -> None:
    ensure_src_in_pythonpath()
    parser = argparse.ArgumentParser(
        description="真实双引擎（vLLM V1 bs=32 + FSDP2 + MCCL Refit）统一 Perfetto Trace 采集脚本"
    )
    parser.add_argument("--topology", choices=list(TOPOLOGY_PRESETS.keys()), default="disagg_4p4t")
    parser.add_argument("--model-dir", default="/dev/shm/models/Qwen3-8B")
    parser.add_argument("--math-jsonl", default="/root/autodl-tmp/phase4_project/datasets/math500/test.jsonl")
    parser.add_argument("--prompts-per-step", type=int, default=8)
    parser.add_argument("--group-size", type=int, default=4)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--partial-budget", type=int, default=256)
    parser.add_argument("--profile-rollout-chunks", type=int, default=2, help="Profile 窗口内并发执行的 Partial Rollout 分块数")
    parser.add_argument("--bucket-mb", type=float, default=256.0)
    parser.add_argument("--pack-strategy", choices=["hybrid_cost", "lpt_l2", "greedy_tokens"], default="hybrid_cost")
    parser.add_argument("--max-tokens-per-pack", type=int, default=3072)
    parser.add_argument("--max-model-len", type=int, default=3072)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.70)
    parser.add_argument("--master-dtype", choices=["auto", "fp32", "bf16"], default="auto")
    parser.add_argument("--lr", type=float, default=1e-6)
    parser.add_argument("--clip-eps", type=float, default=0.2)
    parser.add_argument("--is-clip-max", type=float, default=2.0)
    parser.add_argument("--beta-kl", type=float, default=0.01)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--no-overlap", action="store_true", help="关闭真实并发重叠（改为串行 Rollout -> Train -> Refit）")
    parser.add_argument("--disable-ref-model", action="store_true")
    parser.add_argument("--mock-smoke", action="store_true", help="本地 CPU Mock 双引擎 Trace 合并冒烟验证")
    parser.add_argument("--no-fast-exit", action="store_true", help="禁用 MUSA Kineto 安全 os._exit(0) 快速退出")
    parser.add_argument("--out-trace", default="results/s4000_8gpu/grpo_vllm_fsdp_4p4t.trace.json.gz")
    args = parser.parse_args()

    if args.mock_smoke:
        rollout_gpus: tuple[int, ...] = (0, 1)
        train_gpus: tuple[int, ...] = (0,)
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
        prompts_per_step = 2
        group_size = 2
        max_tokens = 32
        partial_budget = 16
        bucket_mb = 0.05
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
        backend = "vllm"
        model_dir = args.model_dir
        prompts_per_step = args.prompts_per_step
        group_size = args.group_size
        max_tokens = args.max_tokens
        partial_budget = args.partial_budget
        bucket_mb = args.bucket_mb

    tokenizer = None
    if not args.mock_smoke and model_dir and os.path.isdir(model_dir):
        try:
            from transformers import AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
        except Exception as exc:
            print(f"[警告] 加载 tokenizer 失败，回退纯文本编码: {exc}", flush=True)

    raw_probs = Math500Dataset.load(args.math_jsonl, limit=max(prompts_per_step * 4, 16))
    trace_prompts = [
        _TracePrompt(
            problem_id=p.unique_id,
            prompt_token_ids=_encode_prompt(_format_math_prompt(p, tokenizer), tokenizer, model_cfg.vocab_size),
            gold_answer=p.answer,
        )
        for p in raw_probs
    ]
    verifier = Math500Verifier(accuracy_weight=1.0, format_weight=0.1, strict_boxed=False)

    max_prompt_len = max((len(p.prompt_token_ids) for p in trace_prompts), default=256)
    max_model_len = args.max_model_len
    if not args.mock_smoke:
        needed = max_prompt_len + max_tokens + max(partial_budget, 64)
        if max_tokens >= 2048:
            needed = max(needed, 4096)
        max_model_len = max(max_model_len, ((needed + 255) // 256) * 256)

    alpha, beta = calibrate_hybrid_cost_weights(
        model_cfg.hidden_size,
        model_cfg.intermediate_size,
        model_cfg.num_attention_heads,
        model_cfg.num_key_value_heads,
        model_cfg.head_dim,
        activation_checkpointing=(not args.mock_smoke),
    )

    cluster_cfg = DualEngineConfig(
        rollout_gpu_ids=rollout_gpus,
        train_gpu_ids=train_gpus,
        backend=backend,
        model_dir=model_dir,
        model_cfg=model_cfg,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=max_model_len,
        master_dtype=args.master_dtype,
        lr=args.lr,
        use_ref_model=(not args.disable_ref_model),
        activation_checkpointing=(not args.mock_smoke),
        seed=args.seed,
    )

    print(
        f"\n================ [04b Perfetto Trace | {args.topology} | backend={backend}] "
        f"Rollout={list(rollout_gpus)} + Trainer={list(train_gpus)} | "
        f"prompts={prompts_per_step}xG={group_size}, max_tok={max_tokens}, budget={partial_budget}, "
        f"bucket={bucket_mb}MB, overlap={not args.no_overlap} ================",
        flush=True,
    )

    raw_fd, raw_kineto_path = tempfile.mkstemp(prefix="grpo_dual_kineto_", suffix=".json")
    os.close(raw_fd)

    cluster = DualEngineGrpoSystem(cluster_cfg)
    merge_meta: dict[str, Any] = {}
    step_metrics: dict[str, Any] = {}
    try:
        cluster.start()
        print("[04b] Step 0 Warmup: Partial Rollout -> FSDP2 Train -> MCCL Refit ...", flush=True)
        warmup_trajs, _ = _run_partial_rollout_chunks(
            cluster,
            trace_prompts,
            num_prompts=prompts_per_step,
            group_size=group_size,
            max_tokens=max_tokens,
            chunk_budget=partial_budget,
            max_chunks=max(2, (max_tokens + partial_budget - 1) // partial_budget),
            policy_version=0,
            tokenizer=tokenizer,
            is_mock=args.mock_smoke,
            prompt_offset=0,
        )
        warmup_payload, _ = _build_train_payload(warmup_trajs, verifier, group_size)
        _ = cluster.train_step(
            warmup_payload,
            pack_strategy=args.pack_strategy,
            alpha=alpha,
            beta=beta,
            clip_eps=args.clip_eps,
            is_clip_max=args.is_clip_max,
            beta_kl=args.beta_kl,
            grad_clip=args.grad_clip,
            max_tokens_per_pack=args.max_tokens_per_pack,
        )
        _ = cluster.refit_weights(mode="bucketed", bucket_mb=bucket_mb)

        # 若开启真实异步重叠，先准备第 1 步待训练真实批次（来自 v1），以便 Profile 窗口内 vLLM(v1) 与 FSDP2(v1->v2) 同步并发！
        overlap_enabled = not args.no_overlap
        if overlap_enabled:
            ready_trajs, _ = _run_partial_rollout_chunks(
                cluster,
                trace_prompts,
                num_prompts=prompts_per_step,
                group_size=group_size,
                max_tokens=max_tokens,
                chunk_budget=partial_budget,
                max_chunks=max(2, (max_tokens + partial_budget - 1) // partial_budget),
                policy_version=1,
                tokenizer=tokenizer,
                is_mock=args.mock_smoke,
                prompt_offset=prompts_per_step,
            )
            prof_train_payload, _ = _build_train_payload(ready_trajs, verifier, group_size)
        else:
            prof_train_payload = []

        print("[04b] Step 1 Profiled Capture: 启动 Trainer Rank 0 Kineto + 全集群时间轴录制 ...", flush=True)
        prof_start = cluster.start_trainer_profiler(record_shapes=True)
        anchor_mono_us = float(prof_start["anchor_mono_us"])
        step_start_us = _now_mono_us()

        rollout_chunks: list[dict[str, Any]] = []
        reward_verify_span: dict[str, Any] | None = None
        overlap_window_us: tuple[float, float] | None = None

        if overlap_enabled:
            roll_box: dict[str, Any] = {}
            train_box: dict[str, Any] = {}
            err_box: list[BaseException] = []

            def _rollout_thread() -> None:
                try:
                    trajs_next, ch_recs = _run_partial_rollout_chunks(
                        cluster,
                        trace_prompts,
                        num_prompts=prompts_per_step,
                        group_size=group_size,
                        max_tokens=max_tokens,
                        chunk_budget=partial_budget,
                        max_chunks=max(1, args.profile_rollout_chunks),
                        policy_version=1,
                        tokenizer=tokenizer,
                        is_mock=args.mock_smoke,
                        prompt_offset=prompts_per_step * 2,
                    )
                    roll_box["trajs"] = trajs_next
                    roll_box["chunks"] = ch_recs
                except BaseException as exc:  # pragma: no cover
                    err_box.append(exc)

            def _train_thread() -> None:
                try:
                    train_box["res"] = cluster.train_step(
                        prof_train_payload,
                        pack_strategy=args.pack_strategy,
                        alpha=alpha,
                        beta=beta,
                        clip_eps=args.clip_eps,
                        is_clip_max=args.is_clip_max,
                        beta_kl=args.beta_kl,
                        grad_clip=args.grad_clip,
                        max_tokens_per_pack=args.max_tokens_per_pack,
                    )
                except BaseException as exc:  # pragma: no cover
                    err_box.append(exc)

            ov_t0 = _now_mono_us()
            th_r = threading.Thread(target=_rollout_thread, name="vllm_rollout_dispatch")
            th_t = threading.Thread(target=_train_thread, name="fsdp2_trainer_dispatch")
            th_r.start()
            th_t.start()
            th_r.join()
            th_t.join()
            ov_t1 = _now_mono_us()
            if err_box:
                raise err_box[0]

            overlap_window_us = (ov_t0, ov_t1)
            rollout_chunks = roll_box["chunks"]
            train_res = train_box["res"]
            _, reward_verify_span = _build_train_payload(roll_box["trajs"], verifier, group_size)
        else:
            serial_trajs, rollout_chunks = _run_partial_rollout_chunks(
                cluster,
                trace_prompts,
                num_prompts=prompts_per_step,
                group_size=group_size,
                max_tokens=max_tokens,
                chunk_budget=partial_budget,
                max_chunks=max(1, args.profile_rollout_chunks),
                policy_version=1,
                tokenizer=tokenizer,
                is_mock=args.mock_smoke,
                prompt_offset=prompts_per_step,
            )
            prof_train_payload, reward_verify_span = _build_train_payload(serial_trajs, verifier, group_size)
            train_res = cluster.train_step(
                prof_train_payload,
                pack_strategy=args.pack_strategy,
                alpha=alpha,
                beta=beta,
                clip_eps=args.clip_eps,
                is_clip_max=args.is_clip_max,
                beta_kl=args.beta_kl,
                grad_clip=args.grad_clip,
                max_tokens_per_pack=args.max_tokens_per_pack,
            )

        # 仍在同一 Kineto Profiler 窗口内采集真实 256MB 分桶 MCCL 权重热同步
        refit_res = cluster.refit_weights(mode="bucketed", bucket_mb=bucket_mb)
        step_end_us = _now_mono_us()

        _ = cluster.stop_trainer_profiler(raw_kineto_path)

        merge_meta = merge_kineto_and_system_trace(
            raw_kineto_path=raw_kineto_path,
            out_trace_gz_path=args.out_trace,
            anchor_mono_us=anchor_mono_us,
            step_start_us=step_start_us,
            step_end_us=step_end_us,
            overlap_enabled=overlap_enabled,
            overlap_window_us=overlap_window_us,
            rollout_chunks=rollout_chunks,
            reward_verify_span=reward_verify_span,
            train_res=train_res,
            refit_res=refit_res,
            rollout_gpu_ids=rollout_gpus,
            train_gpu_ids=train_gpus,
            meta_config={
                "topology": args.topology,
                "pack_strategy": args.pack_strategy,
                "bucket_mb": bucket_mb,
                "backend": backend,
            },
        )

        rollout_wall_ms = sum(float(c["wall_ms"]) for c in rollout_chunks)
        train_wall_ms = float(train_res["max_train_ms"])
        refit_wall_ms = float(refit_res["total_refit_ms"])
        total_step_ms = (step_end_us - step_start_us) / 1e3
        serial_equiv_ms = rollout_wall_ms + train_wall_ms + refit_wall_ms
        step_metrics = {
            "topology": args.topology,
            "backend": backend,
            "overlap_enabled": overlap_enabled,
            "rollout_gpus": list(rollout_gpus),
            "train_gpus": list(train_gpus),
            "rollout_chunks": len(rollout_chunks),
            "rollout_wall_ms": round(rollout_wall_ms, 2),
            "train_wall_ms": round(train_wall_ms, 2),
            "refit_wall_ms": round(refit_wall_ms, 2),
            "refit_effective_bw_gbps": refit_res.get("effective_bw_gbps"),
            "measured_step_wall_ms": round(total_step_ms, 2),
            "serial_equiv_step_ms": round(serial_equiv_ms, 2),
            "measured_overlap_speedup": round(serial_equiv_ms / max(total_step_ms, 1e-9), 3),
            "profiler_activities": prof_start.get("activities", []),
            "trace_summary": merge_meta,
        }

        summary_path = (
            args.out_trace[:-len(".trace.json.gz")] + "_trace_summary.json"
            if args.out_trace.endswith(".trace.json.gz")
            else args.out_trace + "_summary.json"
        )
        with open(summary_path, "w", encoding="utf-8") as sf:
            json.dump(step_metrics, sf, indent=2)

        print(
            f"[04b Perfetto Trace 完成] -> {args.out_trace} "
            f"({merge_meta['trace_file_size_bytes']/1024.0:.1f} KiB) | "
            f"Kineto={merge_meta['kineto_event_count']} + Overlay={merge_meta['overlay_event_count']} events | "
            f"Align={merge_meta['clock_align_source']} | "
            f"Roll={rollout_wall_ms:.1f}ms Train={train_wall_ms:.1f}ms Refit={refit_wall_ms:.1f}ms "
            f"(Measured={total_step_ms:.1f}ms, Speedup={step_metrics['measured_overlap_speedup']:.2f}x)",
            flush=True,
        )
    finally:
        if os.path.isfile(raw_kineto_path):
            try:
                os.remove(raw_kineto_path)
            except OSError:
                pass
        cluster.shutdown()

    sys.stdout.flush()
    sys.stderr.flush()
    # torch_musa 2.11 Kineto 退出安全阀：仅在 gzip 校验通过且所有子进程已关闭后调用 os._exit(0)
    if (not args.no_fast_exit) and (not args.mock_smoke):
        os._exit(0)


if __name__ == "__main__":
    main()
