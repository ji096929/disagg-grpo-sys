#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""端到端双引擎基准 4：8 卡真实 `vLLM 0.29.1.musa` V1 PagedAttention + `FSDP2` Actor 训推分离。

核心实测与防空转铁证：
1. **跨引擎活体权重热同步（`FSDP2 Actor -> P × live vLLM V1 Workers`）**：
   - 对比 `disk_reload` vs `per_tensor_mccl` vs `bucketed_256m_mccl` vs `bucketed_512m_mccl`；
   - **严格防空转验证**：每种热更新模式前，均先在 FSDP2 Trainer 池执行 1 步真实反向传播与
     优化器参数更新，确认更新后 Actor 权重与活体 `vLLM` 权重产生明确数值差异（`pre_refit_diff > 0`）；
     热同步后再读取全部 `P` 个活体 `vLLM` 引擎的真实参数（自动解融合 `qkv_proj` / `gate_up_proj`），
     铁证 **全模型 399 参数 `MaxAbsDiff == 0.0`、`bitwise_exact == True` 且 `vllm_pre != vllm_post`**！
   - 记录 `current_platform.is_sleep_mode_available()`（MUSA 上为 `False`，构成训推分离的真实硬件动机）。
2. **真实 `vLLM` PagedAttention + Continuous Batching Rollout 吞吐**：
   - 在真实 `MATH-500` 与 `GSM8K` 提示词上实测多卡 `vLLM` 生成吞吐（`tok/s`）、响应长度分布与规则准确率；
3. **双引擎 `4P4T` vs `6P2T` 端到端单步分解**（Rollout / FSDP2 Train / Live vLLM MCCL Refit / 异步重叠潜力）。
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from typing import Any

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from disagg_grpo.dual_engine import (
    DisaggDualEngineCluster,
    DualEngineConfig,
    ensure_src_in_pythonpath,
)
from disagg_grpo.grpo_system import Qwen3GRPOConfig
from disagg_grpo.reward_verifier import (
    Math500Dataset,
    Math500Verifier,
    RuleRewardVerifier,
    load_gsm8k_problems,
)
from disagg_grpo.varlen_packer import calibrate_hybrid_cost_weights


TOPOLOGY_PRESETS: dict[str, tuple[tuple[int, ...], tuple[int, ...]]] = {
    "disagg_4p4t": ((0, 1, 2, 3), (4, 5, 6, 7)),
    "disagg_6p2t": ((0, 1, 2, 3, 4, 5), (6, 7)),
}


def _format_math_prompt(question: str, tokenizer: Any = None, is_math500: bool = True) -> str:
    sys_msg = (
        "Solve the competition math problem step by step concisely, and put your final answer inside \\boxed{}."
        if is_math500
        else "Solve the math word problem step by step concisely, and put your final numeric answer after ####."
    )
    if tokenizer is not None and hasattr(tokenizer, "apply_chat_template"):
        msgs = [
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": question},
        ]
        try:
            return str(
                tokenizer.apply_chat_template(
                    msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
                )
            )
        except TypeError:
            return str(tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
    return f"{sys_msg}\n\nProblem: {question}\nSolution:\n"


def _build_train_items_from_rollout(
    outputs: list[dict[str, Any]],
    rewards: list[float],
    group_size: int,
) -> list[dict[str, Any]]:
    import torch
    from disagg_grpo.reward_verifier import compute_grpo_advantages

    n = len(outputs)
    eff_g = group_size if (n >= group_size and n % group_size == 0) else max(n, 1)
    adv_t = compute_grpo_advantages(torch.tensor(rewards, dtype=torch.float32), group_size=eff_g)
    items: list[dict[str, Any]] = []
    for idx, out in enumerate(outputs):
        p_ids = list(out.get("prompt_token_ids") or [11, 12, 13, 14])
        r_ids = list(out.get("token_ids") or [15, 16, 17, 18])
        lps = list(out.get("logprobs") or [-0.5] * len(r_ids))
        if len(lps) != len(r_ids):
            lps = [-0.5] * len(r_ids)
        # 若整组方差为 0，给验证步赋予确定性非零优势以保证真实梯度非零
        adv_val = float(adv_t[idx].item())
        if abs(adv_val) < 1e-8:
            adv_val = 1.0 if (idx % 2 == 0) else -1.0
        items.append(
            {
                "sample_id": idx,
                "group_id": idx // max(eff_g, 1),
                "prompt_ids": p_ids,
                "response_ids": r_ids,
                "old_log_probs": lps,
                "advantage": adv_val,
            }
        )
    return items


def _run_topology_benchmark(
    mode_name: str,
    args: argparse.Namespace,
    tokenizer: Any,
) -> dict[str, Any]:
    if args.mock_smoke:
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
        rollout_gpus, train_gpus = TOPOLOGY_PRESETS[mode_name]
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

    alpha, beta = calibrate_hybrid_cost_weights(
        model_cfg.hidden_size,
        model_cfg.intermediate_size,
        model_cfg.num_attention_heads,
        model_cfg.num_key_value_heads,
        model_cfg.head_dim,
        activation_checkpointing=True,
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
        use_ref_model=False,  # 基准 4 聚焦跨引擎热同步与双引擎步时分解，留足显存余量
        activation_checkpointing=not args.mock_smoke,
        seed=args.seed,
    )

    # 准备真实 MATH-500 与 GSM8K 测试题集（兼容目录或具体 JSONL 文件路径）
    gsm_path = args.gsm8k_jsonl
    if gsm_path and os.path.isdir(gsm_path):
        for cand in ("test.jsonl", "gsm8k_test.jsonl", "train.jsonl"):
            p_cand = os.path.join(gsm_path, cand)
            if os.path.isfile(p_cand):
                gsm_path = p_cand
                break
    math_probs = Math500Dataset.load(args.math500_jsonl, limit=args.num_eval_prompts)
    gsm_probs = load_gsm8k_problems(gsm_path, limit=args.num_eval_prompts)
    math_verifier = Math500Verifier(strict_boxed=False)
    gsm_verifier = RuleRewardVerifier(strict_extract=False)

    print(
        f"\n================ [{mode_name}] 启动双引擎集群: "
        f"Rollout={list(rollout_gpus)} ({backend}) + Trainer={list(train_gpus)} (FSDP2) ================",
        flush=True,
    )

    with DisaggDualEngineCluster(cluster_cfg) as cluster:
        sleep_avail = bool(cluster.refit_init_meta.get("is_sleep_mode_available", False))
        print(
            f"[{mode_name}] 跨引擎 MCCL 通道就绪: world={cluster.refit_init_meta.get('refit_world_size')} | "
            f"is_sleep_mode_available={sleep_avail} | "
            f"trainer_master_dtype={cluster.trainer_meta[0].get('master_dtype')}",
            flush=True,
        )

        # ---------------- 1. 活体 vLLM Rollout 吞吐实测（MATH-500 + GSM8K） ----------------
        rollout_benchmarks: dict[str, Any] = {}
        first_rollout_outputs: list[dict[str, Any]] = []
        first_rollout_rewards: list[float] = []

        # MATH-500 Rollout
        math_prompts_expanded: list[str] = []
        math_golds_expanded: list[str] = []
        for p in math_probs:
            prompt_str = _format_math_prompt(p.problem, tokenizer=tokenizer, is_math500=True)
            for _ in range(args.group_size):
                math_prompts_expanded.append(prompt_str)
                math_golds_expanded.append(p.answer)

        m_outs, m_meta = cluster.generate_distributed(
            prompts=math_prompts_expanded,
            max_tokens=args.max_tokens if not args.mock_smoke else 32,
            temperature=0.7,
            top_p=0.95,
            mock_gold_answers=math_golds_expanded if args.mock_smoke else None,
            policy_version=0,
        )
        m_scores = [math_verifier.score_one(o["text"], g) for o, g in zip(m_outs, math_golds_expanded)]
        m_lens = [len(o["token_ids"]) for o in m_outs]
        m_tot_toks = sum(m_lens)
        m_tok_s = m_tot_toks / max(m_meta["wall_ms"] / 1e3, 1e-9)
        m_sorted_lens = sorted(m_lens) or [0]
        rollout_benchmarks["math500"] = {
            "num_prompts": len(math_probs),
            "group_size": args.group_size,
            "num_completions": len(m_outs),
            "total_generated_tokens": m_tot_toks,
            "wall_ms": round(m_meta["wall_ms"], 2),
            "aggregate_tokens_per_sec": round(m_tok_s, 1),
            "per_gpu_tokens_per_sec": round(m_tok_s / max(len(rollout_gpus), 1), 1),
            "mean_resp_len": round(m_tot_toks / max(len(m_outs), 1), 1),
            "p95_resp_len": m_sorted_lens[min(len(m_sorted_lens) - 1, int(0.95 * len(m_sorted_lens)))],
            "max_resp_len": max(m_sorted_lens),
            "exact_acc": round(sum(1 for s in m_scores if s.is_correct) / max(len(m_scores), 1), 4),
            "format_acc": round(sum(s.format_reward for s in m_scores) / max(len(m_scores), 1), 4),
            "inter_worker_bubble_ratio": round(m_meta["inter_worker_bubble_ratio"], 4),
        }
        first_rollout_outputs = m_outs[: max(len(train_gpus) * 2, 4)]
        first_rollout_rewards = [s.total_reward for s in m_scores[: len(first_rollout_outputs)]]
        print(
            f"[{mode_name} | vLLM MATH-500] N={len(m_outs)} | GenToks={m_tot_toks} | "
            f"Wall={m_meta['wall_ms']:.1f} ms | Agg={m_tok_s:.1f} tok/s ({m_tok_s/len(rollout_gpus):.1f}/GPU) | "
            f"MeanLen={rollout_benchmarks['math500']['mean_resp_len']} Acc={rollout_benchmarks['math500']['exact_acc']*100:.1f}%",
            flush=True,
        )

        # GSM8K Rollout
        gsm_prompts_expanded: list[str] = []
        gsm_golds_expanded: list[str] = []
        for p in gsm_probs:
            prompt_str = _format_math_prompt(p.question, tokenizer=tokenizer, is_math500=False)
            for _ in range(args.group_size):
                gsm_prompts_expanded.append(prompt_str)
                gsm_golds_expanded.append(p.gold_answer)

        g_outs, g_meta = cluster.generate_distributed(
            prompts=gsm_prompts_expanded,
            max_tokens=args.max_tokens if not args.mock_smoke else 32,
            temperature=0.7,
            top_p=0.95,
            mock_gold_answers=gsm_golds_expanded if args.mock_smoke else None,
            policy_version=0,
        )
        g_scores = [gsm_verifier.score_one(o["text"], g) for o, g in zip(g_outs, gsm_golds_expanded)]
        g_lens = [len(o["token_ids"]) for o in g_outs]
        g_tot_toks = sum(g_lens)
        g_tok_s = g_tot_toks / max(g_meta["wall_ms"] / 1e3, 1e-9)
        rollout_benchmarks["gsm8k"] = {
            "num_prompts": len(gsm_probs),
            "group_size": args.group_size,
            "num_completions": len(g_outs),
            "total_generated_tokens": g_tot_toks,
            "wall_ms": round(g_meta["wall_ms"], 2),
            "aggregate_tokens_per_sec": round(g_tok_s, 1),
            "per_gpu_tokens_per_sec": round(g_tok_s / max(len(rollout_gpus), 1), 1),
            "mean_resp_len": round(g_tot_toks / max(len(g_outs), 1), 1),
            "exact_acc": round(sum(1 for s in g_scores if s.is_correct) / max(len(g_scores), 1), 4),
            "format_acc": round(sum(s.format_reward for s in g_scores) / max(len(g_scores), 1), 4),
            "inter_worker_bubble_ratio": round(g_meta["inter_worker_bubble_ratio"], 4),
        }
        print(
            f"[{mode_name} | vLLM GSM8K   ] N={len(g_outs)} | GenToks={g_tot_toks} | "
            f"Wall={g_meta['wall_ms']:.1f} ms | Agg={g_tok_s:.1f} tok/s ({g_tok_s/len(rollout_gpus):.1f}/GPU) | "
            f"MeanLen={rollout_benchmarks['gsm8k']['mean_resp_len']} Acc={rollout_benchmarks['gsm8k']['exact_acc']*100:.1f}%",
            flush=True,
        )

        # ---------------- 2. 跨引擎活体权重热同步对比 + 严格防空转验证 ----------------
        train_items = _build_train_items_from_rollout(
            first_rollout_outputs, first_rollout_rewards, group_size=min(args.group_size, len(first_rollout_outputs))
        )
        # 预热 1 次常规通信通道（不计入基准）
        if not args.mock_smoke:
            cluster.refit_weights(mode="bucketed", bucket_mb=256.0)

        refit_tasks: list[tuple[str, float]] = []
        for rm in args.refit_modes:
            if rm == "disk_reload":
                refit_tasks.append(("disk_reload", 0.0))
            elif rm == "per_tensor_mccl":
                refit_tasks.append(("per_tensor", 0.0))
            elif rm == "bucketed_256m_mccl":
                refit_tasks.append(("bucketed", 256.0 if not args.mock_smoke else 0.05))
            elif rm == "bucketed_512m_mccl":
                refit_tasks.append(("bucketed", 512.0 if not args.mock_smoke else 0.2))

        refit_results: list[dict[str, Any]] = []
        train_step_stats_list: list[dict[str, Any]] = []

        # 防空转学习率：确保单步 FSDP2 AdamW 更新必然突破 BF16 ULP 产生真实权重位变化！
        verify_step_lr = max(args.verify_step_lr, 5e-4)

        for r_mode, b_mb in refit_tasks:
            # Step A: 读取热同步前活体 vLLM 权重指纹
            vllm_pre_digests = cluster.get_rollout_digests(full_digest=True)

            # Step B: 在 FSDP2 Trainer 池执行 1 步真实前反传 + 优化器参数更新
            t_stats = cluster.train_step(
                train_items,
                pack_strategy="hybrid_cost",
                alpha=alpha,
                beta=beta,
                max_tokens_per_pack=args.max_tokens_per_pack,
                override_lr=verify_step_lr,
            )
            train_step_stats_list.append(t_stats)

            # Step C: 读取更新后的 Actor 规范权重指纹（确认确实相对旧 vLLM 产生变化）
            actor_post_digest = cluster.get_actor_digest(full_digest=True)

            # Step D: 执行真实跨引擎权重热同步（计时）
            refit_m = cluster.refit_weights(mode=r_mode, bucket_mb=b_mb)

            # Step E: 读取热同步后全部活体 vLLM Worker 权重指纹并铁证校验！
            vllm_post_digests = cluster.get_rollout_digests(full_digest=True)
            audit = cluster.verify_refit_non_noop(vllm_pre_digests, actor_post_digest, vllm_post_digests)

            if audit["pre_refit_actor_vs_vllm_max_diff"] <= 0.0:
                raise AssertionError(
                    f"[{mode_name} | {refit_m['mode']}] 防空转校验失败: FSDP2 更新后 Actor 与旧 vLLM 权重未产生差异！"
                )
            if not audit["all_workers_bitwise_exact"] or audit["post_refit_actor_vs_vllm_max_diff"] != 0.0:
                raise AssertionError(
                    f"[{mode_name} | {refit_m['mode']}] 跨引擎热同步位级校验失败: {audit}"
                )
            if not audit["all_workers_weights_mutated_from_pre"]:
                raise AssertionError(
                    f"[{mode_name} | {refit_m['mode']}] 活体 vLLM 权重热同步前后 SHA-256 未变化（疑似空操作）: {audit}"
                )

            rec = {
                "topology": mode_name,
                "num_rollout_gpus": len(rollout_gpus),
                "num_train_gpus": len(train_gpus),
                "is_sleep_mode_available": sleep_avail,
                **refit_m,
                "audit": audit,
            }
            refit_results.append(rec)
            print(
                f"[{mode_name} | {rec['mode']:<18}] Size={rec['total_gb']:.2f} GiB | "
                f"Buckets={rec['num_buckets']:4d} | Refit={rec['total_refit_ms']:8.2f} ms "
                f"({rec['effective_bw_gbps']:5.2f} GB/s) | Pack={rec['pack_ms']:.1f} Comm={rec['comm_ms']:.1f} "
                f"Load={rec['load_ms']:.1f} ms | PreDiff={audit['pre_refit_actor_vs_vllm_max_diff']:.2e} -> "
                f"PostDiff={audit['post_refit_actor_vs_vllm_max_diff']:.1e} (BITWISE EXACT & NON-NOOP VERIFIED)",
                flush=True,
            )

        # ---------------- 3. 双引擎端到端步时分解汇总 ----------------
        mean_train_ms = sum(x["max_train_ms"] for x in train_step_stats_list) / max(len(train_step_stats_list), 1)
        max_train_mem = max((x["max_peak_mem_gb"] for x in train_step_stats_list), default=0.0)
        best_refit = min(refit_results, key=lambda r: r["total_refit_ms"])
        math_rollout_ms = float(rollout_benchmarks["math500"]["wall_ms"])
        serial_step_ms = math_rollout_ms + mean_train_ms + float(best_refit["total_refit_ms"])
        # 异步流水线重叠理论步时：Rollout 与前一步 Train 并行重叠，仅串行叠加低频权重热同步
        overlapped_step_ms = max(math_rollout_ms, mean_train_ms) + float(best_refit["total_refit_ms"])
        e2e_breakdown = {
            "topology": mode_name,
            "rollout_gpus": list(rollout_gpus),
            "train_gpus": list(train_gpus),
            "rollout_ms_math500": round(math_rollout_ms, 2),
            "fsdp2_train_ms": round(mean_train_ms, 2),
            "best_live_vllm_refit_mode": best_refit["mode"],
            "best_live_vllm_refit_ms": best_refit["total_refit_ms"],
            "serial_e2e_step_ms": round(serial_step_ms, 2),
            "async_overlapped_step_ms": round(overlapped_step_ms, 2),
            "overlap_speedup": round(serial_step_ms / max(overlapped_step_ms, 1e-9), 3),
            "rollout_to_train_time_ratio": round(math_rollout_ms / max(mean_train_ms, 1e-9), 3),
            "trainer_peak_mem_gb": round(max_train_mem, 3),
            "rollout_agg_tokens_per_sec": rollout_benchmarks["math500"]["aggregate_tokens_per_sec"],
            "e2e_effective_tokens_per_sec_overlapped": round(
                rollout_benchmarks["math500"]["total_generated_tokens"] / max(overlapped_step_ms / 1e3, 1e-9), 1
            ),
        }
        print(
            f"[{mode_name} | E2E 分解] Rollout={e2e_breakdown['rollout_ms_math500']:.1f} ms | "
            f"FSDP2Train={e2e_breakdown['fsdp2_train_ms']:.1f} ms | "
            f"Refit({best_refit['mode']})={best_refit['total_refit_ms']:.1f} ms | "
            f"Serial={e2e_breakdown['serial_e2e_step_ms']:.1f} ms -> AsyncOverlap={e2e_breakdown['async_overlapped_step_ms']:.1f} ms "
            f"({e2e_breakdown['overlap_speedup']:.2f}x)",
            flush=True,
        )

        return {
            "topology": mode_name,
            "is_sleep_mode_available": sleep_avail,
            "refit_init_meta": cluster.refit_init_meta,
            "trainer_meta": cluster.trainer_meta,
            "rollout_benchmarks": rollout_benchmarks,
            "refit_results": refit_results,
            "e2e_breakdown": e2e_breakdown,
        }


def main() -> None:
    ensure_src_in_pythonpath()
    parser = argparse.ArgumentParser(description="8 卡真实 vLLM 0.29.1.musa V1 + FSDP2 训推分离双引擎基准")
    parser.add_argument(
        "--modes",
        nargs="+",
        default=["disagg_4p4t", "disagg_6p2t"],
        choices=list(TOPOLOGY_PRESETS.keys()),
    )
    parser.add_argument(
        "--refit-modes",
        nargs="+",
        default=["disk_reload", "per_tensor_mccl", "bucketed_256m_mccl", "bucketed_512m_mccl"],
        choices=["disk_reload", "per_tensor_mccl", "bucketed_256m_mccl", "bucketed_512m_mccl"],
    )
    parser.add_argument("--model-dir", default="/dev/shm/models/Qwen3-8B")
    parser.add_argument("--math500-jsonl", default="/root/autodl-tmp/phase4_project/datasets/math500/test.jsonl")
    parser.add_argument("--gsm8k-jsonl", default="/root/autodl-tmp/phase3_project/datasets/gsm8k/test.jsonl")
    parser.add_argument("--num-eval-prompts", type=int, default=16)
    parser.add_argument("--group-size", type=int, default=4)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--max-model-len", type=int, default=2048)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.70)
    parser.add_argument("--master-dtype", choices=["auto", "fp32", "bf16"], default="auto")
    parser.add_argument("--lr", type=float, default=1e-6)
    parser.add_argument("--verify-step-lr", type=float, default=5e-4, help="验证步防 BF16 下溢的学习率")
    parser.add_argument("--max-tokens-per-pack", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--mock-smoke", action="store_true", help="本地 CPU Mock 双引擎全链路验证")
    parser.add_argument("--out-json", default="results/s4000_8gpu/04_vllm_fsdp_disagg.json")
    args = parser.parse_args()

    if args.mock_smoke:
        args.modes = ["disagg_4p4t"]
        args.num_eval_prompts = 4
        args.group_size = 2

    tokenizer = None
    if not args.mock_smoke and args.model_dir and os.path.isdir(args.model_dir):
        try:
            from transformers import AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(args.model_dir, trust_remote_code=True)
        except Exception as exc:
            print(f"[警告] 加载 tokenizer 失败，回退纯文本提示词模板: {exc}", flush=True)

    all_reports: list[dict[str, Any]] = []
    for idx_m, mode_name in enumerate(args.modes):
        if idx_m > 0 and not args.mock_smoke:
            time.sleep(8.0)
        rep = _run_topology_benchmark(mode_name, args, tokenizer)
        all_reports.append(rep)

    out_dir = os.path.dirname(args.out_json)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(all_reports, f, indent=2)

    csv_path = args.out_json[:-5] + ".csv" if args.out_json.endswith(".json") else args.out_json + ".csv"
    fields = [
        "topology", "num_rollout_gpus", "num_train_gpus", "is_sleep_mode_available",
        "mode", "total_gb", "num_buckets", "total_refit_ms", "effective_bw_gbps",
        "pack_ms", "comm_ms", "load_ms", "peak_staging_mb",
        "pre_refit_actor_vs_vllm_max_diff", "post_refit_actor_vs_vllm_max_diff",
        "all_workers_bitwise_exact", "all_workers_weights_mutated_from_pre",
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for rep in all_reports:
            for r in rep["refit_results"]:
                row = {k: r.get(k) for k in fields if k in r}
                row.update({k: r["audit"].get(k) for k in fields if k in r["audit"]})
                w.writerow(row)

    print(f"\n已保存双引擎 vLLM+FSDP2 报告 -> {args.out_json} 与 {csv_path}", flush=True)


if __name__ == "__main__":
    main()
