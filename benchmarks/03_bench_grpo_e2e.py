#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""端到端基准 3：8 卡 Qwen3-8B GSM8K GRPO 闭环（Colocated vs Disagg-4P4T vs Disagg-6P2T）。

支持受控切换：
- 编排模式：`colocated` / `disagg_4p4t` / `disagg_6p2t`；
- Rollout 调度：`bulk_sync` vs `partial_rollout`（预算截断 + 前缀接续 + 空闲槽位回填）；
- 训练端打包：`padded` / `greedy_tokens` / `lpt_l2`；
- 可选 `--profile-trace` 导出压缩 Perfetto `.trace.json.gz` 并调用 `os._exit(0)` 安全退出。
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys

import torch.distributed as dist

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from disagg_grpo.grpo_system import (
    DeviceRuntime,
    Qwen3GRPOConfig,
    init_distributed,
    run_grpo_e2e_experiment,
    summarize_grpo_reports,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="8 卡 Qwen3-8B GSM8K GRPO 端到端闭环基准")
    parser.add_argument("--modes", nargs="+", default=["colocated", "disagg_4p4t", "disagg_6p2t"], choices=["colocated", "disagg_4p4t", "disagg_6p2t"])
    parser.add_argument("--schedulers", nargs="+", default=["bulk_sync", "partial_rollout"], choices=["bulk_sync", "partial_rollout"])
    parser.add_argument("--pack-strategy", default="lpt_l2", choices=["padded", "greedy_tokens", "lpt_l2"])
    parser.add_argument("--num-layers", type=int, default=36, help="36 为完整 Qwen3-8B")
    parser.add_argument("--hidden-size", type=int, default=4096)
    parser.add_argument("--intermediate-size", type=int, default=12288)
    parser.add_argument("--vocab-size", type=int, default=151936)
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--prompts-per-step", type=int, default=4)
    parser.add_argument("--group-size", type=int, default=8)
    parser.add_argument("--min-cot-len", type=int, default=128)
    parser.add_argument("--max-cot-len", type=int, default=1024)
    parser.add_argument("--partial-budget", type=int, default=256)
    parser.add_argument("--bucket-mb", type=float, default=256.0)
    parser.add_argument("--lr", type=float, default=1e-6)
    parser.add_argument("--use-real-decode", action="store_true")
    parser.add_argument("--model-dir", default=None, help="本地 HuggingFace Qwen3-8B 权重目录（如 /dev/shm/models/Qwen3-8B）")
    parser.add_argument("--gsm8k-jsonl", default=None)
    parser.add_argument("--profile-trace", default=None, help="设置后仅对首个配置采集 2 步 Perfetto Trace 并安全退出")
    parser.add_argument("--out-json", default="results/s4000_8gpu/03_grpo_e2e.json")
    args = parser.parse_args()

    runtime = DeviceRuntime()
    rank, world, _, device = init_distributed(runtime)

    cfg = Qwen3GRPOConfig(
        hidden_size=args.hidden_size,
        intermediate_size=args.intermediate_size,
        num_hidden_layers=args.num_layers,
        vocab_size=args.vocab_size,
    )

    summaries: list[dict] = []
    for mode in args.modes:
        for sched in args.schedulers:
            reports = run_grpo_e2e_experiment(
                mode=mode,
                scheduler_mode=sched,
                pack_strategy=args.pack_strategy,
                cfg=cfg,
                runtime=runtime,
                rank=rank,
                world_size=world,
                device=device,
                steps=args.steps,
                prompts_per_step=args.prompts_per_step,
                group_size=args.group_size,
                min_cot_len=args.min_cot_len,
                max_cot_len=args.max_cot_len,
                partial_step_budget=args.partial_budget,
                bucket_size_mb=args.bucket_mb,
                lr=args.lr,
                use_real_decode=args.use_real_decode,
                gsm8k_path=args.gsm8k_jsonl,
                model_dir=args.model_dir,
                trace_gz_path=args.profile_trace,
            )
            summary = summarize_grpo_reports(reports)
            summary["world_size"] = world
            summary["num_layers"] = args.num_layers
            summaries.append(summary)
            if rank == 0:
                last_r = reports[-1] if reports else None
                print(
                    f"[{mode:<12} | {sched:<15}] Step={summary['mean_step_ms']:8.2f} ms "
                    f"(Rollout={summary['mean_rollout_ms']:7.1f} ms, Train={summary['mean_train_ms']:7.1f} ms, "
                    f"Sync={summary['mean_weight_sync_ms']:6.1f} ms) | "
                    f"Bubble={summary['mean_rollout_bubble_ratio']*100:5.1f}% | "
                    f"L2_Imb={summary['mean_l2_imbalance_ratio']:.3f} | "
                    f"E2E={summary['mean_e2e_tokens_per_sec']:7.1f} tok/s | "
                    f"Rew={summary['reward_curve']} Acc={summary['accuracy_curve']} | "
                    f"Loss={last_r.grpo_loss if last_r else 0.0:.4f} KL={last_r.kl_div if last_r else 0.0:.4f} | "
                    f"SyncMaxDiff={summary['max_weight_sync_diff']:.1e}",
                    flush=True,
                )

    if rank == 0 and summaries:
        out_dir = os.path.dirname(args.out_json)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(summaries, f, indent=2)
        csv_path = args.out_json[:-5] + ".csv" if args.out_json.endswith(".json") else args.out_json + ".csv"
        fields = [
            "mode", "scheduler", "pack_strategy", "world_size", "num_layers", "steps",
            "mean_step_ms", "mean_rollout_ms", "mean_train_ms", "mean_weight_sync_ms",
            "mean_rollout_bubble_ratio", "mean_l2_imbalance_ratio",
            "mean_e2e_tokens_per_sec", "max_weight_sync_diff",
        ]
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            for s in summaries:
                w.writerow({k: s[k] for k in fields})
        print(f"已保存端到端 GRPO 报告 -> {args.out_json}", flush=True)

    if dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
