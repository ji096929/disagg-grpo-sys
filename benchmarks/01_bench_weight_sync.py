#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""专项消融 1：8 卡 Qwen3-8B（约 16 GB BF16）全参权重热同步对比。

对照策略：
1. `disk`：磁盘/共享内存（`/dev/shm`）落盘中转；
2. `per_tensor`：逐张量朴素 MCCL 广播（Qwen3-8B 共 399 个参数，触发 399 次独立小消息通信）；
3. `bucketed`：固定 256 MiB / 512 MiB Coalesced Bucketed MCCL 流式广播。

输出每组策略的同步耗时（ms）、有效带宽（GB/s）、峰值暂存显存（MiB）与严格 `MaxAbsDiff == 0.0` 审计结果。
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from dataclasses import asdict

import torch
import torch.distributed as dist

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from disagg_grpo.grpo_system import (
    DeviceRuntime,
    Qwen3GRPOConfig,
    Qwen3GRPOModel,
    export_kineto_trace_and_maybe_exit,
    init_distributed,
)
from disagg_grpo.weight_sync import WeightSyncMetrics, build_weight_synchronizer


def main() -> None:
    parser = argparse.ArgumentParser(description="8 卡 Qwen3-8B 16GB 权重热同步三方法专项消融")
    parser.add_argument("--modes", nargs="+", default=["disk", "per_tensor", "bucketed"], choices=["disk", "per_tensor", "bucketed"])
    parser.add_argument("--bucket-mb", nargs="+", type=float, default=[256.0, 512.0])
    parser.add_argument("--num-layers", type=int, default=36, help="36 为完整 Qwen3-8B（约 16 GB BF16）")
    parser.add_argument("--hidden-size", type=int, default=4096)
    parser.add_argument("--intermediate-size", type=int, default=12288)
    parser.add_argument("--vocab-size", type=int, default=151936)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--iters", type=int, default=3)
    parser.add_argument("--staging-dir", default="/dev/shm/grpo_weight_sync_bench")
    parser.add_argument("--profile-mode", default=None, choices=["per_tensor", "bucketed"])
    parser.add_argument("--trace-out", default=None)
    parser.add_argument("--out-json", default="results/s4000_8gpu/01_weight_sync.json")
    args = parser.parse_args()

    runtime = DeviceRuntime()
    rank, world, _, device = init_distributed(runtime)
    param_dtype = torch.bfloat16 if runtime.device_type in ("musa", "cuda") else torch.float32

    cfg = Qwen3GRPOConfig(
        hidden_size=args.hidden_size,
        intermediate_size=args.intermediate_size,
        num_hidden_layers=args.num_layers,
        vocab_size=args.vocab_size,
    )

    # Rank 0 持源 Actor 权重；其余卡持 Rollout 目标模型（单卡模式下同进程双模型对照）
    is_src = (rank == 0)
    actor_model = None
    rollout_model = None
    if is_src:
        actor_model = Qwen3GRPOModel(cfg).to(device=device, dtype=param_dtype)
        actor_model.init_deterministic_weights(seed=2026)
    if (not is_src) or (world == 1):
        rollout_model = Qwen3GRPOModel(cfg).to(device=device, dtype=param_dtype)
        rollout_model.init_deterministic_weights(seed=9999)  # 故意使用不同初值以检验真实覆写

    if args.profile_mode is not None:
        syncer = build_weight_synchronizer(args.profile_mode, bucket_size_mb=args.bucket_mb[0])
        syncer.sync(actor_model, rollout_model, device=device, src_rank=0, verify=False)
        trace_path = args.trace_out or f"traces/01_weight_sync_{args.profile_mode}.trace.json.gz"
        export_kineto_trace_and_maybe_exit(
            step_fn=lambda: syncer.sync(actor_model, rollout_model, device=device, src_rank=0, verify=False),
            runtime=runtime,
            trace_gz_path=trace_path,
            rank=rank,
            active_steps=2,
            safe_exit=True,
        )
        return

    staging_dir = args.staging_dir if os.path.isdir("/dev/shm") else os.path.join(".", "weight_sync_tmp")
    tasks: list[tuple[str, float]] = []
    for m in args.modes:
        if m == "bucketed":
            for bmb in args.bucket_mb:
                tasks.append(("bucketed", bmb))
        else:
            tasks.append((m, 0.0))

    summary_rows: list[dict] = []
    for mode, bmb in tasks:
        syncer = build_weight_synchronizer(mode, bucket_size_mb=bmb if bmb > 0 else 256.0, staging_dir=staging_dir)
        for _ in range(args.warmup):
            syncer.sync(actor_model, rollout_model, device=device, src_rank=0, verify=False)

        iter_metrics: list[WeightSyncMetrics] = []
        for it in range(args.iters):
            # 每次迭代前扰动源权重（确保非缓存假同步）
            if actor_model is not None:
                with torch.no_grad():
                    actor_model.embed_tokens.weight.add_(0.001)
            m_res = syncer.sync(
                actor_model,
                rollout_model,
                device=device,
                src_rank=0,
                verify=(it == args.iters - 1),
            )
            iter_metrics.append(m_res)

        mean_ms = sum(x.total_sync_ms for x in iter_metrics) / len(iter_metrics)
        mean_bw = sum(x.effective_bw_gbps for x in iter_metrics) / len(iter_metrics)
        last = iter_metrics[-1]
        row = {
            **asdict(last),
            "world_size": world,
            "num_layers": args.num_layers,
            "mean_total_sync_ms": round(mean_ms, 3),
            "mean_effective_bw_gbps": round(mean_bw, 3),
            "iter_sync_ms": [x.total_sync_ms for x in iter_metrics],
        }
        summary_rows.append(row)
        if rank == 0:
            print(
                f"[{row['mode']:<14}] Size={row['total_gb']:.2f} GiB | Buckets={row['num_buckets']:4d} | "
                f"Sync={mean_ms:8.2f} ms ({mean_bw:6.2f} GB/s) | PeakStage={row['peak_staging_mb']:7.1f} MiB | "
                f"MaxAbsDiff={row['max_abs_diff']:.1e} ({'EXACT' if row['bitwise_exact'] else 'MISMATCH'})",
                flush=True,
            )

    if rank == 0:
        out_dir = os.path.dirname(args.out_json)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(summary_rows, f, indent=2)
        csv_path = args.out_json[:-5] + ".csv" if args.out_json.endswith(".json") else args.out_json + ".csv"
        fields = [
            "mode", "world_size", "num_layers", "total_gb", "num_params", "num_buckets",
            "mean_total_sync_ms", "mean_effective_bw_gbps", "pack_ms", "comm_or_io_ms",
            "unpack_ms", "peak_staging_mb", "max_abs_diff", "bitwise_exact",
        ]
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            for r in summary_rows:
                w.writerow({k: r[k] for k in fields})
        print(f"已保存权重同步消融报告 -> {args.out_json}", flush=True)

    if dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
