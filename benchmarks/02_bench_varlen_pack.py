#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""专项消融 2：长尾 CoT（128..2048）下 Padded vs Greedy Pack vs sum(L^2)-Balanced Pack。

对比三种训练端变长序列组织策略：
1. `padded`：常规右填充批处理；
2. `greedy_tokens`：Padding-Free 变长打包，但仅按 token 总数 `sum(L_i)` 跨卡贪心分配；
3. `lpt_l2`：Padding-Free 变长打包 + 按二次注意力代价 `sum(L_i^2)` LPT 跨卡均衡调度。

实测指标：
- 训练步时（ms）、有效 token/s；
- 真实跨卡 Straggler 等待占比（barrier 前卡内真实算时 min/mean/max 与理论 `sum(L^2)` 不均衡度）；
- 单卡 Packed vs Padded 前向损失与反向参数梯度数值等价性验证。
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from dataclasses import asdict

import torch
import torch.distributed as dist

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from disagg_grpo.grpo_system import (
    DeviceRuntime,
    Qwen3GRPOConfig,
    Qwen3GRPOModel,
    init_distributed,
)
from disagg_grpo.rollout_scheduler import sample_long_tail_cot_lengths
from disagg_grpo.varlen_packer import (
    SequenceItem,
    assign_sequences_to_ranks,
    collate_padded_sequences,
    compute_balance_metrics,
    compute_grpo_loss_packed,
    compute_grpo_loss_padded,
    pack_sequences,
)


def _build_synthetic_cot_items(
    num_seqs: int,
    min_len: int,
    max_len: int,
    vocab_size: int,
    seed: int,
) -> list[SequenceItem]:
    resp_lens = sample_long_tail_cot_lengths(num_seqs, min_len=min_len, max_len=max_len, seed=seed)
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed + 101)
    items: list[SequenceItem] = []
    for i, r_len in enumerate(resp_lens):
        p_len = 64
        total_len = p_len + r_len
        ids = torch.randint(10, min(vocab_size, 32000), (total_len,), generator=gen, dtype=torch.long)
        old_lp = -torch.rand(r_len, generator=gen) - 0.1
        ref_lp = old_lp + 0.01 * torch.randn(r_len, generator=gen)
        adv = float(1.0 if (i % 2 == 0) else -1.0)
        items.append(
            SequenceItem(
                sample_id=i,
                group_id=i // 8,
                input_ids=ids,
                prompt_len=p_len,
                response_len=r_len,
                advantage=adv,
                old_log_probs=old_lp,
                ref_log_probs=ref_lp,
            )
        )
    return items


def _check_local_grad_equivalence(
    cfg: Qwen3GRPOConfig,
    device: torch.device,
) -> dict[str, float]:
    """在小型缩减层模型上校验 Packed vs Padded 的 FP32 精确前向与梯度等价性。"""
    small_cfg = Qwen3GRPOConfig(
        hidden_size=min(cfg.hidden_size, 256),
        intermediate_size=min(cfg.intermediate_size, 512),
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        vocab_size=512,
    )
    items = _build_synthetic_cot_items(num_seqs=4, min_len=24, max_len=96, vocab_size=512, seed=7)

    m_pad = Qwen3GRPOModel(small_cfg).to(device=device, dtype=torch.float32)
    m_pad.init_deterministic_weights(seed=123)
    m_pack = Qwen3GRPOModel(small_cfg).to(device=device, dtype=torch.float32)
    m_pack.load_state_dict(m_pad.state_dict())

    padded = collate_padded_sequences(items, device=device)
    packed = pack_sequences(items, device=device)

    lp_pad = m_pad.compute_padded_log_probs(padded)
    loss_pad, _ = compute_grpo_loss_padded(lp_pad, padded, reduction="seq_mean")
    loss_pad.backward()

    lp_pack = m_pack.compute_packed_log_probs(packed, varlen_backend="per_seq")
    loss_pack, _ = compute_grpo_loss_packed(lp_pack, packed, reduction="seq_mean")
    loss_pack.backward()

    max_grad_diff = 0.0
    for (n1, p1), (n2, p2) in zip(m_pad.named_parameters(), m_pack.named_parameters()):
        assert n1 == n2
        if p1.grad is not None and p2.grad is not None:
            d = float((p1.grad - p2.grad).abs().max().item())
            max_grad_diff = max(max_grad_diff, d)

    return {
        "loss_abs_diff": abs(float(loss_pad.item()) - float(loss_pack.item())),
        "max_grad_abs_diff": max_grad_diff,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="长尾 CoT Padding-Free 与 sum(L^2) 均衡专项消融")
    parser.add_argument("--strategies", nargs="+", default=["padded", "greedy_tokens", "lpt_l2"], choices=["padded", "greedy_tokens", "lpt_l2"])
    parser.add_argument("--num-layers", type=int, default=12, help="默认 12 层（36 层为完整 Qwen3-8B）")
    parser.add_argument("--hidden-size", type=int, default=4096)
    parser.add_argument("--intermediate-size", type=int, default=12288)
    parser.add_argument("--vocab-size", type=int, default=151936)
    parser.add_argument("--num-seqs", type=int, default=64)
    parser.add_argument("--min-len", type=int, default=128)
    parser.add_argument("--max-len", type=int, default=2048)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--iters", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-json", default="results/s4000_8gpu/02_varlen_pack.json")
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
    equiv = _check_local_grad_equivalence(cfg, device) if rank == 0 else {}

    model = Qwen3GRPOModel(cfg, use_activation_checkpointing=True).to(device=device, dtype=param_dtype)
    model.init_deterministic_weights(seed=args.seed)
    items = _build_synthetic_cot_items(args.num_seqs, args.min_len, args.max_len, args.vocab_size, args.seed)
    total_valid_tokens = sum(it.total_len for it in items)

    rows: list[dict] = []
    for strat in args.strategies:
        assign_mode = "naive_contiguous" if strat == "padded" else strat
        assignments = assign_sequences_to_ranks(items, num_ranks=world, strategy=assign_mode)
        bal = compute_balance_metrics(assignments, strategy=strat)
        my_items = assignments[rank]

        runtime.reset_peak_memory(device)
        local_compute_ms: list[float] = []
        step_wall_ms: list[float] = []
        straggler_ratios: list[float] = []

        for it_idx in range(args.warmup + args.iters):
            model.zero_grad(set_to_none=True)
            runtime.synchronize()
            if dist.is_initialized():
                dist.barrier()
            t0 = time.perf_counter()

            if my_items:
                if strat == "padded":
                    batch = collate_padded_sequences(my_items, device=device)
                    logp = model.compute_padded_log_probs(batch)
                    loss, _ = compute_grpo_loss_padded(logp, batch)
                else:
                    batch = pack_sequences(my_items, device=device)
                    logp = model.compute_packed_log_probs(batch, varlen_backend="per_seq")
                    loss, _ = compute_grpo_loss_packed(logp, batch)
                loss.backward()

            runtime.synchronize()
            t_local = (time.perf_counter() - t0) * 1e3

            # 统计跨卡真实 Straggler 拖尾比例（max / mean）
            t_vec = torch.tensor([t_local], dtype=torch.float64, device=device)
            if dist.is_initialized() and world > 1:
                gathered = [torch.zeros_like(t_vec) for _ in range(world)]
                dist.all_gather(gathered, t_vec)
                all_ms = [float(x.item()) for x in gathered]
                dist.barrier()
            else:
                all_ms = [t_local]
            t_wall = (time.perf_counter() - t0) * 1e3

            if it_idx >= args.warmup:
                local_compute_ms.append(sum(all_ms) / len(all_ms))
                step_wall_ms.append(t_wall)
                mean_ms = sum(all_ms) / max(len(all_ms), 1)
                straggler_ratios.append(max(all_ms) / max(mean_ms, 1e-9))

        mean_wall = sum(step_wall_ms) / len(step_wall_ms)
        mean_straggler = sum(straggler_ratios) / len(straggler_ratios)
        tok_s = total_valid_tokens / max(mean_wall / 1e3, 1e-9)
        row = {
            "strategy": strat,
            "world_size": world,
            "num_layers": args.num_layers,
            "num_seqs": args.num_seqs,
            "mean_step_ms": round(mean_wall, 3),
            "effective_tokens_per_sec": round(tok_s, 1),
            "measured_straggler_ratio": round(mean_straggler, 4),
            "peak_mem_gb": round(runtime.peak_memory_gb(device), 3),
            **asdict(bal),
            "grad_equivalence": equiv,
        }
        rows.append(row)
        if rank == 0:
            print(
                f"[{strat:<14}] Step={mean_wall:7.2f} ms ({tok_s:8.1f} tok/s) | "
                f"L2_Imb={bal.l2_imbalance_ratio:.3f} | Tok_Imb={bal.token_imbalance_ratio:.3f} | "
                f"Straggler={mean_straggler:.3f}x | PadWaste={bal.padding_waste_ratio*100:.1f}% | "
                f"PeakMem={row['peak_mem_gb']:.2f} GiB",
                flush=True,
            )

    if rank == 0:
        out_dir = os.path.dirname(args.out_json)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(rows, f, indent=2)
        csv_path = args.out_json[:-5] + ".csv" if args.out_json.endswith(".json") else args.out_json + ".csv"
        fields = [
            "strategy", "world_size", "num_layers", "num_seqs", "mean_step_ms",
            "effective_tokens_per_sec", "l2_imbalance_ratio", "token_imbalance_ratio",
            "measured_straggler_ratio", "padding_waste_ratio", "peak_mem_gb",
        ]
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            for r in rows:
                w.writerow({k: r[k] for k in fields})
        print(
            f"梯度等价性核验 (FP32 Packed vs Padded): LossDiff={equiv.get('loss_abs_diff', 0.0):.2e}, "
            f"MaxGradDiff={equiv.get('max_grad_abs_diff', 0.0):.2e}",
            flush=True,
        )
        print(f"已保存 Varlen Pack 消融报告 -> {args.out_json}", flush=True)

    if dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
