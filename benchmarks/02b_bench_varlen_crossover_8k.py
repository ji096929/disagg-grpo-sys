#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""专项消融 2B：长 CoT（512..8192）变长打包策略临界点实测。

实验定位（诚实工程标定）：
- 以工业界 `veRL` 默认的 `greedy_tokens`（仅均衡 `sum(L_i)`）作为**核心强基线**；
- 扫描 4 档长尾思维链区间：`short_128_1024`、`medium_256_2048`、`long_512_4096`、`ultralong_1024_8192`；
- 严格对比：
  1. `padded`：常规右填充批处理（在 4K/8K 发生 OOM 时跨卡安全捕获并记录 `oom=True`，绝不阻塞）；
  2. `greedy_tokens`：工业界 `veRL` 默认按总 token 均衡打包（核心强基线）；
  3. `lpt_l2`：纯注意力二次代价 `sum(L_i^2)` LPT 装箱；
  4. `hybrid_cost`：屋顶线标定自适应混合代价 `sum(alpha * L_i + beta * L_i^2)` LPT 装箱。
- 客观定位 `O(L^2)` 真正反超 `greedy_tokens` 的实测临界序列长度区间，并验证 FP32 下
  `hybrid_cost` vs `padded` 的精确前向与梯度数学等价性（`LossDiff < 1e-6`, `MaxGradDiff < 1e-6`）。
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from dataclasses import asdict
from typing import Any

import numpy as np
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
    calibrate_hybrid_cost_weights,
    collate_padded_sequences,
    compute_balance_metrics,
    compute_grpo_loss_packed,
    compute_grpo_loss_padded,
    compute_hybrid_cost_metrics,
    pack_sequences,
)


REGIME_SPECS: dict[str, dict[str, int]] = {
    "short_128_1024": {"min_len": 128, "max_len": 1024, "num_seqs": 64, "prompt_len": 64},
    "medium_256_2048": {"min_len": 256, "max_len": 2048, "num_seqs": 64, "prompt_len": 64},
    "long_512_4096": {"min_len": 512, "max_len": 4096, "num_seqs": 48, "prompt_len": 64},
    "ultralong_1024_8192": {"min_len": 1024, "max_len": 8192, "num_seqs": 32, "prompt_len": 64},
}


def _empty_cache(runtime: DeviceRuntime) -> None:
    if runtime.device_type == "musa" and hasattr(torch, "musa"):
        torch.musa.empty_cache()
    elif runtime.device_type == "cuda":
        torch.cuda.empty_cache()


def _build_regime_items(
    num_seqs: int,
    min_total_len: int,
    max_total_len: int,
    prompt_len: int,
    vocab_size: int,
    seed: int,
    tail_fraction: float = 0.18,
) -> list[SequenceItem]:
    min_resp = max(8, min_total_len - prompt_len)
    max_resp = max(min_resp + 8, max_total_len - prompt_len)
    resp_lens = sample_long_tail_cot_lengths(
        num_samples=num_seqs,
        min_len=min_resp,
        max_len=max_resp,
        seed=seed,
        tail_fraction=tail_fraction,
    )
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed + 101)
    items: list[SequenceItem] = []
    for i, r_len in enumerate(resp_lens):
        total_len = prompt_len + r_len
        ids = torch.randint(10, min(vocab_size, 32000), (total_len,), generator=gen, dtype=torch.long)
        old_lp = -torch.rand(r_len, generator=gen) - 0.1
        ref_lp = old_lp + 0.01 * torch.randn(r_len, generator=gen)
        adv = float(1.0 if (i % 2 == 0) else -1.0)
        items.append(
            SequenceItem(
                sample_id=i,
                group_id=i // 8,
                input_ids=ids,
                prompt_len=prompt_len,
                response_len=r_len,
                advantage=adv,
                old_log_probs=old_lp,
                ref_log_probs=ref_lp,
            )
        )
    return items


def _check_hybrid_vs_padded_grad_equivalence(
    cfg: Qwen3GRPOConfig,
    device: torch.device,
) -> dict[str, float]:
    """在 FP32 下严格验证 `hybrid_cost` Packed 与 `padded` 的前向损失与反向梯度等价性 (< 1e-6)。"""
    small_cfg = Qwen3GRPOConfig(
        hidden_size=min(cfg.hidden_size, 128),
        intermediate_size=min(cfg.intermediate_size, 256),
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        vocab_size=256,
        lm_head_vocab_chunk=128,
    )
    items = _build_regime_items(
        num_seqs=6,
        min_total_len=24,
        max_total_len=96,
        prompt_len=8,
        vocab_size=256,
        seed=17,
    )
    alpha, beta = calibrate_hybrid_cost_weights(
        small_cfg.hidden_size,
        small_cfg.intermediate_size,
        small_cfg.num_attention_heads,
        small_cfg.num_key_value_heads,
        small_cfg.head_dim,
    )
    # 通过 hybrid_cost 排序打包验证排序后的样本顺序对梯度汇总无任何误差
    ordered_items = assign_sequences_to_ranks(
        items, num_ranks=1, strategy="hybrid_cost", alpha=alpha, beta=beta
    )[0]

    m_pad = Qwen3GRPOModel(small_cfg).to(device=device, dtype=torch.float32)
    m_pad.init_deterministic_weights(seed=2026)
    m_hyb = Qwen3GRPOModel(small_cfg).to(device=device, dtype=torch.float32)
    m_hyb.load_state_dict(m_pad.state_dict())

    padded = collate_padded_sequences(items, device=device)
    packed = pack_sequences(ordered_items, device=device)

    lp_pad = m_pad.compute_padded_log_probs(padded, token_chunk_size=32)
    loss_pad, _ = compute_grpo_loss_padded(lp_pad, padded, reduction="seq_mean")
    loss_pad.backward()

    lp_hyb = m_hyb.compute_packed_log_probs(packed, varlen_backend="per_seq", token_chunk_size=32)
    loss_hyb, _ = compute_grpo_loss_packed(lp_hyb, packed, reduction="seq_mean")
    loss_hyb.backward()

    max_grad_diff = 0.0
    for (n1, p1), (n2, p2) in zip(m_pad.named_parameters(), m_hyb.named_parameters()):
        assert n1 == n2
        if p1.grad is not None and p2.grad is not None:
            d = float((p1.grad - p2.grad).abs().max().item())
            max_grad_diff = max(max_grad_diff, d)

    return {
        "loss_abs_diff": abs(float(loss_pad.item()) - float(loss_hyb.item())),
        "max_grad_abs_diff": max_grad_diff,
    }


def _probe_hardware_roofline_factor(
    model: Qwen3GRPOModel,
    cfg: Qwen3GRPOConfig,
    runtime: DeviceRuntime,
    device: torch.device,
    rank: int,
    alpha_ana: float,
    beta_ana: float,
    probe_lengths: list[int],
) -> tuple[float, dict[str, Any]]:
    """在 Rank 0 上用单序列前反传探针标定实际硬件 SDPA 相对 GEMM 的屋顶线倍率 `attn_roofline_factor`。"""
    probe_ms: dict[int, float] = {}
    rho = 1.0
    if rank == 0:
        for L in probe_lengths:
            items = _build_regime_items(
                num_seqs=1,
                min_total_len=L,
                max_total_len=L,
                prompt_len=min(64, L // 4),
                vocab_size=cfg.vocab_size,
                seed=77 + L,
            )
            batch = pack_sequences(items, device=device)
            times: list[float] = []
            try:
                for it in range(3):
                    model.zero_grad(set_to_none=True)
                    runtime.synchronize()
                    t0 = time.perf_counter()
                    lp = model.compute_packed_log_probs(batch, varlen_backend="per_seq")
                    loss, _ = compute_grpo_loss_packed(lp, batch)
                    loss.backward()
                    runtime.synchronize()
                    dt = (time.perf_counter() - t0) * 1e3
                    if it >= 1:
                        times.append(dt)
                probe_ms[L] = sum(times) / max(len(times), 1)
            except RuntimeError:
                model.zero_grad(set_to_none=True)
                _empty_cache(runtime)

        # 拟合 T(L) / L = c1 + c2 * L -> 实测有效 beta/alpha = c2 / c1
        if len(probe_ms) >= 3:
            ls = np.array(sorted(probe_ms.keys()), dtype=np.float64)
            ts = np.array([probe_ms[int(x)] for x in ls], dtype=np.float64)
            y = ts / ls
            # 简单最小二乘直线拟合 y = c1 + c2 * L
            X = np.stack([np.ones_like(ls), ls], axis=1)
            coef, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
            c1, c2 = float(coef[0]), float(coef[1])
            if c1 > 0.0 and c2 > 0.0 and alpha_ana > 0.0 and beta_ana > 0.0:
                emp_ratio = c2 / c1
                ana_ratio = beta_ana / alpha_ana
                rho = float(np.clip(emp_ratio / ana_ratio, 1.0, 20.0))

    rho_t = torch.tensor([rho], dtype=torch.float32, device=device)
    if dist.is_initialized():
        dist.broadcast(rho_t, src=0)
    rho = float(rho_t.item())
    return rho, {
        "probe_lengths": probe_lengths,
        "probe_step_ms": {str(k): round(v, 3) for k, v in probe_ms.items()},
        "fitted_attn_roofline_factor": round(rho, 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="长 CoT（512..8192）变长打包临界点消融（以 veRL greedy_tokens 为核心强基线）")
    parser.add_argument(
        "--regimes",
        nargs="+",
        default=["short_128_1024", "medium_256_2048", "long_512_4096", "ultralong_1024_8192"],
        choices=list(REGIME_SPECS.keys()),
    )
    parser.add_argument(
        "--strategies",
        nargs="+",
        default=["padded", "greedy_tokens", "lpt_l2", "hybrid_cost"],
        choices=["padded", "greedy_tokens", "lpt_l2", "hybrid_cost"],
    )
    parser.add_argument("--num-layers", type=int, default=12)
    parser.add_argument("--hidden-size", type=int, default=4096)
    parser.add_argument("--intermediate-size", type=int, default=12288)
    parser.add_argument("--num-heads", type=int, default=32)
    parser.add_argument("--num-kv-heads", type=int, default=8)
    parser.add_argument("--head-dim", type=int, default=128)
    parser.add_argument("--vocab-size", type=int, default=151936)
    parser.add_argument("--calibration", choices=["roofline", "analytical"], default="roofline")
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--iters", type=int, default=3)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--cpu-smoke", action="store_true", help="本地 CPU 快速端到端冒烟模式")
    parser.add_argument("--out-json", default="results/s4000_8gpu/02b_varlen_crossover_8k.json")
    args = parser.parse_args()

    runtime = DeviceRuntime("cpu" if args.cpu_smoke else None)
    rank, world, _, device = init_distributed(runtime)
    param_dtype = torch.bfloat16 if runtime.device_type in ("musa", "cuda") else torch.float32

    if args.cpu_smoke:
        args.num_layers = 2
        args.hidden_size = 128
        args.intermediate_size = 256
        args.num_heads = 4
        args.num_kv_heads = 2
        args.head_dim = 32
        args.vocab_size = 512
        args.warmup = 1
        args.iters = 2
        args.calibration = "analytical"

    cfg = Qwen3GRPOConfig(
        hidden_size=args.hidden_size,
        intermediate_size=args.intermediate_size,
        num_hidden_layers=args.num_layers,
        num_attention_heads=args.num_heads,
        num_key_value_heads=args.num_kv_heads,
        head_dim=args.head_dim,
        vocab_size=args.vocab_size,
    )

    equiv = _check_hybrid_vs_padded_grad_equivalence(cfg, device) if rank == 0 else {}

    # 只要扫描包含 >=4096 区间即启用 Activation Checkpointing，确保 8192 在 48 GiB S4000 稳定不 OOM
    max_regime_len = max(REGIME_SPECS[r]["max_len"] for r in args.regimes)
    use_act_ckpt = (not args.cpu_smoke) and (max_regime_len >= 4096)

    alpha_ana, beta_ana = calibrate_hybrid_cost_weights(
        hidden_size=cfg.hidden_size,
        intermediate_size=cfg.intermediate_size,
        num_heads=cfg.num_attention_heads,
        num_kv_heads=cfg.num_key_value_heads,
        head_dim=cfg.head_dim,
        include_backward=True,
        activation_checkpointing=use_act_ckpt,
        causal=True,
        attn_roofline_factor=1.0,
    )

    model = Qwen3GRPOModel(cfg, use_activation_checkpointing=use_act_ckpt).to(device=device, dtype=param_dtype)
    model.init_deterministic_weights(seed=args.seed)

    roofline_info: dict[str, Any] = {"mode": args.calibration, "fitted_attn_roofline_factor": 1.0}
    rho = 1.0
    if args.calibration == "roofline" and not args.cpu_smoke:
        rho, probe_meta = _probe_hardware_roofline_factor(
            model,
            cfg,
            runtime,
            device,
            rank,
            alpha_ana,
            beta_ana,
            probe_lengths=[512, 1024, 2048, 4096],
        )
        roofline_info.update(probe_meta)

    alpha_eff, beta_eff = calibrate_hybrid_cost_weights(
        hidden_size=cfg.hidden_size,
        intermediate_size=cfg.intermediate_size,
        num_heads=cfg.num_attention_heads,
        num_kv_heads=cfg.num_key_value_heads,
        head_dim=cfg.head_dim,
        include_backward=True,
        activation_checkpointing=use_act_ckpt,
        causal=True,
        attn_roofline_factor=rho,
    )

    rows: list[dict[str, Any]] = []
    for r_idx, regime_name in enumerate(args.regimes):
        spec = dict(REGIME_SPECS[regime_name])
        if args.cpu_smoke:
            # CPU 冒烟等比缩放长度，保持相同长尾跨度比（8x）与多卡分配语义
            scale = 16
            spec["min_len"] = max(16, spec["min_len"] // scale)
            spec["max_len"] = max(spec["min_len"] * 4, spec["max_len"] // scale)
            spec["prompt_len"] = 8
            spec["num_seqs"] = max(8, world * 4)

        items = _build_regime_items(
            num_seqs=spec["num_seqs"],
            min_total_len=spec["min_len"],
            max_total_len=spec["max_len"],
            prompt_len=spec["prompt_len"],
            vocab_size=cfg.vocab_size,
            seed=args.seed + r_idx * 31,
        )
        total_valid_tokens = sum(it.total_len for it in items)
        max_actual_len = max(it.total_len for it in items)
        mean_actual_len = total_valid_tokens / max(len(items), 1)

        for strat in args.strategies:
            assign_mode = "naive_contiguous" if strat == "padded" else strat
            assignments = assign_sequences_to_ranks(
                items,
                num_ranks=world,
                strategy=assign_mode,  # type: ignore[arg-type]
                alpha=alpha_eff,
                beta=beta_eff,
            )
            bal = compute_balance_metrics(assignments, strategy=strat)
            hyb_m = compute_hybrid_cost_metrics(assignments, alpha=alpha_eff, beta=beta_eff)
            my_items = assignments[rank]

            runtime.reset_peak_memory(device)
            _empty_cache(runtime)
            step_wall_ms: list[float] = []
            straggler_ratios: list[float] = []
            oom_triggered = False
            oom_error_msg = ""

            for it_idx in range(args.warmup + args.iters):
                model.zero_grad(set_to_none=True)
                runtime.synchronize()
                if dist.is_initialized():
                    dist.barrier()
                t0 = time.perf_counter()

                local_oom = 0
                try:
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
                except RuntimeError as exc:
                    if "out of memory" in str(exc).lower() or "oom" in str(exc).lower():
                        local_oom = 1
                        oom_error_msg = str(exc)[:180]
                        model.zero_grad(set_to_none=True)
                        _empty_cache(runtime)
                    else:
                        raise

                # 关键防挂起：使用 int32 MAX 跨卡同步 OOM 状态，防止单卡 OOM 导致其余卡永久卡在 barrier
                oom_t = torch.tensor([local_oom], dtype=torch.int32, device=device)
                if dist.is_initialized() and world > 1:
                    dist.all_reduce(oom_t, op=dist.ReduceOp.MAX)
                if int(oom_t.item()) > 0:
                    oom_triggered = True
                    model.zero_grad(set_to_none=True)
                    _empty_cache(runtime)
                    break

                t_local = (time.perf_counter() - t0) * 1e3
                # 严格使用 float32 集合通信（规避 MCCL float64 缺陷）
                t_vec = torch.tensor([t_local], dtype=torch.float32, device=device)
                if dist.is_initialized() and world > 1:
                    gathered = [torch.zeros_like(t_vec) for _ in range(world)]
                    dist.all_gather(gathered, t_vec)
                    all_ms = [float(x.item()) for x in gathered]
                    dist.barrier()
                else:
                    all_ms = [t_local]
                t_wall = (time.perf_counter() - t0) * 1e3

                if it_idx >= args.warmup:
                    step_wall_ms.append(t_wall)
                    mean_ms = sum(all_ms) / max(len(all_ms), 1)
                    straggler_ratios.append(max(all_ms) / max(mean_ms, 1e-9))

            if oom_triggered:
                row = {
                    "regime": regime_name,
                    "min_len": spec["min_len"],
                    "max_len": spec["max_len"],
                    "max_actual_len": max_actual_len,
                    "mean_actual_len": round(mean_actual_len, 1),
                    "strategy": strat,
                    "world_size": world,
                    "num_layers": args.num_layers,
                    "num_seqs": spec["num_seqs"],
                    "oom": True,
                    "oom_error": oom_error_msg,
                    "mean_step_ms": None,
                    "effective_tokens_per_sec": 0.0,
                    "measured_straggler_ratio": None,
                    "hybrid_imbalance_ratio": hyb_m["hybrid_imbalance_ratio"],
                    "peak_mem_gb": round(runtime.peak_memory_gb(device), 3),
                    **asdict(bal),
                }
            else:
                mean_wall = sum(step_wall_ms) / max(len(step_wall_ms), 1)
                mean_straggler = sum(straggler_ratios) / max(len(straggler_ratios), 1)
                tok_s = total_valid_tokens / max(mean_wall / 1e3, 1e-9)
                row = {
                    "regime": regime_name,
                    "min_len": spec["min_len"],
                    "max_len": spec["max_len"],
                    "max_actual_len": max_actual_len,
                    "mean_actual_len": round(mean_actual_len, 1),
                    "strategy": strat,
                    "world_size": world,
                    "num_layers": args.num_layers,
                    "num_seqs": spec["num_seqs"],
                    "oom": False,
                    "oom_error": "",
                    "mean_step_ms": round(mean_wall, 3),
                    "effective_tokens_per_sec": round(tok_s, 1),
                    "measured_straggler_ratio": round(mean_straggler, 4),
                    "hybrid_imbalance_ratio": hyb_m["hybrid_imbalance_ratio"],
                    "peak_mem_gb": round(runtime.peak_memory_gb(device), 3),
                    **asdict(bal),
                }
            rows.append(row)

            if rank == 0:
                if oom_triggered:
                    print(
                        f"[{regime_name:<19} | {strat:<13}] OOM (safely caught across {world} ranks) | "
                        f"PadWaste={bal.padding_waste_ratio*100:.1f}%",
                        flush=True,
                    )
                else:
                    print(
                        f"[{regime_name:<19} | {strat:<13}] Step={row['mean_step_ms']:8.2f} ms "
                        f"({row['effective_tokens_per_sec']:8.1f} tok/s) | "
                        f"TokImb={bal.token_imbalance_ratio:.3f} L2Imb={bal.l2_imbalance_ratio:.3f} "
                        f"HybImb={row['hybrid_imbalance_ratio']:.3f} | "
                        f"Straggler={row['measured_straggler_ratio']:.3f}x | PeakMem={row['peak_mem_gb']:.2f} GiB",
                        flush=True,
                    )

    if rank == 0:
        # 诚实临界点分析：以 veRL 默认强基线 greedy_tokens 为分母
        crossover_by_regime: list[dict[str, Any]] = []
        lpt_l2_crossover_regime: str | None = None
        hybrid_crossover_regime: str | None = None

        for regime_name in args.regimes:
            reg_rows = {r["strategy"]: r for r in rows if r["regime"] == regime_name}
            g_row = reg_rows.get("greedy_tokens")
            l2_row = reg_rows.get("lpt_l2")
            h_row = reg_rows.get("hybrid_cost")
            p_row = reg_rows.get("padded")

            g_ms = g_row["mean_step_ms"] if (g_row and not g_row["oom"]) else None
            l2_ms = l2_row["mean_step_ms"] if (l2_row and not l2_row["oom"]) else None
            h_ms = h_row["mean_step_ms"] if (h_row and not h_row["oom"]) else None
            p_ms = p_row["mean_step_ms"] if (p_row and not p_row["oom"]) else None

            l2_vs_greedy = round(g_ms / l2_ms, 4) if (g_ms and l2_ms) else None
            hyb_vs_greedy = round(g_ms / h_ms, 4) if (g_ms and h_ms) else None
            hyb_vs_l2 = round(l2_ms / h_ms, 4) if (l2_ms and h_ms) else None
            greedy_vs_padded = round(p_ms / g_ms, 4) if (p_ms and g_ms) else None

            valid_cands = [
                (name, r["mean_step_ms"])
                for name, r in reg_rows.items()
                if not r["oom"] and r["mean_step_ms"] is not None
            ]
            winner = min(valid_cands, key=lambda kv: kv[1])[0] if valid_cands else "none"

            if lpt_l2_crossover_regime is None and l2_vs_greedy is not None and l2_vs_greedy > 1.0:
                lpt_l2_crossover_regime = regime_name
            if hybrid_crossover_regime is None and hyb_vs_greedy is not None and hyb_vs_greedy > 1.0:
                hybrid_crossover_regime = regime_name

            crossover_by_regime.append(
                {
                    "regime": regime_name,
                    "max_len": REGIME_SPECS[regime_name]["max_len"],
                    "padded_oom": bool(p_row["oom"]) if p_row else False,
                    "greedy_tokens_ms": g_ms,
                    "lpt_l2_ms": l2_ms,
                    "hybrid_cost_ms": h_ms,
                    "padded_ms": p_ms,
                    "lpt_l2_vs_greedy_speedup": l2_vs_greedy,
                    "hybrid_vs_greedy_speedup": hyb_vs_greedy,
                    "hybrid_vs_lpt_l2_speedup": hyb_vs_l2,
                    "greedy_vs_padded_speedup": greedy_vs_padded,
                    "winner_strategy": winner,
                }
            )

        report = {
            "baseline_reference": "greedy_tokens (veRL default sum(L) balanced)",
            "world_size": world,
            "num_layers": args.num_layers,
            "activation_checkpointing": use_act_ckpt,
            "analytical_weights": {
                "alpha": alpha_ana,
                "beta": beta_ana,
                "beta_over_alpha": beta_ana / max(alpha_ana, 1e-12),
                "analytical_crossover_len_tokens": round(alpha_ana / max(beta_ana, 1e-12), 1),
            },
            "effective_weights": {
                "alpha": alpha_eff,
                "beta": beta_eff,
                "beta_over_alpha": beta_eff / max(alpha_eff, 1e-12),
                "effective_crossover_len_tokens": round(alpha_eff / max(beta_eff, 1e-12), 1),
            },
            "roofline_calibration": roofline_info,
            "grad_equivalence_fp32_hybrid_vs_padded": equiv,
            "empirical_crossover_analysis": {
                "first_regime_lpt_l2_beats_greedy_tokens": lpt_l2_crossover_regime,
                "first_regime_hybrid_cost_beats_greedy_tokens": hybrid_crossover_regime,
                "per_regime": crossover_by_regime,
            },
            "rows": rows,
        }

        out_dir = os.path.dirname(args.out_json)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)

        csv_path = args.out_json[:-5] + ".csv" if args.out_json.endswith(".json") else args.out_json + ".csv"
        fields = [
            "regime", "min_len", "max_len", "strategy", "world_size", "num_layers", "num_seqs",
            "oom", "mean_step_ms", "effective_tokens_per_sec", "token_imbalance_ratio",
            "l2_imbalance_ratio", "hybrid_imbalance_ratio", "measured_straggler_ratio",
            "padding_waste_ratio", "peak_mem_gb",
        ]
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            for r in rows:
                w.writerow({k: r.get(k) for k in fields})

        print(
            f"\nFP32 梯度等价性 (hybrid_cost vs padded): "
            f"LossDiff={equiv.get('loss_abs_diff', 0.0):.2e}, MaxGradDiff={equiv.get('max_grad_abs_diff', 0.0):.2e}",
            flush=True,
        )
        print(
            f"临界点汇总（相对 veRL 默认强基线 greedy_tokens）: "
            f"lpt_l2 首次反超={lpt_l2_crossover_regime}, hybrid_cost 首次反超={hybrid_crossover_regime}",
            flush=True,
        )
        print(f"已保存 8K 临界点消融报告 -> {args.out_json} 与 {csv_path}", flush=True)

    if dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
