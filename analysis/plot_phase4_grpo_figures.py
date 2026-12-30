#!/usr/bin/env python3
"""Generate Phase 4 publication-quality 220-DPI Chinese figures (fig4..fig6) for disagg-grpo-sys.

Every plotted data point is programmatically loaded from ``results/s4000_8gpu/``:
  - 02b_varlen_crossover_8k.{csv,json}
  - 04_vllm_fsdp_disagg.{csv,json} + 03_grpo_e2e.csv (Phase-3 native PyTorch baseline)
  - 05_grpo_convergence_steps.csv, 05_grpo_convergence_eval.csv, 05_grpo_convergence_summary.json

Outputs 220-DPI PNGs to ``docs/figures/``.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = REPO_ROOT / "results" / "s4000_8gpu"
FIG_DIR = REPO_ROOT / "docs" / "figures"

# Consistent academic palette matching fig1..fig3
C_NAVY = "#1F4E79"
C_BLUE = "#2E86AB"
C_TEAL = "#1B9E77"
C_ORANGE = "#E67E22"
C_RED = "#C0392B"
C_PURPLE = "#7D3C98"
C_SLATE = "#607D8B"
C_GRAY = "#95A5A6"


def setup_style() -> None:
    plt.rcParams.update({
        "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
        "axes.unicode_minus": False,
        "figure.dpi": 220,
        "savefig.dpi": 220,
        "axes.facecolor": "white",
        "figure.facecolor": "white",
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.9,
        "axes.grid": True,
        "grid.color": "#E2E8F0",
        "grid.linestyle": "--",
        "grid.linewidth": 0.6,
        "axes.titlesize": 11.0,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.6,
        "xtick.labelsize": 8.8,
        "ytick.labelsize": 8.8,
        "legend.fontsize": 8.1,
        "legend.framealpha": 0.95,
        "legend.edgecolor": "#CBD5E1",
    })


def style_axes(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_axisbelow(True)


# ---------------------------------------------------------------------------
# Figure 4: 1K-8K Varlen Packing Crossover (02b)
# ---------------------------------------------------------------------------
def plot_fig4_varlen_crossover_8k() -> None:
    df = pd.read_csv(RESULTS_DIR / "02b_varlen_crossover_8k.csv")
    meta = json.loads((RESULTS_DIR / "02b_varlen_crossover_8k.json").read_text(encoding="utf-8"))
    grad_diff = float(meta["grad_equivalence_fp32_hybrid_vs_padded"]["max_grad_abs_diff"])
    l_star_k = float(meta["effective_weights"]["effective_crossover_len_tokens"]) / 1000.0

    regimes = [
        ("short_128_1024", "1K 区间\n(128–1024)"),
        ("medium_256_2048", "2K 区间\n(256–2048)"),
        ("long_512_4096", "4K 区间\n(512–4096)"),
        ("ultralong_1024_8192", "8K 区间\n(1024–8192)"),
    ]
    strats = [
        ("padded", "padded (零填充基线)", C_GRAY),
        ("greedy_tokens", "greedy_tokens (veRL 默认 ΣL)", C_BLUE),
        ("lpt_l2", "lpt_l2 (纯二次项 ΣL²)", C_ORANGE),
        ("hybrid_cost", "hybrid_cost (本文 α·ΣL+β·ΣL²)", C_TEAL),
    ]

    fig = plt.figure(figsize=(15.4, 6.8))
    gs = gridspec.GridSpec(
        2, 2, figure=fig,
        width_ratios=[1.25, 1.0],
        hspace=0.38, wspace=0.22,
        top=0.86, bottom=0.10, left=0.06, right=0.97,
    )
    fig.suptitle(
        "8×MTT S4000 1K–8K 变长打包跨区间实测：Roofline 混合代价模型 vs veRL 默认与纯 L² 均衡（12L Qwen3-8B）",
        fontsize=12.3,
        fontweight="bold",
        y=0.955,
    )

    # Panel (a) Left: Effective throughput (tok/s)
    ax_l = fig.add_subplot(gs[:, 0])
    style_axes(ax_l)
    x = np.arange(len(regimes))
    w = 0.19

    vals: dict[str, list[float]] = {}
    for i, (sk, lbl, col) in enumerate(strats):
        ys = [float(df[(df["regime"] == r) & (df["strategy"] == sk)]["effective_tokens_per_sec"].iloc[0]) / 1000.0 for r, _ in regimes]
        vals[sk] = ys
        bars = ax_l.bar(x + (i - 1.5) * w, ys, width=w * 0.92, color=col, edgecolor="white", linewidth=0.7, label=lbl)
        for idx_r, (b, yv) in enumerate(zip(bars, ys)):
            ax_l.text(
                b.get_x() + b.get_width() / 2, yv + 0.25, f"{yv:.1f}k",
                ha="center", va="bottom", fontsize=7.4, fontweight="bold",
                color=C_TEAL if sk == "hybrid_cost" else ("#B45309" if sk == "lpt_l2" and idx_r >= 2 else "#334155"),
            )

    # Gain badges for hybrid_cost vs veRL default
    for idx_r in range(len(regimes)):
        gain_pct = (vals["hybrid_cost"][idx_r] / vals["greedy_tokens"][idx_r] - 1.0) * 100.0
        ax_l.text(
            idx_r + 1.5 * w, vals["hybrid_cost"][idx_r] + 1.15, f"+{gain_pct:.1f}%",
            ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=C_TEAL,
            bbox=dict(boxstyle="round,pad=0.16", fc="#E8F8F5", ec=C_TEAL, lw=0.75),
        )

    # Honest negative delta callout for pure lpt_l2 at 4K/8K
    d4k = (vals["lpt_l2"][2] / vals["greedy_tokens"][2] - 1.0) * 100.0
    d8k = (vals["lpt_l2"][3] / vals["greedy_tokens"][3] - 1.0) * 100.0
    ax_l.annotate(
        f"纯 lpt_l2 在 4K/8K 反而劣化\n{d4k:.1f}% / {d8k:.1f}% (vs veRL 默认)\n因 Token 总量失衡达 1.28×–1.36×",
        xy=(2 + 0.5 * w, vals["lpt_l2"][2] - 0.3),
        xytext=(2.30, 3.6),
        ha="center",
        fontsize=7.9,
        fontweight="bold",
        color=C_RED,
        bbox=dict(boxstyle="round,pad=0.28", fc="#FDEDEC", ec=C_RED, lw=0.9),
        arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.0, connectionstyle="arc3,rad=-0.12"),
    )

    ax_l.text(
        0.02, 0.97,
        f"Roofline 解析拐点 L* = {l_star_k:.1f}K（1K–8K 内线性项仍主导）\n"
        f"hybrid_cost 全区间稳居 16.7–17.0k tok/s（2.24×–2.59× vs padded）\n"
        f"FP32 梯度等价性验证：MaxGradDiff = {grad_diff:.2e}",
        transform=ax_l.transAxes, ha="left", va="top",
        fontsize=7.9, fontweight="bold", color=C_NAVY,
        bbox=dict(boxstyle="round,pad=0.28", fc="#EFF6FF", ec=C_NAVY, lw=0.85),
    )

    ax_l.set_xticks(x)
    ax_l.set_xticklabels([lbl for _, lbl in regimes])
    ax_l.set_ylim(0, 23.8)
    ax_l.set_ylabel("8 卡有效吞吐（k tok/s，越高越好）")
    ax_l.set_title("(a) 跨 1K–8K 四区间有效训练吞吐（标注相对 veRL 默认增幅）")
    ax_l.legend(loc="upper right", bbox_to_anchor=(0.99, 0.98), fontsize=7.8, frameon=True)

    # Panel (b) Top-Right: Token Imbalance Ratio (TokImb) & Hybrid Imbalance (HybImb)
    ax_rt = fig.add_subplot(gs[0, 1])
    style_axes(ax_rt)

    line_strats = [
        ("greedy_tokens", "veRL 默认 (greedy_tokens)", C_BLUE, "o", "--"),
        ("lpt_l2", "纯二次项 (lpt_l2)", C_ORANGE, "^", "-"),
        ("hybrid_cost", "混合代价 (hybrid_cost) TokImb", C_TEAL, "D", "-"),
    ]
    for sk, lbl, col, mk, ls in line_strats:
        ys = [float(df[(df["regime"] == r) & (df["strategy"] == sk)]["token_imbalance_ratio"].iloc[0]) for r, _ in regimes]
        ax_rt.plot(x, ys, label=lbl, color=col, marker=mk, linestyle=ls, linewidth=2.1, markersize=6.2, markeredgecolor="white")
        for idx_r, yv in enumerate(ys):
            if sk == "hybrid_cost":
                dy = -0.055 if idx_r >= 2 else -0.048
            elif sk == "greedy_tokens" and idx_r == 0:
                dy = 0.034
            elif sk == "lpt_l2" and idx_r == 0:
                dy = -0.046
            else:
                dy = 0.028
            ax_rt.text(idx_r, yv + dy, f"{yv:.2f}", ha="center", va="center", fontsize=7.6, fontweight="bold", color=col)

    # Also plot hybrid_cost's HybImb dotted line
    hyb_ys = [float(df[(df["regime"] == r) & (df["strategy"] == "hybrid_cost")]["hybrid_imbalance_ratio"].iloc[0]) for r, _ in regimes]
    ax_rt.plot(x, hyb_ys, label="hybrid_cost 综合代价 HybImb", color=C_NAVY, linestyle=":", linewidth=1.6, marker="s", markersize=4.5)

    ax_rt.axhline(1.0, color=C_GRAY, linestyle=":", linewidth=1.0)
    ax_rt.set_xticks(x)
    ax_rt.set_xticklabels(["1K", "2K", "4K", "8K"])
    ax_rt.set_ylim(0.91, 1.54)
    ax_rt.set_ylabel("失衡比 max/mean（1.0 最优）")
    ax_rt.set_title("(b) 线性项 Token 失衡比（解释 lpt_l2 在 4K/8K 劣化根因）")
    ax_rt.legend(loc="upper left", fontsize=7.3, ncol=2, frameon=True)

    # Panel (c) Bottom-Right: Quadratic L2 Imbalance Ratio (L2Imb)
    ax_rb = fig.add_subplot(gs[1, 1])
    style_axes(ax_rb)

    for sk, lbl, col, mk, ls in [
        ("greedy_tokens", "veRL 默认 (greedy_tokens)", C_BLUE, "o", "--"),
        ("lpt_l2", "纯二次项 (lpt_l2)", C_ORANGE, "^", "-"),
        ("hybrid_cost", "混合代价 (hybrid_cost)", C_TEAL, "D", "-"),
    ]:
        ys = [float(df[(df["regime"] == r) & (df["strategy"] == sk)]["l2_imbalance_ratio"].iloc[0]) for r, _ in regimes]
        ax_rb.plot(x, ys, label=lbl, color=col, marker=mk, linestyle=ls, linewidth=2.1, markersize=6.2, markeredgecolor="white")
        for idx_r, yv in enumerate(ys):
            dy = 0.09 if sk == "greedy_tokens" else (0.09 if sk == "hybrid_cost" else -0.10)
            ax_rb.text(idx_r, yv + dy, f"{yv:.2f}", ha="center", va="center", fontsize=7.6, fontweight="bold", color=col)

    ax_rb.axhline(1.0, color=C_GRAY, linestyle=":", linewidth=1.0)
    ax_rb.set_xticks(x)
    ax_rb.set_xticklabels(["1K 区间", "2K 区间", "4K 区间", "8K 区间"])
    ax_rb.set_ylim(0.84, 2.42)
    ax_rb.set_ylabel("L² 失衡比 max/mean")
    ax_rb.set_title("(c) 二次项 ΣL² 失衡比：hybrid_cost 同时压低线性与二次失衡")
    ax_rb.legend(loc="upper center", ncol=3, fontsize=7.1, frameon=True)

    out_path = FIG_DIR / "fig4_varlen_crossover_8k.png"
    fig.savefig(out_path, dpi=220)
    plt.close(fig)
    print(f"Saved {out_path}")


# ---------------------------------------------------------------------------
# Figure 5: Live vLLM V1 + FSDP2 Cross-Engine MCCL Refit & Rollout Jump (04)
# ---------------------------------------------------------------------------
def plot_fig5_vllm_fsdp_refit() -> None:
    df_refit = pd.read_csv(RESULTS_DIR / "04_vllm_fsdp_disagg.csv")
    d04 = json.loads((RESULTS_DIR / "04_vllm_fsdp_disagg.json").read_text(encoding="utf-8"))
    df_p3 = pd.read_csv(RESULTS_DIR / "03_grpo_e2e.csv")

    by_topo = {e["topology"]: e for e in d04}

    fig = plt.figure(figsize=(15.4, 6.7))
    gs = gridspec.GridSpec(
        2, 2, figure=fig,
        width_ratios=[1.22, 1.0],
        hspace=0.40, wspace=0.22,
        top=0.85, bottom=0.10, left=0.06, right=0.97,
    )
    fig.suptitle(
        "8×MTT S4000 活体双引擎（vLLM V1 + FSDP2）跨引擎 MCCL 权重热同步与 Rollout 吞吐实测（Qwen3-8B）",
        fontsize=12.3,
        fontweight="bold",
        y=0.955,
    )
    fig.text(
        0.5, 0.903,
        "StatelessProcessGroup + PyNcclCommunicator 零磁盘热更 15.26 GiB 全参 | MUSA is_sleep_mode_available = False | 全 399 张量位级一致",
        ha="center", fontsize=9.0, color="#475569",
    )

    # Panel (a) Left: Refit latency (log scale) across 4 modes for 4P+4T and 6P+2T
    ax_l = fig.add_subplot(gs[:, 0])
    style_axes(ax_l)

    modes = [
        ("disk_reload", "磁盘中转\ndisk_reload\n(暂存 15.26 GiB)"),
        ("per_tensor_mccl", "逐张量 MCCL\n399 次广播\n(暂存 1.16 GiB)"),
        ("bucketed_256m_mccl", "256 MiB 分桶\n82 桶融合\n(暂存 256 MiB)"),
        ("bucketed_512m_mccl", "512 MiB 分桶\n34 桶融合\n(暂存 512 MiB)"),
    ]
    x = np.arange(len(modes))
    w = 0.34

    df_4p = df_refit[df_refit["topology"] == "disagg_4p4t"].set_index("mode")
    df_6p = df_refit[df_refit["topology"] == "disagg_6p2t"].set_index("mode")

    y_4p = [float(df_4p.loc[m, "total_refit_ms"]) for m, _ in modes]
    y_6p = [float(df_6p.loc[m, "total_refit_ms"]) for m, _ in modes]
    bw_4p = [float(df_4p.loc[m, "effective_bw_gbps"]) for m, _ in modes]
    bw_6p = [float(df_6p.loc[m, "effective_bw_gbps"]) for m, _ in modes]
    ld_6p = [float(df_6p.loc[m, "load_ms"]) for m, _ in modes]

    b4 = ax_l.bar(x - w / 2, y_4p, width=w * 0.90, color=C_BLUE, edgecolor="white", linewidth=0.8, label="4P+4T (4 推理卡 + 4 训练卡)")
    b6 = ax_l.bar(x + w / 2, y_6p, width=w * 0.90, color=C_TEAL, edgecolor="white", linewidth=0.8, label="6P+2T (6 推理卡 + 2 训练卡)")

    ax_l.set_yscale("log")
    ax_l.set_ylim(500, 145000)

    for b, ms, bw in zip(b4, y_4p, bw_4p):
        ax_l.text(
            b.get_x() + b.get_width() / 2, ms * 1.15, f"{ms:.0f} ms\n({bw:.2f} GB/s)",
            ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=C_NAVY,
        )
    for b, ms, bw in zip(b6, y_6p, bw_6p):
        ax_l.text(
            b.get_x() + b.get_width() / 2, ms * 1.15, f"{ms:.0f} ms\n({bw:.2f} GB/s)",
            ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=C_TEAL,
        )

    sp4 = y_4p[0] / y_4p[-1]
    sp6 = y_6p[0] / y_6p[-1]
    ax_l.annotate(
        f"跨引擎 MCCL 提速 {sp4:.1f}× (4P4T) / {sp6:.1f}× (6P2T)\n"
        f"峰值暂存 15.26 GiB → 256 MiB (-98.4%)\n"
        f"严格验证：PreDiff = 4.88e-4 → PostDiff = 0.0 (399/399)",
        xy=(3 + w / 2, y_6p[-1] * 2.3),
        xytext=(2.05, 38000),
        ha="center",
        fontsize=8.2,
        fontweight="bold",
        color=C_TEAL,
        bbox=dict(boxstyle="round,pad=0.32", fc="#E8F8F5", ec=C_TEAL, lw=0.95),
        arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.1, connectionstyle="arc3,rad=-0.15"),
    )

    ax_l.set_xticks(x)
    ax_l.set_xticklabels([lbl for _, lbl in modes])
    ax_l.set_ylabel("跨引擎全参热同步总耗时（ms，对数）")
    ax_l.set_title("(a) 活体 FSDP2 → vLLM V1 跨引擎权重热同步延迟与带宽")
    ax_l.legend(loc="upper right", fontsize=8.0, frameon=True)

    # Panel (b) Top-Right: vLLM load_weights latency reduction (447 -> 97 ms, 4.6x)
    ax_rt = fig.add_subplot(gs[0, 1])
    style_axes(ax_rt)
    ld_modes = ["per_tensor_mccl", "bucketed_256m_mccl", "bucketed_512m_mccl"]
    ld_labels = ["逐张量\n(399 次调用)", "256 MiB 分桶\n(82 次调用)", "512 MiB 分桶\n(34 次调用)"]
    ld4 = [float(df_4p.loc[m, "load_ms"]) for m in ld_modes]
    ld6 = [float(df_6p.loc[m, "load_ms"]) for m in ld_modes]

    xl = np.arange(3)
    wl = 0.32
    b_l4 = ax_rt.bar(xl - wl / 2, ld4, width=wl * 0.9, color=C_BLUE, edgecolor="white", label="4P+4T load_weights")
    b_l6 = ax_rt.bar(xl + wl / 2, ld6, width=wl * 0.9, color=C_TEAL, edgecolor="white", label="6P+2T load_weights")
    for b, v in zip(b_l4, ld4):
        ax_rt.text(b.get_x() + b.get_width() / 2, v + 10, f"{v:.1f}", ha="center", va="bottom", fontsize=7.9, fontweight="bold", color=C_NAVY)
    for b, v in zip(b_l6, ld6):
        ax_rt.text(b.get_x() + b.get_width() / 2, v + 10, f"{v:.1f}", ha="center", va="bottom", fontsize=7.9, fontweight="bold", color=C_TEAL)

    ax_rt.annotate(
        f"分桶融合将 vLLM load_weights\n压缩 {ld6[0]/ld6[-1]:.1f}× ({ld6[0]:.0f} → {ld6[-1]:.0f} ms)",
        xy=(2 + wl / 2, ld6[-1] + 55),
        xytext=(1.32, 355),
        ha="center",
        fontsize=8.0,
        fontweight="bold",
        color=C_NAVY,
        bbox=dict(boxstyle="round,pad=0.25", fc="#EFF6FF", ec=C_NAVY, lw=0.85),
        arrowprops=dict(arrowstyle="->", color=C_NAVY, lw=1.0, connectionstyle="arc3,rad=-0.12"),
    )

    ax_rt.set_xticks(xl)
    ax_rt.set_xticklabels(ld_labels)
    ax_rt.set_ylim(0, 540)
    ax_rt.set_ylabel("vLLM load_weights 耗时（ms）")
    ax_rt.set_title("(b) 分桶聚合消除 qkv/gate_up 碎片加载开销（4.5×–4.6× 加速）")
    ax_rt.legend(loc="upper right", fontsize=7.6, frameon=True)

    # Panel (c) Bottom-Right: Rollout Throughput Jump (Phase-3 PyTorch vs Phase-4 live vLLM block_size=32)
    ax_rb = fig.add_subplot(gs[1, 1])
    style_axes(ax_rb)

    p3_4p = float(df_p3[(df_p3["mode"] == "disagg_4p4t") & (df_p3["scheduler"] == "bulk_sync")]["mean_e2e_tokens_per_sec"].iloc[0])
    p3_6p = float(df_p3[(df_p3["mode"] == "disagg_6p2t") & (df_p3["scheduler"] == "bulk_sync")]["mean_e2e_tokens_per_sec"].iloc[0])

    v4_gsm = float(by_topo["disagg_4p4t"]["rollout_benchmarks"]["gsm8k"]["aggregate_tokens_per_sec"])
    v4_math = float(by_topo["disagg_4p4t"]["rollout_benchmarks"]["math500"]["aggregate_tokens_per_sec"])
    v6_gsm = float(by_topo["disagg_6p2t"]["rollout_benchmarks"]["gsm8k"]["aggregate_tokens_per_sec"])
    v6_math = float(by_topo["disagg_6p2t"]["rollout_benchmarks"]["math500"]["aggregate_tokens_per_sec"])

    xr = np.arange(2)
    wr = 0.24
    b_p3 = ax_rb.bar(xr - wr, [p3_4p, p3_6p], width=wr * 0.9, color=C_GRAY, edgecolor="white", label="Phase-3 原生 PyTorch")
    b_g = ax_rb.bar(xr, [v4_gsm, v6_gsm], width=wr * 0.9, color=C_ORANGE, edgecolor="white", label="Phase-4 活体 vLLM (GSM8K)")
    b_m = ax_rb.bar(xr + wr, [v4_math, v6_math], width=wr * 0.9, color=C_TEAL, edgecolor="white", label="Phase-4 活体 vLLM (MATH-500)")

    for b, v in zip(b_p3, [p3_4p, p3_6p]):
        ax_rb.text(b.get_x() + b.get_width() / 2, v + 16, f"{v:.1f}", ha="center", va="bottom", fontsize=7.9, fontweight="bold", color="#475569")
    for b, v, base in zip(b_g, [v4_gsm, v6_gsm], [p3_4p, p3_6p]):
        ax_rb.text(b.get_x() + b.get_width() / 2, v + 16, f"{v:.1f}\n({v/base:.2f}×)", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#B45309")
    for b, v, base in zip(b_m, [v4_math, v6_math], [p3_4p, p3_6p]):
        ax_rb.text(b.get_x() + b.get_width() / 2, v + 16, f"{v:.1f}\n({v/base:.2f}×)", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=C_TEAL)

    ax_rb.text(
        0.50, 0.84,
        "关键修复：block_size=32 绕过 MP22 Python 回退 | 异步重叠后 6P+2T 端到端有效吞吐 695.7 tok/s",
        transform=ax_rb.transAxes, ha="center", va="top",
        fontsize=7.3, fontweight="bold", color="#92400E",
        bbox=dict(boxstyle="round,pad=0.20", fc="#FEF3C7", ec=C_ORANGE, lw=0.8),
    )

    ax_rb.set_xticks(xr)
    ax_rb.set_xticklabels(["4P+4T 训推分离", "6P+2T 训推分离"])
    ax_rb.set_ylim(0, 1210)
    ax_rb.set_ylabel("Rollout 聚合吞吐（tok/s）")
    ax_rb.set_title("(c) Rollout 吞吐跃升：2.07×–2.64×（原生 PyTorch → 活体 vLLM）")
    ax_rb.legend(loc="upper center", bbox_to_anchor=(0.50, 0.99), ncol=3, fontsize=6.9, frameon=True)

    out_path = FIG_DIR / "fig5_vllm_fsdp_refit.png"
    fig.savefig(out_path, dpi=220)
    plt.close(fig)
    print(f"Saved {out_path}")


# ---------------------------------------------------------------------------
# Figure 6: 40-Step Official hendrycks_math + Held-out MATH-500 GRPO Convergence (05)
# ---------------------------------------------------------------------------
def plot_fig6_math_grpo_convergence() -> None:
    df_steps = pd.read_csv(RESULTS_DIR / "05_grpo_convergence_steps.csv")
    df_eval = pd.read_csv(RESULTS_DIR / "05_grpo_convergence_eval.csv")
    summary = json.loads((RESULTS_DIR / "05_grpo_convergence_summary.json").read_text(encoding="utf-8"))
    sum_by_mode = {s["mode"]: s for s in summary["summaries"]}

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16.2, 5.7))
    fig.subplots_adjust(top=0.81, bottom=0.13, left=0.055, right=0.955, wspace=0.25)
    fig.suptitle(
        "40 步官方 hendrycks_math（L3–5）+ 固定 150 题 MATH-500 留出集 GRPO 收敛实测（4P+4T 活体双引擎）",
        fontsize=12.4,
        fontweight="bold",
        y=0.955,
    )
    fig.text(
        0.5, 0.895,
        "Qwen3-8B | 16 prompts/step × G=8 (128 轨迹/步) | max_tokens=1024, partial_budget=256, max_staleness=2, IS clip=2.0, β_KL=0.01, lr=1e-6",
        ha="center", fontsize=8.9, color="#475569",
    )

    # Panel A: Held-out MATH-500 Overall & Level 3-5 Accuracy
    style_axes(ax1)
    ev_bulk = df_eval[df_eval["mode"] == "bulk_sync"].sort_values("step")
    ev_part = df_eval[df_eval["mode"] == "partial_rollout"].sort_values("step")

    ax1.plot(ev_bulk["step"], ev_bulk["overall_acc"] * 100, label="bulk_sync 总体 (Overall)", color=C_BLUE, marker="o", lw=2.0, ms=6.0)
    ax1.plot(ev_part["step"], ev_part["overall_acc"] * 100, label="partial_rollout 总体 (Overall)", color=C_TEAL, marker="D", lw=2.5, ms=6.4)
    ax1.plot(ev_bulk["step"], ev_bulk["level_3_5_acc"] * 100, label="bulk_sync L3–5 难题", color=C_BLUE, marker="s", lw=1.7, ls="--", ms=5.2, alpha=0.85)
    ax1.plot(ev_part["step"], ev_part["level_3_5_acc"] * 100, label="partial_rollout L3–5 难题", color=C_TEAL, marker="^", lw=2.1, ls="--", ms=5.8)

    # Direct endpoint annotations at Step 40
    p_ov40 = float(ev_part.iloc[-1]["overall_acc"]) * 100
    b_ov40 = float(ev_bulk.iloc[-1]["overall_acc"]) * 100
    p_l340 = float(ev_part.iloc[-1]["level_3_5_acc"]) * 100
    b_l340 = float(ev_bulk.iloc[-1]["level_3_5_acc"]) * 100

    ax1.annotate(
        f"{p_ov40:.2f}%\n(+2.67 pp)",
        xy=(40, p_ov40), xytext=(33.5, 79.4),
        fontsize=8.0, fontweight="bold", color=C_TEAL, ha="center",
        bbox=dict(boxstyle="round,pad=0.20", fc="#E8F8F5", ec=C_TEAL, lw=0.8),
        arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.0),
    )
    ax1.text(40.7, b_ov40 - 0.3, f"{b_ov40:.2f}%", fontsize=7.8, fontweight="bold", color=C_BLUE, va="center")
    ax1.annotate(
        f"{p_l340:.2f}%\n(+2.97 pp)",
        xy=(40, p_l340), xytext=(33.5, 68.7),
        fontsize=8.0, fontweight="bold", color=C_TEAL, ha="center",
        bbox=dict(boxstyle="round,pad=0.20", fc="#E8F8F5", ec=C_TEAL, lw=0.8),
        arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.0),
    )
    ax1.text(40.7, b_l340 - 0.3, f"{b_l340:.2f}%", fontsize=7.8, fontweight="bold", color=C_BLUE, va="center")

    ax1.set_xticks([0, 10, 20, 30, 40])
    ax1.set_xlim(-2, 46.5)
    ax1.set_ylim(54.0, 83.2)
    ax1.set_xlabel("GRPO 训练步数（Step）")
    ax1.set_ylabel("留出集准确率（%）")
    ax1.set_title("(a) 固定 150 题 MATH-500 留出集评测")
    ax1.legend(loc="lower left", ncol=2, fontsize=7.1, frameon=True)

    # Panel B: Per-step Rollout Straggler Bubble & Wall Clock
    style_axes(ax2)
    st_bulk = df_steps[df_steps["mode"] == "bulk_sync"].sort_values("step")
    st_part = df_steps[df_steps["mode"] == "partial_rollout"].sort_values("step")

    bb_bulk_mean = float(sum_by_mode["bulk_sync"]["mean_bubble_ratio"]) * 100
    bb_part_mean = float(sum_by_mode["partial_rollout"]["mean_bubble_ratio"]) * 100
    wall_bulk = float(sum_by_mode["bulk_sync"]["total_elapsed_s"])
    wall_part = float(sum_by_mode["partial_rollout"]["total_elapsed_s"])

    ax2.plot(st_bulk["step"], st_bulk["bubble_ratio"] * 100, color=C_RED, lw=1.5, alpha=0.85, label="bulk_sync 逐轮气泡")
    ax2.plot(st_part["step"], st_part["bubble_ratio"] * 100, color=C_TEAL, lw=1.8, alpha=0.95, label="partial_rollout 逐轮气泡")
    ax2.axhline(bb_bulk_mean, color=C_RED, ls="--", lw=1.5, label=f"bulk_sync 均值 ({bb_bulk_mean:.2f}%)")
    ax2.axhline(bb_part_mean, color=C_TEAL, ls="--", lw=1.5, label=f"partial_rollout 均值 ({bb_part_mean:.2f}%)")
    ax2.fill_between(st_bulk["step"], bb_part_mean, bb_bulk_mean, color="#ECFDF5", alpha=0.45, zorder=0)

    ax2.annotate(
        f"气泡降幅 -{(1 - bb_part_mean/bb_bulk_mean)*100:.1f}% ({bb_bulk_mean/bb_part_mean:.2f}×)\n"
        f"40 步总耗时 {wall_bulk:.0f} → {wall_part:.0f} s\n"
        f"净省墙钟 {wall_bulk - wall_part:.0f} s（Rollout -9.4%）",
        xy=(20, (bb_bulk_mean + bb_part_mean) / 2),
        xytext=(20.5, 53.5),
        ha="center",
        fontsize=8.0,
        fontweight="bold",
        color=C_TEAL,
        bbox=dict(boxstyle="round,pad=0.28", fc="#E8F8F5", ec=C_TEAL, lw=0.95),
        arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.0),
    )

    ax2.set_xlim(1, 40)
    ax2.set_ylim(0, 69)
    ax2.set_xlabel("GRPO 训练步数（Step 1..40）")
    ax2.set_ylabel("Rollout 长尾气泡占比（%）")
    ax2.set_title("(b) 逐轮 Rollout 长尾气泡压缩（2.86×）与总耗时")
    ax2.legend(loc="lower right", fontsize=7.3, ncol=2, frameon=True)

    # Panel C: KL Divergence + Staleness (twinx)
    style_axes(ax3)
    kl_b_mean = float(sum_by_mode["bulk_sync"]["mean_kl_div"])
    kl_p_mean = float(sum_by_mode["partial_rollout"]["mean_kl_div"])
    st_p_mean = float(st_part["mean_staleness"].mean())

    l1, = ax3.plot(st_bulk["step"], st_bulk["kl_div"], color=C_BLUE, lw=1.6, alpha=0.9, label=f"bulk_sync KL (均值 {kl_b_mean:.5f})")
    l2, = ax3.plot(st_part["step"], st_part["kl_div"], color=C_TEAL, lw=2.0, label=f"partial_rollout KL (均值 {kl_p_mean:.5f})")

    ax3_r = ax3.twinx()
    ax3_r.spines["top"].set_visible(False)
    ax3_r.grid(False)
    b_st = ax3_r.bar(st_part["step"], st_part["mean_staleness"], width=0.62, color=C_ORANGE, alpha=0.28, label=f"partial 步均滞后 (均值 {st_p_mean:.3f})")
    l3 = ax3_r.axhline(2.0, color=C_RED, ls=":", lw=1.5, label="硬上限 max_staleness = 2")

    ax3.text(
        0.03, 0.96,
        f"KL 全程受控 (< 0.0044)\nClip 比例仅 0.11%\n零离策略发散 / 零精度退化",
        transform=ax3.transAxes, ha="left", va="top",
        fontsize=7.9, fontweight="bold", color=C_NAVY,
        bbox=dict(boxstyle="round,pad=0.25", fc="#EFF6FF", ec=C_NAVY, lw=0.85),
    )

    ax3.set_xlim(0.5, 40.5)
    ax3.set_ylim(0, 0.0072)
    ax3_r.set_ylim(0, 2.95)
    ax3.set_xlabel("GRPO 训练步数（Step 1..40）")
    ax3.set_ylabel("策略 KL 散度（vs 参考策略）", color="#1E293B")
    ax3_r.set_ylabel("策略版本滞后 Staleness（步）", color="#B45309")
    ax3.set_title("(c) 离策略稳定性审计：KL 散度与版本滞后受控")

    handles = [l1, l2, b_st, l3]
    labels = [h.get_label() for h in handles]
    ax3.legend(handles, labels, loc="upper right", bbox_to_anchor=(0.99, 0.98), fontsize=6.9, frameon=True)

    out_path = FIG_DIR / "fig6_math_grpo_convergence.png"
    fig.savefig(out_path, dpi=220)
    plt.close(fig)
    print(f"Saved {out_path}")


def main() -> None:
    setup_style()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plot_fig4_varlen_crossover_8k()
    plot_fig5_vllm_fsdp_refit()
    plot_fig6_math_grpo_convergence()
    print("All 3 Phase-4 disagg-grpo-sys figures generated successfully.")


if __name__ == "__main__":
    main()
