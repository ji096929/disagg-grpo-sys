# SPDX-License-Identifier: Apache-2.0
"""Phase 5 单元测试：Off-Policy IS 上界消融数学行为、3-Arm 2048 消融链路与双引擎 Perfetto Trace 合并校验。"""

from __future__ import annotations

import csv
import gzip
import importlib.util
import json
import math
import os
import subprocess
import sys
import tempfile

import torch

from disagg_grpo.varlen_packer import SequenceItem, compute_grpo_loss_packed, pack_sequences


REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def _run_script(script_rel: str, extra_args: list[str]) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    src_dir = os.path.join(REPO_ROOT, "src")
    env["PYTHONPATH"] = src_dir + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    cmd = [sys.executable, os.path.join(REPO_ROOT, script_rel)] + extra_args
    return subprocess.run(cmd, cwd=REPO_ROOT, env=env, capture_output=True, text=True, timeout=240)


def _make_fixed_ratio_item(
    sample_id: int,
    *,
    prompt_len: int = 4,
    resp_len: int = 8,
    advantage: float = -1.5,
    old_lp_val: float = -5.0,
) -> SequenceItem:
    total_len = prompt_len + resp_len
    ids = torch.arange(10, 10 + total_len, dtype=torch.long)
    return SequenceItem(
        sample_id=sample_id,
        group_id=0,
        input_ids=ids,
        prompt_len=prompt_len,
        response_len=resp_len,
        advantage=advantage,
        old_log_probs=torch.full((resp_len,), old_lp_val, dtype=torch.float32),
        ref_log_probs=torch.full((resp_len,), old_lp_val, dtype=torch.float32),
    )


def test_is_clip_max_disabled_vs_enabled_exact_math_and_diagnostics() -> None:
    """精确校验 `is_clip_max=0.0` vs `2.0` 在负优势高比率样本（r=8.0, A=-1.5）上的损失、梯度与诊断统计。"""
    item = _make_fixed_ratio_item(0, prompt_len=4, resp_len=8, advantage=-1.5, old_lp_val=-5.0)
    packed = pack_sequences([item])
    n_valid = int(packed.loss_mask.sum().item())
    assert n_valid == 8

    # 令所有 response token 的 raw_ratio = exp(log_pi - log_old) = 8.0
    target_lp_val = -5.0 + math.log(8.0)

    # 1) is_clip_max=0.0（关闭 IS 上界）、None、-1.0 必须严格等价，允许原始离策略梯度穿透
    losses_disabled: list[float] = []
    grad_norms_disabled: list[float] = []
    for cap_val in (0.0, None, -1.0):
        pol = torch.full((packed.input_ids.numel(),), target_lp_val, dtype=torch.float32, requires_grad=True)
        loss, stats = compute_grpo_loss_packed(
            pol,
            packed,
            clip_eps_low=0.2,
            clip_eps_high=0.2,
            beta_kl=0.0,
            reduction="token_mean",
            is_clip_max=cap_val,
        )
        loss.backward()
        assert pol.grad is not None
        # 解析真值：r=8.0, A=-1.5 -> -min(8*(-1.5), 1.2*(-1.5)) = +12.0；每有效 token 梯度 = +12.0 / 8 = +1.5
        assert abs(float(loss.item()) - 12.0) < 1e-4
        valid_grads = pol.grad[packed.loss_mask]
        assert torch.allclose(valid_grads, torch.full_like(valid_grads, 12.0 / n_valid), atol=1e-4)
        assert abs(stats["max_is_ratio"] - 8.0) < 1e-4
        assert abs(stats["p99_is_ratio"] - 8.0) < 1e-4
        assert stats["is_capped_frac"] == 0.0
        assert stats["clip_fraction"] == 1.0
        losses_disabled.append(float(loss.item()))
        grad_norms_disabled.append(float(pol.grad.norm().item()))

    assert abs(losses_disabled[0] - losses_disabled[1]) < 1e-6
    assert abs(losses_disabled[0] - losses_disabled[2]) < 1e-6
    assert abs(grad_norms_disabled[0] - grad_norms_disabled[1]) < 1e-6

    # 2) is_clip_max=2.0（启用 Off-Policy IS 上界截断）：loss 压低 4x 至 +3.0，超界处梯度归零
    pol_cap = torch.full((packed.input_ids.numel(),), target_lp_val, dtype=torch.float32, requires_grad=True)
    loss_cap, stats_cap = compute_grpo_loss_packed(
        pol_cap,
        packed,
        clip_eps_low=0.2,
        clip_eps_high=0.2,
        beta_kl=0.0,
        reduction="token_mean",
        is_clip_max=2.0,
    )
    loss_cap.backward()
    assert pol_cap.grad is not None
    assert abs(float(loss_cap.item()) - 3.0) < 1e-4
    assert float(pol_cap.grad.norm().item()) == 0.0
    assert grad_norms_disabled[0] > 4.0  # sqrt(8) * 1.5 ≈ 4.2426 vs 0.0 清晰分化
    assert abs(stats_cap["max_is_ratio"] - 8.0) < 1e-4
    assert abs(stats_cap["p99_is_ratio"] - 8.0) < 1e-4
    assert abs(stats_cap["is_capped_frac"] - 1.0) < 1e-6

    # 3) 混合批次验证（seq0: r=1.5 未触达 cap=2.0，seq1: r=8.0 触达 cap=2.0）：仅超界段被截断，正常段保留梯度
    seq0 = _make_fixed_ratio_item(10, prompt_len=4, resp_len=6, advantage=-1.5, old_lp_val=-5.0)
    seq1 = _make_fixed_ratio_item(11, prompt_len=4, resp_len=4, advantage=-1.5, old_lp_val=-5.0)
    packed_mix = pack_sequences([seq0, seq1])
    pol_init = torch.full((packed_mix.input_ids.numel(),), -5.0 + math.log(1.5), dtype=torch.float32)
    # seq1 位于偏移 seq0.total_len=10 之后
    pol_init[seq0.total_len :] = -5.0 + math.log(8.0)
    pol_mix = pol_init.clone().requires_grad_(True)
    loss_mix, stats_mix = compute_grpo_loss_packed(
        pol_mix,
        packed_mix,
        clip_eps_low=0.2,
        clip_eps_high=0.2,
        beta_kl=0.0,
        reduction="token_mean",
        is_clip_max=2.0,
    )
    loss_mix.backward()
    assert pol_mix.grad is not None
    seq0_mask = packed_mix.loss_mask.clone()
    seq0_mask[seq0.total_len :] = False
    seq1_mask = packed_mix.loss_mask.clone()
    seq1_mask[: seq0.total_len] = False
    assert float(pol_mix.grad[seq0_mask].abs().min().item()) > 0.1  # r=1.5 保留有效梯度
    assert float(pol_mix.grad[seq1_mask].abs().max().item()) == 0.0  # r=8.0 被 cap=2.0 截断
    assert abs(stats_mix["is_capped_frac"] - 0.4) < 1e-6  # 4 / 10 个有效 token 超界
    assert abs(stats_mix["max_is_ratio"] - 8.0) < 1e-4

    # 4) 正优势高比率（r=8.0, A=+1.5）：无论 is_clip_max=0.0 还是 2.0，标准 PPO 1+eps=1.2 均生效
    pos_item = _make_fixed_ratio_item(20, prompt_len=4, resp_len=8, advantage=+1.5, old_lp_val=-5.0)
    packed_pos = pack_sequences([pos_item])
    for cap_val in (0.0, 2.0):
        pol_p = torch.full((packed_pos.input_ids.numel(),), target_lp_val, dtype=torch.float32, requires_grad=True)
        loss_p, _ = compute_grpo_loss_packed(
            pol_p,
            packed_pos,
            clip_eps_low=0.2,
            clip_eps_high=0.2,
            beta_kl=0.0,
            reduction="token_mean",
            is_clip_max=cap_val,
        )
        loss_p.backward()
        assert abs(float(loss_p.item()) - (-1.8)) < 1e-4
        assert pol_p.grad is not None and float(pol_p.grad.abs().max().item()) == 0.0


def test_max_model_len_auto_adjust_for_long_cot_2048() -> None:
    """验证 05 脚本的 `resolve_auto_max_model_len` 在 `--max-tokens 2048` 下自动扩容至 >=4096 且覆盖长题干。"""
    spec = importlib.util.spec_from_file_location(
        "bench_05_mod", os.path.join(REPO_ROOT, "benchmarks", "05_bench_grpo_convergence.py")
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["bench_05_mod"] = mod
    spec.loader.exec_module(mod)

    # 1024 场景下若 requested=3072 已充裕，保持 3072 不变
    assert mod.resolve_auto_max_model_len(3072, 420, 1024, 1024, 256) == 3072
    # 2048 场景下即使默认 requested=3072，也自动拉升至 4096
    assert mod.resolve_auto_max_model_len(3072, 600, 2048, 2048, 256) == 4096
    # 超长题干（2100）+ 2048 + 256 = 4404 -> 向上对齐 256 倍数至 4608
    auto_big = mod.resolve_auto_max_model_len(3072, 2100, 2048, 2048, 256)
    assert auto_big >= 2100 + 2048 + 256
    assert auto_big % 256 == 0


def test_benchmark_05_ablation_arms_3arm_cpu_smoke() -> None:
    """端到端冒烟 `05_bench_grpo_convergence.py --ablation-arms bulk_sync partial_clipped_s2 partial_unclipped_s4`."""
    with tempfile.TemporaryDirectory() as tmpdir:
        proc = _run_script(
            "benchmarks/05_bench_grpo_convergence.py",
            [
                "--ablation-arms",
                "bulk_sync",
                "partial_clipped_s2",
                "partial_unclipped_s4",
                "--out-prefix",
                "05b_smoke",
                "--cpu-smoke",
                "--out-dir",
                tmpdir,
            ],
        )
        assert proc.returncode == 0, f"05b 3-arm smoke 失败:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"

        steps_csv = os.path.join(tmpdir, "05b_smoke_steps.csv")
        eval_csv = os.path.join(tmpdir, "05b_smoke_eval.csv")
        summ_json = os.path.join(tmpdir, "05b_smoke_summary.json")
        assert os.path.isfile(steps_csv)
        assert os.path.isfile(eval_csv)
        assert os.path.isfile(summ_json)
        # 确认不会覆盖默认 05_grpo_convergence_* 文件
        assert not os.path.exists(os.path.join(tmpdir, "05_grpo_convergence_summary.json"))

        with open(steps_csv, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            fields = set(reader.fieldnames or [])
            for req_col in (
                "mode",
                "scheduler",
                "configured_max_staleness",
                "configured_is_clip_max",
                "max_is_ratio",
                "p99_is_ratio",
                "is_capped_frac",
                "rollout_share_pct",
                "effective_step_speedup",
                "max_staleness",
            ):
                assert req_col in fields, f"steps.csv 缺少诊断列: {req_col}"
            rows = list(reader)

        assert len(rows) == 9  # 3 arms * 3 steps
        by_mode: dict[str, list[dict[str, str]]] = {}
        for r in rows:
            by_mode.setdefault(r["mode"], []).append(r)

        assert set(by_mode.keys()) == {"bulk_sync", "partial_clipped_s2", "partial_unclipped_s4"}
        for r in by_mode["bulk_sync"]:
            assert r["scheduler"] == "bulk_sync"
            assert int(r["configured_max_staleness"]) == 0
            assert float(r["configured_is_clip_max"]) == 2.0
            assert int(r["max_staleness"]) == 0
        for r in by_mode["partial_clipped_s2"]:
            assert r["scheduler"] == "partial_rollout"
            assert int(r["configured_max_staleness"]) == 2
            assert float(r["configured_is_clip_max"]) == 2.0
        for r in by_mode["partial_unclipped_s4"]:
            assert r["scheduler"] == "partial_rollout"
            assert int(r["configured_max_staleness"]) == 4
            assert float(r["configured_is_clip_max"]) == 0.0
            assert float(r["is_capped_frac"]) == 0.0

        for r in rows:
            assert float(r["max_is_ratio"]) > 0.0
            assert float(r["p99_is_ratio"]) > 0.0
            assert 0.0 < float(r["rollout_share_pct"]) < 100.0
            assert float(r["effective_step_speedup"]) >= 1.0

        summ = json.load(open(summ_json, encoding="utf-8"))
        assert summ["config"]["out_prefix"] == "05b_smoke"
        assert summ["config"]["ablation_arms"] == ["bulk_sync", "partial_clipped_s2", "partial_unclipped_s4"]
        assert len(summ["summaries"]) == 3
        for s in summ["summaries"]:
            assert "global_max_is_ratio" in s
            assert "mean_is_capped_frac" in s
            assert "mean_rollout_share_pct" in s
            assert "mean_effective_step_speedup" in s
            assert "rollout_speedup_vs_bulk_sync" in s


def test_benchmark_04b_capture_dual_engine_trace_mock_smoke() -> None:
    """端到端冒烟 `04b_capture_dual_engine_trace.py --mock-smoke` 验证 Kineto + 跨引擎轨道合并与时钟对齐。"""
    with tempfile.TemporaryDirectory() as tmpdir:
        out_trace = os.path.join(tmpdir, "grpo_vllm_fsdp_4p4t.trace.json.gz")
        proc = _run_script(
            "benchmarks/04b_capture_dual_engine_trace.py",
            ["--mock-smoke", "--out-trace", out_trace],
        )
        assert proc.returncode == 0, f"04b mock smoke 失败:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        assert os.path.isfile(out_trace)
        assert os.path.getsize(out_trace) > 256

        summary_path = os.path.join(tmpdir, "grpo_vllm_fsdp_4p4t_trace_summary.json")
        assert os.path.isfile(summary_path)
        summary = json.load(open(summary_path, encoding="utf-8"))
        assert summary["trace_summary"]["verified_gzip_readable"] is True
        assert summary["trace_summary"]["kineto_event_count"] > 0
        assert summary["trace_summary"]["overlay_event_count"] > 0

        with gzip.open(out_trace, "rt", encoding="utf-8") as f:
            trace = json.load(f)
        events = trace.get("traceEvents") or []
        assert len(events) == summary["trace_summary"]["total_event_count"]

        pids = {str(ev.get("pid")) for ev in events if "pid" in ev}
        for req_pid in (
            "DualEngine_Orchestrator",
            "vLLM_Rollout_GPU0",
            "vLLM_Rollout_GPU1",
            "FSDP2_Trainer_GPU0",
            "MCCL_Weight_Refit",
        ):
            assert req_pid in pids, f"合并 Trace 缺少跨引擎轨道: {req_pid} (实有: {sorted(pids)})"

        x_names = {str(ev.get("name")) for ev in events if ev.get("ph") == "X"}
        for req_span in (
            "Profiled_DualEngine_GRPO_Step",
            "Async_Rollout_Train_Overlap_Window",
            "vLLM_PartialRollout_Chunk0",
            "FSDP2_FwdBwd_VarlenHybrid",
            "CPUOffloadAdamW_Step",
            "MCCL_Recv_And_Load_Weights",
            "Bucket_00_Pack",
            "Bucket_00_PyNccl_Broadcast",
            # Kineto 原生 record_function 标记（证明 Kineto 轨道确实保留在同一文件中）
            "__disagg_grpo_clock_anchor__",
            "fsdp2_grpo_train_step",
            "cpu_offload_adamw_step",
            "mccl_refit_bucketed_total",
        ):
            assert req_span in x_names, f"合并 Trace 缺少关键事件: {req_span}"

        # 关键对齐校验：系统时间轴事件与 Kineto 原生事件必须落在同一时间窗口内（零跨纪元漂移！）
        overlay_pids = {
            "DualEngine_Orchestrator",
            "vLLM_Rollout_GPU0",
            "vLLM_Rollout_GPU1",
            "FSDP2_Trainer_GPU0",
            "MCCL_Weight_Refit",
        }
        overlay_ts = [float(ev["ts"]) for ev in events if ev.get("ph") == "X" and str(ev.get("pid")) in overlay_pids]
        kineto_ts = [
            float(ev["ts"])
            for ev in events
            if ev.get("ph") == "X" and ev.get("name") in ("fsdp2_grpo_train_step", "mccl_refit_bucketed_total")
        ]
        assert overlay_ts and kineto_ts
        drift_us = abs(min(kineto_ts) - min(overlay_ts))
        assert drift_us < 30_000_000.0, f"Kineto 与系统时间轴存在异常纪元漂移: {drift_us} us"
