# SPDX-License-Identifier: Apache-2.0
"""Phase 4 升级单元测试：Roofline Hybrid Cost、Countdown-4/MATH-500 校验、vLLM Refit 桶与脚本冒烟。"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile

import torch
import torch.nn as nn

from disagg_grpo.grpo_system import Qwen3GRPOConfig, Qwen3GRPOModel
from disagg_grpo.reward_verifier import (
    CountdownDataset,
    CountdownVerifier,
    Math500Dataset,
    Math500Problem,
    Math500Verifier,
)
from disagg_grpo.varlen_packer import (
    SequenceItem,
    assign_sequences_to_ranks,
    calibrate_hybrid_cost_weights,
    compute_balance_metrics,
    compute_grpo_loss_packed,
    compute_hybrid_cost_metrics,
    pack_sequences,
)
from disagg_grpo.vllm_refit_worker import (
    DisaggGrpoVllmWorkerExtension,
    compare_canonical_digests,
    compute_canonical_weight_digest,
    local_to_hf_param_name,
    pack_state_dict_to_buckets,
    unpack_bucket_to_named_tensors,
)


REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def _make_seq_items(lengths: list[int], vocab_size: int = 256, seed: int = 11) -> list[SequenceItem]:
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    items: list[SequenceItem] = []
    for idx, total_len in enumerate(lengths):
        p_len = max(4, min(64, total_len // 4))
        r_len = total_len - p_len
        ids = torch.randint(1, vocab_size, (total_len,), generator=gen, dtype=torch.long)
        old_lp = -torch.rand(r_len, generator=gen) - 0.1
        ref_lp = old_lp + 0.02 * torch.randn(r_len, generator=gen)
        items.append(
            SequenceItem(
                sample_id=idx,
                group_id=idx // 4,
                input_ids=ids,
                prompt_len=p_len,
                response_len=r_len,
                advantage=1.0 if (idx % 2 == 0) else -1.0,
                old_log_probs=old_lp,
                ref_log_probs=ref_lp,
            )
        )
    return items


# ---------------------------------------------------------------------------
# 1. Roofline Hybrid Cost 标定、单调性与跨区间优势检验
# ---------------------------------------------------------------------------


def test_hybrid_cost_calibration_exact_flops_and_monotonicity() -> None:
    """验证 `calibrate_hybrid_cost_weights` 严格吻合第一性原理 FLOPs 公式并满足单调性。"""
    # Qwen3-8B: H=4096, I=12288, Nh=32, Nkv=8, dh=128
    alpha, beta = calibrate_hybrid_cost_weights(
        hidden_size=4096,
        intermediate_size=12288,
        num_heads=32,
        num_kv_heads=8,
        head_dim=128,
        include_backward=True,
        activation_checkpointing=False,
        causal=True,
        attn_roofline_factor=1.0,
    )
    h, inter, h_q, h_kv = 4096.0, 12288.0, 32.0 * 128.0, 8.0 * 128.0
    expected_alpha = 3.0 * 2.0 * (2.0 * h * h_q + 2.0 * h * h_kv + 3.0 * h * inter)
    expected_beta = 3.5 * 4.0 * h_q * 0.5
    assert abs(alpha - expected_alpha) / expected_alpha < 1e-12
    assert abs(beta - expected_beta) / expected_beta < 1e-12

    # 单调性 1：增大 MLP intermediate_size -> alpha 严格增大、beta 不变 -> beta/alpha 严格下降
    a_big_mlp, b_big_mlp = calibrate_hybrid_cost_weights(4096, 24576, 32, 8, 128)
    assert a_big_mlp > alpha
    assert b_big_mlp == beta
    assert (b_big_mlp / a_big_mlp) < (beta / alpha)

    # 单调性 2：增大 attn_roofline_factor -> beta/alpha 严格线性放大
    a_rf, b_rf = calibrate_hybrid_cost_weights(4096, 12288, 32, 8, 128, attn_roofline_factor=4.0)
    assert a_rf == alpha
    assert abs(b_rf - 4.0 * beta) < 1e-9
    assert (b_rf / a_rf) > (beta / alpha)


def test_hybrid_cost_beats_greedy_on_long_skew_and_beats_lpt_l2_on_short_skew() -> None:
    """验证混合代价装箱在超长偏斜批次优于 `greedy_tokens`，在短序列线性主导批次优于纯 `lpt_l2`。"""
    # 场景 A（长序列偏斜，注意力占显著比例）：设 alpha=4000, beta=1（临界点 L*=4000）
    # 1 条 8192 + 24 条 1024 分配到 2 卡：
    # - greedy_tokens 把 8192 + 8*1024 放同一卡（141.0M）；
    # - lpt_l2 因 24*1024^2 < 8192^2 把全部 24 条 1024 塞给另一卡（123.5M）；
    # - hybrid_cost 精确均衡 alpha*L + beta*L^2（max=113.2M），同时严格击败两者！
    long_items = _make_seq_items([8192] + [1024] * 24, seed=101)
    alpha_long, beta_long = 4000.0, 1.0
    a_greedy = assign_sequences_to_ranks(long_items, num_ranks=2, strategy="greedy_tokens")
    a_l2 = assign_sequences_to_ranks(long_items, num_ranks=2, strategy="lpt_l2")
    a_hyb = assign_sequences_to_ranks(
        long_items, num_ranks=2, strategy="hybrid_cost", alpha=alpha_long, beta=beta_long
    )

    m_greedy_long = compute_hybrid_cost_metrics(a_greedy, alpha_long, beta_long)
    m_l2_long = compute_hybrid_cost_metrics(a_l2, alpha_long, beta_long)
    m_hyb_long = compute_hybrid_cost_metrics(a_hyb, alpha_long, beta_long)
    assert m_hyb_long["max_rank_hybrid_cost"] < m_greedy_long["max_rank_hybrid_cost"]
    assert m_hyb_long["max_rank_hybrid_cost"] < m_l2_long["max_rank_hybrid_cost"]

    # 场景 B（短中序列线性主导，Qwen3-8B 解析权重下 alpha/beta ≈ 40375 >> L）：
    # 1 条 1024 + 16 条 256 分配到 2 卡：纯 lpt_l2 会把 1024 独自放一卡造成 4x token 倾斜，
    # 而 hybrid_cost 同时最小化真实线性+二次总开销，显著优于纯 lpt_l2！
    short_items = _make_seq_items([1024] + [256] * 16, seed=202)
    alpha_q3, beta_q3 = calibrate_hybrid_cost_weights(4096, 12288, 32, 8, 128)
    s_l2 = assign_sequences_to_ranks(short_items, num_ranks=2, strategy="lpt_l2")
    s_hyb = assign_sequences_to_ranks(
        short_items, num_ranks=2, strategy="hybrid_cost", alpha=alpha_q3, beta=beta_q3
    )
    m_l2_short = compute_hybrid_cost_metrics(s_l2, alpha_q3, beta_q3)
    m_hyb_short = compute_hybrid_cost_metrics(s_hyb, alpha_q3, beta_q3)
    b_l2_short = compute_balance_metrics(s_l2, "lpt_l2")
    b_hyb_short = compute_balance_metrics(s_hyb, "hybrid_cost")
    assert m_hyb_short["max_rank_hybrid_cost"] < m_l2_short["max_rank_hybrid_cost"]
    assert b_hyb_short.token_imbalance_ratio < b_l2_short.token_imbalance_ratio


def test_off_policy_is_clip_bounds_negative_advantage_gradient() -> None:
    """验证 Off-Policy IS 上界截断 `is_clip_max` 能有效压制负优势离策略高 ratio 梯度尖峰。"""
    items = _make_seq_items([24, 24], seed=5)
    # 构造负优势 + 极大离策略对数概率差（ratio = exp(4) ≈ 54.6）
    for it in items:
        it.advantage = -2.0
        it.old_log_probs = torch.full((it.response_len,), -6.0)
        it.ref_log_probs = torch.full((it.response_len,), -2.0)
    packed = pack_sequences(items)

    pol_unbounded = torch.full((packed.input_ids.numel(),), -2.0, requires_grad=True)
    loss_no_cap, _ = compute_grpo_loss_packed(pol_unbounded, packed, beta_kl=0.0, is_clip_max=None)
    loss_no_cap.backward()

    pol_capped = torch.full((packed.input_ids.numel(),), -2.0, requires_grad=True)
    loss_capped, stats_capped = compute_grpo_loss_packed(pol_capped, packed, beta_kl=0.0, is_clip_max=2.0)
    loss_capped.backward()

    assert float(loss_capped.item()) < float(loss_no_cap.item()) * 0.1
    assert float(pol_capped.grad.abs().max().item()) == 0.0  # 被 is_clip_max 截断处梯度安全归零
    assert stats_capped["clip_fraction"] == 1.0


# ---------------------------------------------------------------------------
# 2. Countdown-4 数据集与安全校验器 + MATH-500 校验与分层划分
# ---------------------------------------------------------------------------


def test_countdown_dataset_solvability_disjointness_and_verifier_safety() -> None:
    """验证 CountdownDataset 100% 可解、train/eval 严格零重叠，及 AST 安全校验器所有边界。"""
    ds = CountdownDataset.generate(num_train=60, num_eval=20, seed=42)
    assert len(ds.train) == 60
    assert len(ds.eval) == 20

    train_keys = {p.canonical_key for p in ds.train}
    eval_keys = {p.canonical_key for p in ds.eval}
    assert len(train_keys & eval_keys) == 0, "train 与 eval 之间存在重叠题目！"

    v = CountdownVerifier(accuracy_weight=1.0, format_weight=0.1, require_all_numbers=True)
    for prob in ds.train[:20] + ds.eval:
        sc = v.score_problem(f"<think>ok</think><answer>{prob.reference_solution}</answer>", prob)
        assert sc.is_correct is True
        assert sc.accuracy_reward == 1.0
        assert sc.format_reward == 1.0
        assert abs(sc.total_reward - 1.1) < 1e-9

    # 精确多集校验：重复使用数字必须被拒绝
    bad_reuse = v.score_one("<answer>6 + 6 + 6 + 6</answer>", numbers=(6, 4, 3, 2), target=24)
    assert bad_reuse.is_correct is False
    assert bad_reuse.format_reward == 1.0
    assert abs(bad_reuse.total_reward - 0.1) < 1e-9

    # 等号后缀兼容："<answer>(8 + 4) * (3 - 1) = 24</answer>"
    eq_valid = v.score_one("<answer>(8 + 4) * (3 - 1) = 24</answer>", numbers=(8, 4, 3, 1), target=24)
    assert eq_valid.is_correct is True

    # 除零安全返回 0 分不抛异常
    div0 = v.score_one("<answer>(8 / (4 - 4)) + 3 + 1</answer>", numbers=(8, 4, 4, 3, 1), target=24)
    assert div0.is_correct is False

    # AST 安全拦截：代码注入、幂运算 DoS、布尔值欺骗一律拒绝
    for malicious in (
        "<answer>__import__('os').system('echo pwn')</answer>",
        "<answer>9 ** 9 ** 9</answer>",
        "<answer>True + True + 22</answer>",
        "<answer>(lambda: 24)()</answer>",
    ):
        r = v.score_one(malicious, numbers=(1, 2, 3, 4), target=24)
        assert r.is_correct is False


def test_math500_verifier_balanced_boxed_and_stratified_split() -> None:
    """验证 Math500Verifier 嵌套 \\boxed{\\frac{1}{2}} 解析规范化及分层零重叠切分。"""
    v = Math500Verifier(accuracy_weight=1.0, format_weight=0.1)

    cases = [
        (r"Therefore, the probability is \boxed{\frac{1}{2}}.", r"\frac{1}{2}", True),
        (r"Simplifying gives \boxed{\dfrac{2}{4}}.", "0.5", True),
        (r"Thus \boxed{\frac12}.", r"\frac{1}{2}", True),
        (r"So \boxed{\frac{\sqrt{2}}{2}}.", r"\frac{\sqrt{2}}{2}", True),
        (r"Answer: \boxed{x = 42}.", "42", True),
        (r"Answer: \boxed{45^\circ}.", "45", True),
        (r"Wrong result \boxed{\frac{1}{3}}.", r"\frac{1}{2}", False),
    ]
    for comp, gold, expected in cases:
        sc = v.score_one(comp, gold)
        assert sc.is_correct is expected, f"用例失败: {comp!r} vs {gold!r} -> {sc}"
        assert sc.format_reward == 1.0

    # 用临时 100 题 JSONL 验证 Math500Dataset.load_train_eval_split 分层零重叠与 Level 3-5 过滤
    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "math_test.jsonl")
        with open(path, "w", encoding="utf-8") as f:
            for i in range(100):
                lvl = (i % 5) + 1
                row = {
                    "unique_id": f"m_{i:03d}",
                    "problem": f"Compute {i} + 1.",
                    "answer": str(i + 1),
                    "solution": "",
                    "subject": "Algebra" if i % 2 == 0 else "Geometry",
                    "level": lvl,
                }
                f.write(json.dumps(row) + "\n")

        tr, ev, meta = Math500Dataset.load_train_eval_split(
            train_jsonl_path=os.path.join(tmpdir, "nonexistent_train.jsonl"),
            eval_jsonl_path=path,
            train_size=70,
            eval_size=30,
            train_min_level=3,
            seed=2026,
        )
        tr_ids = {p.unique_id for p in tr}
        ev_ids = {p.unique_id for p in ev}
        assert len(tr_ids & ev_ids) == 0
        assert len(ev) == 30
        assert all(p.level >= 3 for p in tr)
        assert meta["split_source"] == "math500_stratified"


# ---------------------------------------------------------------------------
# 3. vLLM Refit 桶打包/解包零误差、融合参数规范指纹与属性零冲突检查
# ---------------------------------------------------------------------------


def test_vllm_refit_bucket_roundtrip_exact_zero_error_and_worker_collision_check() -> None:
    """验证 `pack_state_dict_to_buckets` / `unpack_bucket_to_named_tensors` 位级零误差与扩展类属性零冲突。"""
    cfg = Qwen3GRPOConfig(
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        vocab_size=256,
    )
    model = Qwen3GRPOModel(cfg)
    model.init_deterministic_weights(seed=99)
    hf_named = [(local_to_hf_param_name(n), p.detach().to(torch.bfloat16)) for n, p in model.named_parameters()]

    # 用极小桶上限（0.02 MiB ≈ 20 KiB）强制触发 embed_tokens / lm_head 超大张量多分片！
    buckets = pack_state_dict_to_buckets(hf_named, bucket_mb=0.02)
    assert len(buckets) > 4
    assert any(len(spec) == 7 for _, specs, _ in buckets for spec in specs), "应触发超大张量 7 元组分片"

    partial_staging: dict[str, torch.Tensor] = {}
    rebuilt: dict[str, torch.Tensor] = {}
    for buf, specs, _ in buckets:
        assert int(buf.numel()) * buf.element_size() <= int(0.02 * 1024 * 1024) + 64
        for name, t in unpack_bucket_to_named_tensors(buf, specs, partial_staging=partial_staging):
            rebuilt[name] = t.clone()

    assert not partial_staging, "解包后不应残留未完成的分片缓存"
    src_map = dict(hf_named)
    assert set(rebuilt.keys()) == set(src_map.keys())
    for name, orig in src_map.items():
        diff = float((orig.float() - rebuilt[name].float()).abs().max().item())
        assert diff == 0.0, f"参数 {name} 还原误差非零: {diff}"
        assert torch.equal(orig.view(torch.uint8), rebuilt[name].view(torch.uint8))

    # 验证融合参数（模拟 vLLM 内部 qkv_proj / gate_up_proj）解融合后与原始 Actor 规范指纹完全一致！
    vllm_fused: list[tuple[str, torch.Tensor]] = []
    for l_idx in range(cfg.num_hidden_layers):
        p = f"model.layers.{l_idx}"
        qkv = torch.cat(
            [
                src_map[f"{p}.self_attn.q_proj.weight"],
                src_map[f"{p}.self_attn.k_proj.weight"],
                src_map[f"{p}.self_attn.v_proj.weight"],
            ],
            dim=0,
        )
        gu = torch.cat(
            [src_map[f"{p}.mlp.gate_proj.weight"], src_map[f"{p}.mlp.up_proj.weight"]],
            dim=0,
        )
        vllm_fused.append((f"{p}.self_attn.qkv_proj.weight", qkv))
        vllm_fused.append((f"{p}.mlp.gate_up_proj.weight", gu))
    skip_suffixes = (
        ".self_attn.q_proj.weight",
        ".self_attn.k_proj.weight",
        ".self_attn.v_proj.weight",
        ".mlp.gate_proj.weight",
        ".mlp.up_proj.weight",
    )
    for name, t in hf_named:
        if not name.endswith(skip_suffixes):
            vllm_fused.append((name, t))

    d_actor = compute_canonical_weight_digest(hf_named, num_heads=4, num_kv_heads=2, head_dim=16)
    d_vllm = compute_canonical_weight_digest(vllm_fused, num_heads=4, num_kv_heads=2, head_dim=16)
    cmp = compare_canonical_digests(d_actor, d_vllm)
    assert cmp["bitwise_exact"] is True
    assert cmp["max_abs_diff"] == 0.0
    assert cmp["actor_num_params"] == cmp["vllm_num_params"]

    # 扩展类命名防碰撞检查：所有非魔术成员必须带 grpo_ / _grpo_ 前缀，且不得覆写 __init__
    assert "__init__" not in DisaggGrpoVllmWorkerExtension.__dict__
    forbidden_worker_attrs = {
        "device", "rank", "local_rank", "model_runner", "load_model", "reload_weights",
        "execute_model", "init_device", "initialize_cache", "sleep", "wake_up",
    }
    ext_attrs = {k for k in DisaggGrpoVllmWorkerExtension.__dict__ if not (k.startswith("__") and k.endswith("__"))}
    assert len(ext_attrs & forbidden_worker_attrs) == 0
    for attr in ext_attrs:
        assert attr.startswith("grpo_") or attr.startswith("_grpo_"), f"非 grpo_ 前缀成员可能与 vLLM Worker 冲突: {attr}"


# ---------------------------------------------------------------------------
# 4. 本地 CPU 端到端冒烟验证（02b / 04 / 05）
# ---------------------------------------------------------------------------


def _run_script(script_rel: str, extra_args: list[str]) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    src_dir = os.path.join(REPO_ROOT, "src")
    env["PYTHONPATH"] = src_dir + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    cmd = [sys.executable, os.path.join(REPO_ROOT, script_rel)] + extra_args
    return subprocess.run(cmd, cwd=REPO_ROOT, env=env, capture_output=True, text=True, timeout=180)


def test_benchmark_02b_cpu_smoke() -> None:
    """端到端冒烟 `02b_bench_varlen_crossover_8k.py --cpu-smoke` 并检查 JSON/CSV 与梯度等价性。"""
    with tempfile.TemporaryDirectory() as tmpdir:
        out_json = os.path.join(tmpdir, "02b_smoke.json")
        proc = _run_script(
            "benchmarks/02b_bench_varlen_crossover_8k.py",
            ["--cpu-smoke", "--regimes", "short_128_1024", "ultralong_1024_8192", "--out-json", out_json],
        )
        assert proc.returncode == 0, f"02b smoke 失败:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        assert os.path.isfile(out_json)
        assert os.path.isfile(out_json[:-5] + ".csv")
        data = json.load(open(out_json, encoding="utf-8"))
        eq = data["grad_equivalence_fp32_hybrid_vs_padded"]
        assert eq["loss_abs_diff"] < 1e-6
        assert eq["max_grad_abs_diff"] < 1e-6
        assert len(data["empirical_crossover_analysis"]["per_regime"]) == 2


def test_benchmark_04_mock_smoke() -> None:
    """端到端冒烟 `04_bench_vllm_fsdp_disagg.py --mock-smoke` 验证跨引擎防空转热同步与位级零误差。"""
    with tempfile.TemporaryDirectory() as tmpdir:
        out_json = os.path.join(tmpdir, "04_smoke.json")
        proc = _run_script(
            "benchmarks/04_bench_vllm_fsdp_disagg.py",
            ["--mock-smoke", "--out-json", out_json],
        )
        assert proc.returncode == 0, f"04 mock smoke 失败:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        assert os.path.isfile(out_json)
        assert os.path.isfile(out_json[:-5] + ".csv")
        reports = json.load(open(out_json, encoding="utf-8"))
        assert len(reports) == 1
        for r in reports[0]["refit_results"]:
            audit = r["audit"]
            assert audit["pre_refit_actor_vs_vllm_max_diff"] > 0.0
            assert audit["post_refit_actor_vs_vllm_max_diff"] == 0.0
            assert audit["all_workers_bitwise_exact"] is True
            assert audit["all_workers_weights_mutated_from_pre"] is True


def test_benchmark_05_cpu_smoke() -> None:
    """端到端冒烟 `05_bench_grpo_convergence.py --cpu-smoke`（默认真实 `--task math` 路径）。"""
    with tempfile.TemporaryDirectory() as tmpdir:
        proc = _run_script(
            "benchmarks/05_bench_grpo_convergence.py",
            ["--cpu-smoke", "--out-dir", tmpdir],
        )
        assert proc.returncode == 0, f"05 cpu smoke 失败:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        assert os.path.isfile(os.path.join(tmpdir, "05_grpo_convergence_steps.csv"))
        assert os.path.isfile(os.path.join(tmpdir, "05_grpo_convergence_eval.csv"))
        summ_path = os.path.join(tmpdir, "05_grpo_convergence_summary.json")
        assert os.path.isfile(summ_path)
        summ = json.load(open(summ_path, encoding="utf-8"))
        assert summ["config"]["task"] == "math"
        assert len(summ["summaries"]) == 2
        assert {s["mode"] for s in summ["summaries"]} == {"bulk_sync", "partial_rollout"}
