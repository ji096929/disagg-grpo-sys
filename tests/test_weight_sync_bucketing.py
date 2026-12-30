# SPDX-License-Identifier: Apache-2.0
"""单元测试：分桶流式权重热同步位级零误差（MaxDiff == 0.0）、超大张量边界与编排冒烟。"""

from __future__ import annotations

import tempfile

import torch
import torch.nn as nn

from disagg_grpo.grpo_system import (
    DeviceRuntime,
    Qwen3GRPOConfig,
    Qwen3GRPOModel,
    build_grpo_topology,
    run_grpo_e2e_experiment,
)
from disagg_grpo.weight_sync import (
    CoalescedBucketedMcclWeightSync,
    DiskStagingWeightSync,
    PerTensorMcclWeightSync,
    build_coalesced_bucket_plan,
    extract_param_metas,
    pack_bucket_into_buffer,
    unpack_bucket_from_buffer,
    verify_weight_sync_exactness,
)


class _MixedDtypeBoundaryModule(nn.Module):
    """覆盖所有边界场景的混合精度测试模型：
    - 极小标量参数（2 字节 BF16）；
    - 非 16 字节整数倍长度的 FP16 / BF16 向量；
    - 精确贴合单桶上限的张量；
    - 超过单桶上限 3.4 倍的巨型参数（模拟 Qwen3-8B 1.16 GiB 词表配 256 MiB 桶）。
    """

    def __init__(self, seed: int) -> None:
        super().__init__()
        gen = torch.Generator(device="cpu")
        gen.manual_seed(seed)
        self.tiny_bf16 = nn.Parameter(torch.randn(1, generator=gen).to(torch.bfloat16))
        self.odd_fp16 = nn.Parameter(torch.randn(13, generator=gen).to(torch.float16))
        self.norm_fp32 = nn.Parameter(torch.randn(37, generator=gen, dtype=torch.float32))
        self.exact_bucket_fp32 = nn.Parameter(torch.randn(256, generator=gen, dtype=torch.float32))  # 1024 B
        self.oversized_bf16 = nn.Parameter(torch.randn(40, 44, generator=gen).to(torch.bfloat16))   # 3520 B > 1024 B
        self.tail_fp32 = nn.Parameter(torch.randn(7, 5, generator=gen, dtype=torch.float32))


def test_coalesced_bucketing_mixed_dtypes_and_oversized_tensor_exact_zero_error() -> None:
    """验证混合 dtype 与超大张量分片在多档桶上限下的打包/解包严格达到 MaxAbsDiff == 0.0。"""
    src = _MixedDtypeBoundaryModule(seed=101)

    for bucket_bytes in (256, 512, 1024, 4096):
        dst = _MixedDtypeBoundaryModule(seed=999)
        metas = extract_param_metas(src.named_parameters())
        meta_map = {m.name: m for m in metas}
        plan = build_coalesced_bucket_plan(metas, bucket_size_bytes=bucket_bytes)

        # 不变量 1：任何通信桶不得超过 bucket_size_bytes
        assert len(plan) >= 1
        for b in plan:
            assert 0 < b.used_bytes <= bucket_bytes

        # 仅分配 1 个固定上限缓冲，验证显存 O(bucket_size) 边界
        staging = torch.empty(bucket_bytes, dtype=torch.uint8)
        src_map = dict(src.named_parameters())
        dst_map = dict(dst.named_parameters())
        vllm_received: dict[str, torch.Tensor] = {}
        partial_staging: dict[str, torch.Tensor] = {}

        def _vllm_cb(items: list[tuple[str, torch.Tensor]]) -> None:
            for name, t in items:
                vllm_received[name] = t.clone()

        mat_cache: dict[str, torch.Tensor] = {}
        for bucket in plan:
            active = staging[: bucket.used_bytes]
            pack_bucket_into_buffer(bucket, src_map, active, materialized_cache=mat_cache)
            unpack_bucket_from_buffer(
                bucket=bucket,
                buffer=active,
                meta_map=meta_map,
                target_params=dst_map,
                vllm_update_fn=_vllm_cb,
                partial_staging=partial_staging,
            )

        assert not partial_staging, "解包结束后不应残留未拼装完成的超大张量分片"
        assert not mat_cache, "打包结束后不应残留未释放的缓存张量"

        # 原位模型路径严格位级零误差
        max_diff_native, exact_native = verify_weight_sync_exactness(src_map, dst_map)
        assert max_diff_native == 0.0
        assert exact_native is True

        # vLLM update_weights 回调路径同样严格位级零误差
        max_diff_vllm, exact_vllm = verify_weight_sync_exactness(src_map, vllm_received)
        assert max_diff_vllm == 0.0
        assert exact_vllm is True


def test_all_three_weight_sync_modes_zero_error() -> None:
    """验证 disk / per_tensor / bucketed 三套同步器在 Qwen3 结构上均实现 MaxAbsDiff == 0.0。"""
    cfg = Qwen3GRPOConfig(
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        vocab_size=256,
    )
    actor = Qwen3GRPOModel(cfg)
    actor.init_deterministic_weights(seed=42)
    device = torch.device("cpu")

    with tempfile.TemporaryDirectory() as tmpdir:
        synchronizers = [
            DiskStagingWeightSync(staging_dir=tmpdir),
            PerTensorMcclWeightSync(),
            CoalescedBucketedMcclWeightSync(bucket_size_mb=0.05),  # 51.2 KiB 强制触发多桶 + 词表切分
            CoalescedBucketedMcclWeightSync(bucket_size_mb=1.0),
        ]
        for syncer in synchronizers:
            rollout = Qwen3GRPOModel(cfg)
            rollout.init_deterministic_weights(seed=777)
            m = syncer.sync(actor, rollout, device=device, verify=True)
            assert m.max_abs_diff == 0.0
            assert m.bitwise_exact is True
            assert m.total_bytes > 0
            assert m.effective_bw_gbps > 0.0


def test_grpo_topology_mapping_and_e2e_smoke() -> None:
    """验证 8 卡三种编排模式拓扑亲和性与单进程 GRPO 闭环端到端冒烟。"""
    t_col = build_grpo_topology("colocated", world_size=8)
    assert t_col.rollout_ranks == tuple(range(8))
    assert t_col.train_ranks == tuple(range(8))

    t_4p4t = build_grpo_topology("disagg_4p4t", world_size=8, gpus_per_switch=4)
    assert t_4p4t.rollout_ranks == (0, 1, 2, 3)
    assert t_4p4t.train_ranks == (4, 5, 6, 7)
    assert t_4p4t.train_intra_switch_only is True
    assert t_4p4t.sync_src_rank == 4
    assert t_4p4t.sync_group_ranks == (4, 0, 1, 2, 3)

    t_6p2t = build_grpo_topology("disagg_6p2t", world_size=8, gpus_per_switch=4)
    assert t_6p2t.rollout_ranks == (0, 1, 2, 3, 4, 5)
    assert t_6p2t.train_ranks == (6, 7)
    assert t_6p2t.train_intra_switch_only is True

    # 单卡 CPU 端到端闭环冒烟（同时验证 bulk_sync 与 partial_rollout）
    small_cfg = Qwen3GRPOConfig(
        hidden_size=48, intermediate_size=96, num_hidden_layers=1,
        num_attention_heads=4, num_key_value_heads=2, head_dim=12, vocab_size=128,
    )
    rt = DeviceRuntime("cpu")
    for sched in ("bulk_sync", "partial_rollout"):
        reps = run_grpo_e2e_experiment(
            mode="colocated",
            scheduler_mode=sched,
            pack_strategy="lpt_l2",
            cfg=small_cfg,
            runtime=rt,
            rank=0,
            world_size=1,
            device=torch.device("cpu"),
            steps=2,
            prompts_per_step=2,
            group_size=4,
            min_cot_len=12,
            max_cot_len=48,
            partial_step_budget=20,
            activation_checkpointing=False,
        )
        assert len(reps) == 2
        assert all(r.generated_tokens > 0 and r.total_step_ms > 0 for r in reps)
