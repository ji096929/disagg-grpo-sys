# SPDX-License-Identifier: Apache-2.0
"""痛点 2 治理：跨进程 FSDP2 Actor -> Rollout 引擎分桶流式 MCCL 权重热同步。

提供三组严格受控对照实现：
1. `disk`（磁盘中转基线）：Actor 全参聚合后落盘（如 `/dev/shm`），屏障同步后再由 Rollout 引擎读盘加载。
2. `per_tensor`（逐张量朴素广播）：遍历近 400 个模型参数逐一调用 `dist.broadcast`，暴露高频小消息启动开销。
3. `bucketed`（固定 256–512 MiB Coalesced Bucketed MCCL Broadcast）：
   - 按 16 字节对齐将任意混合 dtype 参数（BF16/FP16/FP32 等）无损视图打包至固定大小连续 `uint8` 显存桶；
   - 自动处理超过单桶上限的超大参数（如 Qwen3-8B `embed_tokens` / `lm_head`，单张量约 1.16 GiB > 256 MiB），
     沿字节流分片流式广播与原位解包，确保峰值暂存显存严格受控于 `O(bucket_size_mb)`；
   - 完整支持 FSDP2 `DTensor` 协同聚合（非源训练卡按完全一致的参数序协同调用 `full_tensor()` 后即时释放，
     既无集合通信死锁，也避免整模型 16 GB 全参同时滞留显存）；
   - 同时兼容原生 MUSA/PyTorch Rollout `nn.Module` 原位覆写与 vLLM Worker `update_weights` 回调接口；
   - 内置同步后全参数 `MaxAbsDiff == 0.0` 与逐字节 SHA-256 指纹严格校验。
"""

from __future__ import annotations

import hashlib
import os
import tempfile
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import torch
import torch.distributed as dist
import torch.nn as nn

try:
    from torch.distributed.tensor import DTensor
except ImportError:  # pragma: no cover
    DTensor = None  # type: ignore[assignment]


ALIGN_BYTES = 16


def _align_up(n: int, align: int = ALIGN_BYTES) -> int:
    return ((n + align - 1) // align) * align


@dataclass(frozen=True)
class ParamMeta:
    """单个同步参数的静态元信息（发送与接收双方顺序完全一致）。"""

    name: str
    shape: tuple[int, ...]
    dtype: torch.dtype
    numel: int
    element_size: int
    nbytes: int


@dataclass(frozen=True)
class BucketSliceSpec:
    """描述某个参数（或超大参数的字节分片）在某个通信桶中的精确位置。"""

    param_name: str
    param_byte_start: int
    param_byte_end: int
    bucket_byte_offset: int
    is_partial: bool
    is_final_slice: bool

    @property
    def slice_nbytes(self) -> int:
        return self.param_byte_end - self.param_byte_start


@dataclass(frozen=True)
class BucketPlanEntry:
    """单个固定上限通信桶的打包布局。"""

    bucket_idx: int
    used_bytes: int
    slices: tuple[BucketSliceSpec, ...]


@dataclass
class WeightSyncMetrics:
    """单次权重热同步的真实物理性能与零误差审计报告。"""

    mode: str
    bucket_size_mb: float
    num_params: int
    num_buckets: int
    total_bytes: int
    total_gb: float
    pack_ms: float
    comm_or_io_ms: float
    unpack_ms: float
    total_sync_ms: float
    effective_bw_gbps: float
    peak_staging_mb: float
    max_abs_diff: float
    bitwise_exact: bool


def extract_param_metas(named_params: Iterable[tuple[str, torch.Tensor]]) -> list[ParamMeta]:
    """从模型参数迭代器提取确定性元信息列表。"""
    metas: list[ParamMeta] = []
    for name, p in named_params:
        shape = tuple(int(d) for d in p.shape)
        numel = int(p.numel())
        elem_size = int(p.element_size())
        metas.append(
            ParamMeta(
                name=name,
                shape=shape,
                dtype=p.dtype,
                numel=numel,
                element_size=elem_size,
                nbytes=numel * elem_size,
            )
        )
    return metas


def build_coalesced_bucket_plan(
    metas: Sequence[ParamMeta],
    bucket_size_bytes: int,
    align_bytes: int = ALIGN_BYTES,
) -> list[BucketPlanEntry]:
    """构建确定性分桶规划，严格保证任意单桶占用 `<= bucket_size_bytes`。

    当单个参数字节数超过 `bucket_size_bytes`（例如 1.16 GiB 的词表权重配 256 MiB 桶）时，
    自动将其切分为多个连续字节分片，在独立桶中流式传输并原位还原。
    """
    if bucket_size_bytes < align_bytes:
        raise ValueError(f"bucket_size_bytes ({bucket_size_bytes}) 不能小于对齐字节数 {align_bytes}")

    plan: list[BucketPlanEntry] = []
    cur_slices: list[BucketSliceSpec] = []
    cur_offset = 0

    def _flush() -> None:
        nonlocal cur_slices, cur_offset
        if cur_slices:
            plan.append(
                BucketPlanEntry(
                    bucket_idx=len(plan),
                    used_bytes=cur_offset,
                    slices=tuple(cur_slices),
                )
            )
            cur_slices = []
            cur_offset = 0

    for meta in metas:
        if meta.nbytes == 0:
            continue

        # 情况 A：超大参数（单张量 > bucket_size_bytes），切分为连续字节分片流式发送
        if meta.nbytes > bucket_size_bytes:
            _flush()
            byte_pos = 0
            while byte_pos < meta.nbytes:
                chunk_bytes = min(bucket_size_bytes, meta.nbytes - byte_pos)
                byte_end = byte_pos + chunk_bytes
                is_final = byte_end >= meta.nbytes
                plan.append(
                    BucketPlanEntry(
                        bucket_idx=len(plan),
                        used_bytes=chunk_bytes,
                        slices=(
                            BucketSliceSpec(
                                param_name=meta.name,
                                param_byte_start=byte_pos,
                                param_byte_end=byte_end,
                                bucket_byte_offset=0,
                                is_partial=True,
                                is_final_slice=is_final,
                            ),
                        ),
                    )
                )
                byte_pos = byte_end
            continue

        # 情况 B：常规参数，按 16B 对齐装箱至当前桶；放不下则先 flush 再开新桶
        aligned_off = _align_up(cur_offset, align_bytes)
        if cur_slices and aligned_off + meta.nbytes > bucket_size_bytes:
            _flush()
            aligned_off = 0

        cur_slices.append(
            BucketSliceSpec(
                param_name=meta.name,
                param_byte_start=0,
                param_byte_end=meta.nbytes,
                bucket_byte_offset=aligned_off,
                is_partial=False,
                is_final_slice=True,
            )
        )
        cur_offset = aligned_off + meta.nbytes

    _flush()
    return plan


def tensor_to_flat_uint8(t: torch.Tensor) -> torch.Tensor:
    """将任意维度、任意 dtype 的张量转为 1D 连续 `uint8` 字节视图（无精度损失）。"""
    return t.detach().contiguous().view(-1).view(torch.uint8)


def materialize_full_tensor(param: torch.Tensor) -> torch.Tensor:
    """若参数为 FSDP2 `DTensor`，则在对应进程组内聚合为完整张量；否则直接返回 detach 视图。"""
    if DTensor is not None and isinstance(param, DTensor):
        return param.full_tensor().detach()
    return param.detach()


def pack_bucket_into_buffer(
    bucket: BucketPlanEntry,
    param_lookup: dict[str, torch.Tensor],
    buffer: torch.Tensor,
    materialized_cache: dict[str, torch.Tensor] | None = None,
    digest_hasher: Any | None = None,
    checksum_acc: list[float] | None = None,
) -> torch.Tensor:
    """将 `bucket` 对应的参数字节片段打包进预分配的 `uint8` 缓冲 `buffer`。"""
    if buffer.dtype != torch.uint8 or buffer.ndim != 1:
        raise ValueError("buffer 必须是一维 uint8 张量")
    if int(buffer.numel()) < bucket.used_bytes:
        raise ValueError(f"buffer 容量 ({buffer.numel()}) 小于桶所需字节 ({bucket.used_bytes})")

    cache = materialized_cache if materialized_cache is not None else {}

    for sl in bucket.slices:
        if sl.param_name in cache:
            full_t = cache[sl.param_name]
        else:
            full_t = materialize_full_tensor(param_lookup[sl.param_name])
            if sl.is_partial and not sl.is_final_slice:
                cache[sl.param_name] = full_t
            if digest_hasher is not None:
                raw_cpu = tensor_to_flat_uint8(full_t).cpu()
                digest_hasher.update(sl.param_name.encode("utf-8"))
                digest_hasher.update(raw_cpu.numpy().tobytes())
            if checksum_acc is not None:
                checksum_acc[0] += float(full_t.float().sum().item())

        raw_bytes = tensor_to_flat_uint8(full_t)
        src_slice = raw_bytes[sl.param_byte_start : sl.param_byte_end]
        dst_slice = buffer[sl.bucket_byte_offset : sl.bucket_byte_offset + sl.slice_nbytes]
        dst_slice.copy_(src_slice, non_blocking=False)

        if sl.is_final_slice:
            cache.pop(sl.param_name, None)

    return buffer[: bucket.used_bytes]


def unpack_bucket_from_buffer(
    bucket: BucketPlanEntry,
    buffer: torch.Tensor,
    meta_map: dict[str, ParamMeta],
    target_params: dict[str, torch.Tensor] | None = None,
    vllm_update_fn: Callable[[Sequence[tuple[str, torch.Tensor]]], None] | None = None,
    partial_staging: dict[str, torch.Tensor] | None = None,
) -> None:
    """从 `uint8` 通信桶无损解包至目标 Rollout 模型参数或 vLLM Worker `update_weights` 回调。"""
    if partial_staging is None:
        partial_staging = {}

    vllm_batch: list[tuple[str, torch.Tensor]] = []
    for sl in bucket.slices:
        meta = meta_map[sl.param_name]
        src_bytes = buffer[sl.bucket_byte_offset : sl.bucket_byte_offset + sl.slice_nbytes]

        # 路径 1：直接原位覆写原生 PyTorch/MUSA 模型参数
        if target_params is not None and sl.param_name in target_params:
            dst_param = target_params[sl.param_name]
            with torch.no_grad():
                if dst_param.is_contiguous():
                    dst_u8 = dst_param.data.view(-1).view(torch.uint8)
                    dst_u8[sl.param_byte_start : sl.param_byte_end].copy_(src_bytes, non_blocking=False)
                else:
                    if sl.is_partial:
                        buf = partial_staging.get(sl.param_name)
                        if buf is None:
                            buf = torch.empty(meta.nbytes, dtype=torch.uint8, device=dst_param.device)
                            partial_staging[sl.param_name] = buf
                        buf[sl.param_byte_start : sl.param_byte_end].copy_(src_bytes)
                        if sl.is_final_slice:
                            rebuilt = buf.view(meta.dtype).view(meta.shape)
                            dst_param.data.copy_(rebuilt)
                            partial_staging.pop(sl.param_name, None)
                    else:
                        rebuilt = src_bytes.contiguous().view(meta.dtype).view(meta.shape)
                        dst_param.data.copy_(rebuilt)

        # 路径 2：回调 vLLM Worker `update_weights`
        if vllm_update_fn is not None:
            if sl.is_partial:
                buf = partial_staging.get(sl.param_name)
                if buf is None:
                    buf = torch.empty(meta.nbytes, dtype=torch.uint8, device=buffer.device)
                    partial_staging[sl.param_name] = buf
                buf[sl.param_byte_start : sl.param_byte_end].copy_(src_bytes)
                if sl.is_final_slice:
                    rebuilt = buf.view(meta.dtype).view(meta.shape)
                    vllm_batch.append((sl.param_name, rebuilt))
                    partial_staging.pop(sl.param_name, None)
            else:
                rebuilt = src_bytes.contiguous().view(meta.dtype).view(meta.shape)
                vllm_batch.append((sl.param_name, rebuilt))

    if vllm_update_fn is not None and vllm_batch:
        vllm_update_fn(vllm_batch)


def compute_weights_byte_digest(named_params: Iterable[tuple[str, torch.Tensor]]) -> tuple[str, float]:
    """计算全参数逐字节 SHA-256 指纹与 FP64 校验和（用于跨进程零误差审计）。"""
    h = hashlib.sha256()
    checksum = 0.0
    for name, p in named_params:
        full_t = materialize_full_tensor(p)
        cpu_u8 = tensor_to_flat_uint8(full_t).cpu()
        h.update(name.encode("utf-8"))
        h.update(cpu_u8.numpy().tobytes())
        checksum += float(full_t.float().sum().item())
    return h.hexdigest(), checksum


def verify_weight_sync_exactness(
    src_params: dict[str, torch.Tensor],
    dst_params: dict[str, torch.Tensor],
) -> tuple[float, bool]:
    """本地或同进程全参数逐元素比对，返回 `(max_abs_diff, bitwise_exact)`。"""
    if set(src_params.keys()) != set(dst_params.keys()):
        raise ValueError("同步前后参数键集合不一致")

    max_abs_diff = 0.0
    bitwise_exact = True
    for name in sorted(src_params.keys()):
        a = materialize_full_tensor(src_params[name]).to("cpu")
        b = materialize_full_tensor(dst_params[name]).to("cpu")
        if a.shape != b.shape or a.dtype != b.dtype:
            return float("inf"), False
        if not torch.equal(tensor_to_flat_uint8(a), tensor_to_flat_uint8(b)):
            bitwise_exact = False
        diff = float((a.float() - b.float()).abs().max().item()) if a.numel() > 0 else 0.0
        if diff > max_abs_diff:
            max_abs_diff = diff
    return max_abs_diff, bitwise_exact


def _sync_device(device: torch.device) -> None:
    if device.type == "musa" and hasattr(torch, "musa"):
        torch.musa.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


def _compare_distributed_digests(
    my_digest_hex: str,
    my_checksum: float,
    src_rank: int,
    sync_group: Any,
    device: torch.device,
) -> tuple[float, bool]:
    """在 `sync_group` 内比对源卡与全部接收卡的全参字节 SHA-256 指纹与校验和。"""
    if not dist.is_initialized():
        return 0.0, True

    digest_bytes = torch.tensor(list(bytes.fromhex(my_digest_hex)), dtype=torch.uint8, device=device)
    src_digest_bytes = digest_bytes.clone()
    dist.broadcast(src_digest_bytes, src=src_rank, group=sync_group)

    src_sum_t = torch.tensor([my_checksum], dtype=torch.float64, device=device)
    dist.broadcast(src_sum_t, src=src_rank, group=sync_group)

    local_bitwise = bool(torch.equal(digest_bytes, src_digest_bytes))
    local_diff = 0.0 if local_bitwise else max(abs(my_checksum - float(src_sum_t.item())), 1e-12)

    exact_flag = torch.tensor([1 if local_bitwise else 0], dtype=torch.int32, device=device)
    # MTT S4000 MCCL 在 float64 ReduceOp.MAX 上存在返回 1.000 的已知缺陷，归约最大值统一使用 float32
    diff_t = torch.tensor([local_diff], dtype=torch.float32, device=device)
    dist.all_reduce(exact_flag, op=dist.ReduceOp.MIN, group=sync_group)
    dist.all_reduce(diff_t, op=dist.ReduceOp.MAX, group=sync_group)
    return float(diff_t.item()), bool(exact_flag.item() == 1)


class BaseWeightSynchronizer:
    """权重热同步统一基类。"""

    mode_name: str = "base"

    def sync(
        self,
        actor_model: nn.Module | None,
        rollout_model: nn.Module | None,
        device: torch.device,
        src_rank: int = 0,
        sync_group: Any = None,
        in_sync_group: bool = True,
        vllm_update_fn: Callable[[Sequence[tuple[str, torch.Tensor]]], None] | None = None,
        verify: bool = True,
    ) -> WeightSyncMetrics:
        raise NotImplementedError


class DiskStagingWeightSync(BaseWeightSynchronizer):
    """对照 1：磁盘中转权重同步（Actor 落盘 -> Barrier -> Rollout 读盘加载）。"""

    mode_name = "disk"

    def __init__(self, staging_dir: str | None = None) -> None:
        self.staging_dir = staging_dir or tempfile.gettempdir()

    def sync(
        self,
        actor_model: nn.Module | None,
        rollout_model: nn.Module | None,
        device: torch.device,
        src_rank: int = 0,
        sync_group: Any = None,
        in_sync_group: bool = True,
        vllm_update_fn: Callable[[Sequence[tuple[str, torch.Tensor]]], None] | None = None,
        verify: bool = True,
    ) -> WeightSyncMetrics:
        rank = dist.get_rank() if dist.is_initialized() else 0
        is_src = (rank == src_rank) or (not dist.is_initialized())
        os.makedirs(self.staging_dir, exist_ok=True)
        ckpt_path = os.path.join(self.staging_dir, f"grpo_weight_sync_src{src_rank}.pt")

        _sync_device(device)
        if dist.is_initialized() and in_sync_group:
            dist.barrier(group=sync_group)
        t_start = time.perf_counter()

        total_bytes = 0
        num_params = 0

        t_pack0 = time.perf_counter()
        if is_src:
            if actor_model is None:
                raise ValueError("源卡必须提供 actor_model")
            cpu_sd: dict[str, torch.Tensor] = {}
            for name, p in actor_model.named_parameters():
                full_t = materialize_full_tensor(p)
                total_bytes += int(full_t.numel()) * int(full_t.element_size())
                num_params += 1
                cpu_sd[name] = full_t.cpu()
        elif actor_model is not None:
            # 非源训练卡协同参与 FSDP2 full_tensor 集合聚合后即时丢弃
            for _, p in actor_model.named_parameters():
                if DTensor is not None and isinstance(p, DTensor):
                    _ = p.full_tensor()
        pack_ms = (time.perf_counter() - t_pack0) * 1e3

        if not in_sync_group:
            _sync_device(device)
            total_ms = (time.perf_counter() - t_start) * 1e3
            if verify and actor_model is not None:
                for _, p in actor_model.named_parameters():
                    if DTensor is not None and isinstance(p, DTensor):
                        _ = p.full_tensor()
            return WeightSyncMetrics(
                mode=self.mode_name,
                bucket_size_mb=0.0,
                num_params=num_params,
                num_buckets=1,
                total_bytes=total_bytes,
                total_gb=0.0,
                pack_ms=round(pack_ms, 3),
                comm_or_io_ms=0.0,
                unpack_ms=0.0,
                total_sync_ms=round(total_ms, 3),
                effective_bw_gbps=0.0,
                peak_staging_mb=0.0,
                max_abs_diff=0.0,
                bitwise_exact=True,
            )

        t_io0 = time.perf_counter()
        if is_src:
            torch.save(cpu_sd, ckpt_path)
            del cpu_sd
        if dist.is_initialized():
            dist.barrier(group=sync_group)
        io_ms = (time.perf_counter() - t_io0) * 1e3

        t_unpack0 = time.perf_counter()
        if rollout_model is not None or vllm_update_fn is not None:
            loaded_sd = torch.load(ckpt_path, map_location=device, weights_only=True)
            if rollout_model is not None:
                dst_map = dict(rollout_model.named_parameters())
                with torch.no_grad():
                    for name, tensor in loaded_sd.items():
                        dst_map[name].data.copy_(tensor)
            if vllm_update_fn is not None:
                vllm_update_fn(list(loaded_sd.items()))
            if total_bytes == 0:
                total_bytes = sum(int(t.numel()) * int(t.element_size()) for t in loaded_sd.values())
                num_params = len(loaded_sd)
            del loaded_sd

        _sync_device(device)
        if dist.is_initialized():
            dist.barrier(group=sync_group)
        unpack_ms = (time.perf_counter() - t_unpack0) * 1e3
        total_ms = (time.perf_counter() - t_start) * 1e3

        if is_src and os.path.exists(ckpt_path):
            try:
                os.remove(ckpt_path)
            except OSError:
                pass

        max_diff = 0.0
        exact = True
        if verify:
            if not dist.is_initialized() and actor_model is not None and rollout_model is not None:
                max_diff, exact = verify_weight_sync_exactness(
                    dict(actor_model.named_parameters()), dict(rollout_model.named_parameters())
                )
            elif dist.is_initialized():
                if is_src and actor_model is not None:
                    my_dig, my_s = compute_weights_byte_digest(actor_model.named_parameters())
                elif rollout_model is not None:
                    my_dig, my_s = compute_weights_byte_digest(rollout_model.named_parameters())
                else:
                    my_dig, my_s = hashlib.sha256().hexdigest(), 0.0
                max_diff, exact = _compare_distributed_digests(my_dig, my_s, src_rank, sync_group, device)

        total_gb = total_bytes / (1024**3)
        return WeightSyncMetrics(
            mode=self.mode_name,
            bucket_size_mb=0.0,
            num_params=num_params,
            num_buckets=1,
            total_bytes=total_bytes,
            total_gb=round(total_gb, 4),
            pack_ms=round(pack_ms, 3),
            comm_or_io_ms=round(io_ms, 3),
            unpack_ms=round(unpack_ms, 3),
            total_sync_ms=round(total_ms, 3),
            effective_bw_gbps=round(total_gb / max(total_ms / 1e3, 1e-9), 3),
            peak_staging_mb=round(total_bytes / (1024**2), 2),
            max_abs_diff=max_diff,
            bitwise_exact=exact,
        )


class PerTensorMcclWeightSync(BaseWeightSynchronizer):
    """对照 2：逐张量朴素 MCCL 广播（每个参数独立触发 1 次 `dist.broadcast`）。"""

    mode_name = "per_tensor"

    def sync(
        self,
        actor_model: nn.Module | None,
        rollout_model: nn.Module | None,
        device: torch.device,
        src_rank: int = 0,
        sync_group: Any = None,
        in_sync_group: bool = True,
        vllm_update_fn: Callable[[Sequence[tuple[str, torch.Tensor]]], None] | None = None,
        verify: bool = True,
    ) -> WeightSyncMetrics:
        rank = dist.get_rank() if dist.is_initialized() else 0
        is_src = (rank == src_rank) or (not dist.is_initialized())
        ref_model = actor_model if actor_model is not None else rollout_model
        if ref_model is None:
            raise ValueError("参与同步的进程必须提供 actor_model 或 rollout_model")

        actor_map = dict(actor_model.named_parameters()) if actor_model is not None else {}
        rollout_map = dict(rollout_model.named_parameters()) if rollout_model is not None else {}
        metas = extract_param_metas(ref_model.named_parameters())
        total_bytes = sum(m.nbytes for m in metas)

        _sync_device(device)
        if dist.is_initialized() and in_sync_group:
            dist.barrier(group=sync_group)
        t_start = time.perf_counter()

        pack_s = 0.0
        comm_s = 0.0
        unpack_s = 0.0
        peak_bytes = 0

        for meta in metas:
            peak_bytes = max(peak_bytes, meta.nbytes)
            tp0 = time.perf_counter()
            if is_src:
                buf = materialize_full_tensor(actor_map[meta.name]).to(device=device).contiguous()
            elif actor_model is not None and not in_sync_group:
                # 非源 FSDP2 训练卡按一致顺序协同聚合后即时丢弃
                _ = materialize_full_tensor(actor_map[meta.name])
                pack_s += time.perf_counter() - tp0
                continue
            else:
                if meta.name in rollout_map and rollout_map[meta.name].is_contiguous():
                    buf = rollout_map[meta.name].data
                else:
                    buf = torch.empty(meta.shape, dtype=meta.dtype, device=device)
            pack_s += time.perf_counter() - tp0

            tc0 = time.perf_counter()
            if dist.is_initialized() and in_sync_group:
                dist.broadcast(buf, src=src_rank, group=sync_group)
            comm_s += time.perf_counter() - tc0

            tu0 = time.perf_counter()
            if rollout_model is not None and meta.name in rollout_map:
                if rollout_map[meta.name].data.data_ptr() != buf.data_ptr():
                    with torch.no_grad():
                        rollout_map[meta.name].data.copy_(buf)
            if vllm_update_fn is not None:
                vllm_update_fn([(meta.name, buf)])
            unpack_s += time.perf_counter() - tu0

        _sync_device(device)
        if dist.is_initialized() and in_sync_group:
            dist.barrier(group=sync_group)
        total_ms = (time.perf_counter() - t_start) * 1e3

        max_diff = 0.0
        exact = True
        if verify:
            if not dist.is_initialized() and actor_model is not None and rollout_model is not None:
                max_diff, exact = verify_weight_sync_exactness(actor_map, rollout_map)
            elif dist.is_initialized():
                if is_src and actor_model is not None:
                    my_dig, my_s = compute_weights_byte_digest(actor_model.named_parameters())
                elif actor_model is not None and not in_sync_group:
                    for _, p in actor_model.named_parameters():
                        if DTensor is not None and isinstance(p, DTensor):
                            _ = p.full_tensor()
                    my_dig, my_s = "", 0.0
                elif rollout_model is not None:
                    my_dig, my_s = compute_weights_byte_digest(rollout_model.named_parameters())
                else:
                    my_dig, my_s = hashlib.sha256().hexdigest(), 0.0
                if in_sync_group:
                    max_diff, exact = _compare_distributed_digests(my_dig, my_s, src_rank, sync_group, device)

        total_gb = total_bytes / (1024**3)
        return WeightSyncMetrics(
            mode=self.mode_name,
            bucket_size_mb=0.0,
            num_params=len(metas),
            num_buckets=len(metas),
            total_bytes=total_bytes,
            total_gb=round(total_gb, 4),
            pack_ms=round(pack_s * 1e3, 3),
            comm_or_io_ms=round(comm_s * 1e3, 3),
            unpack_ms=round(unpack_s * 1e3, 3),
            total_sync_ms=round(total_ms, 3),
            effective_bw_gbps=round(total_gb / max(total_ms / 1e3, 1e-9), 3),
            peak_staging_mb=round(peak_bytes / (1024**2), 2),
            max_abs_diff=max_diff,
            bitwise_exact=exact,
        )


class CoalescedBucketedMcclWeightSync(BaseWeightSynchronizer):
    """核心方案：固定 256–512 MiB Coalesced Bucketed MCCL 流式权重热同步。

    设计要点：
    - 仅在 GPU 预分配 1 个固定上限 `bucket_size_mb` MiB 的连续 `uint8` 暂存桶，峰值显存恒定 `O(bucket_size_mb)`；
    - 合并中小张量为 256–512 MiB 大包一次广播，吃满 MCCL `BUFF8M+CH28` 与 PCIe 5.0 带宽；
    - 自动切分超过单桶上限的巨型张量（如 Qwen3-8B `embed_tokens` / `lm_head`）按字节分片流式广播；
    - 完整支持 FSDP2 非源训练卡按桶顺序协同聚合 `full_tensor()`，杜绝跨卡集合通信死锁。
    """

    mode_name = "bucketed"

    def __init__(self, bucket_size_mb: float = 256.0) -> None:
        if bucket_size_mb <= 0:
            raise ValueError(f"bucket_size_mb 必须为正数，当前为 {bucket_size_mb}")
        self.bucket_size_mb = float(bucket_size_mb)
        self.bucket_size_bytes = _align_up(int(round(bucket_size_mb * 1024 * 1024)), ALIGN_BYTES)
        self._cached_buffer: torch.Tensor | None = None
        self._cached_device: torch.device | None = None

    def _get_staging_buffer(self, device: torch.device, max_used_bytes: int) -> torch.Tensor:
        alloc_bytes = min(self.bucket_size_bytes, max_used_bytes)
        if (
            self._cached_buffer is None
            or self._cached_device != device
            or int(self._cached_buffer.numel()) < alloc_bytes
        ):
            self._cached_buffer = torch.empty(alloc_bytes, dtype=torch.uint8, device=device)
            self._cached_device = device
        return self._cached_buffer

    def sync(
        self,
        actor_model: nn.Module | None,
        rollout_model: nn.Module | None,
        device: torch.device,
        src_rank: int = 0,
        sync_group: Any = None,
        in_sync_group: bool = True,
        vllm_update_fn: Callable[[Sequence[tuple[str, torch.Tensor]]], None] | None = None,
        verify: bool = True,
    ) -> WeightSyncMetrics:
        rank = dist.get_rank() if dist.is_initialized() else 0
        is_src = (rank == src_rank) or (not dist.is_initialized())
        ref_model = actor_model if actor_model is not None else rollout_model
        if ref_model is None:
            raise ValueError("参与同步的进程必须提供 actor_model 或 rollout_model")

        actor_map = dict(actor_model.named_parameters()) if actor_model is not None else {}
        rollout_map = dict(rollout_model.named_parameters()) if rollout_model is not None else {}

        metas = extract_param_metas(ref_model.named_parameters())
        meta_map = {m.name: m for m in metas}
        plan = build_coalesced_bucket_plan(metas, self.bucket_size_bytes)
        total_bytes = sum(m.nbytes for m in metas)
        max_bucket_bytes = max((b.used_bytes for b in plan), default=0)

        staging_buf = (
            self._get_staging_buffer(device, max_bucket_bytes)
            if (in_sync_group and max_bucket_bytes > 0)
            else torch.empty(0, dtype=torch.uint8, device=device)
        )

        _sync_device(device)
        if dist.is_initialized() and in_sync_group:
            dist.barrier(group=sync_group)
        t_start = time.perf_counter()

        pack_s = 0.0
        comm_s = 0.0
        unpack_s = 0.0
        partial_staging: dict[str, torch.Tensor] = {}
        materialized_cache: dict[str, torch.Tensor] = {}
        seen_non_src: set[str] = set()

        for bucket in plan:
            tp0 = time.perf_counter()
            if is_src:
                active_view = staging_buf[: bucket.used_bytes]
                pack_bucket_into_buffer(
                    bucket=bucket,
                    param_lookup=actor_map,
                    buffer=active_view,
                    materialized_cache=materialized_cache,
                    digest_hasher=None,
                    checksum_acc=None,
                )
            elif actor_model is not None and not in_sync_group:
                # 非源 FSDP2 训练卡：对每个首次遇到的参数协同触发 1 次 full_tensor()，随即释放
                for sl in bucket.slices:
                    if sl.param_name not in seen_non_src:
                        seen_non_src.add(sl.param_name)
                        _ = materialize_full_tensor(actor_map[sl.param_name])
                    if sl.is_final_slice:
                        seen_non_src.discard(sl.param_name)
                pack_s += time.perf_counter() - tp0
                continue
            else:
                active_view = staging_buf[: bucket.used_bytes]
            pack_s += time.perf_counter() - tp0

            tc0 = time.perf_counter()
            if dist.is_initialized() and in_sync_group:
                dist.broadcast(active_view, src=src_rank, group=sync_group)
            comm_s += time.perf_counter() - tc0

            tu0 = time.perf_counter()
            if rollout_model is not None or vllm_update_fn is not None:
                unpack_bucket_from_buffer(
                    bucket=bucket,
                    buffer=active_view,
                    meta_map=meta_map,
                    target_params=rollout_map if rollout_model is not None else None,
                    vllm_update_fn=vllm_update_fn,
                    partial_staging=partial_staging,
                )
            unpack_s += time.perf_counter() - tu0

        _sync_device(device)
        if dist.is_initialized() and in_sync_group:
            dist.barrier(group=sync_group)
        total_ms = (time.perf_counter() - t_start) * 1e3

        max_diff = 0.0
        exact = True
        if verify:
            if not dist.is_initialized() and actor_model is not None and rollout_model is not None:
                max_diff, exact = verify_weight_sync_exactness(actor_map, rollout_map)
            elif dist.is_initialized():
                if is_src and actor_model is not None:
                    my_dig, my_s = compute_weights_byte_digest(actor_model.named_parameters())
                elif actor_model is not None and not in_sync_group:
                    for _, p in actor_model.named_parameters():
                        if DTensor is not None and isinstance(p, DTensor):
                            _ = p.full_tensor()
                    my_dig, my_s = "", 0.0
                elif rollout_model is not None:
                    my_dig, my_s = compute_weights_byte_digest(rollout_model.named_parameters())
                else:
                    my_dig, my_s = hashlib.sha256().hexdigest(), 0.0
                if in_sync_group:
                    max_diff, exact = _compare_distributed_digests(my_dig, my_s, src_rank, sync_group, device)

        total_gb = total_bytes / (1024**3)
        return WeightSyncMetrics(
            mode=f"bucketed_{int(round(self.bucket_size_mb))}m",
            bucket_size_mb=self.bucket_size_mb,
            num_params=len(metas),
            num_buckets=len(plan),
            total_bytes=total_bytes,
            total_gb=round(total_gb, 4),
            pack_ms=round(pack_s * 1e3, 3),
            comm_or_io_ms=round(comm_s * 1e3, 3),
            unpack_ms=round(unpack_s * 1e3, 3),
            total_sync_ms=round(total_ms, 3),
            effective_bw_gbps=round(total_gb / max(total_ms / 1e3, 1e-9), 3),
            peak_staging_mb=round(int(staging_buf.numel()) / (1024**2), 2),
            max_abs_diff=max_diff,
            bitwise_exact=exact,
        )


def build_weight_synchronizer(
    mode: Literal["disk", "per_tensor", "bucketed"],
    bucket_size_mb: float = 256.0,
    staging_dir: str | None = None,
) -> BaseWeightSynchronizer:
    """权重同步策略工厂。"""
    if mode == "disk":
        return DiskStagingWeightSync(staging_dir=staging_dir)
    if mode == "per_tensor":
        return PerTensorMcclWeightSync()
    if mode == "bucketed":
        return CoalescedBucketedMcclWeightSync(bucket_size_mb=bucket_size_mb)
    raise ValueError(f"未知权重同步模式: {mode!r}")
