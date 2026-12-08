"""SM120 BF16 grouped matmul for frozen expert weights.

This path handles the common token-by-expert-weight layout with cumulative row
offsets. The native grouped_mm remains the fallback for other devices, dtypes,
layouts, and trainable weights.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

_BM = 64
_BN = 128
_BK = 64


@triton.jit
def _grouped_mm_kernel(
    a_ptr,
    b_ptr,
    offs_ptr,
    out_ptr,
    total_rows,
    k_size: tl.constexpr,
    n_size: tl.constexpr,
    a_stride_m: tl.constexpr,
    a_stride_k: tl.constexpr,
    b_stride_e: tl.constexpr,
    b_stride_k: tl.constexpr,
    b_stride_n: tl.constexpr,
    out_stride_m: tl.constexpr,
    out_stride_n: tl.constexpr,
    NUM_EXPERTS: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    tile = tl.program_id(0).to(tl.int64)
    col_tiles: tl.constexpr = tl.cdiv(n_size, BN)
    pid = tile // col_tiles
    col_tile = tile % col_tiles

    # Expert e owns tile ids [floor(offs[e-1]/BM)+e,
    # floor(offs[e]/BM)+e]. Binary search the first exclusive upper bound
    # greater than pid. The final tile per expert may be a masked tail tile.
    low = 0
    high = NUM_EXPERTS
    while low < high:
        mid = (low + high) // 2
        end = tl.load(offs_ptr + mid).to(tl.int64)
        boundary = end // BM + mid + 1
        if boundary > pid:
            high = mid
        else:
            low = mid + 1
    expert = low
    if expert >= NUM_EXPERTS:
        return
    prev_end = tl.load(offs_ptr + expert - 1, mask=expert > 0, other=0).to(tl.int64)
    end = tl.load(offs_ptr + expert).to(tl.int64)
    local_tile = pid - (prev_end // BM + expert)
    row_start = prev_end + local_tile * BM
    if (expert < NUM_EXPERTS) & (row_start < end) & (row_start < total_rows):
        rows = row_start + tl.arange(0, BM).to(tl.int64)
        cols = col_tile * BN + tl.arange(0, BN).to(tl.int64)
        ks = tl.arange(0, BK).to(tl.int64)
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for k_start in range(tl.cdiv(k_size, BK)):
            k = k_start * BK + ks
            a = tl.load(
                a_ptr + rows[:, None] * a_stride_m + k[None, :] * a_stride_k,
                mask=(rows[:, None] < end) & (rows[:, None] < total_rows) & (k[None, :] < k_size),
                other=0,
            )
            b = tl.load(
                b_ptr + expert.to(tl.int64) * b_stride_e + k[:, None] * b_stride_k + cols[None, :] * b_stride_n,
                mask=(k[:, None] < k_size) & (cols[None, :] < n_size),
                other=0,
            )
            acc = tl.dot(a, b, acc)
        tl.store(
            out_ptr + rows[:, None] * out_stride_m + cols[None, :] * out_stride_n,
            acc,
            mask=(rows[:, None] < end) & (rows[:, None] < total_rows) & (cols[None, :] < n_size),
        )


def _run_grouped_mm(mat_a: torch.Tensor, mat_b: torch.Tensor, offs: torch.Tensor) -> torch.Tensor:
    total_rows, k_size = mat_a.shape
    num_experts, b_k, n_size = mat_b.shape
    if k_size != b_k:
        raise ValueError(f"grouped_mm K mismatch: {k_size} != {b_k}")
    out = torch.empty((total_rows, n_size), device=mat_a.device, dtype=mat_a.dtype)
    if total_rows == 0 or n_size == 0:
        return out
    row_tiles = total_rows // _BM + num_experts
    _grouped_mm_kernel[(row_tiles * triton.cdiv(n_size, _BN),)](
        mat_a,
        mat_b,
        offs,
        out,
        total_rows,
        k_size,
        n_size,
        *mat_a.stride(),
        *mat_b.stride(),
        *out.stride(),
        NUM_EXPERTS=num_experts,
        BM=_BM,
        BN=_BN,
        BK=_BK,
        num_warps=4,
    )
    return out


class _FrozenWeightGroupedMM(torch.autograd.Function):
    @staticmethod
    def forward(ctx, mat_a: torch.Tensor, mat_b: torch.Tensor, offs: torch.Tensor):
        ctx.save_for_backward(mat_b, offs)
        return _run_grouped_mm(mat_a, mat_b, offs)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        mat_b, offs = ctx.saved_tensors
        if not ctx.needs_input_grad[0]:
            return None, None, None
        # Reuse the same grouped kernel with the expert weights transposed.
        if torch.is_grad_enabled():
            # Preserve higher-order differentiation through the backward operation.
            grad_a = F.grouped_mm(grad_output, mat_b.transpose(-2, -1), offs=offs)
        else:
            grad_a = _run_grouped_mm(grad_output, mat_b.transpose(-2, -1), offs)
        return grad_a, None, None


def supports_grouped_mm_sm120(mat_a: torch.Tensor, mat_b: torch.Tensor, offs: torch.Tensor | None) -> bool:
    if offs is None or not (mat_a.is_cuda and mat_b.is_cuda and offs.is_cuda):
        return False
    if mat_a.device != mat_b.device or mat_a.device != offs.device:
        return False
    if mat_a.dtype != torch.bfloat16 or mat_b.dtype != torch.bfloat16 or mat_a.ndim != 2 or mat_b.ndim != 3:
        return False
    if mat_b.requires_grad or offs.dtype not in (torch.int32, torch.int64):
        return False
    if offs.ndim != 1 or offs.stride(0) != 1 or offs.numel() != mat_b.shape[0] or mat_a.shape[1] != mat_b.shape[1]:
        return False
    if mat_a.shape[0] == 0 or mat_b.shape[0] == 0 or mat_b.shape[2] == 0:
        return False
    return torch.cuda.get_device_capability(mat_a.device) == (12, 0)


def grouped_mm_sm120(mat_a: torch.Tensor, mat_b: torch.Tensor, offs: torch.Tensor) -> torch.Tensor:
    return _FrozenWeightGroupedMM.apply(mat_a, mat_b, offs.to(torch.int32))
