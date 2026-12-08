"""Native SM120 TMA NVFP4 (e2m1 + float8_e4m3fn block-16 scales) Grouped GEMM for frozen Inkling-2-Mini experts.

Compared to MXFP4 (block-32 E8M0 power-of-2 scales), NVFP4 uses 2x smaller blocks (16) and
FP8 E4M3 scales (3 mantissa bits = 8x finer scale resolution), cutting quantization MSE by ~4x
while running on the same Blackwell SM120 4-bit Tensor Cores (1,222 TF/s hardware SOL).
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

_TMA_ALLOCATOR_SET = False


def _ensure_tma_allocator() -> None:
    global _TMA_ALLOCATOR_SET
    if not _TMA_ALLOCATOR_SET:
        triton.set_allocator(lambda size, align, stream: torch.empty(size, dtype=torch.int8, device="cuda"))
        _TMA_ALLOCATOR_SET = True


@triton.jit
def _pack_e2m1x2_ptx(ve, vo):
    return tl.inline_asm_elementwise(
        asm="{ .reg .b8 tmp; cvt.rn.satfinite.e2m1x2.f32 tmp, $2, $1; mov.b32 $0, {tmp, 0, 0, 0}; }",
        constraints="=r,f,f",
        args=[ve, vo],
        dtype=tl.uint32,
        is_pure=True,
        pack=1,
    ).to(tl.uint8)


@triton.jit
def _quant_nvfp4_2d_kernel(
    x_ptr,
    q_ptr,
    s_ptr,
    inv_gscale,
    K: tl.constexpr,
    G_CHUNK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    k_groups: tl.constexpr = K // 16
    pair_idx = tl.arange(0, 8)
    for g0 in range(0, k_groups, G_CHUNK):
        offs_b = g0 + tl.arange(0, G_CHUNK)
        b_mask = offs_b < k_groups
        k_even = offs_b[:, None] * 16 + pair_idx[None, :] * 2
        k_odd = k_even + 1
        xe = tl.load(x_ptr + row * K + k_even, mask=b_mask[:, None], other=0.0).to(tl.float32) * inv_gscale
        xo = tl.load(x_ptr + row * K + k_odd, mask=b_mask[:, None], other=0.0).to(tl.float32) * inv_gscale
        amax = tl.maximum(tl.max(tl.abs(xe), axis=1), tl.max(tl.abs(xo), axis=1))
        s_fp8 = tl.clamp(amax / 6.0, 1e-6, 448.0).to(tl.float8e4nv)
        inv_s = 1.0 / tl.maximum(s_fp8.to(tl.float32), 1e-12)
        packed = _pack_e2m1x2_ptx(xe * inv_s[:, None], xo * inv_s[:, None])
        out_k = offs_b[:, None] * 8 + pair_idx[None, :]
        tl.store(q_ptr + row * (K // 2) + out_k, packed, mask=b_mask[:, None])
        tl.store(s_ptr + row * k_groups + offs_b, s_fp8, mask=b_mask)


@triton.jit
def _quant_nvfp4_weights_3d_kernel(
    w_ptr,
    q_ptr,
    s_ptr,
    inv_gs_ptr,
    N: tl.constexpr,
    K: tl.constexpr,
    G_CHUNK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    expert = row // N
    inv_gscale = tl.load(inv_gs_ptr + expert).to(tl.float32)
    k_groups: tl.constexpr = K // 16
    pair_idx = tl.arange(0, 8)
    for g0 in range(0, k_groups, G_CHUNK):
        offs_b = g0 + tl.arange(0, G_CHUNK)
        b_mask = offs_b < k_groups
        k_even = offs_b[:, None] * 16 + pair_idx[None, :] * 2
        k_odd = k_even + 1
        xe = tl.load(w_ptr + row * K + k_even, mask=b_mask[:, None], other=0.0).to(tl.float32) * inv_gscale
        xo = tl.load(w_ptr + row * K + k_odd, mask=b_mask[:, None], other=0.0).to(tl.float32) * inv_gscale
        amax = tl.maximum(tl.max(tl.abs(xe), axis=1), tl.max(tl.abs(xo), axis=1))
        s_fp8 = tl.clamp(amax / 6.0, 1e-6, 448.0).to(tl.float8e4nv)
        inv_s = 1.0 / tl.maximum(s_fp8.to(tl.float32), 1e-12)
        packed = _pack_e2m1x2_ptx(xe * inv_s[:, None], xo * inv_s[:, None])
        out_k = offs_b[:, None] * 8 + pair_idx[None, :]
        tl.store(q_ptr + row * (K // 2) + out_k, packed, mask=b_mask[:, None])
        tl.store(s_ptr + row * k_groups + offs_b, s_fp8, mask=b_mask)


def quant_nvfp4_weights_3d(w_en_k: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize [E, N, K] BF16 weights into NVFP4 (q [E, N, K//2] uint8, s [E, N, K//16] fp8_e4m3, gs [E] fp32)."""
    w_c = w_en_k.contiguous()
    E, N, K = w_c.shape
    # Center per-expert block scales around [0.01, 32.0] so E4M3 never hits subnormals or overflows.
    w_gs = (w_c.abs().amax(dim=(1, 2)).float() / (6.0 * 32.0)).clamp_min(1e-12).contiguous()
    inv_gs = (1.0 / w_gs).contiguous()
    q = torch.empty((E, N, K // 2), device=w_c.device, dtype=torch.uint8)
    s = torch.empty((E, N, K // 16), device=w_c.device, dtype=torch.float8_e4m3fn)
    _quant_nvfp4_weights_3d_kernel[(E * N,)](w_c, q, s, inv_gs, N=N, K=K, G_CHUNK=32, num_warps=4)
    return q, s, w_gs


def quant_nvfp4_2d(x: torch.Tensor, gscale: float = 1.0) -> tuple[torch.Tensor, torch.Tensor]:
    x_c = x.contiguous()
    M, K = x_c.shape
    q = torch.empty((M, K // 2), device=x_c.device, dtype=torch.uint8)
    s = torch.empty((M, K // 16), device=x_c.device, dtype=torch.float8_e4m3fn)
    if M > 0:
        _quant_nvfp4_2d_kernel[(M,)](x_c, q, s, 1.0 / gscale, K=K, G_CHUNK=32, num_warps=4)
    return q, s


@triton.jit
def _tma_grouped_mm_nvfp4_nt_kernel(
    a_ptr,
    sa_ptr,
    b_ptr,
    sb_ptr,
    gs_b_ptr,
    offs_ptr,
    out_ptr,
    gscale_a,
    total_rows,
    K: tl.constexpr,
    N: tl.constexpr,
    NUM_EXPERTS: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    """TMA-backed SM120 NVFP4 Grouped GEMM: out[e] = (A[e] @ B[e]^T) * gscale_a * gs_b[e]."""
    pid = tl.program_id(0)
    num_n = tl.cdiv(N, BN)
    row_tile = pid // num_n
    col_tile = pid % num_n

    e_offs = tl.arange(0, NUM_EXPERTS)
    ends = tl.load(offs_ptr + e_offs)
    prev_ends = tl.load(offs_ptr + e_offs - 1, mask=e_offs > 0, other=0)
    tiles_per_e = tl.cdiv(ends - prev_ends, BM)
    cum_tiles = tl.cumsum(tiles_per_e, axis=0)
    total_tiles = tl.max(cum_tiles, axis=0)
    if row_tile >= total_tiles:
        return

    expert = tl.sum((cum_tiles <= row_tile).to(tl.int32), axis=0)
    prev_end = tl.load(offs_ptr + expert - 1, mask=expert > 0, other=0)
    end = tl.load(offs_ptr + expert)
    m_len = end - prev_end
    if m_len <= 0:
        return
    tile_start = tl.sum(tl.where(e_offs < expert, tiles_per_e, 0), axis=0)
    local_tile = row_tile - tile_start
    row_start = prev_end + local_tile * BM
    local_row = local_tile * BM

    a_desc = tl.make_tensor_descriptor(
        a_ptr + prev_end.to(tl.int64) * (K // 2),
        shape=[m_len, K // 2],
        strides=[K // 2, 1],
        block_shape=[BM, BK // 2],
    )
    b_desc = tl.make_tensor_descriptor(
        b_ptr + expert.to(tl.int64) * N * (K // 2),
        shape=[N, K // 2],
        strides=[K // 2, 1],
        block_shape=[BN, BK // 2],
    )

    k_scales: tl.constexpr = K // 16
    offs_m = row_start + tl.arange(0, BM)
    m_mask = (offs_m < end) & (offs_m < total_rows)
    offs_n = col_tile * BN + tl.arange(0, BN)
    n_mask = offs_n < N
    offs_sk = tl.arange(0, BK // 16)
    sb_e_base = sb_ptr + expert.to(tl.int64) * N * k_scales

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        a = a_desc.load([local_row, k // 2])
        b = b_desc.load([col_tile * BN, k // 2])
        sk = (k // 16) + offs_sk
        sa = tl.load(sa_ptr + offs_m[:, None].to(tl.int64) * k_scales + sk[None, :], mask=m_mask[:, None], other=0.0)
        sb = tl.load(sb_e_base + offs_n[:, None].to(tl.int64) * k_scales + sk[None, :], mask=n_mask[:, None], other=0.0)
        acc = tl.dot_scaled(a, sa, "e2m1", b.T, sb, "e2m1", acc=acc)

    scale = gscale_a * tl.load(gs_b_ptr + expert).to(tl.float32)
    out_desc = tl.make_tensor_descriptor(
        out_ptr + prev_end.to(tl.int64) * N,
        shape=[m_len, N],
        strides=[N, 1],
        block_shape=[BM, BN],
    )
    out_desc.store([local_row, col_tile * BN], (acc * scale).to(tl.bfloat16))


def run_grouped_mm_nvfp4_prequant(
    a_q: torch.Tensor,
    a_s: torch.Tensor,
    gscale_a: float,
    w_q: torch.Tensor,
    w_s: torch.Tensor,
    w_gs: torch.Tensor,
    offs: torch.Tensor,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    total_rows = a_q.shape[0]
    k_size = a_q.shape[1] * 2
    num_experts, n_size, _ = w_q.shape
    out = torch.empty((total_rows, n_size), device=a_q.device, dtype=out_dtype)
    if total_rows == 0 or n_size == 0:
        return out
    _ensure_tma_allocator()
    if total_rows >= 16384:
        bm, bn, bk, nw, ns = 128, 128, 128, 4, 3
    else:
        bm = 64
        bn = 256 if n_size >= 2048 else 128
        bk, nw, ns = 128, (8 if bn == 256 else 4), 3
    row_tiles = total_rows // bm + num_experts
    _tma_grouped_mm_nvfp4_nt_kernel[(row_tiles * triton.cdiv(n_size, bn),)](
        a_q,
        a_s,
        w_q,
        w_s,
        w_gs,
        offs,
        out,
        gscale_a,
        total_rows,
        K=k_size,
        N=n_size,
        NUM_EXPERTS=num_experts,
        BM=bm,
        BN=bn,
        BK=bk,
        num_warps=nw,
        num_stages=ns,
    )
    return out


class _GroupedMMNVFP4(torch.autograd.Function):
    @staticmethod
    def forward(ctx, mat_a: torch.Tensor, weight: torch.Tensor, offs: torch.Tensor) -> torch.Tensor:
        offs_i32 = offs.to(torch.int32).contiguous()
        a_q, a_s = quant_nvfp4_2d(mat_a, gscale=1.0 / 16.0)
        out = run_grouped_mm_nvfp4_prequant(
            a_q,
            a_s,
            1.0 / 16.0,
            getattr(weight, "_halo_nvfp4_fwd_q"),
            getattr(weight, "_halo_nvfp4_fwd_s"),
            getattr(weight, "_halo_nvfp4_fwd_gs"),
            offs_i32,
            out_dtype=mat_a.dtype,
        )
        ctx.save_for_backward(weight, offs_i32)
        ctx.in_dtype = mat_a.dtype
        return out

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        weight, offs_i32 = ctx.saved_tensors
        if not ctx.needs_input_grad[0]:
            return None, None, None
        from halo.kernels.grouped_mm_mxfp4_sm120 import quant_mxfp4, run_grouped_mm_mxfp4_prequant  # noqa: PLC0415

        dy_q, dy_s = quant_mxfp4(grad_output.contiguous())
        dx = run_grouped_mm_mxfp4_prequant(
            dy_q,
            dy_s,
            getattr(weight, "_halo_mxfp4_bwd_q"),
            getattr(weight, "_halo_mxfp4_bwd_s"),
            offs_i32,
            out_dtype=ctx.in_dtype,
        )
        return dx, None, None


def grouped_mm_nvfp4_sm120(mat_a: torch.Tensor, weight: torch.Tensor, offs: torch.Tensor) -> torch.Tensor:
    return _GroupedMMNVFP4.apply(mat_a, weight, offs)
