"""SM120 per-expert FP8 grouped matmul for frozen MoE expert weights.

Quantizes frozen BF16 expert weights once in-place into ``float8_e4m3fn`` with a
per-expert FP32 scale ``[E]``, halving expert weight VRAM (~24 GiB freed on
Inkling-2-Mini) and running pure Tensor-Core ``acc = tl.dot(a, b, acc)`` in both
forward (``A @ W``) and input-gradient backward (``dY @ W.T``).
"""

from __future__ import annotations

import logging
import threading

import torch
import triton
import triton.language as tl

from halo.env import env_flag

logger = logging.getLogger(__name__)

FUSE_FP8_EXPERTS = env_flag("HALO_INKLING_FP8_EXPERTS", True)
FUSE_FP8_TMA = env_flag("HALO_INKLING_FP8_TMA", True)
FP8_SCALE_ATTR = "_halo_fp8_expert_scale"
_FP8_DTYPE = torch.float8_e4m3fn
_FP8_MAX = 448.0
_TMA_ALLOCATOR_LOCAL = threading.local()


def _tma_alloc(size: int, alignment: int, stream: int) -> torch.Tensor:
    return torch.empty(size, device="cuda", dtype=torch.int8)


def _ensure_tma_allocator() -> None:
    if not getattr(_TMA_ALLOCATOR_LOCAL, "is_set", False):
        triton.set_allocator(_tma_alloc)
        _TMA_ALLOCATOR_LOCAL.is_set = True


@triton.jit
def _quant_row_fp8_kernel(
    X_ptr,
    Q_ptr,
    S_ptr,
    n_rows,
    K: tl.constexpr,
    x_stride_m: tl.constexpr,
    x_stride_k: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offs_k = tl.arange(0, BLOCK_K)
    mask = offs_k < K
    x = tl.load(X_ptr + row * x_stride_m + offs_k * x_stride_k, mask=mask, other=0.0).to(tl.float32)
    amax = tl.max(tl.abs(x), axis=0)
    scale = tl.maximum(amax / 448.0, 1e-12)
    q = tl.clamp(x / scale, -448.0, 448.0).to(Q_ptr.dtype.element_ty)
    tl.store(Q_ptr + row * K + offs_k, q, mask=mask)
    tl.store(S_ptr + row, scale)


def quant_row_fp8(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    m, k = x.shape
    q = torch.empty((m, k), device=x.device, dtype=_FP8_DTYPE)
    s = torch.empty((m,), device=x.device, dtype=torch.float32)
    if m == 0 or k == 0:
        return q, s
    bk = triton.next_power_of_2(k)
    nw = 8 if bk >= 4096 else 4
    _quant_row_fp8_kernel[(m,)](
        x, q, s, m, K=k, x_stride_m=x.stride(0), x_stride_k=x.stride(1), BLOCK_K=bk, num_warps=nw
    )
    return q, s


@triton.jit
def _grouped_mm_fp8_kernel(
    a_ptr,
    as_ptr,
    b_ptr,
    bs_ptr,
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
        row_mask = (rows < end) & (rows < total_rows)
        col_mask = cols < n_size
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        b_e_base = b_ptr + expert.to(tl.int64) * b_stride_e
        for k_start in range(tl.cdiv(k_size, BK)):
            k = k_start * BK + ks
            a = tl.load(
                a_ptr + rows[:, None] * a_stride_m + k[None, :] * a_stride_k,
                mask=row_mask[:, None] & (k[None, :] < k_size),
                other=0.0,
            )
            b = tl.load(
                b_e_base + k[:, None] * b_stride_k + cols[None, :] * b_stride_n,
                mask=(k[:, None] < k_size) & col_mask[None, :],
                other=0.0,
            )
            acc = tl.dot(a, b, acc)
        a_scale = tl.load(as_ptr + rows, mask=row_mask, other=0.0)
        b_scale = tl.load(bs_ptr + expert)
        out = (acc * (a_scale[:, None] * b_scale)).to(out_ptr.dtype.element_ty)
        tl.store(
            out_ptr + rows[:, None] * out_stride_m + cols[None, :] * out_stride_n,
            out,
            mask=row_mask[:, None] & col_mask[None, :],
        )


@triton.jit
def _tma_grouped_mm_fp8_nn_kernel(
    a_ptr,
    as_ptr,
    b_ptr,
    bs_ptr,
    offs_ptr,
    out_ptr,
    total_rows,
    k_size: tl.constexpr,
    n_size: tl.constexpr,
    NUM_EXPERTS: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    tile = tl.program_id(0)
    col_tiles: tl.constexpr = tl.cdiv(n_size, BN)
    pid = tile // col_tiles
    col_tile = tile % col_tiles

    low = 0
    high = NUM_EXPERTS
    while low < high:
        mid = (low + high) // 2
        end = tl.load(offs_ptr + mid)
        if end // BM + mid + 1 > pid:
            high = mid
        else:
            low = mid + 1
    expert = low
    if expert >= NUM_EXPERTS:
        return
    prev_end = tl.load(offs_ptr + expert - 1, mask=expert > 0, other=0)
    end = tl.load(offs_ptr + expert)
    local_tile = pid - (prev_end // BM + expert)
    row_start = prev_end + local_tile * BM
    if (row_start >= end) | (row_start >= total_rows):
        return
    m_len = tl.minimum(end, total_rows) - prev_end
    local_row = local_tile * BM

    a_desc = tl.make_tensor_descriptor(
        a_ptr + prev_end.to(tl.int64) * k_size,
        shape=[m_len, k_size],
        strides=[k_size, 1],
        block_shape=[BM, BK],
    )
    b_desc = tl.make_tensor_descriptor(
        b_ptr + expert.to(tl.int64) * k_size * n_size,
        shape=[k_size, n_size],
        strides=[n_size, 1],
        block_shape=[BK, BN],
    )
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, k_size, BK):
        a = a_desc.load([local_row, k])
        b = b_desc.load([k, col_tile * BN])
        acc = tl.dot(a, b, acc)

    rows = row_start + tl.arange(0, BM)
    row_mask = (rows < end) & (rows < total_rows)
    a_scale = tl.load(as_ptr + rows, mask=row_mask, other=0.0)
    b_scale = tl.load(bs_ptr + expert)
    acc = acc * (a_scale[:, None] * b_scale)

    out_desc = tl.make_tensor_descriptor(
        out_ptr + prev_end.to(tl.int64) * n_size,
        shape=[m_len, n_size],
        strides=[n_size, 1],
        block_shape=[BM, BN],
    )
    out_desc.store([local_row, col_tile * BN], acc.to(tl.bfloat16))


@triton.jit
def _tma_grouped_mm_fp8_nt_kernel(
    a_ptr,
    as_ptr,
    b_ptr,
    bs_ptr,
    offs_ptr,
    out_ptr,
    total_rows,
    k_size: tl.constexpr,
    n_size: tl.constexpr,
    NUM_EXPERTS: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    tile = tl.program_id(0)
    col_tiles: tl.constexpr = tl.cdiv(n_size, BN)
    pid = tile // col_tiles
    col_tile = tile % col_tiles

    low = 0
    high = NUM_EXPERTS
    while low < high:
        mid = (low + high) // 2
        end = tl.load(offs_ptr + mid)
        if end // BM + mid + 1 > pid:
            high = mid
        else:
            low = mid + 1
    expert = low
    if expert >= NUM_EXPERTS:
        return
    prev_end = tl.load(offs_ptr + expert - 1, mask=expert > 0, other=0)
    end = tl.load(offs_ptr + expert)
    local_tile = pid - (prev_end // BM + expert)
    row_start = prev_end + local_tile * BM
    if (row_start >= end) | (row_start >= total_rows):
        return
    m_len = tl.minimum(end, total_rows) - prev_end
    local_row = local_tile * BM

    a_desc = tl.make_tensor_descriptor(
        a_ptr + prev_end.to(tl.int64) * k_size,
        shape=[m_len, k_size],
        strides=[k_size, 1],
        block_shape=[BM, BK],
    )
    b_desc = tl.make_tensor_descriptor(
        b_ptr + expert.to(tl.int64) * n_size * k_size,
        shape=[n_size, k_size],
        strides=[k_size, 1],
        block_shape=[BN, BK],
    )
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, k_size, BK):
        a = a_desc.load([local_row, k])
        b = b_desc.load([col_tile * BN, k])
        acc = tl.dot(a, tl.trans(b), acc)

    rows = row_start + tl.arange(0, BM)
    row_mask = (rows < end) & (rows < total_rows)
    a_scale = tl.load(as_ptr + rows, mask=row_mask, other=0.0)
    b_scale = tl.load(bs_ptr + expert)
    acc = acc * (a_scale[:, None] * b_scale)

    out_desc = tl.make_tensor_descriptor(
        out_ptr + prev_end.to(tl.int64) * n_size,
        shape=[m_len, n_size],
        strides=[n_size, 1],
        block_shape=[BM, BN],
    )
    out_desc.store([local_row, col_tile * BN], acc.to(tl.bfloat16))


def run_grouped_mm_fp8_prequant(
    a_fp8: torch.Tensor,
    a_scales: torch.Tensor,
    w_fp8: torch.Tensor,
    w_scales: torch.Tensor,
    offs: torch.Tensor,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    total_rows, k_size = a_fp8.shape
    num_experts, b_k, n_size = w_fp8.shape
    if k_size != b_k:
        raise ValueError(f"grouped_mm_fp8 K mismatch: {k_size} != {b_k}")
    out = torch.empty((total_rows, n_size), device=a_fp8.device, dtype=out_dtype)
    if total_rows == 0 or n_size == 0:
        return out

    if (
        FUSE_FP8_TMA
        and hasattr(tl, "make_tensor_descriptor")
        and out_dtype == torch.bfloat16
        and k_size % 128 == 0
        and n_size % 16 == 0
    ):
        is_nn = (
            w_fp8.stride(2) == 1
            and w_fp8.stride(1) == n_size
            and w_fp8.stride(0) == k_size * n_size
        )
        is_nt = (
            w_fp8.stride(1) == 1
            and w_fp8.stride(2) == k_size
            and w_fp8.stride(0) == k_size * n_size
        )
        if is_nn:
            w_nt = getattr(w_fp8, "_halo_fp8_fwd_nt", None)
            if w_nt is not None:
                w_fp8 = w_nt
                is_nn = False
                is_nt = True
        if is_nn or is_nt:
            _ensure_tma_allocator()
            if total_rows >= 16384:
                bm = 128
                bn = 256 if n_size >= 2048 else 128
                bk, nw, ns = 128, 8, 3
            else:
                bm = 64
                bn = 256 if n_size >= 2048 else 128
                bk, nw, ns = 128, (8 if bn == 256 else 4), 3
            row_tiles = total_rows // bm + num_experts
            kernel = _tma_grouped_mm_fp8_nn_kernel if is_nn else _tma_grouped_mm_fp8_nt_kernel
            kernel[(row_tiles * triton.cdiv(n_size, bn),)](
                a_fp8,
                a_scales,
                w_fp8,
                w_scales,
                offs,
                out,
                total_rows,
                k_size,
                n_size,
                NUM_EXPERTS=num_experts,
                BM=bm,
                BN=bn,
                BK=bk,
                num_warps=nw,
                num_stages=ns,
            )
            return out

    if n_size >= 2048 and total_rows >= 16384:
        bm, bn, bk, nw, ns = 128, 256, 64, 8, 3
    else:
        bm, bn, bk, nw, ns = 64, 128, 64, 4, 3
    row_tiles = total_rows // bm + num_experts
    _grouped_mm_fp8_kernel[(row_tiles * triton.cdiv(n_size, bn),)](
        a_fp8,
        a_scales,
        w_fp8,
        w_scales,
        offs,
        out,
        total_rows,
        k_size,
        n_size,
        a_fp8.stride(0),
        a_fp8.stride(1),
        w_fp8.stride(0),
        w_fp8.stride(1),
        w_fp8.stride(2),
        out.stride(0),
        out.stride(1),
        NUM_EXPERTS=num_experts,
        BM=bm,
        BN=bn,
        BK=bk,
        num_warps=nw,
        num_stages=ns,
    )
    return out


def _run_grouped_mm_fp8(
    mat_a: torch.Tensor,
    w_fp8: torch.Tensor,
    w_scales: torch.Tensor,
    offs: torch.Tensor,
) -> torch.Tensor:
    total_rows, k_size = mat_a.shape
    num_experts, b_k, n_size = w_fp8.shape
    if k_size != b_k:
        raise ValueError(f"grouped_mm_fp8 K mismatch: {k_size} != {b_k}")
    if total_rows == 0 or n_size == 0:
        return torch.empty((total_rows, n_size), device=mat_a.device, dtype=mat_a.dtype)
    a_fp8, a_scales = quant_row_fp8(mat_a)
    return run_grouped_mm_fp8_prequant(a_fp8, a_scales, w_fp8, w_scales, offs, out_dtype=mat_a.dtype)


class _FrozenFP8GroupedMM(torch.autograd.Function):
    @staticmethod
    def forward(ctx, mat_a: torch.Tensor, w_fp8: torch.Tensor, w_scales: torch.Tensor, offs: torch.Tensor):
        ctx.save_for_backward(w_fp8, w_scales, offs)
        return _run_grouped_mm_fp8(mat_a, w_fp8, w_scales, offs)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        w_fp8, w_scales, offs = ctx.saved_tensors
        if not ctx.needs_input_grad[0]:
            return None, None, None, None
        grad_a = _run_grouped_mm_fp8(grad_output, w_fp8.transpose(-2, -1), w_scales, offs)
        return grad_a, None, None, None


def grouped_mm_fp8_sm120(
    mat_a: torch.Tensor,
    w_fp8: torch.Tensor,
    w_scales: torch.Tensor,
    offs: torch.Tensor,
) -> torch.Tensor:
    return _FrozenFP8GroupedMM.apply(mat_a, w_fp8, w_scales, offs.to(torch.int32))


_QUANTIZED_COUNT = 0


def maybe_quantize_frozen_expert_param(param: torch.Tensor) -> torch.Tensor | None:
    """Lazily quantize a frozen 3D BF16 expert weight in-place on SM120 and return its FP32 per-expert scales."""
    global _QUANTIZED_COUNT
    if param.dtype in (_FP8_DTYPE, torch.uint8):
        return getattr(param, FP8_SCALE_ATTR, None)
    if (
        not FUSE_FP8_EXPERTS
        or param.requires_grad
        or not param.is_cuda
        or param.dtype != torch.bfloat16
        or param.ndim != 3
        or torch.cuda.get_device_capability(param.device)[0] < 9
    ):
        return None
    with torch.no_grad():
        w = param.data
        scales = (w.abs().amax(dim=(1, 2)).float() / _FP8_MAX).clamp_min(1e-12).contiguous()
        w_fp8 = (w.float() / scales[:, None, None]).clamp(-_FP8_MAX, _FP8_MAX).to(_FP8_DTYPE).contiguous()
        param.data = w_fp8
        setattr(param, FP8_SCALE_ATTR, scales)
        _QUANTIZED_COUNT += 1
        if _QUANTIZED_COUNT == 1:
            logger.info("Lazily quantizing frozen SM120 MoE expert weights to FP8 in-place")
    return scales


def quantize_frozen_inkling_experts_fp8(model: torch.nn.Module) -> int:
    """Quantize frozen 3D BF16 MoE expert weights to FP8 in-place on SM120, freeing half their VRAM."""
    if not FUSE_FP8_EXPERTS or not torch.cuda.is_available():
        return 0
    cap = torch.cuda.get_device_capability()
    has_fp4 = cap[0] in (10, 12)
    cache_hopper_nt = (
        cap[0] == 9
        and torch.cuda.get_device_properties(0).total_memory >= 100 * (1024**3)
        and env_flag("HALO_INKLING_HOPPER_FP8_NT", True)
    )
    use_mxfp4_bwd = has_fp4 and env_flag("HALO_INKLING_MXFP4_BWD", True)
    use_nvfp4_fwd = has_fp4 and env_flag("HALO_INKLING_NVFP4_FWD", True)
    use_mxfp4_gu_fwd = has_fp4 and env_flag("HALO_INKLING_MXFP4_GU_FWD", False)
    if use_mxfp4_bwd or use_mxfp4_gu_fwd:
        from halo.kernels.grouped_mm_mxfp4_sm120 import quant_mxfp4  # noqa: PLC0415
    if use_nvfp4_fwd:
        from halo.kernels.grouped_mm_nvfp4_sm120 import quant_nvfp4_weights_3d  # noqa: PLC0415

    moe_modules = [m for m in model.modules() if hasattr(m, "_expert_base_proj")]
    n_moe = len(moe_modules)
    edge_fp8 = max(1, n_moe // 6)
    nvfp4_edge = min(2, n_moe // 4)
    quantized = 0
    freed_bytes = 0
    for moe_idx, module in enumerate(moe_modules):
        allow_nvfp4 = use_nvfp4_fwd and (nvfp4_edge <= moe_idx < n_moe - nvfp4_edge)
        allow_mxfp4_gu = (not use_nvfp4_fwd) and use_mxfp4_gu_fwd and (edge_fp8 <= moe_idx < n_moe - edge_fp8)
        for attr in ("gate_up_proj", "gate_proj", "up_proj", "down_proj"):
            param = getattr(module, attr, None)
            if (
                not isinstance(param, torch.nn.Parameter)
                or param.requires_grad
                or not param.is_cuda
                or param.dtype != torch.bfloat16
                or param.ndim != 3
                or torch.cuda.get_device_capability(param.device)[0] < 9
            ):
                continue
            with torch.no_grad():
                w = param.data
                E, K, N = w.shape
                scales = (w.abs().amax(dim=(1, 2)).float() / _FP8_MAX).clamp_min(1e-12).contiguous()
                fwd_q = fwd_s = nv_q = nv_s = nv_gs = bwd_q = bwd_s = None
                if allow_nvfp4 and attr in ("gate_up_proj", "down_proj") and K % 128 == 0 and N % 128 == 0:
                    w_fwd_t = w.transpose(1, 2).contiguous()
                    nv_q, nv_s, nv_gs = quant_nvfp4_weights_3d(w_fwd_t)
                    del w_fwd_t
                elif allow_mxfp4_gu and attr == "gate_up_proj" and K % 128 == 0 and N % 128 == 0:
                    w_fwd_t = w.transpose(1, 2).contiguous()
                    fwd_q, fwd_s = quant_mxfp4(w_fwd_t.view(E * N, K))
                    fwd_q = fwd_q.view(E, N, K // 2).contiguous()
                    fwd_s = fwd_s.view(E, N, K // 32).contiguous()
                    del w_fwd_t
                else:
                    w_fp8 = (w.float() / scales[:, None, None]).clamp(-_FP8_MAX, _FP8_MAX).to(_FP8_DTYPE).contiguous()
                if use_mxfp4_bwd and K % 128 == 0 and N % 128 == 0:
                    bwd_q, bwd_s = quant_mxfp4(w.contiguous().view(E * K, N))
                    bwd_q = bwd_q.view(E, K, N // 2).contiguous()
                    bwd_s = bwd_s.view(E, K, N // 32).contiguous()
                if nv_q is not None:
                    freed_bytes += w.numel() * w.element_size() - nv_q.numel() - nv_s.numel()
                    param.data = nv_q
                    setattr(param, "_halo_nvfp4_fwd_q", nv_q)
                    setattr(param, "_halo_nvfp4_fwd_s", nv_s)
                    setattr(param, "_halo_nvfp4_fwd_gs", nv_gs)
                    setattr(param, "_halo_orig_k", K)
                elif fwd_q is not None:
                    freed_bytes += w.numel() * w.element_size() - fwd_q.numel()
                    param.data = fwd_q
                    setattr(param, "_halo_mxfp4_fwd_q", fwd_q)
                    setattr(param, "_halo_mxfp4_fwd_s", fwd_s)
                    setattr(param, "_halo_orig_k", K)
                else:
                    freed_bytes += w.numel() * w.element_size() - w_fp8.numel() * w_fp8.element_size()
                    param.data = w_fp8
                    setattr(param, "_halo_orig_k", K)
                    if cache_hopper_nt:
                        # Hopper wgmma FP8 requires K-major B; store [E, N, K] view as [E, K, N] (stride(1)==1)
                        # so forward uses _tma_grouped_mm_fp8_nt_kernel (10x faster than _nn on SM90).
                        w_fp8_nt = w_fp8.transpose(1, 2).contiguous().transpose(1, 2)
                        setattr(param, "_halo_fp8_fwd_nt", w_fp8_nt)
                        freed_bytes -= w_fp8_nt.numel() * w_fp8_nt.element_size()
                setattr(param, FP8_SCALE_ATTR, scales)
                if bwd_q is not None:
                    setattr(param, "_halo_mxfp4_bwd_q", bwd_q)
                    setattr(param, "_halo_mxfp4_bwd_s", bwd_s)
                quantized += 1
    if quantized:
        torch.cuda.empty_cache()
        logger.info(
            f"Quantized {quantized} frozen expert weight banks to FP8 on SM120 "
            f"(freed {freed_bytes / 1024**3:.2f} GiB)"
        )
    return quantized
