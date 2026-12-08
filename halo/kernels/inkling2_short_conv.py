"""Fused Triton kernels for Inkling-2 ShortConvolution and DynamicShortConvolution.

Eliminates:
- Python per-lag loops, F.pad, torch.where, index_add, and FP32 copies (~11k+ launches on 1024x1)
- Materialization of the ~640 MiB/layer [B, S, num_heads, head_dim, K] FP32 unfold/weights tensors
  in DynamicShortConvolution (saving ~4.8 GiB across the 8 full-attention layers on 2048x5)
- All activation saves in frozen-weight ShortConvolution (0 bytes saved for backward)

100% CUDA-Graph-safe (zero host syncs, branchless document-boundary masking via position_ids).
"""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl

from halo.env import env_flag

FUSE_SHORT_CONV = env_flag("HALO_INKLING_SHORT_CONV", True)


@triton.jit
def _short_conv_fwd_kernel(
    x_ptr,
    w_ptr,
    b_ptr,
    pos_ptr,
    mask_ptr,
    y_ptr,
    S,
    H: tl.constexpr,
    K: tl.constexpr,
    INV_SCALE: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    HAS_POS: tl.constexpr,
    HAS_MASK: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    pid_bs = tl.program_id(0)
    pid_h = tl.program_id(1)
    num_s_tiles = tl.cdiv(S, BLOCK_S)
    batch = pid_bs // num_s_tiles
    s_tile = pid_bs % num_s_tiles

    offs_s = s_tile * BLOCK_S + tl.arange(0, BLOCK_S)
    offs_h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    s_mask = offs_s < S
    h_mask = offs_h < H
    mask = s_mask[:, None] & h_mask[None, :]

    base_b = batch.to(tl.int64) * S * H
    bs_base = batch.to(tl.int64) * S
    x_cur = tl.load(x_ptr + base_b + offs_s[:, None].to(tl.int64) * H + offs_h[None, :], mask=mask, other=0.0).to(
        tl.float32
    )
    acc = x_cur
    if HAS_BIAS:
        bias = tl.load(b_ptr + offs_h, mask=h_mask, other=0.0).to(tl.float32)
        acc = acc + bias[None, :]

    if HAS_POS:
        pos = tl.load(pos_ptr + bs_base + offs_s, mask=s_mask, other=0)
    if HAS_MASK:
        cm_cur = (tl.load(mask_ptr + bs_base + offs_s, mask=s_mask, other=0) != 0).to(tl.float32)

    # causal_conv1d uses w[c, K - 1 - lag] for lag in 0..K-1
    for lag in tl.static_range(K):
        w_lag = tl.load(w_ptr + offs_h.to(tl.int64) * K + (K - 1 - lag), mask=h_mask, other=0.0).to(tl.float32)
        if lag == 0:
            if HAS_MASK:
                acc = acc + (x_cur * cm_cur[:, None]) * w_lag[None, :]
            else:
                acc = acc + x_cur * w_lag[None, :]
        else:
            src_s = offs_s - lag
            valid_s = s_mask & (offs_s >= lag)
            if HAS_POS:
                valid_s = valid_s & (pos >= lag)
            if HAS_MASK:
                cm_lag = tl.load(mask_ptr + bs_base + src_s, mask=valid_s, other=0) != 0
                valid_s = valid_s & cm_lag
            x_lag = tl.load(
                x_ptr + base_b + src_s[:, None].to(tl.int64) * H + offs_h[None, :],
                mask=valid_s[:, None] & h_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            acc = acc + x_lag * w_lag[None, :]

    out = (acc * INV_SCALE).to(y_ptr.dtype.element_ty)
    tl.store(y_ptr + base_b + offs_s[:, None].to(tl.int64) * H + offs_h[None, :], out, mask=mask)


@triton.jit
def _short_conv_bwd_kernel(
    dy_ptr,
    w_ptr,
    pos_ptr,
    mask_ptr,
    dx_ptr,
    S,
    H: tl.constexpr,
    K: tl.constexpr,
    INV_SCALE: tl.constexpr,
    HAS_POS: tl.constexpr,
    HAS_MASK: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    pid_bs = tl.program_id(0)
    pid_h = tl.program_id(1)
    num_s_tiles = tl.cdiv(S, BLOCK_S)
    batch = pid_bs // num_s_tiles
    s_tile = pid_bs % num_s_tiles

    offs_s = s_tile * BLOCK_S + tl.arange(0, BLOCK_S)
    offs_h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    s_mask = offs_s < S
    h_mask = offs_h < H
    mask = s_mask[:, None] & h_mask[None, :]

    base_b = batch.to(tl.int64) * S * H
    bs_base = batch.to(tl.int64) * S
    dy_cur = tl.load(dy_ptr + base_b + offs_s[:, None].to(tl.int64) * H + offs_h[None, :], mask=mask, other=0.0).to(
        tl.float32
    )
    acc_conv = tl.zeros((BLOCK_S, BLOCK_H), dtype=tl.float32)

    for lag in tl.static_range(K):
        w_lag = tl.load(w_ptr + offs_h.to(tl.int64) * K + (K - 1 - lag), mask=h_mask, other=0.0).to(tl.float32)
        if lag == 0:
            acc_conv = acc_conv + dy_cur * w_lag[None, :]
        else:
            fut_s = offs_s + lag
            valid_f = s_mask & (fut_s < S)
            if HAS_POS:
                pos_f = tl.load(pos_ptr + bs_base + fut_s, mask=valid_f, other=0)
                valid_f = valid_f & (pos_f >= lag)
            dy_fut = tl.load(
                dy_ptr + base_b + fut_s[:, None].to(tl.int64) * H + offs_h[None, :],
                mask=valid_f[:, None] & h_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            acc_conv = acc_conv + dy_fut * w_lag[None, :]

    if HAS_MASK:
        cm_cur = (tl.load(mask_ptr + bs_base + offs_s, mask=s_mask, other=0) != 0).to(tl.float32)
        acc = dy_cur + acc_conv * cm_cur[:, None]
    else:
        acc = dy_cur + acc_conv

    dx = (acc * INV_SCALE).to(dx_ptr.dtype.element_ty)
    tl.store(dx_ptr + base_b + offs_s[:, None].to(tl.int64) * H + offs_h[None, :], dx, mask=mask)


class _FusedShortConv(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        position_ids: torch.Tensor | None,
        conv_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        x_c = x.contiguous()
        w_c = weight.contiguous()
        b_c = bias.contiguous() if bias is not None else None
        pos_c = position_ids.contiguous() if position_ids is not None else None
        mask_c = conv_mask.contiguous() if conv_mask is not None else None
        B, S, H = x_c.shape
        K = w_c.shape[1]
        y = torch.empty_like(x_c)
        inv_scale = 1.0 / math.sqrt(K + 1)
        block_s, block_h = 64, 128
        grid = (B * triton.cdiv(S, block_s), triton.cdiv(H, block_h))
        _short_conv_fwd_kernel[grid](
            x_c,
            w_c,
            b_c if b_c is not None else w_c,
            pos_c if pos_c is not None else w_c,
            mask_c if mask_c is not None else w_c,
            y,
            S,
            H=H,
            K=K,
            INV_SCALE=inv_scale,
            HAS_BIAS=b_c is not None,
            HAS_POS=pos_c is not None,
            HAS_MASK=mask_c is not None,
            BLOCK_S=block_s,
            BLOCK_H=block_h,
            num_warps=4,
        )
        # Zero activation memory saved: only frozen weight and tiny int64 position_ids / conv_mask!
        ctx.save_for_backward(w_c, pos_c, mask_c)
        ctx.inv_scale = inv_scale
        return y

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        w_c, pos_c, mask_c = ctx.saved_tensors
        dy_c = dy.contiguous()
        B, S, H = dy_c.shape
        K = w_c.shape[1]
        dx = torch.empty_like(dy_c)
        block_s, block_h = 64, 128
        grid = (B * triton.cdiv(S, block_s), triton.cdiv(H, block_h))
        _short_conv_bwd_kernel[grid](
            dy_c,
            w_c,
            pos_c if pos_c is not None else w_c,
            mask_c if mask_c is not None else w_c,
            dx,
            S,
            H=H,
            K=K,
            INV_SCALE=ctx.inv_scale,
            HAS_POS=pos_c is not None,
            HAS_MASK=mask_c is not None,
            BLOCK_S=block_s,
            BLOCK_H=block_h,
            num_warps=4,
        )
        return dx, None, None, None, None


def fused_short_conv(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    position_ids: torch.Tensor | None,
    conv_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    return _FusedShortConv.apply(x, weight, bias, position_ids, conv_mask)


@triton.jit
def _dyn_short_conv_fwd_kernel(
    x_ptr,
    dw_ptr,
    sw_ptr,
    pos_ptr,
    mask_ptr,
    y_ptr,
    S,
    H: tl.constexpr,
    NUM_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    K: tl.constexpr,
    INV_SCALE: tl.constexpr,
    HAS_POS: tl.constexpr,
    HAS_MASK: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid_bs = tl.program_id(0)
    head = tl.program_id(1)
    num_s_tiles = tl.cdiv(S, BLOCK_S)
    batch = pid_bs // num_s_tiles
    s_tile = pid_bs % num_s_tiles

    offs_s = s_tile * BLOCK_S + tl.arange(0, BLOCK_S)
    offs_d = tl.arange(0, BLOCK_D)
    s_mask = offs_s < S
    d_mask = offs_d < HEAD_DIM
    mask = s_mask[:, None] & d_mask[None, :]

    offs_c = head * HEAD_DIM + offs_d
    base_b = batch.to(tl.int64) * S * H
    bs_base = batch.to(tl.int64) * S
    dw_base = batch.to(tl.int64) * S * NUM_HEADS * K + head.to(tl.int64) * K

    x_cur = tl.load(x_ptr + base_b + offs_s[:, None].to(tl.int64) * H + offs_c[None, :], mask=mask, other=0.0).to(
        tl.float32
    )
    acc = x_cur

    if HAS_POS:
        pos = tl.load(pos_ptr + bs_base + offs_s, mask=s_mask, other=0)
    if HAS_MASK:
        cm_cur = (tl.load(mask_ptr + bs_base + offs_s, mask=s_mask, other=0) != 0).to(tl.float32)

    for lag in tl.static_range(K):
        w_stat = tl.load(sw_ptr + lag * H + offs_c, mask=d_mask, other=0.0).to(tl.float32)
        w_dyn = tl.load(
            dw_ptr + dw_base + offs_s.to(tl.int64) * (NUM_HEADS * K) + lag, mask=s_mask, other=0.0
        ).to(tl.float32)
        w_eff = w_stat[None, :] + w_dyn[:, None]
        if lag == 0:
            if HAS_MASK:
                acc = acc + (x_cur * cm_cur[:, None]) * w_eff
            else:
                acc = acc + x_cur * w_eff
        else:
            src_s = offs_s - lag
            valid_s = s_mask & (offs_s >= lag)
            if HAS_POS:
                valid_s = valid_s & (pos >= lag)
            if HAS_MASK:
                cm_lag = tl.load(mask_ptr + bs_base + src_s, mask=valid_s, other=0) != 0
                valid_s = valid_s & cm_lag
            x_lag = tl.load(
                x_ptr + base_b + src_s[:, None].to(tl.int64) * H + offs_c[None, :],
                mask=valid_s[:, None] & d_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            acc = acc + x_lag * w_eff

    out = (acc * INV_SCALE).to(y_ptr.dtype.element_ty)
    tl.store(y_ptr + base_b + offs_s[:, None].to(tl.int64) * H + offs_c[None, :], out, mask=mask)


@triton.jit
def _dyn_short_conv_bwd_kernel(
    dy_ptr,
    x_ptr,
    dw_ptr,
    sw_ptr,
    pos_ptr,
    mask_ptr,
    dx_ptr,
    ddw_ptr,
    S,
    H: tl.constexpr,
    NUM_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    K: tl.constexpr,
    INV_SCALE: tl.constexpr,
    HAS_POS: tl.constexpr,
    HAS_MASK: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid_bs = tl.program_id(0)
    head = tl.program_id(1)
    num_s_tiles = tl.cdiv(S, BLOCK_S)
    batch = pid_bs // num_s_tiles
    s_tile = pid_bs % num_s_tiles

    offs_s = s_tile * BLOCK_S + tl.arange(0, BLOCK_S)
    offs_d = tl.arange(0, BLOCK_D)
    s_mask = offs_s < S
    d_mask = offs_d < HEAD_DIM
    mask = s_mask[:, None] & d_mask[None, :]

    offs_c = head * HEAD_DIM + offs_d
    base_b = batch.to(tl.int64) * S * H
    bs_base = batch.to(tl.int64) * S
    dw_base = batch.to(tl.int64) * S * NUM_HEADS * K + head.to(tl.int64) * K

    dy_cur = tl.load(dy_ptr + base_b + offs_s[:, None].to(tl.int64) * H + offs_c[None, :], mask=mask, other=0.0).to(
        tl.float32
    )
    acc_conv = tl.zeros((BLOCK_S, BLOCK_D), dtype=tl.float32)

    if HAS_POS:
        pos = tl.load(pos_ptr + bs_base + offs_s, mask=s_mask, other=0)
    if HAS_MASK:
        cm_cur = (tl.load(mask_ptr + bs_base + offs_s, mask=s_mask, other=0) != 0).to(tl.float32)

    for lag in tl.static_range(K):
        w_stat = tl.load(sw_ptr + lag * H + offs_c, mask=d_mask, other=0.0).to(tl.float32)

        if lag == 0:
            x_lag = tl.load(
                x_ptr + base_b + offs_s[:, None].to(tl.int64) * H + offs_c[None, :],
                mask=mask,
                other=0.0,
            ).to(tl.float32)
            if HAS_MASK:
                x_lag = x_lag * cm_cur[:, None]
            w_dyn_cur = tl.load(
                dw_ptr + dw_base + offs_s.to(tl.int64) * (NUM_HEADS * K) + lag, mask=s_mask, other=0.0
            ).to(tl.float32)
            acc_conv = acc_conv + dy_cur * (w_stat[None, :] + w_dyn_cur[:, None])
        else:
            src_s = offs_s - lag
            valid_src = s_mask & (offs_s >= lag)
            if HAS_POS:
                valid_src = valid_src & (pos >= lag)
            if HAS_MASK:
                cm_lag = tl.load(mask_ptr + bs_base + src_s, mask=valid_src, other=0) != 0
                valid_src = valid_src & cm_lag
            x_lag = tl.load(
                x_ptr + base_b + src_s[:, None].to(tl.int64) * H + offs_c[None, :],
                mask=valid_src[:, None] & d_mask[None, :],
                other=0.0,
            ).to(tl.float32)

            fut_s = offs_s + lag
            valid_fut = s_mask & (fut_s < S)
            if HAS_POS:
                pos_f = tl.load(pos_ptr + bs_base + fut_s, mask=valid_fut, other=0)
                valid_fut = valid_fut & (pos_f >= lag)
            dy_fut = tl.load(
                dy_ptr + base_b + fut_s[:, None].to(tl.int64) * H + offs_c[None, :],
                mask=valid_fut[:, None] & d_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            w_dyn_fut = tl.load(
                dw_ptr + dw_base + fut_s.to(tl.int64) * (NUM_HEADS * K) + lag, mask=valid_fut, other=0.0
            ).to(tl.float32)
            acc_conv = acc_conv + dy_fut * (w_stat[None, :] + w_dyn_fut[:, None])

        ddw_lag = tl.sum(dy_cur * x_lag, axis=1) * INV_SCALE
        tl.store(
            ddw_ptr + dw_base + offs_s.to(tl.int64) * (NUM_HEADS * K) + lag,
            ddw_lag.to(ddw_ptr.dtype.element_ty),
            mask=s_mask,
        )

    if HAS_MASK:
        acc_dx = dy_cur + acc_conv * cm_cur[:, None]
    else:
        acc_dx = dy_cur + acc_conv
    dx = (acc_dx * INV_SCALE).to(dx_ptr.dtype.element_ty)
    tl.store(dx_ptr + base_b + offs_s[:, None].to(tl.int64) * H + offs_c[None, :], dx, mask=mask)


class _FusedDynamicShortConv(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        dynamic_weights: torch.Tensor,
        static_weight: torch.Tensor,
        position_ids: torch.Tensor | None,
        conv_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        x_c = x.contiguous()
        dw_c = dynamic_weights.contiguous()
        sw_c = static_weight.contiguous()
        pos_c = position_ids.contiguous() if position_ids is not None else None
        mask_c = conv_mask.contiguous() if conv_mask is not None else None
        B, S, H = x_c.shape
        num_heads = dw_c.shape[2]
        K = dw_c.shape[3]
        head_dim = H // num_heads
        block_d = triton.next_power_of_2(head_dim)
        block_s = 64
        inv_scale = 1.0 / math.sqrt(2 * K + 1)
        y = torch.empty_like(x_c)
        grid = (B * triton.cdiv(S, block_s), num_heads)
        _dyn_short_conv_fwd_kernel[grid](
            x_c,
            dw_c,
            sw_c,
            pos_c if pos_c is not None else sw_c,
            mask_c if mask_c is not None else sw_c,
            y,
            S,
            H=H,
            NUM_HEADS=num_heads,
            HEAD_DIM=head_dim,
            K=K,
            INV_SCALE=inv_scale,
            HAS_POS=pos_c is not None,
            HAS_MASK=mask_c is not None,
            BLOCK_S=block_s,
            BLOCK_D=block_d,
            num_warps=4,
        )
        # Only saves BF16 x (45 MiB) + dynamic_weights (1.6 MiB) instead of 640 MiB FP32 unfold/weights!
        ctx.save_for_backward(x_c, dw_c, sw_c, pos_c, mask_c)
        ctx.inv_scale = inv_scale
        return y

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        x_c, dw_c, sw_c, pos_c, mask_c = ctx.saved_tensors
        dy_c = dy.contiguous()
        B, S, H = dy_c.shape
        num_heads = dw_c.shape[2]
        K = dw_c.shape[3]
        head_dim = H // num_heads
        block_d = triton.next_power_of_2(head_dim)
        block_s = 64
        dx = torch.empty_like(dy_c)
        ddw = torch.empty_like(dw_c)
        grid = (B * triton.cdiv(S, block_s), num_heads)
        _dyn_short_conv_bwd_kernel[grid](
            dy_c,
            x_c,
            dw_c,
            sw_c,
            pos_c if pos_c is not None else sw_c,
            mask_c if mask_c is not None else sw_c,
            dx,
            ddw,
            S,
            H=H,
            NUM_HEADS=num_heads,
            HEAD_DIM=head_dim,
            K=K,
            INV_SCALE=ctx.inv_scale,
            HAS_POS=pos_c is not None,
            HAS_MASK=mask_c is not None,
            BLOCK_S=block_s,
            BLOCK_D=block_d,
            num_warps=4,
        )
        return dx, ddw, None, None, None


def fused_dynamic_short_conv(
    x: torch.Tensor,
    dynamic_weights: torch.Tensor,
    static_weight: torch.Tensor,
    position_ids: torch.Tensor | None,
    conv_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    return _FusedDynamicShortConv.apply(x, dynamic_weights, static_weight, position_ids, conv_mask)
