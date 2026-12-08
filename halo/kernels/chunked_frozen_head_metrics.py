"""Bounded Triton reductions of the pinned CE kernel's in-place gradient buffer."""

import triton
import triton.language as tl
from triton.language.extra import libdevice

METRIC_BLOCK_V = 4096


@triton.jit
def mutated_gradient_metrics_kernel(
    gradient,
    labels,
    entropy,
    prediction,
    divisor,
    tanh_values,
    normalization_scale,
    row_scale_ptr,
    vocab: tl.constexpr,
    BLOCK_V: tl.constexpr,
    FUSE_EPILOGUE: tl.constexpr,
    TRACK_SCALE: tl.constexpr = False,
):
    """Reduce CE-buffer metrics and optionally transform it in place for dX."""
    row = tl.program_id(0)
    label = tl.load(labels + row)
    if label == -100:
        tl.store(entropy + row, 0.0)
        tl.store(prediction + row, 0)
        if TRACK_SCALE:
            tl.store(row_scale_ptr + row, 1e-12)
        if FUSE_EPILOGUE:
            row_normalization_scale = tl.load(normalization_scale)
            zero_gradient = libdevice.mul_rn(0.0, row_normalization_scale)
            ignored_columns = tl.arange(0, BLOCK_V)
            for block in range(tl.cdiv(vocab, BLOCK_V)):
                ignored_offsets = block * BLOCK_V + ignored_columns
                tl.store(gradient + row * vocab + ignored_offsets, zero_gradient, mask=ignored_offsets < vocab)
        return

    row_divisor = tl.load(divisor)
    if FUSE_EPILOGUE:
        row_normalization_scale = tl.load(normalization_scale)
    columns = tl.arange(0, BLOCK_V)
    row_pointer = gradient + row * vocab
    running_max = -float("inf")
    running_exp_sum = 0.0
    running_weighted_sum = 0.0
    running_argmax = vocab
    running_amax = 0.0

    for block in range(tl.cdiv(vocab, BLOCK_V)):
        offsets = block * BLOCK_V + columns
        valid = offsets < vocab
        values = tl.load(row_pointer + offsets, mask=valid, other=-float("inf"))
        ce_gradient = tl.where(valid, values, 0.0)
        values = values / row_divisor
        tile_max = tl.max(values, 0)
        tile_argmax = tl.min(tl.where(valid & (values == tile_max), offsets, vocab), 0)
        next_max = tl.maximum(running_max, tile_max)
        old_scale = tl.exp(running_max - next_max)
        exps = tl.exp(values - next_max)
        weighted = tl.where(valid, exps * values, 0.0)
        running_exp_sum = running_exp_sum * old_scale + tl.sum(exps, 0)
        running_weighted_sum = running_weighted_sum * old_scale + tl.sum(weighted, 0)
        running_argmax = tl.where(
            tile_max > running_max,
            tile_argmax,
            tl.where(tile_max == running_max, tl.minimum(running_argmax, tile_argmax), running_argmax),
        )
        running_max = next_max
        if FUSE_EPILOGUE:
            tanh_value = tl.load(tanh_values + row * vocab + offsets, mask=valid, other=0.0).to(tl.float32)
            derivative = 1.0 - libdevice.mul_rn(tanh_value, tanh_value)
            transformed = ce_gradient * derivative
            transformed = transformed * row_normalization_scale
            if TRACK_SCALE:
                running_amax = tl.maximum(running_amax, tl.max(tl.abs(transformed), 0))
            tl.store(row_pointer + offsets, transformed, mask=valid)

    row_entropy = running_max + tl.log(running_exp_sum) - running_weighted_sum / running_exp_sum
    tl.store(entropy + row, row_entropy)
    tl.store(prediction + row, running_argmax)
    if TRACK_SCALE:
        tl.store(row_scale_ptr + row, tl.maximum(running_amax / 448.0, 1e-12))


@triton.jit
def softcap_bf16_to_fp32_kernel(
    in_ptr,
    out_logits_ptr,
    out_tanh_ptr,
    in_stride,
    vocab: tl.constexpr,
    softcap,
    inv_softcap,
    BLOCK_V: tl.constexpr,
):
    """Single-pass softcap: reads BF16 logits [M, vocab_pad], writes FP32 softcapped logits and BF16 tanh."""
    row = tl.program_id(0).to(tl.int64)
    col_block = tl.program_id(1).to(tl.int64)
    offs = col_block * BLOCK_V + tl.arange(0, BLOCK_V)
    mask = offs < vocab
    x = tl.load(in_ptr + row * in_stride + offs, mask=mask, other=0.0).to(tl.float32)
    t = libdevice.tanh(x * inv_softcap)
    tl.store(out_tanh_ptr + row * vocab + offs, t.to(out_tanh_ptr.dtype.element_ty), mask=mask)
    tl.store(out_logits_ptr + row * vocab + offs, t * softcap, mask=mask)


@triton.jit
def quant_row_fp8_pad_from_scale_kernel(
    in_ptr,
    out_ptr,
    scale_ptr,
    vocab: tl.constexpr,
    vocab_pad: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    """Single-pass 2D-parallel FP8 quantization using precomputed row scales."""
    row = tl.program_id(0).to(tl.int64)
    col_block = tl.program_id(1).to(tl.int64)
    offs = col_block * BLOCK_V + tl.arange(0, BLOCK_V)
    in_mask = offs < vocab
    out_mask = offs < vocab_pad
    inv_scale = 1.0 / tl.load(scale_ptr + row)
    x = tl.load(in_ptr + row * vocab + offs, mask=in_mask, other=0.0).to(tl.float32)
    q = tl.clamp(x * inv_scale, -448.0, 448.0).to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + row * vocab_pad + offs, q, mask=out_mask)
