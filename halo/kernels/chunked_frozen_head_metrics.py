"""Bounded Triton reductions of the pinned CE kernel's in-place gradient buffer."""

import triton
import triton.language as tl

METRIC_BLOCK_V = 4096


@triton.jit
def mutated_gradient_metrics_kernel(
    gradient,
    labels,
    entropy,
    prediction,
    divisor,
    vocab: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    """Metrics from the CE-mutated row without modifying the buffer needed later for dX."""
    row = tl.program_id(0)
    label = tl.load(labels + row)
    if label == -100:
        tl.store(entropy + row, 0.0)
        tl.store(prediction + row, 0)
        return

    row_divisor = tl.load(divisor)
    columns = tl.arange(0, BLOCK_V)
    row_pointer = gradient + row * vocab
    running_max = -float("inf")
    running_exp_sum = 0.0
    running_weighted_sum = 0.0
    running_argmax = vocab

    for block in range(tl.cdiv(vocab, BLOCK_V)):
        offsets = block * BLOCK_V + columns
        valid = offsets < vocab
        values = tl.load(row_pointer + offsets, mask=valid, other=-float("inf"))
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

    row_entropy = running_max + tl.log(running_exp_sum) - running_weighted_sum / running_exp_sum
    tl.store(entropy + row, row_entropy)
    tl.store(prediction + row, running_argmax)
