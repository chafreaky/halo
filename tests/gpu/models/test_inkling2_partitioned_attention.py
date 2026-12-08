"""CUDA correctness and steady-state time of Inkling's full-attention partition against stock relative FlexAttention."""

import contextlib
import statistics
from unittest import mock

import torch

from halo.models.attention import inkling2_relative_flex as kernel
from tests.common.harness import gpu_test_main, record_check
from tests.common.rank_log import log


def _inputs(length, heads, kv_heads, width, extent, batch=1, dtype=torch.bfloat16):
    def sample(*shape):
        return torch.randn(shape, device="cuda", dtype=dtype).requires_grad_()

    return (
        sample(batch, heads, length, width),
        sample(batch, kv_heads, length, width),
        sample(batch, kv_heads, length, width),
        sample(batch, length, heads, extent).transpose(1, 2).detach().requires_grad_(),
        sample(batch, heads, length, 1),
    )


def _evaluate(inputs, positions, padding, dy):
    q, k, v, bias, sinks = inputs
    out, _ = kernel.inkling2_relative_flex_attention(
        None, q, k, v, padding, q.shape[-1] ** -0.5, position_bias=bias, position_ids=positions, sinks=sinks
    )
    grads = torch.autograd.grad(out, inputs, dy)
    return (out.detach(), *grads)


def _stock():
    return mock.patch.object(kernel, "_split_full_attention", return_value=False)


def check_partitioned_gradients():
    torch.manual_seed(1234)
    # The document break and extent both cut a sparse tile. Some queries have no near keys,
    # some no far keys, and for a left-padded prefix both masses vanish.
    length, extent = 769, 137
    positions = torch.stack(
        [
            torch.arange(length),
            torch.cat([torch.arange(211), torch.arange(84), torch.arange(length - 295)]),
        ]
    ).cuda()
    padding = torch.ones_like(positions)
    padding[0, :19] = 0
    padding[1, 440:613] = 0
    padding[1, 111::13] = 0
    for dtype in (torch.bfloat16, torch.float16):
        inputs = _inputs(length, 6, 2, 64, extent, 2, dtype)
        dy = torch.randn(2, length, 6, 64, dtype=dtype, device="cuda")
        assert kernel._split_full_attention(inputs[0], None, extent)
        with _stock():
            expected = _evaluate(inputs, positions, padding, dy)
        got = _evaluate(inputs, positions, padding, dy)
        for name, actual, reference in zip(("out", "q", "k", "v", "bias", "sink"), got, expected, strict=True):
            actual, reference = actual.float(), reference.float()
            delta = actual - reference
            rel = delta.norm() / reference.norm()
            peak = delta.abs().amax() / reference.abs().amax()
            log(f"{dtype} {name}: relative L2 {rel.item():.5g}, relative peak {peak.item():.5g}")
            tol = 0.014 if dtype == torch.bfloat16 else 0.002
            assert rel < tol and peak < 3 * tol, (dtype, name, rel, peak)
        assert not got[0][0, :19].count_nonzero()


def check_partitioned_time():
    torch.manual_seed(23)
    for length in (2048, 4096, 8192, 16384, 32768):
        inputs = _inputs(length, 24, 8, 128, 1024)
        positions = torch.arange(length, device="cuda")[None]
        dy = torch.randn(1, length, 24, 128, device="cuda", dtype=torch.bfloat16)
        assert kernel._split_full_attention(inputs[0], None, 1024)
        timings = {True: [], False: []}
        peaks = {}
        for iteration in range(6):
            for split in (False, True) if iteration % 2 == 0 else (True, False):
                with contextlib.nullcontext() if split else _stock():
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                    base = torch.cuda.memory_allocated()
                    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                    start.record()
                    _evaluate(inputs, positions, None, dy)
                    end.record()
                    end.synchronize()
                    if iteration:
                        timings[split].append(start.elapsed_time(end))
                        peaks[split] = (torch.cuda.max_memory_allocated() - base) / 2**30
        stock, candidate = (statistics.median(timings[s]) for s in (False, True))
        log(f"length={length} stock={stock:.2f}ms split={candidate:.2f}ms peak GiB={peaks}")
        assert min(stock, candidate) > 0


@gpu_test_main(exact_world_size=1, prefix="inkling2_partitioned_attention", partial_state=False)
def run(ctx) -> dict:
    checks = {}
    record_check(checks, "partitioned_gradients", check_partitioned_gradients)
    record_check(checks, "partitioned_time", check_partitioned_time)
    return {"checks": checks}


if __name__ == "__main__":
    run()
