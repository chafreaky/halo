#!/usr/bin/env python
"""Inkling's fused, weightless CUDA RMSNorm preserves values and gradients and combines the eager kernel launches."""

import torch
from torch.profiler import ProfilerActivity, profile
from transformers.models.inkling2.modeling_inkling2 import Inkling2UnweightedRMSNorm
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopUnweightedRMSNorm

from halo.models.families.inkling2 import apply_inkling2_patches
from tests.common.harness import gpu_test_main, record_check
from tests.common.rank_log import log


def check_norm(device):
    apply_inkling2_patches()
    gen = torch.Generator(device=device).manual_seed(427)
    for norm_cls in (Inkling2UnweightedRMSNorm, Inkling2LoopUnweightedRMSNorm):
        norm = norm_cls(eps=3e-5)
        upstream = norm_cls.forward.__wrapped__
        for dtype in (torch.float32, torch.bfloat16, torch.float16, torch.float64):
            # Irregular last width, strided groups, zero rows and rows dominated by epsilon.
            values = torch.randn(3, 9, 257, device=device, dtype=dtype, generator=gen).transpose(0, 1)
            values[0].zero_()
            values[1].mul_(1e-4)
            x = values.requires_grad_()
            probe = torch.randn(3, 9, 257, device=device, dtype=dtype, generator=gen).transpose(0, 1)
            ref = upstream(norm, x)
            actual = norm(x)
            (ref_grad,) = torch.autograd.grad(ref, x, probe)
            (grad,) = torch.autograd.grad(actual, x, probe)
            assert grad.dtype == actual.dtype == dtype
            if dtype in (torch.float16, torch.bfloat16):
                torch.testing.assert_close(actual, ref)
                torch.testing.assert_close(grad, ref_grad)
            else:
                torch.testing.assert_close(actual, ref, rtol=4e-5, atol=2e-6)
                torch.testing.assert_close(grad, ref_grad, rtol=4e-5, atol=1e-4)


def check_fused_kernels(device):
    apply_inkling2_patches()
    norm = Inkling2LoopUnweightedRMSNorm()
    gen = torch.Generator(device=device).manual_seed(29)
    x = torch.randn(1, 512, 2304, device=device, generator=gen, requires_grad=True)
    grad = torch.randn(x.shape, device=device, generator=gen)

    def launches(forward):
        torch.autograd.grad(forward(x), x, grad)
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as recording:
            torch.autograd.grad(forward(x), x, grad)
            torch.cuda.synchronize()
        events = recording.events()
        kernels = [e for e in events if e.device_type == torch.autograd.DeviceType.CUDA]
        return {e.key for e in events}, kernels

    stock_ops, stock = launches(lambda x: type(norm).forward.__wrapped__(norm, x))
    fused_ops, fused = launches(norm)
    log(f"FP32 RMSNorm, forward and backward: {len(stock)} stock CUDA launches; {len(fused)} fused CUDA launches.")
    log(f"Fused CUDA events: {[e.name for e in fused]}")
    assert "aten::_fused_rms_norm" not in stock_ops
    assert {"aten::_fused_rms_norm", "aten::_fused_rms_norm_backward"} <= fused_ops
    assert 0 < len(fused) < len(stock)


@gpu_test_main(exact_world_size=1, prefix="inkling2_unweighted_norm", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    record_check(checks, "values_and_gradients", lambda: check_norm(ctx.device))
    record_check(checks, "fused_fp32_kernels", lambda: check_fused_kernels(ctx.device))
    return {"checks": checks}


if __name__ == "__main__":
    run()
