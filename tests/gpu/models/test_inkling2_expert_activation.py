#!/usr/bin/env python
"""Inkling's expert activation reads strided projection halves with one CUDA kernel per direction."""

from types import SimpleNamespace

import torch
from torch.profiler import ProfilerActivity, profile
from transformers.models.inkling2.modeling_inkling2 import Inkling2SoftcappedSwiGLU
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopSoftcappedSwiGLU

from halo.models.families.inkling2 import apply_inkling2_patches
from tests.common.harness import gpu_test_main, record_check
from tests.common.rank_log import log


def check_activation(device):
    apply_inkling2_patches()
    gen = torch.Generator(device=device).manual_seed(32)
    config = SimpleNamespace(mlp_gate_softcap=3.75, mlp_up_softcap=17.0)
    for cls in (Inkling2SoftcappedSwiGLU, Inkling2LoopSoftcappedSwiGLU):
        module = cls(config)
        for dtype in (torch.bfloat16, torch.float16, torch.float32):
            inputs = torch.randn(17, 514, dtype=dtype, device=device, generator=gen) * 30
            inputs[:, ::17] = 0
            gate, up = inputs.requires_grad_().chunk(2, -1)
            probe = torch.randn(257, 17, device=device, generator=gen, dtype=dtype).t()
            ref = type(module).forward.__wrapped__(module, gate, up)
            actual = module(gate, up)
            expected_grads = torch.autograd.grad(ref, (gate, up), probe)
            grads = torch.autograd.grad(actual, (gate, up), probe)
            if dtype == torch.float32:
                torch.testing.assert_close(actual, ref, rtol=3e-6, atol=5e-6)
                torch.testing.assert_close(grads, expected_grads, rtol=5e-5, atol=4e-6)
            else:
                torch.testing.assert_close(actual, ref)
                torch.testing.assert_close(grads, expected_grads)

    # Child hooks must still see the fp32 gate and participate in both the output and its gradient.
    with module.gate_softcap.register_forward_hook(lambda layer, args, out: out + 1):
        actual = module(gate, up)
        expected = type(module).forward.__wrapped__(module, gate, up)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        torch.testing.assert_close(
            torch.autograd.grad(actual, gate, probe), torch.autograd.grad(expected, gate, probe)
        )


def check_fusion(device):
    apply_inkling2_patches()
    module = Inkling2LoopSoftcappedSwiGLU(SimpleNamespace(mlp_gate_softcap=4, mlp_up_softcap=25))
    inputs = torch.randn(257, 4608, dtype=torch.bfloat16, device=device, requires_grad=True)
    gate, up = inputs.chunk(2, -1)
    probe = torch.ones_like(gate)

    def events(forward):
        torch.autograd.grad(forward(gate, up), (gate, up), probe)
        torch.cuda.synchronize()
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as recording:
            torch.autograd.grad(forward(gate, up), (gate, up), probe)
            torch.cuda.synchronize()
        return [e.name for e in recording.events() if e.device_type == torch.autograd.DeviceType.CUDA]

    original = events(lambda g, u: type(module).forward.__wrapped__(module, g, u))
    fused = events(module)
    log(f"Expert activation forward and backward CUDA launches: stock {len(original)}, fused {len(fused)}: {fused}")
    assert len(fused) == 2 and all("_softcapped_swiglu_kernel" in name for name in fused)
    assert len(original) > len(fused)


@gpu_test_main(exact_world_size=1, prefix="inkling2_expert_activation", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    record_check(checks, "values_and_gradients", lambda: check_activation(ctx.device))
    record_check(checks, "fused_kernels", lambda: check_fusion(ctx.device))
    return {"checks": checks}


if __name__ == "__main__":
    run()
