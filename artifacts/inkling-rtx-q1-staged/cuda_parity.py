"""Check active Q=1 model dispatch, CUDA VJPs and the multi-query fallback before training."""
import os
import statistics
import time
from types import SimpleNamespace

import torch
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopBlockAttentionResidual
from halo.models.families.inkling2 import _block_attention_residual_forward, apply_inkling2_patches

FLAG = "HALO_INKLING2_BLOCK_RESIDUAL_TRITON"
torch.manual_seed(912)
apply_inkling2_patches()
large_ratios = []
for hidden, rows, count, queries in [(2304, 128, 2, 1), (2304, 1024, 6, 1), (2304, 8192, 2, 1), (2304, 8192, 6, 1), (2304, 128, 6, 3)]:
    config = SimpleNamespace(hidden_size=hidden, _attn_implementation="eager")
    module = Inkling2LoopBlockAttentionResidual(config, num_queries=queries).cuda()
    module.query.requires_grad_(False).normal_()
    blocks = torch.randn(1, rows, count, hidden, dtype=torch.bfloat16, device="cuda").requires_grad_()
    partial = torch.randn(1, rows, hidden, device="cuda").requires_grad_()
    grad = torch.randn(queries, 1, rows, hidden, device="cuda")

    def evaluate(enabled):
        os.environ[FLAG] = str(int(enabled))
        vals = _block_attention_residual_forward(module, blocks, partial)
        node = vals[0].grad_fn.next_functions[0][0]
        fused = "BlockResidualBackward" in type(node).__name__
        assert fused == (enabled and queries == 1), (enabled, queries, node)
        stacked = torch.stack(vals)
        return (stacked.detach(), *torch.autograd.grad(stacked, (blocks, partial), grad))
    reference = evaluate(False)
    candidate = evaluate(True)
    for i, (base, actual) in enumerate(zip(reference, candidate, strict=True)):
        tol = (1e-2, 2e-2) if base.dtype == torch.bfloat16 else (1e-4, 1e-4)
        torch.testing.assert_close(actual, base, rtol=tol[0], atol=tol[1])
        print("max absolute difference", rows, queries, i, (actual.float() - base.float()).abs().max().item())
    if queries == 1:
        timings = {False: [], True: []}
        for enabled in [False, True, True, False] * 3:
            torch.cuda.synchronize()
            start = time.perf_counter()
            evaluate(enabled)
            torch.cuda.synchronize()
            timings[enabled].append((time.perf_counter() - start)*1000)
        medians = [statistics.median(v) for v in timings.values()]
        print("eager/fused median ms", rows, count, medians)
        if rows == 8192:
            large_ratios.append(medians[1] / medians[0])
assert min(large_ratios) < 1.15, f"Both production-size microbenchmarks slower than eager: {large_ratios}"
print("RESULT: PASS")
