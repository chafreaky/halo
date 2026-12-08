"""The Q=1 residual kernel under Triton's CPU interpreter, including the decoder's mixed storage dtypes."""

from __future__ import annotations

from tests.common.repo import probe_findings

_MARKER = "INKLING2_BLOCK_RESIDUAL_FINDINGS:"
_PROBE = """
import os
os.environ["TRITON_INTERPRET"] = "1"
import sys, types
sys.modules["halo.kernels.hub_kernel_dispatch"] = types.ModuleType("halo.kernels.hub_kernel_dispatch")
import torch
from halo.kernels.inkling2_block_residual import _BlockResidual, _block_residual_bwd


def one_case(batch, sequence, n_blocks, hidden, block_dtype, partial_dtype, seed):
    torch.manual_seed(seed)
    blocks = torch.randn(batch, sequence, n_blocks, hidden).to(block_dtype).requires_grad_()
    partial = torch.randn(batch, sequence, hidden).to(partial_dtype).requires_grad_()
    query = torch.randn(hidden, dtype=torch.float32)  # frozen Q=1 parameter
    cotangent = torch.randn(batch, sequence, 1, hidden)

    actual = _BlockResidual.apply(blocks, partial, query, 1e-6)
    stacked = torch.cat([blocks, partial.unsqueeze(-2)], dim=-2).float()
    normalized = torch.nn.functional.rms_norm(stacked, (hidden,), eps=1e-6)
    probabilities = (normalized @ query[:, None] * hidden**-0.5).softmax(dim=-2)
    expected = probabilities.transpose(-1, -2) @ normalized
    actual_grads = torch.autograd.grad(actual, (blocks, partial), cotangent)
    expected_grads = torch.autograd.grad(expected, (blocks, partial), cotangent)

    # Compare the custom kernel's pre-cast derivatives with eager FP32 derivatives.
    # This distinguishes an algebra error from a one-ULP difference at the final BF16 store.
    raw_blocks = blocks.detach().float().requires_grad_()
    raw_partial = partial.detach().float().requires_grad_()
    raw_stacked = torch.cat([raw_blocks, raw_partial.unsqueeze(-2)], dim=-2)
    raw_normalized = torch.nn.functional.rms_norm(raw_stacked, (hidden,), eps=1e-6)
    raw_probabilities = (raw_normalized @ query[:, None] * hidden**-0.5).softmax(dim=-2)
    raw_expected = raw_probabilities.transpose(-1, -2) @ raw_normalized
    raw_expected_grads = torch.autograd.grad(raw_expected, (raw_blocks, raw_partial), cotangent)
    raw_actual_blocks = torch.empty_like(blocks, dtype=torch.float32)
    raw_actual_partial = torch.empty_like(partial, dtype=torch.float32)
    rows = batch * sequence
    _block_residual_bwd[(rows,)](
        blocks,
        partial,
        query,
        actual.detach().contiguous().view(rows, hidden),
        cotangent.contiguous().view(rows, hidden),
        raw_actual_blocks,
        raw_actual_partial,
        rows,
        n_blocks,
        hidden,
        1e-6,
        hidden**-0.5,
        NEEDS_BLOCK=True,
        NEEDS_PARTIAL=True,
        BLOCK_H=32,
        num_warps=8,
    )

    if not torch.allclose(actual, expected, rtol=2e-4, atol=2e-4):
        return [f"output mismatch B={batch} H={hidden} {block_dtype}/{partial_dtype}"]
    findings = []
    for index, (actual_grad, expected_grad) in enumerate(zip(actual_grads, expected_grads, strict=True)):
        # The CPU interpreter truncates some bf16 pointer stores, while CUDA uses
        # round-to-nearest-even. Match the production CUDA parity envelope for bf16;
        # keep the stricter threshold for fp32 and separately check the pre-store VJP.
        rtol, atol = (1e-2, 2e-2) if expected_grad.dtype == torch.bfloat16 else (5e-4, 5e-4)
        if not torch.allclose(actual_grad, expected_grad, rtol=rtol, atol=atol):
            difference = (actual_grad.float() - expected_grad.float()).abs()
            worst = int(difference.argmax())
            findings.append(
                f"gradient mismatch input={index} B={batch} H={hidden} "
                f"{block_dtype}/{partial_dtype} max_abs={difference.max().item():.9g} "
                f"actual={actual_grad.flatten()[worst].item():.9g} "
                f"expected={expected_grad.flatten()[worst].item():.9g} "
                f"max_index={worst} mismatches={int((difference > atol + rtol * expected_grad.float().abs()).sum())}"
            )
    for index, (actual_raw, expected_raw) in enumerate(
        zip((raw_actual_blocks, raw_actual_partial), raw_expected_grads, strict=True)
    ):
        difference = (actual_raw - expected_raw).abs()
        if difference.max() > 2e-5:
            findings.append(
                f"precast gradient mismatch input={index} max_abs={difference.max().item():.9g} "
                f"max_index={int(difference.argmax())}"
            )
    if findings:
        return findings
    if actual_grads[0].dtype != block_dtype or actual_grads[1].dtype != partial_dtype:
        return [f"gradient dtype mismatch B={batch} {actual_grads[0].dtype}/{actual_grads[1].dtype}"]
    if not all(torch.isfinite(grad).all() for grad in actual_grads):
        return [f"non-finite gradient B={batch} H={hidden}"]
    return []


findings = []
for index, (batch, block_dtype, partial_dtype) in enumerate(
    ((1, torch.bfloat16, torch.float32), (8, torch.bfloat16, torch.float32), (2, torch.float32, torch.bfloat16))
):
    for seed in (21, 24, 28):
        findings += one_case(batch, 3, 4, 32, block_dtype, partial_dtype, seed + index * 100)
print("INKLING2_BLOCK_RESIDUAL_FINDINGS:" + "|".join(findings))
"""


def test_mixed_dtype_forward_and_gradients_match_under_triton_interpreter():
    findings = probe_findings(_PROBE, _MARKER)
    assert not findings, "\n".join(findings)
