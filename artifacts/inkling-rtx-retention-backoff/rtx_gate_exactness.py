#!/usr/bin/env python3
"""Standalone message-gate bit-exactness probe for a later RTX run; it launches no model/training job.

Run from the Halo checkout with its environment, for example:
  python /path/to/work/rtx_gate_exactness.py --batch 8 --sequence 1024 --hidden 2304

The default tensors use the decoder's real unbind layouts. Synthetic inputs are seeded and saved in the report
metadata; use --inputs-file with a dict containing hidden_source, message_source, forget_logits, gain_logits,
cotangent to substitute captured first-layer inputs/cotangent. This script directly imports the current
inkling2_message_gate_mix implementation and compares it with the literal eager expression.
"""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from halo.kernels.gated_residual import inkling2_message_gate_mix, _inkling2_message_gate_mix_eager


@triton.jit
def _tanh_backward_arithmetic(logits_ptr, upstream_ptr, torch_tanh_ptr,
                              triton_tanh_ptr, torch_split_ptr, torch_fma_ptr,
                              triton_split_ptr, triton_fma_ptr, n,
                              BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n
    logits = tl.load(logits_ptr + offsets, mask, 0).to(tl.float32)
    upstream = tl.load(upstream_ptr + offsets, mask, 0).to(tl.float32)
    torch_tanh = tl.load(torch_tanh_ptr + offsets, mask, 0).to(tl.float32)
    triton_tanh = libdevice.tanh(logits)
    torch_split = upstream * (1.0 - torch_tanh * torch_tanh)
    torch_fma = upstream * libdevice.fma(-torch_tanh, torch_tanh, 1.0)
    triton_split = upstream * (1.0 - triton_tanh * triton_tanh)
    triton_fma = upstream * libdevice.fma(-triton_tanh, triton_tanh, 1.0)
    tl.store(triton_tanh_ptr + offsets, triton_tanh, mask)
    tl.store(torch_split_ptr + offsets, torch_split, mask)
    tl.store(torch_fma_ptr + offsets, torch_fma, mask)
    tl.store(triton_split_ptr + offsets, triton_split, mask)
    tl.store(triton_fma_ptr + offsets, triton_fma, mask)


def _ordered_float_bits(value: torch.Tensor) -> torch.Tensor:
    bits = value.contiguous().view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    sign = (bits & 0x80000000) != 0
    return torch.where(sign, (~bits) & 0xFFFFFFFF, bits | 0x80000000)


def _diff(actual: torch.Tensor, expected: torch.Tensor) -> dict[str, int | float | bool]:
    a, b = actual.detach().float().contiguous(), expected.detach().float().contiguous()
    delta = (a - b).abs()
    ulps = (_ordered_float_bits(a) - _ordered_float_bits(b)).abs()
    a_bits = a.view(torch.int32)
    b_bits = b.view(torch.int32)
    return {
        "bit_exact": bool(torch.equal(a_bits, b_bits)),
        "bitwise_mismatches": int(torch.count_nonzero(a_bits != b_bits).item()),
        "elements": a.numel(),
        "max_abs": float(delta.max().item()) if a.numel() else 0.0,
        "max_ulp": int(ulps.max().item()) if a.numel() else 0,
    }


def _stats(value: torch.Tensor) -> dict[str, float]:
    x = value.detach().float()
    return {
        "rms": float(x.square().mean().sqrt().item()),
        "mean_abs": float(x.abs().mean().item()),
        "max_abs": float(x.abs().max().item()),
    }


def _make_synthetic(args, device):
    gen = torch.Generator(device=device).manual_seed(args.seed)
    hsrc = torch.randn((args.batch, args.sequence, 3, args.hidden), generator=gen, device=device) * args.state_std
    msrc = torch.randn((args.batch, args.sequence, 4, args.hidden), generator=gen, device=device) * args.state_std
    forget = torch.randn((args.batch, args.sequence, args.hidden), generator=gen, device=device) * args.logit_std
    gain = torch.randn((args.batch, args.sequence, args.hidden), generator=gen, device=device) * args.logit_std
    cotangent = torch.randn((args.batch, args.sequence, args.hidden), generator=gen, device=device) * args.cotangent_std
    return {"hidden_source": hsrc, "message_source": msrc,
            "forget_logits": forget, "gain_logits": gain, "cotangent": cotangent}


def _load_inputs(path: Path, device):
    data = torch.load(path, map_location=device, weights_only=False)
    required = {"hidden_source", "message_source", "forget_logits", "gain_logits", "cotangent"}
    missing = required - data.keys()
    if missing:
        raise ValueError(f"input file lacks keys: {sorted(missing)}")
    return {key: data[key].to(device=device, dtype=torch.float32) for key in required}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--sequence", type=int, default=1024)
    parser.add_argument("--hidden", type=int, default=2304)
    parser.add_argument("--seed", type=int, default=31008)
    parser.add_argument("--state-std", type=float, default=0.75,
                        help="synthetic hidden/message RMS scale")
    parser.add_argument("--logit-std", type=float, default=0.5,
                        help="synthetic saved forget/gain logit scale")
    parser.add_argument("--cotangent-std", type=float, default=1.0e-4,
                        help="synthetic initial layer cotangent scale")
    parser.add_argument("--inputs-file", type=Path,
                        help="optional torch.save dict of captured input tensors; overrides synthetic inputs")
    parser.add_argument("--save-inputs", type=Path,
                        help="save the exact input dict for deterministic replay")
    parser.add_argument("--report", type=Path,
                        help="write the JSON result report")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("This experiment exercises the actual Triton path and requires a CUDA device.")
    device = torch.device("cuda")
    data = _load_inputs(args.inputs_file, device) if args.inputs_file else _make_synthetic(args, device)
    if args.save_inputs:
        args.save_inputs.parent.mkdir(parents=True, exist_ok=True)
        torch.save({k: v.detach().cpu() for k, v in data.items()}, args.save_inputs)

    hsrc = data["hidden_source"].detach().clone().requires_grad_()
    msrc = data["message_source"].detach().clone().requires_grad_()
    forget = data["forget_logits"].detach().clone().requires_grad_()
    gain = data["gain_logits"].detach().clone().requires_grad_()
    cotangent = data["cotangent"].detach().clone()
    if hsrc.ndim != 4 or hsrc.shape[-2] < 1 or msrc.ndim != 4 or msrc.shape[-2] < 1:
        raise ValueError("sources must have [batch, sequence, streams, hidden] shape")
    if hsrc.shape[:2] != msrc.shape[:2] or hsrc.shape[-1] != msrc.shape[-1]:
        raise ValueError("hidden/message source leading and hidden sizes must match")
    shape = (*hsrc.shape[:2], hsrc.shape[-1])
    if forget.shape != shape or gain.shape != shape or cotangent.shape != shape:
        raise ValueError(f"logits/cotangent must have shape {shape}")
    hidden = hsrc.unbind(-2)[0]
    message = msrc.unbind(-2)[0]
    if hidden.stride(-1) != 1 or hidden.is_contiguous() or message.is_contiguous():
        raise RuntimeError("input sources did not produce the expected row-strided unbind views")

    inputs = (hsrc, msrc, forget, gain)
    actual = inkling2_message_gate_mix(hidden, message, forget, gain)
    grad_fn_name = type(actual.grad_fn).__name__ if actual.grad_fn is not None else None
    if not grad_fn_name or "Inkling2MessageGateMixBackward" not in grad_fn_name:
        raise RuntimeError(f"source path fell back instead of using Triton: {grad_fn_name}")
    actual_grads = torch.autograd.grad(actual, inputs, cotangent)

    ehsrc = hsrc.detach().clone().requires_grad_()
    emsrc = msrc.detach().clone().requires_grad_()
    eforget = forget.detach().clone().requires_grad_()
    egain = gain.detach().clone().requires_grad_()
    eager_inputs = (ehsrc, emsrc, eforget, egain)
    expected = _inkling2_message_gate_mix_eager(ehsrc.unbind(-2)[0], emsrc.unbind(-2)[0], eforget, egain)
    expected_grads = torch.autograd.grad(expected, eager_inputs, cotangent)

    f = torch.tanh(forget.detach())
    g = torch.tanh(gain.detach())
    upstream_f = cotangent * (-hidden.detach())
    upstream_g = cotangent * message.detach()
    torch_tanh_grads = []
    split_manual = []
    for logits, upstream in ((forget.detach(), upstream_f), (gain.detach(), upstream_g)):
        leaf = logits.detach().requires_grad_()
        t = torch.tanh(leaf)
        torch_tanh_grads.append(torch.autograd.grad(t, leaf, upstream)[0])
        split_manual.append(upstream * (1.0 - t.detach() * t.detach()))

    triton_tanh_f, triton_tanh_g = torch.empty_like(forget), torch.empty_like(gain)
    torch_split_f, torch_fma_f = torch.empty_like(forget), torch.empty_like(forget)
    triton_split_f, triton_fma_f = torch.empty_like(forget), torch.empty_like(forget)
    torch_split_g, torch_fma_g = torch.empty_like(gain), torch.empty_like(gain)
    triton_split_g, triton_fma_g = torch.empty_like(gain), torch.empty_like(gain)
    block = 512
    _tanh_backward_arithmetic[(triton.cdiv(forget.numel(), block),)](
        forget, upstream_f, f, triton_tanh_f, torch_split_f, torch_fma_f,
        triton_split_f, triton_fma_f, forget.numel(), BLOCK=block,
        num_warps=4, enable_fp_fusion=False,
    )
    _tanh_backward_arithmetic[(triton.cdiv(gain.numel(), block),)](
        gain, upstream_g, g, triton_tanh_g, torch_split_g, torch_fma_g,
        triton_split_g, triton_fma_g, gain.numel(), BLOCK=block,
        num_warps=4, enable_fp_fusion=False,
    )
    torch.cuda.synchronize()

    comparisons = {
        "forward_total": _diff(actual, expected),
        "tanh_forget_torch_vs_libdevice": _diff(f, triton_tanh_f),
        "tanh_gain_torch_vs_libdevice": _diff(g, triton_tanh_g),
        "tanh_backward_forget_torch_autograd_vs_split": _diff(torch_tanh_grads[0], split_manual[0]),
        "tanh_backward_gain_torch_autograd_vs_split": _diff(torch_tanh_grads[1], split_manual[1]),
        "tanh_backward_forget_fma_vs_split": _diff(torch_fma_f, torch_split_f),
        "tanh_backward_gain_fma_vs_split": _diff(torch_fma_g, torch_split_g),
        "tanh_backward_forget_triton_fma_vs_split": _diff(triton_fma_f, triton_split_f),
        "tanh_backward_gain_triton_fma_vs_split": _diff(triton_fma_g, triton_split_g),
        "tanh_backward_forget_torch_vs_triton_split": _diff(torch_tanh_grads[0], triton_split_f),
        "tanh_backward_gain_torch_vs_triton_split": _diff(torch_tanh_grads[1], triton_split_g),
        "tanh_backward_forget_torch_autograd_vs_triton_fma": _diff(torch_tanh_grads[0], triton_fma_f),
        "tanh_backward_gain_torch_autograd_vs_triton_fma": _diff(torch_tanh_grads[1], triton_fma_g),
    }
    for index, name in enumerate(("hidden_source", "message_source", "forget_logits", "gain_logits")):
        comparisons[f"grad_{name}"] = _diff(actual_grads[index], expected_grads[index])

    # The source kernel's arithmetic is intentionally compiled with fp fusion off. These two comparisons match its
    # exact parenthesization for the two tanh-logit gradients and help localize any full-backward discrepancy.
    actual_dforget_formula = upstream_f * (1.0 - f * f)
    actual_dgain_formula = upstream_g * (1.0 - g * g)
    comparisons["actual_forget_grad_vs_torch_tanh_autograd"] = _diff(actual_grads[2], torch_tanh_grads[0])
    comparisons["actual_gain_grad_vs_torch_tanh_autograd"] = _diff(actual_grads[3], torch_tanh_grads[1])
    comparisons["actual_forget_grad_vs_triton_split"] = _diff(actual_grads[2], triton_split_f)
    comparisons["actual_gain_grad_vs_triton_split"] = _diff(actual_grads[3], triton_split_g)
    comparisons["actual_forget_grad_vs_formula"] = _diff(actual_grads[2], actual_dforget_formula)
    comparisons["actual_gain_grad_vs_formula"] = _diff(actual_grads[3], actual_dgain_formula)

    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        commit = "unknown"
    report = {
        "source_commit": commit,
        "kernel_grad_fn": grad_fn_name,
        "device": torch.cuda.get_device_name(device),
        "shape": {"batch": hsrc.shape[0], "sequence": hsrc.shape[1], "hidden": hsrc.shape[-1]},
        "strides": {"hidden": list(hidden.stride()), "message": list(message.stride()),
                    "forget": list(forget.stride()), "gain": list(gain.stride())},
        "synthetic_parameters": None if args.inputs_file else {
            "seed": args.seed, "state_std": args.state_std,
            "logit_std": args.logit_std, "cotangent_std": args.cotangent_std,
        },
        "input_rms": {name: _stats(value) for name, value in {
            "hidden": hidden, "message": message, "forget_logits": forget,
            "gain_logits": gain, "cotangent": cotangent,
        }.items()},
        "grad_rms": {name: _stats(value) for name, value in zip(
            ("hidden_source", "message_source", "forget_logits", "gain_logits"), actual_grads, strict=True
        )},
        "comparisons": comparisons,
    }
    encoded = json.dumps(report, indent=2)
    print(encoded)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(encoded + "\n")


if __name__ == "__main__":
    main()
