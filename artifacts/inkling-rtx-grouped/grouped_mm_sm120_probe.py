"""Preview a Halo grouped_mm drop-in on Inkling-2-Mini shaped, skewed frozen-weight workloads.

Compares the candidate Halo wrapper to the pinned stock wrapper for forward and input-gradient (dX) correctness and
CUDA-event latency. This is a focused kernel preview, never the Halo competition result.
"""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import json
import statistics
import traceback
import sys
from pathlib import Path

STOCK_BASE = "d18283633f241412d888c2d9a3c3858698be38bd"
DEFAULT_CANDIDATE = "halo.kernels.grouped_mm:grouped_mm"
EXPERTS = 128
TOP_K = 8
HIDDEN = 2304
EXPERT_INTERMEDIATE = 1152
ROUTE_BIAS_STD = 0.8
SEED = 42
TOLERANCE = {
    "bf16": {"atol": 0.03125, "rtol": 0.02},
    "fp16": {"atol": 0.004, "rtol": 0.004},
}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-root", type=Path, required=True)
    parser.add_argument("--stock-root", type=Path, required=True)
    parser.add_argument("--sequence", type=int, required=True)
    parser.add_argument("--batch", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--candidate", default=DEFAULT_CANDIDATE, help="module.path:callable")
    parser.add_argument("--dtype", choices=tuple(TOLERANCE), default="bf16")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=SEED)
    return parser.parse_args(argv)


def _candidate_callable(spec: str):
    module_name, separator, attribute = spec.partition(":")
    if not separator or not module_name or not attribute:
        raise ValueError("--candidate must have the form module.path:callable")
    function = getattr(importlib.import_module(module_name), attribute)
    if not callable(function):
        raise TypeError(f"candidate {spec} is not callable")
    return function


def _stock_callable(stock_root: Path):
    source = stock_root / "halo/kernels/grouped_mm.py"
    if not source.is_file():
        raise FileNotFoundError(f"pinned stock grouped_mm source is missing: {source}")
    module_spec = importlib.util.spec_from_file_location("_halo_stock_grouped_mm", source)
    if module_spec is None or module_spec.loader is None:
        raise ImportError(f"cannot load stock grouped_mm from {source}")
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    return module.grouped_mm, source


def _routing_counts(torch, *, tokens: int, seed: int) -> list[int]:
    """Simulate top-8 router output with per-expert logit bias, preserving no-duplicate top-k assignments."""
    generator = torch.Generator(device="cpu").manual_seed(seed)
    biases = torch.randn(EXPERTS, generator=generator) * ROUTE_BIAS_STD
    token_noise = torch.randn(tokens, EXPERTS, generator=generator)
    selected = (token_noise + biases).topk(TOP_K, dim=-1).indices.reshape(-1)
    return torch.bincount(selected, minlength=EXPERTS).tolist()


def _error_stats(torch, candidate, stock, *, atol: float, rtol: float) -> dict:
    if candidate.shape != stock.shape or candidate.dtype != stock.dtype:
        return {
            "passed": False,
            "candidate_shape": list(candidate.shape),
            "stock_shape": list(stock.shape),
            "candidate_dtype": str(candidate.dtype),
            "stock_dtype": str(stock.dtype),
        }
    candidate_f = candidate.float()
    stock_f = stock.float()
    absolute = (candidate_f - stock_f).abs()
    allowed = atol + rtol * stock_f.abs()
    finite = bool(torch.isfinite(candidate_f).all() and torch.isfinite(stock_f).all())
    failures = int((absolute > allowed).sum().item()) if finite else int(absolute.numel())
    denom = allowed.clamp_min(torch.finfo(torch.float32).tiny)
    return {
        "passed": finite and failures == 0,
        "atol": atol,
        "rtol": rtol,
        "failed_elements": failures,
        "elements": absolute.numel(),
        "max_abs": float(absolute.max().item()) if absolute.numel() else 0.0,
        "rms_abs": float(torch.mean(absolute.square()).sqrt().item()) if absolute.numel() else 0.0,
        "max_scaled_error": float((absolute / denom).max().item()) if absolute.numel() else 0.0,
        "finite": finite,
    }


def _events_ms(torch, operation, *, warmup: int, iterations: int, rounds: int) -> dict:
    for _ in range(warmup):
        operation()
    torch.cuda.synchronize()
    samples = []
    for _ in range(rounds):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(iterations):
            operation()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) / iterations)
    return {"median_ms": statistics.median(samples), "samples_ms": samples, "warmup": warmup, "iterations_per_round": iterations}


def _dx_events_ms(torch, function, x, weights, offsets, grad_output, *, warmup: int, iterations: int, rounds: int) -> dict:
    x_leaf = x.detach().requires_grad_(True)
    output = function(x_leaf, weights, offs=offsets)
    torch.cuda.synchronize()

    def backward_only():
        x_leaf.grad = None
        output.backward(grad_output, retain_graph=True)

    result = _events_ms(torch, backward_only, warmup=warmup, iterations=iterations, rounds=rounds)
    del output, x_leaf
    return result


def _preflight(torch, args: argparse.Namespace) -> tuple[object, dict]:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")
    if torch.cuda.device_count() != 1:
        raise RuntimeError(f"expected one visible GPU, found {torch.cuda.device_count()}")
    capability = torch.cuda.get_device_capability(0)
    gpu_name = torch.cuda.get_device_name(0)
    if capability != (12, 0) or "RTX PRO 6000" not in gpu_name:
        raise RuntimeError(f"requires SM120 RTX PRO 6000, found {gpu_name} with SM{capability[0]}{capability[1]}")
    if not hasattr(torch.nn.functional, "grouped_mm"):
        raise RuntimeError("stock torch.nn.functional.grouped_mm is unavailable in this image")
    if not args.candidate_root.is_dir() or not args.stock_root.is_dir():
        raise FileNotFoundError("candidate-root and stock-root must be existing checkout trees")
    if args.sequence < 1 or args.batch < 1:
        raise ValueError("sequence and batch must be positive")
    if args.warmup < 1 or args.iterations < 1 or args.rounds < 3:
        raise ValueError("warmup and iterations must be positive; use at least three event-timing rounds")
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite grouped_mm result: {args.output}")
    for name, value in (("candidate-root", args.candidate_root), ("stock-root", args.stock_root)):
        if not (value / "halo/kernels/grouped_mm.py").is_file() and name == "stock-root":
            raise FileNotFoundError(f"{name} has no halo/kernels/grouped_mm.py")

    candidate = _candidate_callable(args.candidate)
    stock, stock_source = _stock_callable(args.stock_root)
    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float16
    element_size = torch.empty((), dtype=dtype).element_size()
    output_features = 2 * EXPERT_INTERMEDIATE  # fused gate + up projection for Mini's MoE FFN
    if HIDDEN * element_size % 16 or output_features * element_size % 16:
        raise ValueError("matrix K and N dimensions must meet grouped_mm's 16-byte stride alignment")
    assignments = args.sequence * args.batch * TOP_K
    # Conservative peak estimate: frozen weights, source/grad inputs, reference/candidate outputs and backward buffers.
    estimated_bytes = element_size * (EXPERTS * HIDDEN * output_features + 8 * assignments * (HIDDEN + output_features))
    free_bytes, total_bytes = torch.cuda.mem_get_info()
    if estimated_bytes > free_bytes * 0.75:
        raise MemoryError(
            f"estimated probe footprint {estimated_bytes / 2**30:.1f} GiB exceeds 75% of free GPU memory "
            f"({free_bytes / 2**30:.1f} GiB free)"
        )
    config = {
        "candidate": args.candidate,
        "candidate_source": str(Path(importlib.import_module(args.candidate.partition(":")[0]).__file__).resolve()),
        "stock_source": str(stock_source.resolve()),
        "stock_base": STOCK_BASE,
        "gpu": gpu_name,
        "capability": list(capability),
        "dtype": args.dtype,
        "tolerance": TOLERANCE[args.dtype],
        "experts": EXPERTS,
        "top_k": TOP_K,
        "hidden": HIDDEN,
        "expert_intermediate": EXPERT_INTERMEDIATE,
        "output_features": output_features,
        "sequence": args.sequence,
        "batch": args.batch,
        "routed_rows": assignments,
        "seed": args.seed,
        "routing_model": "synthetic top-k over Gaussian token scores with Gaussian expert bias",
        "routing_bias_std": ROUTE_BIAS_STD,
        "free_memory_bytes": free_bytes,
        "total_memory_bytes": total_bytes,
        "estimated_peak_bytes": estimated_bytes,
        "stock_function": stock,
        "candidate_function": candidate,
    }
    return dtype, config


def run_probe(args: argparse.Namespace) -> dict:
    import torch

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    dtype, config = _preflight(torch, args)
    stock = config.pop("stock_function")
    candidate = config.pop("candidate_function")
    output_features = config["output_features"]
    assignments = config["routed_rows"]

    counts = _routing_counts(torch, tokens=args.sequence * args.batch, seed=args.seed)
    offsets = torch.tensor(counts, device="cuda", dtype=torch.int32).cumsum(0, dtype=torch.int32)
    x = torch.randn((assignments, HIDDEN), device="cuda", dtype=dtype)
    weights = torch.randn((EXPERTS, HIDDEN, output_features), device="cuda", dtype=dtype)
    weights.requires_grad_(False)
    grad_output = torch.randn((assignments, output_features), device="cuda", dtype=dtype)
    tolerance = TOLERANCE[args.dtype]

    with torch.no_grad():
        stock_forward = stock(x, weights, offs=offsets)
        candidate_forward = candidate(x, weights, offs=offsets)
        forward_error = _error_stats(torch, candidate_forward, stock_forward, **tolerance)

    stock_leaf = x.detach().requires_grad_(True)
    stock_output = stock(stock_leaf, weights, offs=offsets)
    stock_dx = torch.autograd.grad(stock_output, stock_leaf, grad_outputs=grad_output)[0]
    del stock_output, stock_leaf
    x_for_grad = x.detach().requires_grad_(True)
    candidate_output = candidate(x_for_grad, weights, offs=offsets)
    candidate_dx = torch.autograd.grad(candidate_output, x_for_grad, grad_outputs=grad_output)[0]
    dx_error = _error_stats(torch, candidate_dx, stock_dx, **tolerance)
    del stock_forward, candidate_forward, stock_dx, candidate_output, candidate_dx, x_for_grad
    torch.cuda.synchronize()

    stock_forward_ms = _events_ms(
        torch, lambda: stock(x, weights, offs=offsets), warmup=args.warmup,
        iterations=args.iterations, rounds=args.rounds,
    )
    candidate_forward_ms = _events_ms(
        torch, lambda: candidate(x, weights, offs=offsets), warmup=args.warmup,
        iterations=args.iterations, rounds=args.rounds,
    )
    stock_dx_ms = _dx_events_ms(
        torch, stock, x, weights, offsets, grad_output, warmup=args.warmup,
        iterations=args.iterations, rounds=args.rounds,
    )
    candidate_dx_ms = _dx_events_ms(
        torch, candidate, x, weights, offsets, grad_output, warmup=args.warmup,
        iterations=args.iterations, rounds=args.rounds,
    )
    torch.cuda.synchronize()

    nonzero = [n for n in counts if n]
    result = {
        "schema": "halo-grouped-mm-sm120-preview-v1",
        "classification": "kernel_preview_not_official",
        "passed": forward_error["passed"] and dx_error["passed"],
        "config": config,
        "routing": {
            "counts_by_expert": counts,
            "empty_experts": sum(n == 0 for n in counts),
            "min_nonzero_count": min(nonzero) if nonzero else 0,
            "max_count": max(counts),
            "mean_count": statistics.fmean(counts),
            "coefficient_of_variation": statistics.pstdev(counts) / statistics.fmean(counts),
        },
        "correctness": {"forward": forward_error, "dx": dx_error},
        "timing_ms": {
            "stock_forward": stock_forward_ms,
            "candidate_forward": candidate_forward_ms,
            "forward_speedup": stock_forward_ms["median_ms"] / candidate_forward_ms["median_ms"],
            "stock_dx": stock_dx_ms,
            "candidate_dx": candidate_dx_ms,
            "dx_speedup": stock_dx_ms["median_ms"] / candidate_dx_ms["median_ms"],
        },
        "timing_method": "CUDA events after per-path warmups; dX events time only repeated backward on a retained forward graph with frozen weights",
        "caveat": "Synthetic router scores approximate skewed top-k dispatch; this focused check is not a full layer or official Halo comparison.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    return result


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        result = run_probe(args)
    except Exception as error:
        result = {
            "schema": "halo-grouped-mm-sm120-preview-v1",
            "classification": "kernel_preview_not_official",
            "passed": False,
            "traceback": traceback.format_exc(),
            "error_type": type(error).__name__,
            "error": str(error),
        }
        if not args.output.exists():
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result, indent=2), file=sys.stderr, flush=True)
        return 1
    finally:
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
        except Exception:
            pass
    print(json.dumps(result, indent=2), flush=True)
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
