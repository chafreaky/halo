"""External, optional SM120 grouped_mm tile sweep; this is a kernel preview, never an official Halo result."""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import itertools
import json
import math
import os
import statistics
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from grouped_mm_sm120_probe import TOLERANCE, _error_stats

EXPECTED_ACCOUNT = "chafik-boukhalfa-72581"
STOCK_BASE = "d18283633f241412d888c2d9a3c3858698be38bd"
EXPERTS = 128
TOP_K = 8
HIDDEN = 2304
INTERMEDIATE = 1152
SEED = 42
SCREEN = {"warmup": 2, "iterations": 2, "rounds": 3}
CURRENT = (32, 64, 32)
TILE_CONFIGS = [
    {"BM": bm, "BN": bn, "BK": bk}
    for bm, bn, bk in itertools.product((32, 64, 128), (64, 128), (32, 64))
]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-root", type=Path, required=True)
    parser.add_argument("--stock-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dtype", choices=tuple(TOLERANCE), default="bf16")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--workspace", required=True, help="must match the guarded personal Modal workspace")
    return parser.parse_args(argv)


def _guard_workspace(args: argparse.Namespace) -> None:
    if args.workspace != EXPECTED_ACCOUNT:
        raise RuntimeError(f"workspace guard failed: expected {EXPECTED_ACCOUNT}")
    profile = os.environ.get("MODAL_PROFILE")
    if profile != EXPECTED_ACCOUNT:
        raise RuntimeError("profile guard failed; invoke from the runner after its authenticated workspace check")


def _load_callables(candidate_root: Path, stock_root: Path):
    if not (candidate_root / "halo/kernels/grouped_mm.py").is_file():
        raise FileNotFoundError(f"candidate grouped_mm missing from {candidate_root}")
    stock_path = stock_root / "halo/kernels/grouped_mm.py"
    if not stock_path.is_file():
        raise FileNotFoundError(f"stock grouped_mm missing from {stock_root}")
    sys.path.insert(0, str(candidate_root.resolve()))
    candidate_mod = importlib.import_module("halo.kernels.grouped_mm")
    tile_mod = importlib.import_module("halo.kernels.grouped_mm_sm120")
    spec = importlib.util.spec_from_file_location("_halo_stock_grouped_mm_tiles", stock_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load stock grouped_mm from {stock_path}")
    stock_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(stock_mod)
    return candidate_mod.grouped_mm, stock_mod.grouped_mm, tile_mod


def _time_events(torch, operation, settings: dict[str, int]) -> dict:
    for _ in range(settings["warmup"]):
        operation()
    torch.cuda.synchronize()
    samples = []
    for _ in range(settings["rounds"]):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(settings["iterations"]):
            operation()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) / settings["iterations"])
    return {"median_ms": statistics.median(samples), "samples_ms": samples, **settings}


def _dx_operation(torch, function, x, weights, offsets, grad_output):
    x_leaf = x.detach().requires_grad_(True)
    output = function(x_leaf, weights, offs=offsets)
    torch.cuda.synchronize()

    def backward_only():
        torch.autograd.grad(output, x_leaf, grad_outputs=grad_output, retain_graph=True)

    return x_leaf, output, backward_only


def _workloads() -> list[dict]:
    # Halo sends contiguous [E,K,N] weights to forward and the transpose view to dX.
    return [
        {"tokens": tokens, "name": name, "K": k_size, "N": HIDDEN}
        for tokens in (1024, 8192)
        for name, k_size in (("gate_up", HIDDEN), ("down", INTERMEDIATE))
    ]


def run_sweep(args: argparse.Namespace) -> dict:
    import torch
    import torch.nn.functional as F

    _guard_workspace(args)
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("expected exactly one visible CUDA GPU")
    capability = torch.cuda.get_device_capability(0)
    gpu_name = torch.cuda.get_device_name(0)
    if capability != (12, 0) or "RTX PRO 6000" not in gpu_name:
        raise RuntimeError(f"requires SM120 RTX PRO 6000; found {gpu_name} / SM{capability[0]}{capability[1]}")
    if not hasattr(F, "grouped_mm"):
        raise RuntimeError("stock torch.nn.functional.grouped_mm is unavailable")
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite {args.output}")

    candidate, stock, tile_mod = _load_callables(args.candidate_root, args.stock_root)
    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float16
    generator = torch.Generator(device="cuda").manual_seed(args.seed)
    results = []
    for workload in _workloads():
        tokens = workload["tokens"]
        rows = tokens * TOP_K
        k_size, n_size = workload["K"], workload["N"]
        # Reuse probe's deterministic top-k routing and preserve exactly the same offsets across variants.
        from grouped_mm_sm120_probe import _routing_counts

        counts = _routing_counts(torch, tokens=tokens, seed=args.seed)
        offsets = torch.tensor(counts, device="cuda", dtype=torch.int32).cumsum(0, dtype=torch.int32)
        x = torch.randn((rows, k_size), device="cuda", dtype=dtype, generator=generator)
        weights = torch.randn((EXPERTS, k_size, n_size), device="cuda", dtype=dtype, generator=generator)
        weights.requires_grad_(False)
        grad_output = torch.randn((rows, n_size), device="cuda", dtype=dtype, generator=generator)
        element_size = torch.empty((), dtype=dtype).element_size()
        estimated = element_size * (EXPERTS * k_size * n_size + rows * (2 * k_size + 2 * n_size))
        free_bytes, total_bytes = torch.cuda.mem_get_info()
        if estimated > free_bytes * 0.70:
            raise MemoryError(f"{workload['name']} {tokens} token probe estimates {estimated / 2**30:.1f} GiB")

        with torch.no_grad():
            stock_y = stock(x, weights, offs=offsets)
        stock_leaf, stock_output, stock_backward = _dx_operation(torch, stock, x, weights, offsets, grad_output)
        stock_dx = torch.autograd.grad(stock_output, stock_leaf, grad_outputs=grad_output)[0]
        del stock_leaf, stock_output
        stock_fwd_ms = _time_events(
            torch, lambda x=x, weights=weights, offsets=offsets: stock(x, weights, offs=offsets), SCREEN
        )
        stock_leaf, stock_output, stock_backward = _dx_operation(torch, stock, x, weights, offsets, grad_output)
        stock_dx_ms = _time_events(torch, stock_backward, SCREEN)
        del stock_leaf, stock_output
        reference = {"forward": stock_fwd_ms, "dx": stock_dx_ms}

        case = {
            **workload,
            "packed_rows": rows,
            "counts_by_expert": counts,
            "weight_layout": "forward contiguous [E,K,N]; dX uses transpose(-2,-1) stride view, matching Halo",
            "estimated_peak_bytes": estimated,
            "free_memory_bytes": free_bytes,
            "total_memory_bytes": total_bytes,
            "stock": reference,
            "configs": [],
        }
        for config in TILE_CONFIGS:
            tile_mod._BM, tile_mod._BN, tile_mod._BK = config["BM"], config["BN"], config["BK"]
            try:
                with torch.no_grad():
                    candidate_y = candidate(x, weights, offs=offsets)
                fwd_error = _error_stats(torch, candidate_y, stock_y, **TOLERANCE[args.dtype])
                leaf, output, backward = _dx_operation(torch, candidate, x, weights, offsets, grad_output)
                candidate_dx = torch.autograd.grad(output, leaf, grad_outputs=grad_output)[0]
                dx_error = _error_stats(torch, candidate_dx, stock_dx, **TOLERANCE[args.dtype])
                del leaf, output, candidate_y, candidate_dx

                fwd_ms = _time_events(
                    torch, lambda x=x, weights=weights, offsets=offsets: candidate(x, weights, offs=offsets), SCREEN
                )
                leaf, output, backward = _dx_operation(torch, candidate, x, weights, offsets, grad_output)
                dx_ms = _time_events(torch, backward, SCREEN)
                del leaf, output
                case["configs"].append({
                    **config,
                    "is_current": (config["BM"], config["BN"], config["BK"]) == CURRENT,
                    "correctness": {"forward": fwd_error, "dx": dx_error},
                    "timing": {"forward": fwd_ms, "dx": dx_ms},
                    "speedup": {
                        "forward": reference["forward"]["median_ms"] / fwd_ms["median_ms"],
                        "dx": reference["dx"]["median_ms"] / dx_ms["median_ms"],
                    },
                })
            except Exception as error:  # noqa: BLE001 - record unsupported Triton tiles and continue the sweep.
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
                case["configs"].append({
                    **config,
                    "is_current": (config["BM"], config["BN"], config["BK"]) == CURRENT,
                    "error_type": type(error).__name__,
                    "error": str(error),
                    "correctness": {"forward": {"passed": False}, "dx": {"passed": False}},
                    "timing": None,
                    "speedup": {"forward": 0.0, "dx": 0.0},
                })
        torch.cuda.synchronize()
        results.append(case)
        del stock_y, stock_dx, x, weights, grad_output, offsets
        torch.cuda.empty_cache()

    scores = []
    for config in TILE_CONFIGS:
        factors = []
        passes = True
        for case in results:
            row = next(item for item in case["configs"] if item["BM"] == config["BM"] and item["BN"] == config["BN"] and item["BK"] == config["BK"])
            passes &= row["correctness"]["forward"]["passed"] and row["correctness"]["dx"]["passed"]
            factors.extend(row["speedup"].values())
        score = math.exp(statistics.fmean(math.log(max(x, 1e-12)) for x in factors)) if passes else 0.0
        scores.append({**config, "geomean_speedup": score, "all_tolerances_passed": passes})
    ranked = sorted(scores, key=lambda item: item["geomean_speedup"], reverse=True)
    report = {
        "schema": "halo-grouped-mm-sm120-tiles-v1",
        "classification": "external_kernel_preview_not_official",
        "workspace": EXPECTED_ACCOUNT,
        "candidate_root": str(args.candidate_root.resolve()),
        "stock_root": str(args.stock_root.resolve()),
        "stock_base": STOCK_BASE,
        "gpu": gpu_name,
        "capability": list(capability),
        "dtype": args.dtype,
        "tolerance": TOLERANCE[args.dtype],
        "seed": args.seed,
        "top_k": TOP_K,
        "experts": EXPERTS,
        "timing_method": "CUDA events; screen used 2 warmups, 2 iterations per event, 3 rounds; forward and dX timed separately",
        "screen_configs": TILE_CONFIGS,
        "best_configs_from_screen": ranked[:3],
        "ranking": ranked,
        "cases": results,
        "caveat": "Screening preview only; no official compare.py result or Halo training measurement.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    return report


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        report = run_sweep(args)
    except Exception as error:  # noqa: BLE001 - persist actionable failure details in the external preview artifact.
        report = {
            "schema": "halo-grouped-mm-sm120-tiles-v1",
            "classification": "external_kernel_preview_not_official",
            "passed": False,
            "error_type": type(error).__name__,
            "error": str(error),
            "traceback": traceback.format_exc(),
        }
        if not args.output.exists():
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report, indent=2), file=sys.stderr)
        return 1
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
