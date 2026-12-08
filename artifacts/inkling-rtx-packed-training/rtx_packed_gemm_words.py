"""Offline screening prototype: decode packed NVFP4/MXFP8 weights inside SM120 grouped GEMM.

No global BF16 weight tensor is materialized on the candidate path. The reference path uses
Transformers' exact packed-to-BF16 loader conversion, then the existing grouped BF16 kernel.
This is a screening script only; it does not patch the Halo implementation.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import triton
import triton.language as tl

BM, BN, BK = 64, 128, 64


@triton.jit
def _mul_rn(a, b):
    return tl.inline_asm_elementwise(
        "mul.rn.f32 $0, $1, $2;",
        "=r,r,r",
        [a, b],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _pow2(e):
    bits = tl.where(e == -127, 0x00400000, (e + 127) << 23)
    return bits.to(tl.float32, bitcast=True)


@triton.jit
def _mx_scale(e):
    # Matches torch.exp2(float32) for the -127 subnormal boundary.
    bits = tl.where(e == -127, 0x003FFFFF, (e + 127) << 23)
    return bits.to(tl.float32, bitcast=True)


@triton.jit
def _e2m1(code):
    magnitude = code & 7
    exponent = magnitude >> 1
    mantissa = (magnitude & 1).to(tl.float32)
    value = tl.where(
        exponent == 0, mantissa * 0.5, (1.0 + mantissa * 0.5) * _pow2(exponent - 1)
    )
    return value * tl.where(code >= 8, -1.0, 1.0)


@triton.jit
def _load_byte_from_words(ptr, byte_offset, mask):
    word = tl.load(ptr + byte_offset // 2, mask=mask, other=0).to(tl.uint32)
    return ((word >> ((byte_offset & 1) * 8)) & 0xFF).to(tl.int32)


@triton.jit
def _grouped_packed_kernel(
    a_ptr,
    data_ptr,
    scale_ptr,
    global_ptr,
    offs_ptr,
    out_ptr,
    total_rows,
    K: tl.constexpr,
    N: tl.constexpr,
    PK: tl.constexpr,
    PN: tl.constexpr,
    a_stride_m: tl.constexpr,
    a_stride_k: tl.constexpr,
    out_stride_m: tl.constexpr,
    out_stride_n: tl.constexpr,
    NUM_EXPERTS: tl.constexpr,
    FORMAT: tl.constexpr,
    INTERLEAVE: tl.constexpr,
    TRANSPOSE: tl.constexpr,
    BM_: tl.constexpr,
    BN_: tl.constexpr,
    BK_: tl.constexpr,
    PREPACKED: tl.constexpr = False,
):
    tile = tl.program_id(0).to(tl.int64)
    col_tiles: tl.constexpr = tl.cdiv(N, BN_)
    pid = tile // col_tiles
    col_tile = tile % col_tiles
    low = 0
    high = NUM_EXPERTS
    while low < high:
        mid = (low + high) // 2
        end = tl.load(offs_ptr + mid).to(tl.int64)
        if end // BM_ + mid + 1 > pid:
            high = mid
        else:
            low = mid + 1
    expert = low
    if expert < NUM_EXPERTS:
        prev_end = tl.load(offs_ptr + expert - 1, mask=expert > 0, other=0).to(tl.int64)
        end = tl.load(offs_ptr + expert).to(tl.int64)
        local_tile = pid - (prev_end // BM_ + expert)
        row_start = prev_end + local_tile * BM_
        if (row_start < end) & (row_start < total_rows):
            rows = row_start + tl.arange(0, BM_).to(tl.int64)
            cols = col_tile * BN_ + tl.arange(0, BN_).to(tl.int64)
            ks = tl.arange(0, BK_).to(tl.int64)
            acc = tl.zeros((BM_, BN_), dtype=tl.float32)
            for k_start in range(tl.cdiv(K, BK_)):
                kk = k_start * BK_ + ks
                a = tl.load(
                    a_ptr + rows[:, None] * a_stride_m + kk[None, :] * a_stride_k,
                    mask=(rows[:, None] < end)
                    & (rows[:, None] < total_rows)
                    & (kk[None, :] < K),
                    other=0,
                )
                # Convert matmul [k,n] tile coordinates to original logical weight [N,K].
                if TRANSPOSE:
                    wn = kk[:, None] + tl.full((BK_, BN_), 0, tl.int64)
                    wk = cols[None, :] + tl.full((BK_, BN_), 0, tl.int64)
                else:
                    wn = cols[None, :] + tl.full((BK_, BN_), 0, tl.int64)
                    wk = kk[:, None] + tl.full((BK_, BN_), 0, tl.int64)
                valid_w = (kk[:, None] < K) & (cols[None, :] < N)
                # The decode helper loads scalar addresses; vectorize equivalent indexing here.
                if FORMAT == 0:
                    if PREPACKED and not TRANSPOSE:
                        data_offset = expert * PK * (PN // 2) + wk * (PN // 2) + wn // 2
                        packed = _load_byte_from_words(data_ptr, data_offset, valid_w)
                        code = tl.where(wn % 2 == 0, packed & 0x0F, packed >> 4)
                        scale_offset = expert * (PK // 16) * PN + (wk // 16) * PN + wn
                    else:
                        source_n = tl.where(
                            INTERLEAVE, 2 * (wn % (PN // 2)) + wn // (PN // 2), wn
                        )
                        data_offset = (
                            expert * PN * (PK // 2) + source_n * (PK // 2) + wk // 2
                        )
                        packed = _load_byte_from_words(data_ptr, data_offset, valid_w)
                        code = tl.where(wk % 2 == 0, packed & 0x0F, packed >> 4)
                        scale_offset = (
                            expert * PN * (PK // 16) + source_n * (PK // 16) + wk // 16
                        )
                    scale_bits = _load_byte_from_words(scale_ptr, scale_offset, valid_w)
                    sf = (
                        scale_bits.to(tl.uint8)
                        .to(tl.float8e4nv, bitcast=True)
                        .to(tl.float32)
                    )
                    gs = tl.load(global_ptr + expert)
                    b = _mul_rn(_mul_rn(_e2m1(code), sf), gs).to(tl.bfloat16)
                else:
                    if PREPACKED and not TRANSPOSE:
                        data_offset = expert * PK * PN + wk * PN + wn
                        raw_bits = _load_byte_from_words(data_ptr, data_offset, valid_w)
                        scale_offset = expert * (PK // 32) * PN + (wk // 32) * PN + wn
                    else:
                        source_n = tl.where(
                            INTERLEAVE, 2 * (wn % (PN // 2)) + wn // (PN // 2), wn
                        )
                        data_offset = expert * PN * PK + source_n * PK + wk
                        raw_bits = _load_byte_from_words(data_ptr, data_offset, valid_w)
                        scale_offset = (
                            expert * PN * (PK // 32) + source_n * (PK // 32) + wk // 32
                        )
                    raw = (
                        raw_bits.to(tl.uint8)
                        .to(tl.float8e4nv, bitcast=True)
                        .to(tl.float32)
                    )
                    scale_bits = _load_byte_from_words(scale_ptr, scale_offset, valid_w)
                    b = _mul_rn(raw, _mx_scale(scale_bits - 127)).to(tl.bfloat16)
                # b is already [matmul K, matmul N]; TRANSPOSE changes its source coordinate mapping.
                acc = tl.dot(a, b, acc)
            tl.store(
                out_ptr + rows[:, None] * out_stride_m + cols[None, :] * out_stride_n,
                acc,
                mask=(rows[:, None] < end)
                & (rows[:, None] < total_rows)
                & (cols[None, :] < N),
            )


def packed_mm(
    a,
    data,
    scales,
    global_scale,
    offs,
    fmt,
    interleave,
    transpose=False,
    prepacked=False,
    logical_n=None,
    logical_k=None,
):
    import torch

    if prepacked:
        experts = data.shape[0]
        if logical_n is None or logical_k is None:
            raise ValueError("prepacked GEMM requires original logical_n and logical_k")
        pn, pk = logical_n, logical_k
    else:
        experts, pn, packed_k = data.shape
        pk = packed_k * (2 if fmt == "nvfp4" else 1)
    k, n = (pn, pk) if transpose else (pk, pn)
    out = torch.empty((a.shape[0], n), device=a.device, dtype=a.dtype)
    if a.shape[0] == 0 or n == 0:
        return out
    _grouped_packed_kernel[((a.shape[0] // BM + experts) * triton.cdiv(n, BN),)](
        a,
        data.view(torch.uint16),
        scales.view(torch.uint16),
        global_scale if global_scale is not None else data.view(torch.uint16),
        offs,
        out,
        a.shape[0],
        k,
        n,
        pk,
        pn,
        *a.stride(),
        *out.stride(),
        NUM_EXPERTS=experts,
        FORMAT=0 if fmt == "nvfp4" else 1,
        INTERLEAVE=interleave,
        TRANSPOSE=transpose,
        BM_=BM,
        BN_=BN,
        BK_=BK,
        PREPACKED=prepacked,
        num_warps=4,
    )
    return out


def prepack_forward(data, scales, fmt, interleave, chunk_k=256):
    """Repack one expert at a time into output-row-contiguous paired bytes."""
    import torch

    experts, pn, packed_k = data.shape
    pk = packed_k * (2 if fmt == "nvfp4" else 1)
    src_n = torch.arange(pn, device=data.device, dtype=torch.int64)
    if interleave:
        src_n = 2 * (src_n % (pn // 2)) + src_n // (pn // 2)
    data_u8, scales_u8 = data.view(torch.uint8), scales.view(torch.uint8)
    if fmt == "nvfp4":
        out_data = torch.empty(
            (experts, pk, pn // 2), dtype=torch.uint8, device=data.device
        )
        out_scales = torch.empty(
            (experts, pk // 16, pn), dtype=torch.uint8, device=data.device
        )
        for e in range(experts):
            for k0 in range(0, pk, chunk_k):
                k1 = min(pk, k0 + chunk_k)
                if (k0 | k1) & 1:
                    raise ValueError("NVFP4 prepack K boundaries must be even")
                src = data_u8[e, :, k0 // 2 : k1 // 2].to(torch.int16)
                codes = torch.empty(
                    (pn, k1 - k0), dtype=torch.uint8, device=data.device
                )
                codes[:, 0::2] = (src & 15).to(torch.uint8)
                codes[:, 1::2] = (src >> 4).to(torch.uint8)
                codes = codes[src_n]
                out_data[e, k0:k1] = (
                    (codes[0::2] | (codes[1::2] << 4)).transpose(0, 1).contiguous()
                )
            groups = pk // 16
            step = max(1, chunk_k // 16)
            for g0 in range(0, groups, step):
                g1 = min(groups, g0 + step)
                out_scales[e, g0:g1] = (
                    scales_u8[e, src_n, g0:g1].transpose(0, 1).contiguous()
                )
    else:
        out_data = torch.empty((experts, pk, pn), dtype=torch.uint8, device=data.device)
        out_scales = torch.empty(
            (experts, pk // 32, pn), dtype=torch.uint8, device=data.device
        )
        for e in range(experts):
            for k0 in range(0, pk, chunk_k):
                k1 = min(pk, k0 + chunk_k)
                out_data[e, k0:k1] = (
                    data_u8[e, src_n, k0:k1].transpose(0, 1).contiguous()
                )
            groups = pk // 32
            step = max(1, chunk_k // 32)
            for g0 in range(0, groups, step):
                g1 = min(groups, g0 + step)
                out_scales[e, g0:g1] = (
                    scales_u8[e, src_n, g0:g1].transpose(0, 1).contiguous()
                )
    return out_data.contiguous(), out_scales.contiguous()


def screen(snapshot: Path, repo_root: Path, counts_spec: str, actual_hashes: dict):
    import hashlib
    import torch
    from safetensors import safe_open
    from transformers.core_model_loading import (
        Inkling2LoopDequantizeExperts,
        Interleave,
    )

    sys.path.insert(0, str(repo_root.resolve()))
    from halo.kernels.grouped_mm_sm120 import _run_grouped_mm

    if not torch.cuda.is_available() or torch.cuda.get_device_capability(0) != (12, 0):
        raise RuntimeError("Expected an SM120 CUDA device")
    weight_map = json.loads((snapshot / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    decoder = Inkling2LoopDequantizeExperts()

    class Bf16Target:
        @staticmethod
        def get_parameter(_name):
            return torch.empty((), dtype=torch.bfloat16)

    expected_hash_keys = {
        f"{layer}.{name}" for layer in (0, 20) for name in ("gate_up_proj", "down_proj")
    }
    if set(actual_hashes) != expected_hash_keys:
        raise ValueError(
            f"Expected exactly four independent loaded hashes: {sorted(expected_hash_keys)}"
        )

    def digest(t):
        return hashlib.sha256(
            memoryview(t.detach().contiguous().cpu().view(torch.uint8).numpy())
        ).hexdigest()

    def differences(actual, expected):
        different = actual.view(torch.int16) != expected.view(torch.int16)
        return {
            "mismatched_words": int(different.sum().item()),
            "count": actual.numel(),
            "max_abs": (actual.float() - expected.float()).abs().max().item(),
        }

    report = {
        "snapshot": str(snapshot),
        "gpu": torch.cuda.get_device_name(0),
        "paired_byte_loads": True,
        "no_global_bf16_staging_candidate": True,
        "accumulation": "same 64-wide K tiles and tl.dot order as grouped_mm_sm120",
        "bitwise_validation": "BF16 outputs compared as raw int16 words",
        "random_seed": 0,
        "prepack_chunk_k": 256,
        "prepack_scratch_bound_bytes_per_expert": "bounded by one K chunk (256), no full decoded tensor",
        "experiments": [],
    }
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    counts = [int(x) for x in counts_spec.split(",")]
    for layer, fmt in ((0, "nvfp4"), (20, "mxfp8")):
        for projection, target, interleave in (
            ("w13_weight", "gate_up_proj", True),
            ("w2_weight", "down_proj", False),
        ):
            prefix = f"model.llm.layers.{layer}.mlp.experts.{projection}"
            suffixes = (
                ("", "_scale", "_amax", "_outer_scale_denominator")
                if fmt == "nvfp4"
                else ("", "_scale")
            )
            keys = [projection + suffix for suffix in suffixes]
            with safe_open(
                str(snapshot / weight_map[prefix]), framework="pt", device="cpu"
            ) as f:
                raw = {
                    key: f.get_tensor(prefix + suffix)
                    for key, suffix in zip(keys, suffixes, strict=True)
                }
            if fmt == "nvfp4":
                raw[projection + "_amax"] = raw[projection + "_amax"].to(torch.bfloat16)
                raw[projection + "_outer_scale_denominator"] = raw[
                    projection + "_outer_scale_denominator"
                ].to(torch.bfloat16)
            conversion_sources = [
                projection + suffix
                for suffix in ("", "_scale", "_amax", "_outer_scale_denominator")
            ]
            decoded = next(
                iter(
                    decoder.convert(
                        raw, conversion_sources, [target], model=Bf16Target()
                    ).values()
                )
            )
            if interleave:
                decoded = next(
                    iter(
                        Interleave(dim=1)
                        .convert({target: decoded}, [target], [target])
                        .values()
                    )
                )
            ref_cpu = decoded.transpose(1, 2).contiguous()
            loaded_value = actual_hashes[f"{layer}.{target}"]
            loaded_hash = (
                loaded_value.get("loaded", loaded_value).get("sha256")
                if isinstance(loaded_value, dict)
                else loaded_value
            )
            converter_row_hash = digest(ref_cpu[0, :, 0])
            if loaded_hash != converter_row_hash:
                raise AssertionError(
                    f"Converter row differs from independent loaded row at {layer}/{projection}"
                )
            ref = ref_cpu.cuda()
            data, scales = raw[projection].cuda(), raw[projection + "_scale"].cuda()
            logical_n = data.shape[1]
            logical_k = data.shape[2] * (2 if fmt == "nvfp4" else 1)
            gs = (
                None
                if fmt != "nvfp4"
                else (
                    raw[projection + "_amax"].float()
                    / raw[projection + "_outer_scale_denominator"].float()
                )
                .contiguous()
                .cuda()
            )
            prep_start, prep_end = (
                torch.cuda.Event(enable_timing=True),
                torch.cuda.Event(enable_timing=True),
            )
            prep_start.record()
            transposed_data, transposed_scales = prepack_forward(
                data, scales, fmt, interleave
            )
            prep_end.record()
            prep_end.synchronize()
            prep_ms = prep_start.elapsed_time(prep_end)
            experts = data.shape[0]
            for total in counts:
                weights = (
                    torch.arange(1, experts + 1, device="cuda", dtype=torch.int64) % 7
                    + 1
                )
                weights[1] = 0
                hist = (weights * total // weights.sum()).to(torch.int32)
                hist[0] += total - int(hist.sum().item())
                if int(hist.sum().item()) != total:
                    raise AssertionError("histogram total mismatch")
                offs = hist.cumsum(0)
                k, n = ref.shape[1:]
                x = torch.randn((total, k), device="cuda", dtype=torch.bfloat16)
                dy = torch.randn((total, n), device="cuda", dtype=torch.bfloat16)
                ref_y, ref_dx = (
                    _run_grouped_mm(x, ref, offs),
                    _run_grouped_mm(dy, ref.transpose(1, 2), offs),
                )
                original_fwd = packed_mm(x, data, scales, gs, offs, fmt, interleave)
                original_dx = packed_mm(
                    dy, data, scales, gs, offs, fmt, interleave, True
                )
                transposed_fwd = packed_mm(
                    x,
                    transposed_data,
                    transposed_scales,
                    gs,
                    offs,
                    fmt,
                    interleave,
                    prepacked=True,
                    logical_n=logical_n,
                    logical_k=logical_k,
                )
                err_original_fwd = differences(original_fwd, ref_y)
                err_original_dx = differences(original_dx, ref_dx)
                err_transposed_fwd = differences(transposed_fwd, ref_y)
                if total == counts[0]:

                    def sparse(shape):
                        out = torch.zeros(shape, device="cuda", dtype=torch.bfloat16)
                        return out.scatter_(
                            1,
                            torch.randint(shape[1], (shape[0], 1), device="cuda"),
                            1.0,
                        )

                    px, pdy = sparse(x.shape), sparse(dy.shape)
                    py, pdx = (
                        _run_grouped_mm(px, ref, offs),
                        _run_grouped_mm(pdy, ref.transpose(1, 2), offs),
                    )
                    one_hot = {
                        "original_fwd": differences(
                            packed_mm(px, data, scales, gs, offs, fmt, interleave), py
                        ),
                        "transposed_fwd": differences(
                            packed_mm(
                                px,
                                transposed_data,
                                transposed_scales,
                                gs,
                                offs,
                                fmt,
                                interleave,
                                prepacked=True,
                                logical_n=logical_n,
                                logical_k=logical_k,
                            ),
                            py,
                        ),
                        "original_dx": differences(
                            packed_mm(
                                pdy, data, scales, gs, offs, fmt, interleave, True
                            ),
                            pdx,
                        ),
                    }
                    del px, pdy, py, pdx
                else:
                    one_hot = None
                for _ in range(2):
                    _run_grouped_mm(x, ref, offs)
                    _run_grouped_mm(dy, ref.transpose(1, 2), offs)
                    packed_mm(x, data, scales, gs, offs, fmt, interleave)
                    packed_mm(dy, data, scales, gs, offs, fmt, interleave, True)
                    packed_mm(
                        x,
                        transposed_data,
                        transposed_scales,
                        gs,
                        offs,
                        fmt,
                        interleave,
                        prepacked=True,
                        logical_n=logical_n,
                        logical_k=logical_k,
                    )
                torch.cuda.synchronize()

                def timed(fn, repeats=5):
                    samples = []
                    for _ in range(repeats):
                        a, b = (
                            torch.cuda.Event(enable_timing=True),
                            torch.cuda.Event(enable_timing=True),
                        )
                        a.record()
                        fn()
                        b.record()
                        b.synchronize()
                        samples.append(a.elapsed_time(b))
                    return {
                        "round_ms": [round(v, 4) for v in samples],
                        "median_ms": round(sorted(samples)[len(samples) // 2], 4),
                    }

                row = {
                    "layer": layer,
                    "format": fmt,
                    "projection": projection,
                    "rows": total,
                    "empty_expert": 1,
                    "histogram_min": int(hist.min().item()),
                    "histogram_max": int(hist.max().item()),
                    "loaded_row_sha256": loaded_hash,
                    "converter_row_sha256": converter_row_hash,
                    "paired_word_original_fwd_error": err_original_fwd,
                    "paired_word_original_dx_error": err_original_dx,
                    "paired_word_transposed_fwd_error": err_transposed_fwd,
                    "one_hot_error": one_hot,
                    "prep_ms": round(prep_ms, 4),
                    "persistent_original_bytes": data.numel() + scales.numel(),
                    "persistent_transposed_bytes": transposed_data.numel()
                    + transposed_scales.numel(),
                    "bf16_grouped_fwd_ms": timed(lambda: _run_grouped_mm(x, ref, offs)),
                    "paired_word_original_fwd_ms": timed(
                        lambda: packed_mm(x, data, scales, gs, offs, fmt, interleave)
                    ),
                    "paired_word_transposed_fwd_ms": timed(
                        lambda: packed_mm(
                            x,
                            transposed_data,
                            transposed_scales,
                            gs,
                            offs,
                            fmt,
                            interleave,
                            prepacked=True,
                            logical_n=logical_n,
                            logical_k=logical_k,
                        )
                    ),
                    "bf16_grouped_dx_ms": timed(
                        lambda: _run_grouped_mm(dy, ref.transpose(1, 2), offs)
                    ),
                    "paired_word_original_dx_ms": timed(
                        lambda: packed_mm(
                            dy, data, scales, gs, offs, fmt, interleave, True
                        )
                    ),
                }
                report["experiments"].append(row)
                print(json.dumps(row), file=sys.stderr, flush=True)
            del ref, data, scales, gs, raw, decoded, transposed_data, transposed_scales
            torch.cuda.empty_cache()
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--snapshot", type=Path, required=True)
    p.add_argument("--repo-root", type=Path, default=Path.cwd())
    p.add_argument("--counts", default="8192,65536")
    p.add_argument("--actual-loaded-hashes", type=Path, required=True)
    args = p.parse_args()
    hashes = json.loads(args.actual_loaded_hashes.read_text())
    print(
        json.dumps(
            screen(args.snapshot, args.repo_root, args.counts, hashes),
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
