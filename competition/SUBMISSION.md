# `opt-hf`: Qwen3-4B LoRA SFT Optimization (`1.563×` Official 3× 12-Point Geo-Mean on B200, up to `3.485×`)

- **Track**: `opt-hf` (`sft-step-time`, reference row `qwen3-4b-sft-lora-1gpu`)
- **Model**: `Qwen/Qwen3-4B-Instruct-2507`
- **Base Commit**: `d18283633f241412d888c2d9a3c3858698be38bd`
- **Team lead**: `@chafreaky`
- **Branch of the public fork that holds the final code**: `opt-hf-qwen3-4b-rtx`
- **Writeup**: https://huggingface.co/spaces/cfkydev/halo-opt-hf-writeup
- **Hardware**: 1× NVIDIA B200 (official 3× 12-point sweep), cross-verified across RTX 6000 PRO (SM120), H200 (SM90), and H100 (SM90)

## Summary of Results

### Official 3× Paired `compare.py` Sweep (1× NVIDIA B200)
- **12-point geometric mean**: **`17,058.4 → 26,653.9 tok/s/GPU` (`1.563×` / `+56.3%`, 12/12 points outside noise)**
- **All checks PASSED on every repeat of all 12 points**: `finite_loss`, `batch_digests`, `order`, `data`, `step1_loss`, `loss_band`, `loss_mean`.

| Sweep Point | Base (tok/s/GPU) | Head (tok/s/GPU) | Speedup | Base GiB | Head GiB | Status |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `seq 1k, batch 1` | 4,828.4 | **16,826.7** | **3.485×** | 9.3 | 10.5 | All checks PASS |
| `seq 1k, batch 32` | 27,946.5 | **42,362.3** | **1.516×** | 42.0 | 111.9 | All checks PASS |
| `seq 2k, batch 1` | 10,376.8 | **25,297.8** | **2.438×** | 10.4 | 15.7 | All checks PASS |
| `seq 2k, batch 32` | 27,482.7 | **35,207.2** | **1.281×** | 75.8 | 147.7 | All checks PASS |
| `seq 4k, batch 1` | 17,392.8 | **30,206.7** | **1.737×** | 12.5 | 25.9 | All checks PASS |
| `seq 4k, batch 16` | 25,897.3 | **33,084.3** | **1.278×** | 75.8 | 147.7 | All checks PASS |
| `seq 8k, batch 1` | 20,107.7 | **30,572.9** | **1.520×** | 16.7 | 46.5 | All checks PASS |
| `seq 8k, batch 8` | 23,338.3 | **29,426.2** | **1.261×** | 75.8 | 147.7 | All checks PASS |
| `seq 16k, batch 1` | 18,327.5 | **26,434.1** | **1.442×** | 25.1 | 58.6 | All checks PASS |
| `seq 16k, batch 4` | 19,396.1 | **24,117.8** | **1.243×** | 75.8 | 147.7 | All checks PASS |
| `seq 32k, batch 1` | 14,309.1 | **19,819.1** | **1.385×** | 42.0 | 111.9 | All checks PASS |
| `seq 32k, batch 2` | 14,673.0 | **17,825.8** | **1.215×** | 75.8 | 147.7 | All checks PASS |

### Cross-GPU Non-Regression Matrix (`4096×1`, Paired Parity)
| GPU | Base (tok/s) | Head (tok/s) | Speedup | Peak GiB | Parity |
| --- | ---: | ---: | ---: | ---: | --- |
| **NVIDIA B200 (SM100)** | 17,392.8 | **30,206.7** | **1.737×** | 25.9 | PASS (official 3×) |
| **RTX 6000 PRO (SM120)** | 7,847.6 | **13,974.7** | **1.781×** | 27.8 | 0.3951% (PASS; 32k×1 0.3319% PASS) |
| **NVIDIA H200 (SM90)** | 10,882.5 | **16,626.5** | **1.528×** | 26.0 | 0.3468% (PASS) |
| **NVIDIA H100 (SM90, 80GB)** | 7,936.6 | **14,575.7** | **1.837×** | 26.0 | 0.3116% (PASS) |

## Method (6 Modular Files)
1. **Per-Row Single-Layout FP8 Forward & Backward** (`halo/kernels/frozen_fp8_linear_sm120.py`): Quantizes frozen BF16 base weights per output channel while preserving tied `embed_tokens`/`lm_head` storage; backward uses fused `quant_row_fp8_scaled(dy, scale_row)` + coalesced 64×64 tiled Triton FP8 transpose so every token row gets an independent scale (preventing 8k–32k attention-sink gradient underflow).
2. **Fused `q_proj+k_proj+v_proj` (`_FusedQKV`) & Fused `gate_proj+up_proj+SwiGLU`** (`halo/kernels/muse_glimmer_fusions.py`): Single-GEMM QKV and Gate+Up+SwiGLU projections with direct BF16 activation saving (`<=8k` tokens) and rowwise FP8 saving (`>8k` tokens).
3. **Exact BF16 Chunked CE Head** (`chunked_frozen_head_ce_bf16` in `frozen_fp8_linear_sm120.py`, `sft.py`): Fused 2-pass in-place Triton online CE (`chunk=1024`), eliminating full-vocab logits materialization and FP32 `entropy_from_logits` with 0.000% head quantization error and full CUDA Graph compatibility.
4. **Coalesced 1-Bit Bit-Packed LoRA Dropout**: 8× smaller dropout masks with GPU-side `seed_buf` for CUDA-Graph-safe dropout and fused backward masked addition.
5. **VRAM-Aware Selective GC-Off & Full-Step CUDA Graph Capture** (`sft_cudagraph.py`, `distributed_trainer.py`, `sft.py`): Disables GC on all 36/36 layers on B200 across all 12 points and captures the full forward+backward step into a CUDA Graph.

## Platforms Used
- **Modal**: All profiling, hillclimbing, 4-GPU cross-architecture verification, and the official 3× paired `compare.py` 12-point sweep on 1× B200 ran on Modal serverless GPUs with persistent volumes.

## How to Reproduce
```bash
python scripts/benchmarks/reference/compare.py run qwen3-4b-sft-lora-1gpu \
    --base d18283633f241412d888c2d9a3c3858698be38bd --repeats 3
```
