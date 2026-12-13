# `opt-hf`: Qwen3-4B LoRA SFT Optimization (`1.808×` Official 3× 12-Point Geo-Mean on B200, up to `5.268×`)

- **Track**: `opt-hf` (`sft-step-time`, reference row `qwen3-4b-sft-lora-1gpu`)
- **Model**: `Qwen/Qwen3-4B-Instruct-2507` (revision `cdbee75f17c01a7cc42f958dc650907174af0554`)
- **Best-use tracks**: `modal`
- **Base Commit**: `d18283633f241412d888c2d9a3c3858698be38bd`
- **Team lead**: `@chafreaky`
- **Branch of the public fork that holds the final code**: `opt-hf-qwen3-4b-rtx`
- **Writeup**: https://huggingface.co/spaces/cfkydev/halo-opt-hf-writeup
- **Hardware**: 1× NVIDIA B200 (official 3× 12-point sweep), cross-verified across RTX 6000 PRO (SM120), H200 (SM90), and H100 (SM90)

## Summary of Results

### Official 3× Paired `compare.py` Sweep (1× NVIDIA B200)
- **12-point geometric mean**: **`15,361.1 → 27,766.9 tok/s/GPU` (`1.808×` / `+80.76%`, 12/12 points outside noise)**
- **All checks PASSED on every repeat of all 12 points**: `finite_loss`, `batch_digests`, `order`, `data`, `step1_loss`, `loss_band`, `loss_mean`, and `504/504` optimizer updates matched base.

| Sweep Point | Base (tok/s/GPU) | Head (tok/s/GPU) | Speedup | Base GiB | Head GiB | Status |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `seq 1k, batch 1` | 3,186.6 | **16,785.5** | **5.268×** | 9.3 | 13.9 | All checks PASS |
| `seq 1k, batch 32` | 27,773.4 | **45,001.0** | **1.620×** | 42.0 | 115.3 | All checks PASS |
| `seq 2k, batch 1` | 6,347.4 | **25,813.1** | **4.067×** | 10.4 | 19.3 | All checks PASS |
| `seq 2k, batch 32` | 27,227.4 | **37,111.0** | **1.363×** | 75.8 | 151.0 | All checks PASS |
| `seq 4k, batch 1` | 12,712.5 | **32,411.3** | **2.550×** | 12.5 | 29.5 | All checks PASS |
| `seq 4k, batch 16` | 25,645.7 | **34,656.7** | **1.351×** | 75.8 | 151.0 | All checks PASS |
| `seq 8k, batch 1` | 20,840.3 | **33,114.5** | **1.589×** | 16.7 | 50.0 | All checks PASS |
| `seq 8k, batch 8` | 23,075.7 | **30,622.4** | **1.327×** | 75.8 | 151.0 | All checks PASS |
| `seq 16k, batch 1` | 18,395.1 | **28,311.1** | **1.539×** | 25.1 | 91.1 | All checks PASS |
| `seq 16k, batch 4` | 19,160.6 | **24,718.2** | **1.290×** | 75.8 | 151.0 | All checks PASS |
| `seq 32k, batch 1` | 14,121.4 | **20,131.8** | **1.426×** | 42.0 | 115.3 | All checks PASS |
| `seq 32k, batch 2` | 14,461.3 | **18,089.8** | **1.251×** | 75.8 | 151.1 | All checks PASS |

### Cross-GPU Non-Regression Matrix (`4096×1`, Paired Parity)
| GPU | Base (tok/s) | Head (tok/s) | Speedup | Peak GiB | Parity |
| --- | ---: | ---: | ---: | ---: | --- |
| **NVIDIA B200 (SM100)** | 12,712.5 | **32,411.3** | **2.550×** | 29.5 | PASS (official 3×, 12/12) |
| **RTX 6000 PRO (SM120)** | 7,847.6 | **13,974.7** | **1.781×** | 27.8 | 0.3951% (PASS; 32k×1 0.3319% PASS) |
| **NVIDIA H200 (SM90)** | 10,882.5 | **16,626.5** | **1.528×** | 26.0 | 0.3468% (PASS) |
| **NVIDIA H100 (SM90, 80GB)** | 7,936.6 | **14,575.7** | **1.837×** | 26.0 | 0.3116% (PASS) |

## Method (Modular Kernels)
1. **Per-Row Single-Layout FP8 Forward & Pre-Transposed Per-Row FP8 Backward** (`halo/kernels/frozen_fp8_linear_sm120.py`): Quantizes frozen BF16 base weights per output channel while preserving tied `embed_tokens`/`lm_head` BF16 storage; caches `w._halo_w_t_rm` once at startup (eliminating all 144 backward FP8 transposes/step) and uses zero-spill `BLOCK_K=2048` rowwise scaled FP8 quantization (`quant_row_fp8_scaled`) so every token row gets an independent scale (preventing 8k–32k attention-sink gradient underflow).
2. **Fused `q_proj+k_proj+v_proj` (`_FusedQKV`), Fused `gate_proj+up_proj+SwiGLU`, Fused `Qwen3RMSNorm`, & Zero-Copy `_FusedRoPEQK`** (`halo/kernels/muse_glimmer_fusions.py`): Single-GEMM QKV and Gate+Up+SwiGLU projections with direct BF16 activation saving (`<=16k` tokens on `>=120 GiB` GPUs, `<=8k` otherwise) and rowwise FP8 saving above that, plus fused RMSNorm and `[B,S,H,D]`-layout RoPE for non-Liger paths.
3. **Exact BF16 Chunked CE Head** (`chunked_frozen_head_ce_bf16` in `frozen_fp8_linear_sm120.py`, `sft.py`): Fused 2-pass in-place Triton online CE (`chunk=2048` on `>=120 GiB` GPUs, `1024` otherwise), eliminating full-vocab logits materialization with 0.000% head quantization error and full CUDA Graph compatibility.
4. **4× Faster `tl.rand4x` Dual/Triple Fused 1-Bit Bit-Packed LoRA Dropout**: 8× smaller dropout masks with GPU-side `seed_buf`, 4× fewer Philox PRNG rounds via `tl.rand4x`, single-read dual (`gate+up`) and triple (`q+k+v`) forward dropout kernels, and fused backward masked addition.
5. **VRAM-Aware Selective GC-Off & Full-Step CUDA Graph Capture** (`sft_cudagraph.py`, `distributed_trainer.py`, `sft.py`): Disables GC on all 36/36 layers on B200 across all 12 points and captures the full forward+backward step into a CUDA Graph.

## Numeric Differences Disclosed
- Frozen base linear weights use per-output-channel `float8_e4m3fn` with per-token-row FP8 activation quantization; trainable LoRA adapters (`lora_A`, `lora_B`), `embed_tokens`, `lm_head` CE head, RMSNorms, RoPE, and FlashAttention-4 stay exact BF16/FP32. Every official kit loss check (`step1_loss`, `loss_band`, `loss_mean`) passes across all 12 points and all 3 repeats.
- Gradient checkpointing is dynamically disabled per layer when free VRAM fits (36/36 on B200), falling back to full checkpointing on tighter VRAM budgets.

## Platforms Used

| Platform | What we used it for |
| --- | --- |
| **Modal** | Profiling, iterative hillclimbing, 4-GPU cross-architecture verification (B200, RTX 6000 PRO, H200, H100), and the official 3× paired `compare.py` 12-point sweep on 1× NVIDIA B200 (~12 GPU-hours, ~$65 competition credits on serverless GPUs with persistent volumes). |
| **Hugging Face Spaces** | Public competition writeup hosted at `cfkydev/halo-opt-hf-writeup`. |
| **Hugging Face Datasets** | Public scrubbed coding-agent trajectories hosted at `cfkydev/halo-competition-trajectories`. |

## What it builds on
Nothing beyond stock Halo (`d18283633f241412d888c2d9a3c3858698be38bd`), PyTorch 2.11 / cuBLASLt (`torch._scaled_mm`), Triton 3.6, `Qwen/Qwen3-4B-Instruct-2507` (rev `cdbee75f...`), and `HuggingFaceH4/ultrachat_200k` (`train_sft`, rev `8049631c...`). All custom kernels (per-row FP8 linear/LoRA/dropout/transpose, fused QKV and Gate+Up+SwiGLU, exact BF16 chunked CE, and SFT CUDA Graph runner) were authored from scratch for this competition.

## Limits
Single-GPU (`world_size=1`, `gradient_accumulation_steps=1`) LoRA SFT path on SM90+ GPUs; falls back cleanly to standard Halo paths for multi-GPU or non-SM90 hardware.

## How to Reproduce
Reference config: `scripts/benchmarks/reference/configs/qwen3-4b-sft-lora-1gpu.yaml`
```bash
# Single-point reproduce command (matches submission.yaml run.command)
python scripts/benchmarks/reference/compare.py measure qwen3-4b-sft-lora-1gpu --point 4096x1

# Full 3x paired reference sweep across all 1k-32k points
python scripts/benchmarks/reference/compare.py run qwen3-4b-sft-lora-1gpu \
    --base d18283633f241412d888c2d9a3c3858698be38bd --repeats 3
```

## Acknowledgment
- Rules read and accepted by: @chafreaky, 2026-12-13
