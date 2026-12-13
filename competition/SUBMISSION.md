# `opt-meta`: Muse-Glimmer-30B LoRA SFT Optimization (`2.365×` Official 3× Geo-Mean, `2.924×` @ 4k×1, 16k & 32k Unlocked)

- **Track**: `opt-meta` (`sft-step-time`, reference row `muse-glimmer-30b-sft-lora-1gpu`)
- **Model**: `meta-models/Muse-Glimmer-30B` (revision `1297fd7dfeac4598948a5d15886968435c81c2b7`)
- **Best-use tracks**: `modal`
- **Team lead**: `@chafreaky`
- **Branch of the public fork that holds the final code**: `opt-meta-muse-glimmer-rtx`
- **Writeup**: https://huggingface.co/spaces/cfkydev/halo-opt-meta-writeup
- **Base Commit**: `d18283633f241412d888c2d9a3c3858698be38bd`
- **Hardware**: 1× NVIDIA RTX 6000 PRO (SM120, 95 GiB), verified across B200 (SM100), H200 (SM90), and H100 (SM90)

## Summary of Results

### Official 3× Paired `compare.py` Sweep (1× RTX 6000 PRO)
- **7-point geometric mean**: **`1,355.3 → 3,204.6 tok/s/GPU` (`2.365×` / `+136.5%`)**
- **All checks PASSED on every repeat**: `finite_loss`, `batch_digests`, `order`, `data`, `step1_loss`, `loss_band`, `loss_mean`.

| Sweep Point | Base (tok/s/GPU) | Head (tok/s/GPU) | Speedup | Base GiB | Head GiB | Status |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `seq 1k, batch 1` | 1,356.9 | **3,054.8** | **2.251×** | 61.0 | **57.0** | All checks PASS |
| `seq 1k, batch 8` | 1,361.7 | **3,128.7** | **2.298×** | 84.7 | 85.3 | All checks PASS |
| `seq 2k, batch 1` | 1,471.3 | **3,661.1** | **2.488×** | 64.4 | 67.4 | All checks PASS |
| `seq 2k, batch 5` | 1,322.6 | **2,943.1** | **2.225×** | 91.5 | **84.7** | All checks PASS |
| `seq 4k, batch 1` | 1,341.4 | **3,921.8** | **2.924×** | 71.2 | 87.3 | All checks PASS |
| `seq 4k, batch 2` | 1,334.7 | **3,002.9** | **2.250×** | 84.7 | 85.3 | All checks PASS |
| `seq 8k, batch 1` | 1,304.7 | **2,861.8** | **2.193×** | 84.7 | 85.2 | All checks PASS |
| `seq 16k, batch 1` | OOM | **2,477.1** | **Unlocked** | OOM | **86.0** | Newly fits |
| `seq 32k, batch 1` | OOM | **1,794.8** | **Unlocked** | OOM | **82.0** | Newly fits |

### Cross-GPU Non-Regression Matrix (`4096×1`, 25-step paired parity)
| GPU | Base (tok/s) | Head (tok/s) | Speedup | GC-Off + CUDA Graph | `judging_mean` Parity |
| --- | ---: | ---: | ---: | --- | --- |
| **RTX 6000 PRO (SM120)** | 1,335.5 | **4,016.9** | **3.008×** | 52/52 + CG | 0.0649% (PASS) |
| **B200 (SM100)** | 4,002.8 | **8,886.9** | **2.220×** | 52/52 + CG | 0.1810% (PASS) |
| **H200 (SM90)** | 2,353.0 | **5,154.3** | **2.191×** | 52/52 + CG | 0.1759% (PASS) |
| **H100 (SM90, 80 GB)** | 2,131.6 | **4,453.3** | **2.089×** | 52/52 + CG | 0.1402% (PASS) |

## Method (6 Modular Files)
1. **Single-Layout FP8 Forward + Coalesced 64×64 Tiled FP8 Transpose** (`halo/kernels/frozen_fp8_linear_sm120.py`): Quantizes frozen BF16 base weights to single-layout FP8 (`-26.3 GiB`), uses 1-pass Triton rowwise FP8 activation quantization with 1-entry cache, fuses BF16 LoRA `torch.addmm`, and replaces PyTorch's slow FP8 `.t().contiguous()` (`208 ms/step`) with a coalesced 64×64 tiled Triton transpose.
2. **Hybrid FP8-Forward + Dynamic-Amax NVFP4-Backward** (`halo/kernels/nvfp4_bwd_sm120.py`): Keeps forward in exact FP8 for tight loss parity (`step1 = 0.068%`) while running backward `dx` at `1,170 TFLOP/s` via SM100/SM120 `torch._scaled_mm` (`float4_e2m1fn_x2` + `SWIZZLE_32_4_4`) with zero weight transpose and cached per-layer `dy_amax`.
3. **Fused `gate_proj+up_proj+SwiGLU` & Triton RMSNorm** (`halo/kernels/muse_glimmer_fusions.py`): Concatenates `gate_proj` and `up_proj` into a single `[39936, 6656]` FP8 weight, saves `gu_2d` in rowwise FP8 (`-8.1 GiB`), and fuses `MuseGlimmerTextCenteredRMSNorm` and `MuseGlimmerRMSNorm` (`qk_norm`) in single-pass FP32-internal Triton kernels.
4. **Coalesced 1-Bit Bit-Packed LoRA Dropout + Reused `a_fp8` Saved Inputs**: Compresses PEFT LoRA dropout masks `8×` (`-9.4 GiB`), fuses backward masked-scale into `dx_2d`, and uses a GPU-side `seed_buf` so dropout is 100% CUDA-Graph-safe.
5. **Chunked FP8 Softcap+CE Head** (`halo/kernels/frozen_fp8_linear_sm120.py`, `halo/trainers/sft.py`): Fused 2-pass Triton softcap + online CE + FP8 `d_logits` quantization (`chunk=1024`, eliminating `6.6 GiB` FP32 logits).
6. **VRAM-Aware Selective GC-Off & Full-Step CUDA Graph Capture** (`halo/kernels/sft_cudagraph.py`, `halo/trainers/distributed_trainer.py`, `halo/trainers/sft.py`): Disables GC on all `52/52` layers at `<=4k` tokens (scaling smoothly down to `1/52` at `32k`), and captures the entire 52-layer forward+backward pass into a CUDA Graph.

## Platforms Used

| Platform | What we used it for |
| --- | --- |
| **Modal** | Profiling, iterative hillclimbing, 4-GPU cross-architecture verification (RTX PRO 6000, B200, H200, H100), and official 3× paired `compare.py` sweeps (~14 GPU-hours, ~$75 competition credits on serverless GPUs with persistent volumes). |
| **Hugging Face Spaces** | Public competition writeup hosted at `cfkydev/halo-opt-meta-writeup`. |
| **Hugging Face Datasets** | Public scrubbed coding-agent trajectories hosted at `cfkydev/halo-competition-trajectories`. |

## What it builds on
Nothing beyond stock Halo (`d18283633f241412d888c2d9a3c3858698be38bd`), PyTorch 2.11 / cuBLASLt (`torch._scaled_mm`), Triton 3.6, `meta-models/Muse-Glimmer-30B` (rev `1297fd7d...`), and `HuggingFaceH4/ultrachat_200k` (`train_sft`, rev `8049631c...`). All custom kernels (FP8 linear/LoRA/dropout/transpose/softcap-CE, NVFP4 backward, fused Gate+Up+SwiGLU, Triton CenteredRMSNorm, and SFT CUDA Graph runner) were authored from scratch for this competition.

## Limits
Single-GPU (`world_size=1`, `gradient_accumulation_steps=1`) LoRA SFT path on SM90+ GPUs; NVFP4 backward targets SM100/SM120 and falls back cleanly to coalesced-transpose FP8 backward on SM90 (H100/H200).

## How to Reproduce
Reference config: `scripts/benchmarks/reference/configs/muse-glimmer-30b-sft-lora-1gpu.yaml`
```bash
# Single-point reproduce command (matches submission.yaml run.command)
python scripts/benchmarks/reference/compare.py measure muse-glimmer-30b-sft-lora-1gpu --point 4096x1

# Full 3x paired reference sweep across all 1k-32k points
python scripts/benchmarks/reference/compare.py run muse-glimmer-30b-sft-lora-1gpu \
    --base d18283633f241412d888c2d9a3c3858698be38bd --repeats 3
```

## Acknowledgment
- Rules read and accepted by: @chafreaky, 2026-12-13
