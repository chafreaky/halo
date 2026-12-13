# Submission

## Track

- Track: opt-inkling
- Model: thinkingmachines/Inkling-2-Mini
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): inkling2-mini-sft-lora-1gpu
- Best-use tracks: modal
- Team lead: @chafreaky
- Branch of the public fork that holds the final code: rtx-round17-fp8-attn-and-ptx-decode

## What changed and why

We optimized single-GPU SFT LoRA training of Inkling-2-Mini on NVIDIA RTX PRO 6000 Blackwell (SM120) across the full forward/backward stack while preserving strict loss parity with stock `d1828363`:
1. **Native SM120 CUDA `FlashRelAttn`** (`halo/kernels/inkling2_flash_rel_attn_cuda.py`): replaces materialized relative-bias FlexAttention with 46–48 KiB SMEM (2 CTAs/SM) warp-private relative-bias skew, online attention sinks, hardware `bar.red.or` document-boundary early skip, and fused CUDA GQA `dk`/`dv` reduction.
2. **Hybrid TMA NVFP4/MXFP4 + Hopper K-Major FP8 Frozen MoE Pipeline** (`halo/kernels/grouped_mm_nvfp4_sm120.py`, `grouped_mm_mxfp4_sm120.py`, `grouped_mm_fp8_sm120.py`, `halo/kernels/inkling2_fused_fp8_moe.py`): runs middle MoE layers in native Blackwell (SM100/SM120) TMA NVFP4 forward (keeping 2 edge layers on each end in FP8) and hardware-PTX (`cvt.rn.satfinite.e2m1x2.f32`) MXFP4 backward, with single-pass fused SwiGLU, gather-reduce, and unpermute quantization. On Hopper SM90 (`>=100 GiB`, e.g., H200), caches K-major FP8 NT expert weights (`_halo_fp8_fwd_nt`) so both forward and backward dispatch to native Hopper WGMMA (`_tma_grouped_mm_fp8_nt_kernel`, 10× faster than NN on SM90).
3. **Dual-layout SM120 FP8 Frozen Linears + Fused BF16 LoRA & Router** (`halo/kernels/frozen_fp8_linear.py`, `halo/models/families/inkling2.py`): quantizes frozen attention/gate/`lm_head` linears to dual-layout FP8 (`torch._scaled_mm`) with an in-place BF16 `torch.addmm` LoRA epilogue and BF16 Tensor Core router.
4. **Fused 2-pass `lm_head` Softcap + CE + FP8 Gradient Epilogue** (`halo/kernels/chunked_frozen_head_ce.py`, `chunked_frozen_head_metrics.py`): fuses softcap, online cross-entropy, softcap backward, metrics, and FP8 gradient quantization at `chunk_size=1024`, cutting HBM traffic 6.2x.
5. **Fused Inkling-2 Residuals, Gates & Convolutions + Direct GC Disable & CUDA Graphs** (`halo/kernels/inkling2_short_conv.py`, `inkling2_block_residual.py`, `inkling2_l2_clip.py`, `inkling2_output_gate.py`, `inkling_gate_pair.py`, `halo/callbacks/inkling2_retained_layers.py`, `halo/kernels/inkling2_cudagraph.py`): eliminates activation recomputation across all 48 decoder calls and captures full training steps in CUDA Graphs.

## Result

Official 3x interleaved `compare.py` run on 1x RTX 6000 PRO (seed 42, 25 steps, 3 repeats per side, base `d18283633f241412d888c2d9a3c3858698be38bd`, all checks `finite_loss`, `batch_digests`, `order`, `data`, `step1_loss`, `loss_band`, `loss_mean` passed on every repeat):

- **Headline (7-shape geometric mean)**: **1,539.3 → 9,894.1 tokens/s/GPU** (**6.428x / +542.8%**)
- `seq 1k, batch 1`: 1,069.7 → **7,332.4 tok/s** (6.855x) | VRAM 53.6 → 36.2 GiB | TTFS 37.5 → 34.2s
- `seq 1k, batch 8 (max)`: 1,590.0 → **11,408.1 tok/s** (7.175x) | VRAM 84.2 → 73.6 GiB | TTFS 40.5 → 33.5s
- `seq 2k, batch 1`: 1,606.2 → **9,456.6 tok/s** (5.888x) | VRAM 58.0 → 41.8 GiB | TTFS 36.7 → 34.3s
- `seq 2k, batch 5 (max)`: 1,601.8 → **10,768.5 tok/s** (6.723x) | VRAM 92.9 → 84.2 GiB | TTFS 41.9 → 35.2s
- `seq 4k, batch 1`: 1,688.5 → **10,406.4 tok/s** (6.163x) | VRAM 66.7 → 52.4 GiB | TTFS 38.5 → 34.8s
- `seq 4k, batch 2 (max)`: 1,672.2 → **10,471.8 tok/s** (6.262x) | VRAM 84.2 → 73.6 GiB | TTFS 41.2 → 35.7s
- `seq 8k, batch 1 (max)`: 1,657.1 → **9,998.6 tok/s** (6.034x) | VRAM 84.2 → 73.6 GiB | TTFS 42.0 → 35.1s
- `seq 16k, batch 1`: OOM on base → **7,915.2 tok/s** (89.0 GiB, TTFS 35.6s)
- `seq 32k, batch 1`: OOM on base → **6,268.0 tok/s** (87.2 GiB, TTFS 40.2s)

### Cross-GPU Official 3× Verification on 1× NVIDIA H200 (Hopper SM90, 141 GB)

Official 3× interleaved `compare.py` run on 1× H200 (commit `52acf6d3`, seed 42, 25 steps, 3 repeats per side, base `d18283633f241412d888c2d9a3c3858698be38bd`, all checks `finite_loss`, `batch_digests`, `order`, `data`, `step1_loss`, `loss_band`, `loss_mean` passed on every repeat):

- **Headline (9-shape geometric mean)**: **2,486.4 → 9,470.5 tokens/s/GPU** (**3.809× / +280.9%**)
- `seq 1k, batch 1`: 1,304.0 → **6,973.9 tok/s** (5.348×) | VRAM 53.6 → 56.1 GiB | TTFS 40.5 → 36.8s
- `seq 1k, batch 16 (max)`: 2,709.3 → **12,151.0 tok/s** (4.485×) | VRAM 119.2 → 134.2 GiB | TTFS 44.6 → 37.8s
- `seq 2k, batch 1`: 2,264.5 → **8,891.1 tok/s** (3.926×) | VRAM 58.0 → 62.5 GiB | TTFS 39.3 → 38.2s
- `seq 2k, batch 8 (max)`: 2,875.2 → **11,090.3 tok/s** (3.857×) | VRAM 119.2 → 134.2 GiB | TTFS 44.0 → 37.5s
- `seq 4k, batch 1`: 2,678.4 → **9,837.5 tok/s** (3.673×) | VRAM 66.7 → 74.7 GiB | TTFS 39.8 → 36.2s
- `seq 4k, batch 5 (max)`: 2,905.3 → **9,913.8 tok/s** (3.412×) | VRAM 136.6 → 131.9 GiB | TTFS 46.4 → 38.4s
- `seq 8k, batch 1`: 2,749.6 → **9,835.2 tok/s** (3.577×) | VRAM 84.2 → 99.0 GiB | TTFS 41.5 → 37.3s
- `seq 8k, batch 2 (max)`: 2,821.1 → **9,372.6 tok/s** (3.322×) | VRAM 119.2 → 134.2 GiB | TTFS 45.2 → 37.6s
- `seq 16k, batch 1 (max)`: 2,615.7 → **8,158.4 tok/s** (3.119×) | VRAM 119.2 → 134.2 GiB | TTFS 45.4 → 37.6s
- `seq 32k, batch 1`: OOM on base → **6,204.8 tok/s** (127.5 GiB, TTFS 41.1s)

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure inkling2-mini-sft-lora-1gpu --point 2048x5
```

1x RTX 6000 PRO GPU, ~4 minutes per `compare.py measure` launch (or `compare.py run inkling2-mini-sft-lora-1gpu --base d18283633f241412d888c2d9a3c3858698be38bd --repeats 3` for the full 3x paired sweep).

## What it builds on

Nothing beyond stock Halo (`d1828363`), PyTorch 2.11 / cuBLASLt (`torch._scaled_mm`), and Triton 3.6. All SM120 CUDA/Triton kernels (`FlashRelAttn`, TMA NVFP4/MXFP4/FP8 grouped GEMMs, fused `lm_head` CE+FP8, fused LoRA, ShortConv, Block/Message Residuals, OutputGate, L2Clip, retained-layer tape, and CUDA Graph runner) were implemented from scratch for this submission.

## Platforms Used

| Platform | What we used it for |
| --- | --- |
| **Modal** | Profiling, iterative hillclimbing, 200-step parity verification, 4-GPU cross-architecture non-regression sweeps (RTX PRO 6000, B200, H200, H100), and the official 3× paired RTX PRO 6000 `compare.py` sweep (~18 GPU-hours, ~$95 competition credits). |
| **Hugging Face Jobs** | Official 3× paired cross-GPU `compare.py` sweep on 1× NVIDIA H200 (`3.809×` across 9/9 points) and hidden-shape stress tests (~3.5 GPU-hours). |
| **Hugging Face Spaces** | Public competition writeup hosted at `cfkydev/halo-opt-inkling-writeup`. |
| **Hugging Face Datasets** | Public scrubbed coding-agent trajectories hosted at `cfkydev/halo-competition-trajectories`. |

## Limits

Native TMA NVFP4/MXFP4 kernels target Blackwell (SM100/SM120); Hopper (SM90) uses K-major FP8 WGMMA TMA grouped GEMM (`3.809×` official 3× H200); other GPUs fall back to portable Triton/BF16 paths. All runs were benchmarked on Modal (RTX PRO 6000) and Hugging Face Jobs (H200), with the public writeup hosted on Hugging Face Spaces (`cfkydev/halo-opt-inkling-writeup`). Only single-GPU SFT LoRA (`inkling2-mini-sft-lora-1gpu`) was benchmarked in this submission.

## Acknowledgment

- Rules read and accepted by: @chafreaky, 2026-12-03
