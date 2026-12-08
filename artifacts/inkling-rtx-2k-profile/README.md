# RTX PRO 6000 profile at 2,048 tokens, batch one

The private checkpoint at `220f80e0` measured **2,483.0 tok/s** over 20 steady steps, compared with **2,800.2** on its previous allocation. All 25 losses, gradient norms, batch and layout digests, and stepped-parameter counts matched. Peak allocated memory was 80.48 GiB in both runs. Each used the same 74-file competition benchmark kit and stock configuration. The replays ran on one GPU at a time.

## Nsight Systems

Step six of the truncated training run reused 26 of 48 decoder invocations, matching the uninstrumented run. During the 1,090.3 ms capture, 25,060 kernels occupied a union of 593.8 ms. The GPU spent 493.4 ms without a traced kernel, copy or memset. Of that, 440.7 ms elapsed before the next correlated launch API started. The longest pre-launch gap was 75.9 ms. These figures include tracing overhead and cannot be treated as recoverable steady-state time.

The largest single kernel was the grouped expert matrix multiply at **190.7 ms across 236 calls**. FlexAttention kernels summed to **98.7 ms**. The forward loss calculation overlapped 357.2 ms of pre-launch gaps, compared with 6.2 ms for retained-layer state checks. These host ranges can overlap and describe where a gap occurs, without establishing its cause. The raw Nsight capture is on the personal workspace volume in `runs/rtx-combined-2k-nsys-01/2048x1`.

The separate module-instrumented PyTorch profile bypassed activation reuse and recorded 288 grouped matmuls per step. Its summaries are provided for comparison only. Halo's retained-layer callback checks for active PyTorch profiling, and its state guard also checks for overridden module forwards.

## Grouped GEMM pipeline-depth experiment

For 16,384 routed assignments, the external kernel benchmark uses the checkpoint's Triton kernel and tiles unchanged. It varies the software-pipeline depth for both contiguous forward and transposed input-gradient weights. It uses seeded, uneven synthetic expert counts and tests every BF16 output word. All 16 variants matched the default exactly. Five interleaved rounds, each with eight CUDA-event-timed operations, produced the following medians.

| Projection | Default ms | Two stages ms | Time saved |
|---|---:|---:|---:|
| Gate/up forward | 1.060 | 1.016 | 4.1% |
| Gate/up input gradient | 1.079 | 1.049 | 2.8% |
| Down forward | 0.560 | 0.538 | 3.9% |
| Down input gradient | 0.548 | 0.543 | 0.9% |

At 70 calls per forward projection and 48 per gradient projection, the microbenchmark predicts 6.3 ms saved per step. The modeled default sum of 191.4 ms is close to the measured 190.7 ms. A training A/B test is still needed to establish any throughput gain. The production kernel has its original pipeline setting.

The pipeline-depth experiment follows the latency-hiding mechanism described in the [saved Triton software-pipelining note](https://x.com/jino_rohit/status/2114944146842812591). [SonicMoE](https://arxiv.org/abs/2512.14080) also studies overlapping memory I/O with expert computation. Its published measurements concern different hardware and workloads.
