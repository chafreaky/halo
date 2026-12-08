# Copy kernels during batch-five backward

The personal RTX PRO 6000 captured step 15 with node pre- and post-hooks around both the outer and reentrant autograd graphs. Labels record the executing node, up to three input edges, and the first incoming gradient's dtype, shape and stride. A CUDA launch belongs to the innermost active node on its CPU thread. Forward-module scopes take precedence. The workload retained seven of 48 decoder activations. Instrumentation increased traced step time from 3,410 to 3,991 ms. Summed copy-kernel duration was stable across captures (383.9 and 383.8 ms).

Of 245.8 ms of copies outside tagged forwards, 234.9 ms ran inside autograd nodes. Type conversions accounted for 74.9 ms, checkpoint backward for 52.7 ms, native fused RMSNorm backward for 39.7 ms, and UnsafeView backward for 36.7 ms. A reentrant checkpoint scope includes internal replay work, so that bucket cannot be attributed to a single operation. The two largest individual signatures were a noncontiguous BF16 gradient of shape [5, 2048, 24, 1024] at an UnsafeView feeding a matrix multiplication (36.4 ms), and strided FP32 gradients at RMSNorm nodes feeding Unbind backward (36.0 ms).

The staged gate-pair backward ran 96 times and used 18.45 ms in copy kernels. It casts the whole packed BF16 gradient to FP32 and then returns strided halves to native normalization backward. A diagnostic reversed those two operations, casting each half directly to contiguous FP32. At batch five the combined conversion and two native RMSNorm backwards fell from 0.832 to 0.581 ms; a dedicated Triton unpack measured 0.607 ms. At batch one the same three variants measured 0.116, 0.100 and 0.119 ms. All returned gradients and both native norm input gradients matched as raw FP32 words on the contiguous, transposed and expanded fixtures. The screen excludes training overhead and uses seeded synthetic gradients.

## Full training diagnostic

Two fresh processes ran sequentially on the same GPU, using the same candidate, official 25-step recorder and 2,048-token batch-five workload. The existing gate backward ran first. It measured 3,155.8 tokens/s and a median steady step of 3,243.3 ms. Splitting first and casting each half to contiguous FP32 measured 3,174.4 tokens/s and 3,227.9 ms. Both reached a peak allocation of 76.43 GiB and reused seven of 48 decoder invocations.

Both invoked the measured gate backward 2,400 times, matched all 25 recorded losses and gradient norms, and passed seven checks against the archived stock controls, including parameter updates. The paired throughput gain was 0.59%. This was one ordered comparison at one shape. The separate candidate branch preserves the operation for future combined testing.

## Headroom for a 10% throughput gain

At 2,048 tokens and batch five the fastest paired candidate measured 3,174.4 tokens/s. A 10% improvement requires 3,492 tokens/s, or approximately 293 ms off a 3,228 ms step. The 36.4 ms attention layout copy is too small to clear that target alone.

In the saved BF16 control trace, all 48 decoder checkpoint backward ranges were present. Forty-one launched an expert forward before the first nested gradient node on the same CPU thread; the remaining seven agree with the logged activation reuse. The kernels launched in those 41 intervals summed to 730.7 ms. They include 176.2 ms of grouped expert GEMMs and 90.0 ms in the main FlexAttention forward kernel. The ranking therefore identifies repeated decoder work across operations as one opportunity with sufficient aggregate time. It must recover roughly 40% of that measured pool net of additional storage, transfers and bookkeeping to reach the target at batch five. Even eliminating the 14 most expensive intervals entirely would save at most 290.6 ms of their summed device work.

The trace uses the training-equivalent BF16 control; the newer gate change affects backward gradient layout. Summed kernel duration is a screening estimate. Only uninstrumented paired training on the candidate can establish the speedup.
