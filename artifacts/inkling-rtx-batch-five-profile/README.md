# Inkling 2 Mini at 2,048 tokens and batch five on RTX PRO 6000

The BF16 checkpoint at 917004c2 ran the official batch-five configuration with the training duration shortened to 15 steps for profiling. Nsight Systems captured step 15. CUDA and NVTX were enabled during the step. CPython monitoring identified module forwards without replacing their functions. The fused head and output gate ran, and the training log reported seven of 48 decoder invocations reused, as in the paired uninstrumented control.

| Traced quantity | Milliseconds |
| --- | ---: |
| Step wall time | 3,409.9 |
| Union of GPU kernel execution | 3,169.0 |
| Time without a traced kernel, memory copy or memset | 222.7 |
| Grouped expert GEMM, 274 launches | 585.3 |
| FlexAttention kernel symbols including backward | 462.2 |
| PyTorch direct-copy and BF16-copy kernel symbols | 383.9 |
| Copy kernels launched inside message-gate forward, including nested modules | 28.9 |

The family rows are summed kernel durations. The message-gate row is included in the copy-kernel total. CPU-thread NVTX ranges were matched to correlated kernel launches, so a backward launch outside a tagged forward has no forward-module attribution. Of the copy total, 246.2 ms was outside all tagged forwards. The numbers do not establish how much of that work can be eliminated. The uninstrumented BF16 control had a median steady step of 3,256.3 ms. The earlier attempt to insert ranges by wrapping class methods changed expert activation dispatch and ran out of memory before step one. Only the corrected capture contributes to this table.

The compressed SQLite export contains the raw trace. Run rtx_batch_step_profile.py against a decompressed copy to regenerate module-profile.json.

## Grouped expert tile order

An external Triton kernel screen changed only which output tile each CTA received. It grouped 2, 4 or 8 adjacent row tiles within an expert to reuse weight tiles in cache. The weight matrix layouts, tile dimensions and inner reduction stayed identical to the current BF16 kernel. The screen used the observed 81,920 routed assignments, seeded synthetic routing and values, both projection shapes and both forward and input-gradient layouts. All 12 alternatives matched the baseline BF16 words. Five interleaved CUDA-event rounds gave the following medians in milliseconds.

| Operation | Current | Group 2 | Group 4 | Group 8 |
| --- | ---: | ---: | ---: | ---: |
| Gate/up forward | 2.975 | 2.975 | 2.975 | 2.981 |
| Gate/up input gradient | 3.001 | 3.021 | 3.018 | 3.004 |
| Down forward | 1.548 | 1.549 | 1.549 | 1.552 |
| Down input gradient | 1.504 | 1.523 | 1.522 | 1.515 |

No alternative reduced the baseline median. These results apply to this launch-order change and workload. The training kernel remains at the previously validated implementation. Related implementations also change persistence and memory transfers, which this test held fixed. [PyTorch grouped GEMM implementation notes](https://pytorch.org/blog/accelerating-moes-with-a-triton-persistent-cache-aware-grouped-gemm-kernel/)
