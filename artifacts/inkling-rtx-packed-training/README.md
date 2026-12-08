# Training with packed frozen expert weights on RTX PRO 6000

A one-step Inkling 2 Mini SFT diagnostic used real packed gate/up and down projections for expert layers 0 (NVFP4) and 20 (MXFP8), on the unmodified 1,024-token batch-one inputs at checkpoint `1e853f87`. All four projections executed both forward and input-gradient kernels at the actual 8,192 routed rows. The independent pretraining checks compared every output and input-gradient BF16 word against the loaded BF16 parameters on 256 synthetic assignments with an empty expert. All four comparisons passed in both directions.

The first training loss and gradient norm were 1.274 and 0.5228 at the precision of the trainer log, matching the archived eager run. The full training-step results were not recorded at higher precision. The probe retained the BF16 weights as an independent reference and fallback. It established training compatibility for these two layers. Throughput and reduced training memory residency remain unverified.

## Decoder trace

The saved Kineto module ranges were matched to the saved Nsight launch sequences using kernel symbols, grid and block dimensions, and adjacent kernels. A match required a unique module label among all observed occurrences of that neighborhood. A preceding idle gap is associated with its next kernel; this does not prove which Python code caused the gap. Of 46.91 ms of step-15 pre-launch idle after excluding garbage collection across 47 expert-output-to-attention intervals, 34.04 ms could be labeled. Static short convolution and sliding attention were the largest labeled groups at 8.51 and 8.44 ms. The two traces used different profiler instrumentation; unmatched intervals remain unassigned.
