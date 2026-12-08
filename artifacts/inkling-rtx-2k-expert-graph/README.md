# CUDA Graph replay of one grouped expert layer

On one RTX PRO 6000, a single grouped expert layer ran inside the 2,048-token batch-one Inkling 2 Mini SFT row for two real optimizer steps at checkpoint `daaaed01`. The forward and backward CUDA graphs replayed on both batches with distinct expert assignments, activations, and gate weights. The layer outputs, token gradients, and routing-weight gradients matched eager execution at zero tolerance on each batch. All 240 trainable adapter parameter versions advanced across the run.

| Forward and backward for one layer | Median ms |
|---|---:|
| Eager | 3.733 |
| CUDA Graph replay, including staging and copying results | 3.739 |

Timing used six alternating rounds of four operations on the second real batch after two warm-up rounds. Both arms used the same upstream gradient. Each round ended with a device synchronization. The cost of initial graph capture and synchronous verification is excluded. Timing covers one layer's forward and backward operations with fixed inputs. End-to-end timing and CPU enqueue time were not measured.

The overlapping timings give no basis for promoting this implementation. The training checkpoint still uses eager grouped expert execution. Raw launch logs are on the personal Modal volume at `runs/rtx-graph-expert-2k-01`.
