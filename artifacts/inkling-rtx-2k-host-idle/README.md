# Host idle time during Inkling 2 Mini training

One RTX PRO 6000, 2,048 tokens and batch one. The step-15 Nsight capture and the 25-step host-only run used checkpoint `4d548245`. Step six was captured earlier on training-equivalent source `220f80e0`. These runs used different allocations. Each training log records reuse of 26 of 48 decoder invocations from step six onward.

| Measurement during the forward loss calculation | Nsight step 6 | Nsight step 15 |
|---|---:|---:|
| CPU forward range | 594.1 ms | 1,018.5 ms |
| GPU idle before next launch API | 357.2 ms | 801.4 ms |
| Of this, overlap with main-thread virtual-memory APIs | 103.3 ms | 0 ms |
| Of this, overlap with a generation-2 Python collection | 0 ms | 681.1 ms |

The forward range includes model execution. The timeline compares kernel, copy, and memset intervals with their correlated launch timestamps and the trainer’s forward CPU range. Step six issued 897 `cuMemMap` calls during forward. Step 15 issued none. The generation-2 pause at step 15 ended just before a causal-convolution kernel launch. Removing all measured GC overlap leaves 46.9 ms of pre-launch gaps across the 47 intervals from an expert combine to the next attention call. The subsequent kernel identifies the interval boundary and does not establish the cause.

## Validation without Nsight

A separate 25-step run kept the official row configuration and unchanged Python GC settings. A trainer callback timestamped collections and step boundaries using the host monotonic clock. Steps 6–25 spanned 14.817 seconds. One generation-2 collection took 587.8 ms and reclaimed 8,811 objects at step 15. The 247 generation-0 collections and 22 generation-1 collections together took 50.8 ms. The step containing the full collection lasted 1,288.3 ms, against a median of 697.8 ms.

All GC durations together represent 4.31% of that measured window. Even assuming all of this time could be removed without additional work elsewhere, it would improve throughput by at most 4.50% in this run. The earlier uninstrumented recordings had their longer steady step at step 12. The collector’s timing varies.

The analyses, host-only raw timestamps and Modal run manifests are in this directory. The Nsight SQLite exports remain in the personal workspace volume under `runs/rtx-combined-2k-nsys-01` and `runs/rtx-2k-steady-15-01`. No changes to training code or GC settings were promoted.
