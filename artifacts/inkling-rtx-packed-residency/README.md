# Packed frozen experts at 2,048 tokens, batch one

On one RTX PRO 6000, two fresh processes ran the same 25-step SFT recording with the private checkpoint at dfbd99db. BF16 ran first. The second process released all four BF16 gate/up and down weights in layers 0 and 20 after validating their packed replacements. Each projection executed 50 forwards and 25 input gradients on actual training assignments, with zero dense fallback calls.

| Measurement | BF16 control | Packed |
| --- | ---: | ---: |
| Steady tokens/s | 2,159 | 2,424 |
| Median steady step, ms | 875 | 818 |
| Allocated before training, GiB | 49.17 | 48.40 |
| Peak allocated during training, GiB | 80.48 | 79.72 |
| Decoder invocations reused per step | 26 of 48 | 45 of 48 |

Both arms passed the six recorded stock checks against all three archived competition controls. The complete recorded loss, gradient-norm, batch-digest and layout-digest series matched between arms. Every step updated 240 parameters.

The packed arm gained 12.3% in this single ordered pair. On the preceding allocation, the same BF16 control reached 2,787 tokens/s with 26 of 48 invocations reused. The prior packed arm stopped during kernel warm-up at 16,512 assignments. The retry admitted that warm-up shape and verified 16,384 assignments in training. Allocation-to-allocation variability exceeds the observed paired gain. An order-balanced comparison is needed before promoting this change.

## Repeat with packed weights first

A fresh personal Modal allocation ran the same two processes in reverse order. Both ran all 25 steps at 2,048 tokens and batch one on the same RTX PRO 6000. Git comparison confirmed the candidate's training and reference code matched dfbd99db. Both arms passed all six checks against the three archived stock recordings. All 25 recorded losses and gradient norms matched within the pair.

| Launch order | BF16 tokens/s | Packed tokens/s | Packed gain |
| --- | ---: | ---: | ---: |
| BF16 first | 2,159 | 2,424 | 12.3% |
| Packed first | 2,736 | 3,099 | 13.3% |

The geometric mean of the two paired ratios was 1.128×. The median steady step on the second allocation fell from 687.4 ms to 629.4 ms. Both allocations reproduced the same peak memory savings (0.76 GiB) and the same difference in reused decoder invocations (26 to 45 of 48). The absolute rates varied between allocations. These observations establish a repeatable improvement at this one shape. Packing and activation reuse changed together, so the timings cannot isolate their individual contributions.
