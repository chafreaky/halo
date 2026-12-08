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
