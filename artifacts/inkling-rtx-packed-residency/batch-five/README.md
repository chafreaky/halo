# Two packed expert layers at 2,048 tokens and batch five

Two processes ran on one RTX PRO 6000 with 25 official training steps apiece. Packed ran first. The comparison used the frozen weights in expert layers 0 and 20. Both processes used the same data, benchmark recorder and private training checkpoint (9849980a).

| Metric | BF16 | Packed |
| --- | ---: | ---: |
| Steady tokens/s | 3,144.8 | 3,123.4 |
| Median steady step, ms | 3,256.3 | 3,259.5 |
| Allocated before training, GiB | 49.17 | 48.40 |
| Peak allocated during training, GiB | 76.43 | 78.27 |
| Peak reserved during training, GiB | 77.03 | 79.09 |
| Decoder invocations reused | 7 of 48 | 8 of 48 |

The paired throughput difference was −0.68% and median step time differed by 0.10%. The earlier two order-balanced batch-one comparisons averaged a 12.8% gain and gained 19 activation reuses. Batch five gained one reuse and reached a 1.84 GiB higher training peak. This single pair gives no reason to adopt two-layer packing for batch five.

Both variants passed all six correctness checks against three archived stock runs. The recorded losses, gradient norms, digests, order and updated parameter counts matched across all 25 steps. Every packed projection performed 50 training forwards and 25 input-gradient calls on 81,920 routed assignments, with zero BF16 fallback calls.
