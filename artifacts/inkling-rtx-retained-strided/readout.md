# Combined message gate and activation retention

The unchanged reference workload measured one RTX PRO 6000 on the personal Modal workspace. Candidate 4960dc94 used the row-strided gate, batched FlexAttention and verified activation retention. Each point had one 25-step training run. All six applicable checks passed.

| Sequence × batch | Tokens/s | Verified calls | Steady retention |
| --- | ---: | ---: | --- |
| 1024 × 8 | 2,771.76 | 8 of 48 | 8 reused from step 4 |
| 2048 × 1 | 2,065.28 | 33 of 48 | Reservation pressure forced recalibration |

At 1024 × 8, all recorded losses, gradient norms, batch digests, and counts of stepped parameters matched the earlier gate-only run exactly. Its rate was 2,682.14 tokens/s. Peak allocated memory rose from 57.19 to 78.06 GiB.

At 2048 × 1 the ordinary checkpoint step reserved 51.39 GiB. After testing retention the allocator cached 79.96 GiB, which became the next calibration baseline. Training repeated the calibration eleven times without confirming steady reuse.
