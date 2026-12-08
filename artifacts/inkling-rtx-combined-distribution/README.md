# Inkling 2 Mini on one RTX PRO 6000

Candidate source `2bc904d4` and competition base `d1828363`. Rates are tokens per second per GPU. The archived stock result uses three repeats. Each candidate point uses one recording of 25 steps, timed over the final 20. Batch eight at 1,024 uses the earlier paired preview of the same source. The other six use the organizer’s single-tree measure command.

| Tokens × batch | Stock | Candidate | Gain | Peak allocated GiB | Archived public claim |
|---|---:|---:|---:|---:|---:|
| 1024 × 1 | 1,114.9 | 1,270.1 | 1.139× | 65.50 | 3,223.6 |
| 1024 × 8 | 1,591.4 | 3,447.4 | 2.166× | 78.64 | 4,992.1 |
| 2048 × 1 | 1,604.0 | 2,800.2 | 1.746× | 80.48 | 4,808.6 |
| 2048 × 5 | 1,602.5 | 3,162.6 | 1.974× | 76.43 | 4,547.9 |
| 4096 × 1 | 1,687.1 | 3,305.2 | 1.959× | 79.43 | 4,792.1 |
| 4096 × 2 | 1,673.5 | 3,177.0 | 1.898× | 76.95 | 4,515.8 |
| 8192 × 1 | 1,660.6 | 3,136.3 | 1.889× | 76.95 | 4,372.3 |

The seven-shape candidate geometric mean was 2,778.1, against 1,548.8 for stock (1.794×). The public report claimed 4,426.5 tok/s and 2.981× against its earlier 1,484.9 baseline on AWS. Matching its relative improvement against our stock throughput takes 4,617.1 tok/s.

At 1,024 × 1, the first recording measured 1,270.1 tok/s. A separate same-allocation comparison with one warm-up launch per revision measured 2,069.4 on `57e34e49` and 2,129.8 on the candidate (1.029×). All 25 losses and gradient norms matched exactly. Substituting the paired recording gives a sensitivity estimate of 2,991.0 tok/s. The single-tree command has no separate warm-up launch. The cause of the variation remains unresolved.

Per-shape stock checks and recordings are archived alongside this report. Stock ran out of memory at 16K and 32K. This candidate preview covers the seven shared stock shapes. Official qualification still requires the paired three-repeat sweep and the long-run loss check.

The competitor’s figures come from its [published claim](https://x.com/birmorvanpir/status/2129978155188343181).
