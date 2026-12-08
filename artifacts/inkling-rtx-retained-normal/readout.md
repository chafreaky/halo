# Retained decoder tapes on the official 1024 × 1 workload

One RTX PRO 6000 on the personal Modal workspace, 25 steps. Halo's ordinary reference measurement ran with `HALO_INKLING_RETAINED_LAYERS=1` and the stock config. All 74 reference files matched the competition base. The training logger recorded the following.

- Inkling reentrant tape found 24 decoder layers
- Inkling reentrant tape measured 48 eligible calls of 48 at 50.41 GiB peak reserved
- Inkling reentrant tape verified 48 of 48 budgeted calls
- Inkling reentrant tape reused 48 of 48 decoder invocations at step 4

Steady throughput was 1,909.84 tokens/s, with 72.58 GiB allocated and 72.70 GiB reserved at peak. All 25 losses, gradient norms, batch digests, and counts of stepped parameters matched the earlier ordinary-checkpoint recording from `rtx-remat-speed-profile-01/1024x1` exactly. That separate run reached 1,773.48 tokens/s. The six applicable single-run checks against the three archived stock recordings passed. Paired repeated speed and mean-loss measurements remain open.
