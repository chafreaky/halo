# Can extra decoder tapes buy 10% at batch five?

A four-step BF16 diagnostic at 2,048 tokens and batch five exported the existing planner's calibration. Step 4 retained the same seven of 48 decoder calls seen in the longer timing and profiling runs. Activation costs for each of the 41 remaining calls ranged from 2.44 to 4.84 GiB. The actual device exposed 95.03 GiB and peak allocated memory reached 76.43 GiB.

The fastest paired timing had a median step of 3,227.95 ms. Achieving 10% higher throughput at that duration requires saving 293.45 ms. From the saved step-15 trace, even the 14 longest replay intervals together contain only 290.6 ms of summed kernel work. The 15 cheapest unretained tapes require 38.46 GiB on the planner's accounting. The device has 18.60 GiB above observed peak allocation. Even granting every byte to tapes leaves a 19.86 GiB shortfall. Using the current planner ceiling offers only 3.53 GiB beyond peak.

The optimistic screen pairs the most expensive replays with the cheapest tapes, keeps the current seven, and assumes no admission or transfer overhead. Spending all 18.60 GiB permits seven extra calls in that model, up to 159.18 ms of avoided GPU work or 5.19% projected throughput improvement. The model uses summed kernel time, treats the measured tape sizes as additive, and excludes host-side launch savings. It is a projection for the current whole-layer scheme. It does not measure a modified training run.

This rules out a budget-only sweep as a priority. Recovering 10% through replay at batch five calls for cheaper retained state or another way of avoiding recomputation. One relevant research direction is selective replay of only the producers needed for backward. [TapeSAC](https://arxiv.org/abs/2611.04897)
