# RTX PRO 6000 strided message gate

On the official 1024 × 8 training point, commit 273c8fee recorded 2,682.14 tokens/s with 57.19 GiB peak allocated. The preceding batched-Flex implementation recorded 2,578.60 on a separate allocation. Both ran the canonical 25 steps. The measured difference is 4.02%. A paired three-repeat speed comparison is still required.

A separate trace across two active steps counted 384 fused forward or checkpoint-replay launches and 192 fused backward launches. Under the message-gate forward range there were zero eager tanh calls. The earlier trace recorded 768 tanh calls and zero fused launches. The candidate still spent 118.5 ms on copies and 81.4 ms on concatenations in that range. Device busy time was 97.6% on both profiled steps. Across both steps grouped expert matmuls took 1,001.8 ms and FlexAttention took 579.1 ms.

All eleven focused CUDA checks passed, including real decoder view layouts and grad-grad fallback. All six applicable unpaired checks passed against the three archived stock recordings. Step-one loss, all batch digests and counts of stepped parameters matched the previous batched-Flex checkpoint. Over 25 steps, maximum absolute differences versus that checkpoint were 0.002928 in loss and 0.084805 in gradient norm. The paired mean-loss verdict remains open.
