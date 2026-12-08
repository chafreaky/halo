# Inkling 2 Mini stock baseline on one RTX PRO 6000

Both sides used competition commit `d18283633f241412d888c2d9a3c3858698be38bd`. The official three-repeat comparison covered every point on the single-GPU SFT LoRA row. All seven shared fitting shapes passed the official checks. At 16,384 and 32,768 tokens, batch one exceeded available memory. Maximum stock batch was 8, 5, 2 and 1 at the four shorter lengths.

| Tokens | Batch | Stock tokens/s | Peak allocated GiB | Grouped expert matmuls | Elementwise kernels | FlexAttention |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1024 | 1 | 1,114.9 | 53.58 | 48.5% | 27.8% | 7.1% |
| 1024 | 8 | 1,591.4 | 84.17 | 14.2% | 58.5% | 8.3% |
| 2048 | 1 | 1,604.0 | 57.95 | 34.6% | 38.1% | 9.6% |
| 2048 | 5 | 1,602.5 | 92.90 | 12.9% | 58.2% | 9.3% |
| 4096 | 1 | 1,687.1 | 66.69 | 22.3% | 47.9% | 10.7% |
| 4096 | 2 | 1,673.5 | 84.17 | 14.9% | 54.5% | 10.6% |
| 8192 | 1 | 1,660.6 | 84.17 | 14.8% | 52.9% | 12.6% |

Rates and memory are from the uninstrumented official comparison. Each separate diagnostic used the recorded stock configuration with two active profiler steps after warmup. Percentages refer to summed GPU kernel duration. Grouped expert matmuls include nested kernels of all kinds and can overlap the other classifications. The traces exclude profiler overhead from official throughput.

The geometric mean of the seven stock throughput medians was 1,548.8 tokens/s. The public 2.981× claim used an earlier upstream revision. A new candidate needs its own full paired comparison for a verified speedup.
