# Decode speed, fresh process per model: google/gemma-4-26B-A4B-it

`scripts/decode_speed.py` @ `1dc96e5`: 3 rounds of BF16 then Binade R4, each in its own process, 20 s cool-down between processes, 256 greedy tokens timed after a 16-token warm-up (mlx_lm generate_step).

| model | tok/s per run | median tok/s | median step ms | peak GB |
|---|---|---|---|---|
| bf16 | 132.00, 132.28, 132.31 | 132.28 | 7.6 | 51.9 |
| binade_r4 | 133.79, 133.76, 133.57 | 133.76 | 7.5 | 39.1 |

Binade R4 / BF16: **1.01x**. Token ids identical across all runs of BF16 and Binade: True.
