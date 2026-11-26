# Decode speed, fresh process per model: google/gemma-4-31B-it

`scripts/decode_speed.py` @ `1dc96e5`: 3 rounds of BF16 then Binade R4 then MLX 8-bit, each in its own process, 20 s cool-down between processes, 256 greedy tokens timed after a 16-token warm-up (mlx_lm generate_step).

| model | tok/s per run | median tok/s | median step ms | peak GB |
|---|---|---|---|---|
| bf16 | 22.94, 22.94, 22.98 | 22.94 | 43.6 | 62.1 |
| binade_r4 | 27.43, 27.43, 27.43 | 27.43 | 36.5 | 47.5 |
| q8 | 39.57, 39.59, 39.60 | 39.59 | 25.2 | 35.4 |

Binade R4 / BF16: **1.20x**. Token ids identical across all runs of BF16 and Binade: True.
MLX 8-bit (lossy) / BF16: 1.73x; its 256 greedy tokens identical to the exact models': False.
