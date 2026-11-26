# Decode speed, fresh process per model: Qwen/Qwen3.5-9B

`scripts/decode_speed.py` @ `1dc96e5`: 3 rounds of BF16 then Binade R4 then MLX 8-bit, each in its own process, 20 s cool-down between processes, 256 greedy tokens timed after a 16-token warm-up (mlx_lm generate_step).

| model | tok/s per run | median tok/s | median step ms | peak GB |
|---|---|---|---|---|
| bf16 | 82.32, 82.24, 82.24 | 82.24 | 12.2 | 18.4 |
| binade_r4 | 97.70, 97.57, 97.61 | 97.61 | 10.2 | 14.4 |
| q8 | 133.14, 132.97, 133.01 | 133.01 | 7.5 | 13.6 |

Binade R4 / BF16: **1.19x**. Token ids identical across all runs of BF16 and Binade: True.
MLX 8-bit (lossy) / BF16: 1.62x; its 256 greedy tokens identical to the exact models': False.
