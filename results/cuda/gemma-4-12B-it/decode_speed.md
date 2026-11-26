# Decode speed, fresh process per model: google/gemma-4-12B-it

`scripts/decode_speed.py` @ `1dc96e5`: 3 rounds of BF16 then Binade R4, each in its own process, 20 s cool-down between processes, 256 greedy tokens timed after a 16-token warm-up (mlx_lm generate_step).

| model | tok/s per run | median tok/s | median step ms | peak GB |
|---|---|---|---|---|
| bf16 | 55.51, 55.47, 55.47 | 55.47 | 18.0 | 24.1 |
| binade_r4 | 63.40, 63.34, 63.47 | 63.40 | 15.7 | 18.8 |

Binade R4 / BF16: **1.14x**. Token ids identical across all runs of BF16 and Binade: True.
