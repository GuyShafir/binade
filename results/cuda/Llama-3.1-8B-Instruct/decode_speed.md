# Decode speed, fresh process per model: unsloth/Llama-3.1-8B-Instruct

`scripts/decode_speed.py` @ `1dc96e5`: 3 rounds of BF16 then Binade R4 then MLX 8-bit, each in its own process, 20 s cool-down between processes, 256 greedy tokens timed after a 16-token warm-up (mlx_lm generate_step).

| model | tok/s per run | median tok/s | median step ms | peak GB |
|---|---|---|---|---|
| bf16 | 90.00, 89.62, 89.63 | 89.63 | 11.0 | 16.2 |
| binade_r4 | 101.99, 101.27, 101.48 | 101.48 | 9.7 | 12.6 |
| q8 | 145.37, 145.50, 145.35 | 145.37 | 6.7 | 10.6 |

Binade R4 / BF16: **1.13x**. Token ids identical across all runs of BF16 and Binade: False.
MLX 8-bit (lossy) / BF16: 1.62x; its 256 greedy tokens identical to the exact models': False.
