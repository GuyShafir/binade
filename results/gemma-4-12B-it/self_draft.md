# Self-speculative decoding, fresh process per configuration: google/gemma-4-12B-it

`scripts/self_draft_bench.py` @ `9f3fc34`: 2 rounds, each configuration in its own process, 30 s cool-down, 256 greedy tokens timed after a 16-token warm-up. The draft is the pack's own weights quantized at load to 4-bit affine (group 64); `spec` runs mlx_lm's speculative_generate_step with the pack verifying k draft tokens per step.

| configuration | tok/s per run | median tok/s | draft share | accepted / step | peak GB |
|---|---|---|---|---|---|
| bf16 | 18.35, 19.13 | 18.74 |  |  | 24.0 |
| binade_r4 | 23.63, 24.49 | 24.06 |  |  | 18.8 |
| draft_q4 | 56.87, 58.92 | 57.90 |  |  | 24.9 |
| binade_r4+draft_q4_k2 | 30.27, 32.03 | 31.15 | 0.62 | 1.63 | 25.0 |
| binade_r4+draft_q4_k3 | 31.78, 32.60 | 32.19 | 0.71 | 2.40 | 25.0 |
| binade_r4+draft_q4_k4 | 31.32, 32.31 | 31.82 | 0.75 | 3.05 | 25.0 |
| bf16+draft_q4_k2 | 27.10, 27.90 | 27.50 | 0.62 | 1.63 | 30.9 |
| bf16+draft_q4_k3 | 30.56, 29.79 | 30.17 | 0.71 | 2.40 | 30.9 |
| bf16+draft_q4_k4 | 31.74, 31.39 | 31.56 | 0.75 | 3.05 | 30.9 |

Best: `binade_r4+draft_q4_k3` at 32.19 tok/s, over BF16: **1.72x** and the pack alone: **1.34x**.
Sequential greedy: the pack's tokens identical to BF16's across runs: True.
Speculative: the pack's tokens identical to BF16's with the same draft, per k: k=2: True, k=3: True, k=4: True.
Speculative output identical to sequential greedy, per k: k=2: False, k=3: True, k=4: False (a difference here is a near-tie resolved differently by MLX's multi-row BF16 sum, the same for BF16 and the pack).
The 4-bit draft alone (lossy) produced the same tokens as the exact model: False.
