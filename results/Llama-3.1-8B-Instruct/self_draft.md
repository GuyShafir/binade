# Self-speculative decoding, fresh process per configuration: unsloth/Llama-3.1-8B-Instruct

`scripts/self_draft_bench.py` @ `3c4c98c`: 2 rounds, each configuration in its own process, 30 s cool-down, 256 greedy tokens timed after a 16-token warm-up. The draft is the pack's own weights quantized at load to 4-bit affine (group 64); `spec` runs mlx_lm's speculative_generate_step with the pack verifying k draft tokens per step.

| configuration | tok/s per run | median tok/s | draft share | accepted / step | peak GB |
|---|---|---|---|---|---|
| bf16 | 30.61, 30.26 | 30.44 |  |  | 16.2 |
| binade_r4 | 39.80, 39.86 | 39.83 |  |  | 12.7 |
| draft_q4 | 100.88, 99.64 | 100.26 |  |  | 16.9 |
| binade_r4+draft_q4_k2 | 60.22, 59.03 | 59.63 | 0.65 | 1.87 | 17.3 |
| binade_r4+draft_q4_k3 | 59.79, 59.40 | 59.60 | 0.72 | 2.59 | 17.3 |
| binade_r4+draft_q4_k4 | 56.81, 56.93 | 56.87 | 0.75 | 3.05 | 17.3 |
| bf16+draft_q4_k2 | 51.75, 51.31 | 51.53 | 0.65 | 1.87 | 20.8 |
| bf16+draft_q4_k3 | 54.15, 52.75 | 53.45 | 0.72 | 2.59 | 20.8 |
| bf16+draft_q4_k4 | 53.75, 54.19 | 53.97 | 0.75 | 3.05 | 20.8 |

Best: `binade_r4+draft_q4_k2` at 59.63 tok/s, over BF16: **1.96x** and the pack alone: **1.50x**.
Sequential greedy: the pack's tokens identical to BF16's across runs: True.
Speculative: the pack's tokens identical to BF16's with the same draft, per k: k=2: True, k=3: True, k=4: True.
Speculative output identical to sequential greedy, per k: k=2: True, k=3: True, k=4: True (a difference here is a near-tie resolved differently by MLX's multi-row BF16 sum, the same for BF16 and the pack).
The 4-bit draft alone (lossy) produced the same tokens as the exact model: False.
