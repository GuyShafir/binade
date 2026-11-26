# Self-speculative decoding, fresh process per configuration: unsloth/Llama-3.2-3B-Instruct

`scripts/self_draft_bench.py` @ `d5ea694 (dirty)`: 2 rounds, each configuration in its own process, 30 s cool-down, 256 greedy tokens timed after a 16-token warm-up. The draft is the pack's own weights quantized at load to 4-bit affine (group 64); `spec` runs mlx_lm's speculative_generate_step with the pack verifying k draft tokens per step.

| configuration | tok/s per run | median tok/s | draft share | accepted / step | peak GB |
|---|---|---|---|---|---|
| bf16 | 65.93, 68.51 | 67.22 |  |  | 6.5 |
| binade_r4 | 86.47, 84.75 | 85.61 |  |  | 5.4 |
| draft_q4 | 193.79, 204.93 | 199.36 |  |  | 6.9 |
| binade_r4+draft_q4_k2 | 110.64, 110.16 | 110.40 | 0.64 | 1.74 | 7.2 |
| binade_r4+draft_q4_k3 | 114.51, 114.98 | 114.74 | 0.71 | 2.49 | 7.2 |
| binade_r4+draft_q4_k4 | 118.96, 117.07 | 118.02 | 0.77 | 3.32 | 7.2 |
| bf16+draft_q4_k2 | 101.19, 99.02 | 100.11 | 0.64 | 1.74 | 8.5 |
| bf16+draft_q4_k3 | 110.24, 109.05 | 109.64 | 0.71 | 2.49 | 8.5 |
| bf16+draft_q4_k4 | 116.84, 116.89 | 116.87 | 0.77 | 3.32 | 8.5 |

Best: `binade_r4+draft_q4_k4` at 118.02 tok/s, over BF16: **1.76x** and the pack alone: **1.38x**.
Sequential greedy: the pack's tokens identical to BF16's across runs: True.
Speculative: the pack's tokens identical to BF16's with the same draft, per k: k=2: True, k=3: True, k=4: True.
Speculative output identical to sequential greedy, per k: k=2: True, k=3: True, k=4: True (a difference here is a near-tie resolved differently by MLX's multi-row BF16 sum, the same for BF16 and the pack).
The 4-bit draft alone (lossy) produced the same tokens as the exact model: False.
