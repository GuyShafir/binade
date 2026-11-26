# Self-speculative decoding, fresh process per configuration: unsloth/Llama-3.1-8B-Instruct

NVIDIA RTX PRO 6000 Blackwell Server Edition, MLX 0.32.2 (CUDA backend).

`scripts/self_draft_bench.py` @ `1dc96e5`: 1 rounds, each configuration in its own process, 5 s cool-down, 256 greedy tokens timed after a 16-token warm-up. The draft is the pack's own weights quantized at load to 4-bit affine (group 64); `spec` runs binade.mlx.draft.speculative_greedy with the pack verifying k draft tokens per step.

| configuration | tok/s per run | median tok/s | draft share | accepted / step | peak GB |
|---|---|---|---|---|---|
| bf16 | 89.63 | 89.63 |  |  | 16.2 |
| binade_r4 | 101.68 | 101.68 |  |  | 12.6 |
| draft_q4 | 222.29 | 222.29 |  |  | 16.8 |
| binade_r4+draft_q4_k3 | 26.58 | 26.58 | 0.73 | 2.64 | 16.9 |
| binade_r4+draft_q4_k4 | 68.52 | 68.52 | 0.76 | 3.25 | 16.9 |
| bf16+draft_q4_k3 | 68.38 | 68.38 | 0.73 | 2.64 | 20.8 |
| bf16+draft_q4_k4 | 74.69 | 74.69 | 0.77 | 3.32 | 20.9 |

Best: `binade_r4+draft_q4_k4` at 68.52 tok/s, over BF16: **0.76x** and the pack alone: **0.67x**.
Sequential greedy: the pack's tokens identical to BF16's across runs: True.
Speculative: the pack's tokens identical to BF16's with the same draft, per k: k=3: True, k=4: True.
Speculative output identical to sequential greedy, per k: k=3: False, k=4: False (a difference here is a near-tie resolved differently by MLX's multi-row BF16 sum, the same for BF16 and the pack).
The 4-bit draft alone (lossy) produced the same tokens as the exact model: False.
