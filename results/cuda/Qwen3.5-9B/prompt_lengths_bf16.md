# Prompt lengths seen for the first time: Qwen/Qwen3.5-9B, BF16, one process

`scripts/prompt_lengths.py` @ `8bb7ccc`, MLX 0.32.2, NVIDIA RTX PRO 6000 Blackwell Server Edition. One prompt of WikiText-2 tokens per row, in this order, each on a fresh cache, timed through to the logits of its last position.

| prompt tokens | seconds | length seen before |
|---|---|---|
| 48 | 3.48 | no |
| 48 | 0.06 | yes |
| 49 | 0.06 | no |
| 50 | 0.07 | no |
| 64 | 0.09 | no |
| 100 | 0.14 | no |
| 200 | 0.25 | no |
| 400 | 0.50 | no |
| 49 | 0.06 | yes |
| 100 | 0.11 | yes |

The first prompt of the process took 3.48 s. After it, a length seen for the first time took 0.06 to 0.50 s and a length seen before 0.06 to 0.11 s.
