# Prompt lengths seen for the first time: Binade/Qwen3.5-9B, Binade, one process

`scripts/prompt_lengths.py` @ `8bb7ccc`, MLX 0.32.2, NVIDIA RTX PRO 6000 Blackwell Server Edition. One prompt of WikiText-2 tokens per row, in this order, each on a fresh cache, timed through to the logits of its last position.

| prompt tokens | seconds | length seen before |
|---|---|---|
| 48 | 8.36 | no |
| 48 | 0.07 | yes |
| 49 | 5.67 | no |
| 50 | 0.08 | no |
| 64 | 1.82 | no |
| 100 | 8.12 | no |
| 200 | 5.14 | no |
| 400 | 0.50 | no |
| 49 | 0.07 | yes |
| 100 | 0.12 | yes |

The first prompt of the process took 8.36 s. After it, a length seen for the first time took 0.08 to 8.12 s and a length seen before 0.07 to 0.12 s.
