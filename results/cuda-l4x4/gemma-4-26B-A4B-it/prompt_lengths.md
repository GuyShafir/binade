# Prompt lengths seen for the first time: Binade/gemma-4-26B-A4B-it, Binade, 2 stages

`scripts/prompt_lengths.py` @ `3748648`, MLX 0.32.2, NVIDIA L4. One prompt of WikiText-2 tokens per row, in this order, each on a fresh cache, timed through to the logits of its last position.

| prompt tokens | seconds | length seen before |
|---|---|---|
| 48 | 46.36 | no |
| 48 | 0.16 | yes |
| 49 | 35.28 | no |
| 50 | 0.17 | no |
| 64 | 0.19 | no |
| 100 | 45.92 | no |
| 200 | 29.49 | no |
| 400 | 11.99 | no |
| 49 | 0.17 | yes |
| 100 | 0.20 | yes |

The first prompt of the process took 46.36 s. After it, a length seen for the first time took 0.17 to 45.92 s and a length seen before 0.16 to 0.20 s.
