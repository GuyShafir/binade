# Prompt lengths seen for the first time: google/gemma-4-26B-A4B-it, BF16, 3 stages

`scripts/prompt_lengths.py` @ `3748648`, MLX 0.32.2, NVIDIA L4. One prompt of WikiText-2 tokens per row, in this order, each on a fresh cache, timed through to the logits of its last position.

| prompt tokens | seconds | length seen before |
|---|---|---|
| 48 | 0.29 | no |
| 48 | 0.16 | yes |
| 49 | 0.16 | no |
| 50 | 0.15 | no |
| 64 | 0.17 | no |
| 100 | 0.25 | no |
| 200 | 0.24 | no |
| 400 | 0.31 | no |
| 49 | 0.16 | yes |
| 100 | 0.19 | yes |

The first prompt of the process took 0.29 s. After it, a length seen for the first time took 0.15 to 0.31 s and a length seen before 0.16 to 0.19 s.
