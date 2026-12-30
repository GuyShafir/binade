# Prompt lengths seen for the first time: Binade/gemma-4-26B-A4B-it, Binade, 2 stages

`scripts/prompt_lengths.py` @ `39ff316`, MLX 0.32.2, NVIDIA L4. One prompt of WikiText-2 tokens per row, in this order, each on a fresh cache, timed through to the logits of its last position.

| prompt tokens | seconds | length seen before |
|---|---|---|
| 48 | 46.71 | no |
| 48 | 0.16 | yes |
| 49 | 46.82 | no |
| 50 | 46.88 | no |
| 64 | 46.90 | no |
| 100 | 50.35 | no |
| 200 | 40.24 | no |
| 400 | 12.00 | no |
| 49 | 0.17 | yes |
| 100 | 0.20 | yes |

The first prompt of the process took 46.71 s. After it, a length seen for the first time took 12.00 to 50.35 s and a length seen before 0.16 to 0.20 s.
