# Prompt lengths seen for the first time: Binade/Llama-3.1-8B-Instruct, Binade, one process

`scripts/prompt_lengths.py` @ `3748648`, MLX 0.32.2, NVIDIA L4. One prompt of WikiText-2 tokens per row, in this order, each on a fresh cache, timed through to the logits of its last position.

| prompt tokens | seconds | length seen before |
|---|---|---|
| 48 | 13.05 | no |
| 48 | 0.10 | yes |
| 49 | 10.55 | no |
| 50 | 0.16 | no |
| 64 | 0.16 | no |
| 100 | 14.19 | no |
| 200 | 10.19 | no |
| 400 | 0.35 | no |
| 49 | 0.11 | yes |
| 100 | 0.13 | yes |

The first prompt of the process took 13.05 s. After it, a length seen for the first time took 0.16 to 14.19 s and a length seen before 0.10 to 0.13 s.
