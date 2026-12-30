# Prompt lengths seen for the first time: Binade/Llama-3.1-8B-Instruct, Binade, one process

`scripts/prompt_lengths.py` @ `39ff316`, MLX 0.32.2, NVIDIA L4. One prompt of WikiText-2 tokens per row, in this order, each on a fresh cache, timed through to the logits of its last position.

| prompt tokens | seconds | length seen before |
|---|---|---|
| 48 | 13.38 | no |
| 48 | 0.11 | yes |
| 49 | 12.80 | no |
| 50 | 12.78 | no |
| 64 | 12.78 | no |
| 100 | 14.50 | no |
| 200 | 9.28 | no |
| 400 | 0.35 | no |
| 49 | 0.11 | yes |
| 100 | 0.13 | yes |

The first prompt of the process took 13.38 s. After it, a length seen for the first time took 0.35 to 14.50 s and a length seen before 0.11 to 0.13 s.
