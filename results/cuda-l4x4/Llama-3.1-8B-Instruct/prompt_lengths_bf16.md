# Prompt lengths seen for the first time: unsloth/Llama-3.1-8B-Instruct, BF16, one process

`scripts/prompt_lengths.py` @ `3748648`, MLX 0.32.2, NVIDIA L4. One prompt of WikiText-2 tokens per row, in this order, each on a fresh cache, timed through to the logits of its last position.

| prompt tokens | seconds | length seen before |
|---|---|---|
| 48 | 15.67 | no |
| 48 | 0.07 | yes |
| 49 | 0.12 | no |
| 50 | 0.12 | no |
| 64 | 0.12 | no |
| 100 | 0.14 | no |
| 200 | 0.14 | no |
| 400 | 0.21 | no |
| 49 | 0.07 | yes |
| 100 | 0.08 | yes |

The first prompt of the process took 15.67 s. After it, a length seen for the first time took 0.12 to 0.21 s and a length seen before 0.07 to 0.08 s.
