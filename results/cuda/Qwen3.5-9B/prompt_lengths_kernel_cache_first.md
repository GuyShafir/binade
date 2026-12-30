# Prompt lengths seen for the first time: Binade/Qwen3.5-9B, Binade, one process

`scripts/prompt_lengths.py` @ `8bb7ccc`, MLX 0.32.2, NVIDIA RTX PRO 6000 Blackwell Server Edition. One prompt of WikiText-2 tokens per row, in this order, each on a fresh cache, timed through to the logits of its last position. MLX's kernel cache on disk (`MLX_PTX_CACHE_DIR`) was on: 0 files before the run, 33 after.

| prompt tokens | seconds | length seen before |
|---|---|---|
| 48 | 26.18 | no |
| 48 | 0.07 | yes |
| 49 | 4.64 | no |
| 50 | 0.08 | no |
| 64 | 1.61 | no |
| 100 | 6.95 | no |
| 200 | 4.81 | no |
| 400 | 0.49 | no |
| 49 | 0.07 | yes |
| 100 | 0.12 | yes |

The first prompt of the process took 26.18 s. After it, a length seen for the first time took 0.08 to 6.95 s and a length seen before 0.07 to 0.12 s.
