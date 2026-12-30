# In stages: google/gemma-4-26B-A4B-it

`scripts/pipeline_check.py` @ `39ff316`, MLX 0.32.2, NVIDIA L4. 1 windows of 512 tokens from the WikiText-2 test set (raw), logits at every position in one forward pass; 9 prompts of 48 tokens from later text, 128 greedy tokens each. Each variant in its own process; compared with BF16 in 3 stages. Speeds are medians over the prompts; the first prompt, during which each process compiles its kernels, is in the last column.

| variant | layers per stage | positions with bit-identical logits | generations identical (tokens and log-probs) | GB after load, per stage | peak GB, per stage | decode tok/s | first token s | first prompt: first token s, decode tok/s |
|---|---|---|---|---|---|---|---|---|
| BF16 in 3 stages | 0-9, 10-19, 20-29 | 511 / 511 | 9 / 9 | 0.00 + 0.00 + 0.00 = 0.00 | 18.81 + 17.36 + 18.15 = 54.32 | 20.8 | 0.260 | 0.55, 20.8 |
| Binade in 2 stages | 0-14, 15-29 | 511 / 511 | 9 / 9 | 19.78 + 19.80 = 39.58 | 20.40 + 21.61 = 42.01 | 22.1 | 0.260 | 82.25, 22.4 |

GPU memory in use at the end of the run of BF16 in 3 stages, as nvidia-smi reports it (MiB): GPU 0 (NVIDIA L4) 18935, GPU 1 (NVIDIA L4) 17541, GPU 2 (NVIDIA L4) 19397, GPU 3 (NVIDIA L4) 386.

GPU memory in use at the end of the run of Binade in 2 stages, as nvidia-smi reports it (MiB): GPU 0 (NVIDIA L4) 20413, GPU 1 (NVIDIA L4) 22199, GPU 2 (NVIDIA L4) 500, GPU 3 (NVIDIA L4) 386.
