# In stages: google/gemma-4-26B-A4B-it

`scripts/pipeline_check.py` @ `3748648`, MLX 0.32.2, NVIDIA L4. 8 windows of 512 tokens from the WikiText-2 test set (raw), logits at every position in one forward pass; 8 prompts of 48 tokens from later text, 64 greedy tokens each. Each variant in its own process; compared with BF16 in 3 stages. Speeds are medians over the prompts; the first prompt, during which each process compiles its kernels, is in the last column.

| variant | layers per stage | positions with bit-identical logits | generations identical (tokens and log-probs) | GB after load, per stage | peak GB, per stage | decode tok/s | first token s | first prompt: first token s, decode tok/s |
|---|---|---|---|---|---|---|---|---|
| BF16 in 3 stages | 0-9, 10-19, 20-29 | 4,088 / 4,088 | 8 / 8 | read at first use | 18.81 + 17.36 + 18.48 = 54.65 | 20.8 | 0.261 | 0.56, 20.9 |
| Binade in 2 stages | 0-14, 15-29 | 4,088 / 4,088 | 8 / 8 | 19.78 + 19.80 = 39.58 | 20.40 + 21.66 = 42.06 | 22.2 | 0.261 | 82.15, 22.3 |

GPU memory in use at the end of the run of BF16 in 3 stages, as nvidia-smi reports it (MiB): GPU 0 (NVIDIA L4) 19229, GPU 1 (NVIDIA L4) 17801, GPU 2 (NVIDIA L4) 19495, GPU 3 (NVIDIA L4) 386.

GPU memory in use at the end of the run of Binade in 2 stages, as nvidia-smi reports it (MiB): GPU 0 (NVIDIA L4) 20395, GPU 1 (NVIDIA L4) 22169, GPU 2 (NVIDIA L4) 490, GPU 3 (NVIDIA L4) 386.
