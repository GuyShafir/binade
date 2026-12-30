# In stages: google/gemma-4-31B-it

`scripts/pipeline_check.py` @ `39ff316`, MLX 0.32.2, NVIDIA L4. 1 windows of 512 tokens from the WikiText-2 test set (raw), logits at every position in one forward pass; 9 prompts of 48 tokens from later text, 128 greedy tokens each. Each variant in its own process; compared with BF16 in 4 stages. Speeds are medians over the prompts; the first prompt, during which each process compiles its kernels, is in the last column.

| variant | layers per stage | positions with bit-identical logits | generations identical (tokens and log-probs) | GB after load, per stage | peak GB, per stage | decode tok/s | first token s | first prompt: first token s, decode tok/s |
|---|---|---|---|---|---|---|---|---|
| BF16 in 4 stages | 0-13, 14-29, 30-46, 47-59 | 511 / 511 | 9 / 9 | 0.00 + 0.00 + 0.00 + 0.00 = 0.00 | 16.53 + 15.75 + 16.60 + 15.89 = 64.76 | 3.8 | 0.819 | 1.27, 3.8 |
| Binade in 3 stages | 0-18, 19-40, 41-59 | 511 / 511 | 9 / 9 | 16.11 + 16.15 + 16.19 = 48.44 | 17.29 + 16.65 + 19.29 = 53.23 | 4.4 | 0.827 | 90.50, 4.4 |

GPU memory in use at the end of the run of BF16 in 4 stages, as nvidia-smi reports it (MiB): GPU 0 (NVIDIA L4) 16805, GPU 1 (NVIDIA L4) 16019, GPU 2 (NVIDIA L4) 16851, GPU 3 (NVIDIA L4) 16373.

GPU memory in use at the end of the run of Binade in 3 stages, as nvidia-smi reports it (MiB): GPU 0 (NVIDIA L4) 17725, GPU 1 (NVIDIA L4) 17257, GPU 2 (NVIDIA L4) 21009, GPU 3 (NVIDIA L4) 502.
