# In stages: google/gemma-4-26B-A4B-it

`scripts/pipeline_check.py` @ `85f4721`, MLX 0.32.2, NVIDIA L4. 32 windows of 512 tokens from the WikiText-2 test set (raw), logits at every position in one forward pass; 32 prompts of 48 tokens from later text, 128 greedy tokens each. Each variant in its own process; compared with BF16 in 3 stages.

| variant | layers per stage | positions with bit-identical logits | generations identical (tokens and log-probs) | GB after load, per stage | peak GB, per stage | decode tok/s | first token s |
|---|---|---|---|---|---|---|---|
| BF16 in 3 stages | 0-9, 10-19, 20-29 | 16,352 / 16,352 | 32 / 32 | 0.00 + 0.00 + 0.00 = 0.00 | 18.81 + 17.36 + 18.48 = 54.65 | 20.8 | 0.273 |
| Binade in 3 stages | 0-9, 10-19, 20-29 | 16,352 / 16,352 | 32 / 32 | 13.55 + 12.46 + 13.57 = 39.58 | 14.17 + 12.78 + 15.43 = 42.37 | 21.3 | 4.076 |

GPU memory in use at the end of the run of BF16 in 3 stages, as nvidia-smi reports it (MiB): GPU 0 (NVIDIA L4) 19149, GPU 1 (NVIDIA L4) 17801, GPU 2 (NVIDIA L4) 19495, GPU 3 (NVIDIA L4) 386.

GPU memory in use at the end of the run of Binade in 3 stages, as nvidia-smi reports it (MiB): GPU 0 (NVIDIA L4) 14427, GPU 1 (NVIDIA L4) 13441, GPU 2 (NVIDIA L4) 16255, GPU 3 (NVIDIA L4) 386.
