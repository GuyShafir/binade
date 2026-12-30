# In stages: google/gemma-4-31B-it

`scripts/pipeline_check.py` @ `85f4721`, MLX 0.32.2, NVIDIA L4. 2 windows of 512 tokens from the WikiText-2 test set (raw), logits at every position in one forward pass; 2 prompts of 48 tokens from later text, 16 greedy tokens each. Each variant in its own process; compared with BF16 in 3 stages.

| variant | layers per stage | positions with bit-identical logits | generations identical (tokens and log-probs) | GB after load, per stage | peak GB, per stage | decode tok/s | first token s |
|---|---|---|---|---|---|---|---|
| BF16 in 3 stages | 0-18, 19-40, 41-59 | 1,022 / 1,022 | 2 / 2 | 0.00 + 0.00 + 0.00 = 0.00 | 21.81 + 21.87 + 22.12 = 65.81 | 3.9 | 0.975 |
| Binade in 3 stages | 0-18, 19-40, 41-59 | 1,022 / 1,022 | 2 / 2 | 16.11 + 16.15 + 16.19 = 48.44 | 17.29 + 16.65 + 19.29 = 53.23 | 4.4 | 45.525 |

GPU memory in use at the end of the run of BF16 in 3 stages, as nvidia-smi reports it (MiB): GPU 0 (NVIDIA L4) 21843, GPU 1 (NVIDIA L4) 21877, GPU 2 (NVIDIA L4) 22165, GPU 3 (NVIDIA L4) 386.

GPU memory in use at the end of the run of Binade in 3 stages, as nvidia-smi reports it (MiB): GPU 0 (NVIDIA L4) 17625, GPU 1 (NVIDIA L4) 17255, GPU 2 (NVIDIA L4) 20755, GPU 3 (NVIDIA L4) 386.
