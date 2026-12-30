# In stages: unsloth/Llama-3.1-8B-Instruct

`scripts/pipeline_check.py` @ `39ff316`, MLX 0.32.2, NVIDIA L4. 1 windows of 512 tokens from the WikiText-2 test set (raw), logits at every position in one forward pass; 9 prompts of 48 tokens from later text, 128 greedy tokens each. Each variant in its own process; compared with BF16, one process. Speeds are medians over the prompts; the first prompt, during which each process compiles its kernels, is in the last column.

| variant | layers per stage | positions with bit-identical logits | generations identical (tokens and log-probs) | GB after load, per stage | peak GB, per stage | decode tok/s | first token s | first prompt: first token s, decode tok/s |
|---|---|---|---|---|---|---|---|---|
| BF16, one process | all | 511 / 511 | 9 / 9 | 16.06 | 16.45 | 17.1 | 0.180 | 0.35, 17.0 |
| Binade, one process | all | 511 / 511 | 9 / 9 | 12.12 | 13.31 | 16.4 | 0.215 | 18.60, 16.7 |
| Binade in 4 stages | 0-6, 7-15, 16-24, 25-31 | 511 / 511 | 9 / 9 | 3.10 + 2.96 + 2.96 + 3.10 = 12.12 | 4.48 + 4.35 + 4.35 + 5.29 = 18.46 | 15.8 | 0.229 | 68.19, 15.8 |

GPU memory in use at the end of the run of BF16, one process, as nvidia-smi reports it (MiB): GPU 0 (NVIDIA L4) 16316, GPU 1 (NVIDIA L4) 386, GPU 2 (NVIDIA L4) 386, GPU 3 (NVIDIA L4) 386.

GPU memory in use at the end of the run of Binade, one process, as nvidia-smi reports it (MiB): GPU 0 (NVIDIA L4) 13660, GPU 1 (NVIDIA L4) 386, GPU 2 (NVIDIA L4) 386, GPU 3 (NVIDIA L4) 386.

GPU memory in use at the end of the run of Binade in 4 stages, as nvidia-smi reports it (MiB): GPU 0 (NVIDIA L4) 5343, GPU 1 (NVIDIA L4) 4991, GPU 2 (NVIDIA L4) 4991, GPU 3 (NVIDIA L4) 6347.
