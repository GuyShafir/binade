# In stages: unsloth/Llama-3.1-8B-Instruct

`scripts/pipeline_check.py` @ `85f4721`, MLX 0.32.2, NVIDIA L4. 32 windows of 512 tokens from the WikiText-2 test set (raw), logits at every position in one forward pass; 32 prompts of 48 tokens from later text, 128 greedy tokens each. Each variant in its own process; compared with BF16, one process.

| variant | layers per stage | positions with bit-identical logits | generations identical (tokens and log-probs) | GB after load, per stage | peak GB, per stage | decode tok/s | first token s |
|---|---|---|---|---|---|---|---|
| BF16, one process | all | 16,352 / 16,352 | 32 / 32 | 16.06 | 16.48 | 17.1 | 0.186 |
| Binade, one process | all | 16,352 / 16,352 | 32 / 32 | 12.12 | 13.31 | 16.3 | 0.791 |
| Binade in 4 stages | 0-6, 7-15, 16-24, 25-31 | 16,352 / 16,352 | 32 / 32 | 3.10 + 2.96 + 2.96 + 3.10 = 12.12 | 4.58 + 4.45 + 4.45 + 5.53 = 19.01 | 15.9 | 2.355 |

GPU memory in use at the end of the run of BF16, one process, as nvidia-smi reports it (MiB): GPU 0 (NVIDIA L4) 16318, GPU 1 (NVIDIA L4) 386, GPU 2 (NVIDIA L4) 386, GPU 3 (NVIDIA L4) 386.

GPU memory in use at the end of the run of Binade, one process, as nvidia-smi reports it (MiB): GPU 0 (NVIDIA L4) 13658, GPU 1 (NVIDIA L4) 386, GPU 2 (NVIDIA L4) 386, GPU 3 (NVIDIA L4) 386.

GPU memory in use at the end of the run of Binade in 4 stages, as nvidia-smi reports it (MiB): GPU 0 (NVIDIA L4) 5339, GPU 1 (NVIDIA L4) 5087, GPU 2 (NVIDIA L4) 5087, GPU 3 (NVIDIA L4) 6413.
