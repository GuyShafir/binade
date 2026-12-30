# Run-to-run reproducibility: Amazon-FMR/Ergo-bf16, BF16, layers 0 to 0, cuDNN's attention (MLX's default on CUDA)

`scripts/step_reproducibility.py` @ `7d22821`, MLX 0.32.2, NVIDIA RTX PRO 6000 Blackwell Server Edition. 2 windows of WikiText-2, each run 8 times in one process on a fresh cache: a prompt of 256 tokens in one pass, then 32 single tokens through the cache. A pass is reproducible when the hidden states after layer 0 are the same bits in all 8 runs.

| | passes | passes with more than one result |
|---|---|---|
| prompt passes | 2 | 0 |
| single-token steps | 64 | 3 |

- window 0, step 1: runs 0, 4, 5, 6 / 1, 2, 3, 7
- window 0, step 5: runs 0, 3, 5, 7 / 1, 2, 4, 6
- window 0, step 10: runs 0, 1, 2, 3, 4, 6, 7 / 5
