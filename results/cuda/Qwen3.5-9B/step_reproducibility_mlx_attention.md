# Run-to-run reproducibility: Binade/Qwen3.5-9B, Binade, MLX's own attention kernels (MLX_CUDA_USE_CUDNN_SDPA=0)

`scripts/step_reproducibility.py` @ `a2fe95b`, MLX 0.32.2, NVIDIA RTX PRO 6000 Blackwell Server Edition. 2 windows of WikiText-2, each run 8 times in one process on a fresh cache: a prompt of 256 tokens in one pass, then 32 single tokens through the cache. A pass is reproducible when its logits are the same bits in all 8 runs.

| | passes | passes with more than one result |
|---|---|---|
| prompt passes | 2 | 0 |
| single-token steps | 64 | 0 |
