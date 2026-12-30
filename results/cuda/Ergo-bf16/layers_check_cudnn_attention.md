# Layers 0 to 5 of Amazon-FMR/Ergo-bf16: the pack against BF16, stage by stage on one GPU

`scripts/ergo_layers_check.py` @ `c232635`, MLX 0.32.2, NVIDIA RTX PRO 6000 Blackwell Server Edition. 2 windows of WikiText-2 (raw): a prompt of 256 tokens in one pass, then 32 single tokens through the caches. Each stage runs alone in its own process and hands its hidden states to the next.

Hidden states after layer 5, the pack against BF16: **519 / 576 positions bit-identical**.

Both sides ran MLX's default attention on CUDA, cuDNN's, whose output for a single-token step is not the same in every run of the same inputs: one BF16 value of a layer's attention output comes out one unit in the last place apart at some steps, for the BF16 model against itself as well (`scripts/step_reproducibility.py`). Steps that differ here are those; a prompt pass has shown no such difference. With `MLX_CUDA_USE_CUDNN_SDPA=0` (the script's default since) both sides run MLX's own attention kernels.

| | layers in the stage | GB of weights after load | peak GB | GPU memory in use at the end (MiB of total) | load s | prompt pass s | single-token step ms (median) |
|---|---|---|---|---|---|---|---|
| BF16 | 0 to 2 | 71.27 | 80.63 | 75066 of 97887 | 568 | 0.33 | 5.7 |
| BF16 | 3 to 4 | 69.89 | 70.66 | 65946 of 97887 | 593 | 0.47 | 4.5 |
| BF16 | 5 to 5 | 34.95 | 35.57 | 32672 of 97887 | 301 | 0.27 | 2.7 |
| Binade | 0 to 2 | 56.29 | 65.68 | 62034 of 97887 | 396 | 0.23 | 4.0 |
| Binade | 3 to 5 | 79.37 | 82.86 | 76550 of 97887 | 549 | 0.48 | 4.1 |

GB are MLX's: the arrays the stage holds once its weights are loaded (the token embedding, which the first stage reads at its first use, comes on top) and the most it held during the run. The GPU column is nvidia-smi's at the end of the stage's run. MLX's CUDA backend allocates unified memory, which moves to the GPU when a kernel touches it: a short run reaches only the experts its tokens were routed to, so this column is below the stage's size. The prompt pass is the fastest of the windows; the first one includes the compilation of each kernel the stage uses.
