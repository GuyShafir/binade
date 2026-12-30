# Layers 0 to 1 of Amazon-FMR/Ergo-bf16: the pack against BF16, stage by stage on one GPU

`scripts/ergo_layers_check.py` @ `46abbe9`, MLX 0.32.2, NVIDIA RTX PRO 6000 Blackwell Server Edition. 1 windows of WikiText-2 (raw): a prompt of 32 tokens in one pass, then 4 single tokens through the caches. Each stage runs alone in its own process and hands its hidden states to the next.

Hidden states after layer 1, the pack against BF16: **36 / 36 positions bit-identical** (32 / 32 prompt positions, 4 / 4 single-token steps).

Both sides ran MLX's own attention kernels (`MLX_CUDA_USE_CUDNN_SDPA=0`). MLX's CUDA backend otherwise runs attention through cuDNN, whose output for a single-token step is not the same in every run of the same inputs, for the BF16 model against itself as well (`scripts/step_reproducibility.py`).

| | layers in the stage | GB of weights after load | peak GB | GPU memory in use at the end (MiB of total) | load s | prompt pass s | single-token step ms (median) |
|---|---|---|---|---|---|---|---|
| BF16 | 0 to 1 | 36.32 | 44.98 | 27584 of 97887 | 346 | 22.38 | 39.4 |
| Binade | 0 to 1 | 29.73 | 38.40 | 24560 of 97887 | 225 | 19.24 | 25.0 |

GB are MLX's: the arrays the stage holds once its weights are loaded (the token embedding, which the first stage reads at its first use, comes on top) and the most it held during the run. The GPU column is nvidia-smi's at the end of the stage's run. MLX's CUDA backend allocates unified memory, which moves to the GPU when a kernel touches it: a short run reaches only the experts its tokens were routed to, so this column is below the stage's size. The prompt pass is the fastest of the windows; the first one includes the compilation of each kernel the stage uses.
