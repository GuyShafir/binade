# Layers 0 to 5 of Amazon-FMR/Ergo-bf16: the pack against BF16, stage by stage on one GPU

`scripts/ergo_layers_check.py` @ `46abbe9`, MLX 0.32.2, NVIDIA RTX PRO 6000 Blackwell Server Edition. 2 windows of WikiText-2 (raw): a prompt of 256 tokens in one pass, then 32 single tokens through the caches. Each stage runs alone in its own process and hands its hidden states to the next.

Hidden states after layer 5, the pack against BF16: **576 / 576 positions bit-identical** (512 / 512 prompt positions, 64 / 64 single-token steps).

Then the model's last stage (layer 63, the final norm and the output head) on each side, fed the hidden states that side's layers 0 to 5 put out: **logits bit-identical at 576 / 576 positions** (512 / 512 prompt positions, 64 / 64 single-token steps).

Both sides ran MLX's own attention kernels (`MLX_CUDA_USE_CUDNN_SDPA=0`). MLX's CUDA backend otherwise runs attention through cuDNN, whose output for a single-token step is not the same in every run of the same inputs, for the BF16 model against itself as well (`scripts/step_reproducibility.py`).

| | layers in the stage | GB of weights after load | peak GB | GPU memory in use at the end (MiB of total) | load s | prompt pass s | single-token step ms (median) |
|---|---|---|---|---|---|---|---|
| BF16 | 0 to 2 | 71.27 | 80.64 | 74960 of 97887 | 547 | 0.32 | 5.6 |
| BF16 | 3 to 4 | 69.89 | 70.68 | 65816 of 97887 | 647 | 0.47 | 4.4 |
| BF16 | 5 to 5 | 34.95 | 35.57 | 32668 of 97887 | 325 | 0.26 | 2.6 |
| BF16 | 63, norm and head | 34.95 | 47.86 | 39140 of 97887 | 324 | 0.27 | 9.2 |
| Binade | 0 to 2 | 56.29 | 65.68 | 61874 of 97887 | 413 | 0.23 | 4.0 |
| Binade | 3 to 5 | 79.37 | 82.86 | 76496 of 97887 | 565 | 0.49 | 4.1 |
| Binade | 63, norm and head | 35.04 | 40.63 | 37332 of 97887 | 191 | 0.22 | 8.5 |

GB are MLX's: the arrays the stage holds once its weights are loaded (the token embedding, which the first stage reads at its first use, comes on top) and the most it held during the run. The GPU column is nvidia-smi's at the end of the stage's run. MLX's CUDA backend allocates unified memory, which moves to the GPU when a kernel touches it: a short run reaches only the experts its tokens were routed to, so this column is below the stage's size. The prompt pass is the fastest of the windows; the first one includes the compilation of each kernel the stage uses.
