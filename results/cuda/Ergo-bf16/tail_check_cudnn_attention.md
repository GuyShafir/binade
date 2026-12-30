# Layers 0 to 0 of Amazon-FMR/Ergo-bf16: the pack against BF16, stage by stage on one GPU

`scripts/ergo_layers_check.py` @ `cfdc934`, MLX 0.32.2, NVIDIA RTX PRO 6000 Blackwell Server Edition. 2 windows of WikiText-2 (raw): a prompt of 256 tokens in one pass, then 32 single tokens through the caches. Each stage runs alone in its own process and hands its hidden states to the next.

Hidden states after layer 0, the pack against BF16: **576 / 576 positions bit-identical**.

Then the model's last stage (layer 63, the final norm and the output head) on each side, fed the hidden states that side's layers 0 to 0 put out: **logits bit-identical at 544 / 576 positions**.

Both sides ran MLX's default attention on CUDA, cuDNN's, whose output for a single-token step is not the same in every run of the same inputs: one BF16 value of a layer's attention output comes out one unit in the last place apart at some steps, for the BF16 model against itself as well (`scripts/step_reproducibility.py`). Steps that differ here are those; a prompt pass has shown no such difference. With `MLX_CUDA_USE_CUDNN_SDPA=0` (the script's default since) both sides run MLX's own attention kernels.

| | layers in the stage | GB of weights after load | peak GB | GPU memory in use at the end (MiB of total) | load s | prompt pass s | single-token step ms (median) |
|---|---|---|---|---|---|---|---|
| BF16 | 0 to 0 | 1.38 | 10.14 | 10960 of 97887 | 2 | 0.01 | 1.5 |
| BF16 | 63, norm and head | 34.95 | 47.86 | 33440 of 97887 | 271 | 0.41 | 9.3 |
| Binade | 0 to 0 | 1.04 | 11.18 | 11938 of 97887 | 3 | 0.01 | 1.3 |
| Binade | 63, norm and head | 35.04 | 40.63 | 34229 of 97887 | 176 | 0.31 | 8.5 |

GB are MLX's: the arrays the stage holds once its weights are loaded (the token embedding, which the first stage reads at its first use, comes on top) and the most it held during the run. The GPU column is nvidia-smi's at the end of the stage's run. MLX's CUDA backend allocates unified memory, which moves to the GPU when a kernel touches it: a short run reaches only the experts its tokens were routed to, so this column is below the stage's size. The prompt pass is the fastest of the windows; the first one includes the compilation of each kernel the stage uses.
