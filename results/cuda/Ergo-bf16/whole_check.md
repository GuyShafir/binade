# All 64 layers of Amazon-FMR/Ergo-bf16: the pack against BF16, stage by stage on one GPU

`scripts/ergo_layers_check.py` @ `4542100`, MLX 0.32.2, NVIDIA RTX PRO 6000 Blackwell Server Edition. 2 windows of WikiText-2 (raw): a prompt of 256 tokens in one pass, then 32 single tokens through the caches. Each stage runs alone in its own process and hands its hidden states to the next.

Logits of the whole model (each side's last stage runs layer 63, the final norm and the output head), the pack against BF16: **576 / 576 positions bit-identical** (512 / 512 prompt positions, 64 / 64 single-token steps).

The two sides are cut into stages at different layers, and each side's stages are fed only what that side's earlier stages put out. Where the cuts meet on the way (after layers 7, 13, 19, 25, 31, 37, 43, 49, 55, 61) the hidden states were compared as well: bit-identical at all 576 positions, at each of the 10 boundaries.

Each stage's weight files were downloaded from the Hub before it ran and deleted once no later stage needed them (`--fetch`), so the disk held a few stages of the model at a time.

Both sides ran MLX's own attention kernels (`MLX_CUDA_USE_CUDNN_SDPA=0`). MLX's CUDA backend otherwise runs attention through cuDNN, whose output for a single-token step is not the same in every run of the same inputs, for the BF16 model against itself as well (`scripts/step_reproducibility.py`).

| | layers in the stage | GB of weights after load | peak GB | GPU memory in use at the end (MiB of total) | load s | prompt pass s | single-token step ms (median) |
|---|---|---|---|---|---|---|---|
| BF16 | 0 to 1 | 36.32 | 45.53 | 43316 of 97887 | 77 | 0.19 | 3.6 |
| BF16 | 2 to 3 | 69.89 | 70.65 | 65516 of 97887 | 145 | 0.34 | 4.5 |
| BF16 | 4 to 5 | 69.89 | 70.68 | 64492 of 97887 | 160 | 0.51 | 4.6 |
| BF16 | 6 to 7 | 69.89 | 70.65 | 61618 of 97887 | 158 | 0.59 | 4.6 |
| BF16 | 8 to 9 | 69.89 | 70.68 | 56120 of 97887 | 159 | 0.53 | 4.8 |
| BF16 | 10 to 11 | 69.89 | 70.65 | 51628 of 97887 | 158 | 0.52 | 4.5 |
| BF16 | 12 to 13 | 69.89 | 70.68 | 52242 of 97887 | 156 | 0.65 | 4.7 |
| BF16 | 14 to 15 | 69.89 | 70.65 | 50890 of 97887 | 156 | 0.52 | 4.6 |
| BF16 | 16 to 17 | 69.89 | 70.68 | 49178 of 97887 | 155 | 0.72 | 4.8 |
| BF16 | 18 to 19 | 69.89 | 70.65 | 50018 of 97887 | 155 | 0.67 | 4.7 |
| BF16 | 20 to 21 | 69.89 | 70.68 | 46910 of 97887 | 156 | 0.64 | 4.8 |
| BF16 | 22 to 23 | 69.89 | 70.65 | 39718 of 97887 | 161 | 0.49 | 4.7 |
| BF16 | 24 to 25 | 69.89 | 70.68 | 43376 of 97887 | 155 | 0.65 | 4.9 |
| BF16 | 26 to 27 | 69.89 | 70.65 | 41058 of 97887 | 159 | 0.54 | 4.6 |
| BF16 | 28 to 29 | 69.89 | 70.68 | 41274 of 97887 | 159 | 0.56 | 4.9 |
| BF16 | 30 to 31 | 69.89 | 70.65 | 44002 of 97887 | 157 | 0.49 | 4.8 |
| BF16 | 32 to 33 | 69.89 | 70.68 | 42692 of 97887 | 159 | 0.53 | 4.8 |
| BF16 | 34 to 35 | 69.89 | 70.65 | 46234 of 97887 | 158 | 0.64 | 4.8 |
| BF16 | 36 to 37 | 69.89 | 70.68 | 48650 of 97887 | 155 | 0.60 | 5.0 |
| BF16 | 38 to 39 | 69.89 | 70.65 | 46934 of 97887 | 157 | 0.47 | 4.9 |
| BF16 | 40 to 41 | 69.89 | 70.68 | 50660 of 97887 | 160 | 0.68 | 5.0 |
| BF16 | 42 to 43 | 69.89 | 70.65 | 49432 of 97887 | 159 | 0.51 | 5.0 |
| BF16 | 44 to 45 | 69.89 | 70.68 | 51568 of 97887 | 158 | 0.81 | 5.1 |
| BF16 | 46 to 47 | 69.89 | 70.65 | 53926 of 97887 | 158 | 0.67 | 4.9 |
| BF16 | 48 to 49 | 69.89 | 70.68 | 53564 of 97887 | 156 | 0.71 | 5.1 |
| BF16 | 50 to 51 | 69.89 | 70.65 | 53478 of 97887 | 157 | 0.74 | 5.1 |
| BF16 | 52 to 53 | 69.89 | 70.68 | 51964 of 97887 | 158 | 0.76 | 5.1 |
| BF16 | 54 to 55 | 69.89 | 70.65 | 55076 of 97887 | 156 | 0.72 | 5.2 |
| BF16 | 56 to 57 | 69.89 | 70.68 | 55268 of 97887 | 160 | 0.74 | 5.3 |
| BF16 | 58 to 59 | 69.89 | 70.65 | 56806 of 97887 | 158 | 0.61 | 5.2 |
| BF16 | 60 to 61 | 69.89 | 70.68 | 58542 of 97887 | 155 | 0.57 | 5.2 |
| BF16 | 62 to 63, norm and head | 69.89 | 82.89 | 69832 of 97887 | 145 | 0.66 | 11.5 |
| Binade | 0 to 2 | 56.29 | 65.68 | 61874 of 97887 | 405 | 0.23 | 4.0 |
| Binade | 3 to 4 | 52.97 | 56.46 | 53304 of 97887 | 419 | 0.31 | 2.8 |
| Binade | 5 to 7 | 79.19 | 82.48 | 72994 of 97887 | 595 | 0.56 | 4.1 |
| Binade | 8 to 10 | 79.08 | 82.19 | 63596 of 97887 | 601 | 0.52 | 4.2 |
| Binade | 11 to 13 | 79.15 | 82.42 | 61922 of 97887 | 591 | 0.61 | 4.2 |
| Binade | 14 to 16 | 79.29 | 82.48 | 60116 of 97887 | 592 | 0.54 | 4.2 |
| Binade | 17 to 19 | 79.29 | 82.29 | 58328 of 97887 | 587 | 0.72 | 4.3 |
| Binade | 20 to 22 | 79.32 | 82.16 | 53486 of 97887 | 557 | 0.56 | 4.5 |
| Binade | 23 to 25 | 79.27 | 82.01 | 49240 of 97887 | 562 | 0.61 | 4.4 |
| Binade | 26 to 28 | 79.35 | 82.09 | 47558 of 97887 | 586 | 0.52 | 4.5 |
| Binade | 29 to 31 | 79.35 | 82.08 | 52436 of 97887 | 590 | 0.54 | 4.6 |
| Binade | 32 to 34 | 79.38 | 82.12 | 52106 of 97887 | 591 | 0.55 | 4.7 |
| Binade | 35 to 37 | 79.34 | 82.07 | 56272 of 97887 | 584 | 0.64 | 4.6 |
| Binade | 38 to 40 | 79.31 | 82.04 | 56258 of 97887 | 553 | 0.52 | 4.7 |
| Binade | 41 to 43 | 79.38 | 82.13 | 59010 of 97887 | 590 | 0.58 | 4.8 |
| Binade | 44 to 46 | 79.45 | 82.21 | 61108 of 97887 | 600 | 0.73 | 4.8 |
| Binade | 47 to 49 | 79.51 | 82.29 | 63528 of 97887 | 573 | 0.71 | 4.8 |
| Binade | 50 to 52 | 79.71 | 82.51 | 62346 of 97887 | 578 | 0.75 | 4.9 |
| Binade | 53 to 55 | 80.26 | 83.24 | 64370 of 97887 | 595 | 0.75 | 5.0 |
| Binade | 56 to 58 | 80.41 | 83.43 | 66258 of 97887 | 600 | 0.69 | 5.1 |
| Binade | 59 to 61 | 81.92 | 85.10 | 70458 of 97887 | 579 | 0.64 | 5.0 |
| Binade | 62 to 63, norm and head | 62.18 | 68.23 | 60508 of 97887 | 352 | 0.48 | 9.8 |

Loading, all stages together: BF16 1.37 h in 32 stages, Binade 3.41 h in 22 stages.

GB are MLX's: the arrays the stage holds once its weights are loaded (the token embedding, which the first stage reads at its first use, comes on top) and the most it held during the run. The GPU column is nvidia-smi's at the end of the stage's run. MLX's CUDA backend allocates unified memory, which moves to the GPU when a kernel touches it: a short run reaches only the experts its tokens were routed to, so this column is below the stage's size. The prompt pass is the fastest of the windows; the first one includes the compilation of each kernel the stage uses.
