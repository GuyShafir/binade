# A BF16 product with a bias on MLX 0.33.0, NVIDIA RTX PRO 6000 Blackwell Server Edition

`scripts/addmm_rounding.py` @ `199817f`. `mx.addmm(bias, x, W.T)` on weights and biases that show the order of the sum and the place of the rounding (`_bias_stress` in `tests/test_r4_moe.py`), an input of ones, at 1 to 40 input rows. Each cell: the outputs equal to `addmm`'s, bit for bit.

The R4 layer with the bias (on this backend the weight is rebuilt and `mx.addmm` runs, so it is equal by construction):

| weight | 1 row | 2 rows | 3 rows | 5 rows | 8 rows | 16 rows | 40 rows |
|---|---|---|---|---|---|---|---|
| 37 x 132 | all | all | all | all | all | all | all |
| 96 x 704 | all | all | all | all | all | all | all |
| 512 x 2048 | all | all | all | all | all | all | all |
| 4096 x 512 | all | all | all | all | all | all | all |
| 4099 x 1536 | all | all | all | all | all | all | all |
| 48 x 2816 | all | all | all | all | all | all | all |
| 40 x 64 | all | all | all | all | all | all | all |

The product rounded to BF16 and the bias added to that, `(x @ W.T) + bias`:

| weight | 1 row | 2 rows | 3 rows | 5 rows | 8 rows | 16 rows | 40 rows |
|---|---|---|---|---|---|---|---|
| 37 x 132 | 23 / 37 | 66 / 74 | 99 / 111 | 165 / 185 | 264 / 296 | 528 / 592 | 1,320 / 1,480 |
| 96 x 704 | 27 / 96 | 174 / 192 | 261 / 288 | 435 / 480 | 696 / 768 | 1,392 / 1,536 | 3,480 / 3,840 |
| 512 x 2048 | 293 / 512 | all | all | all | all | all | all |
| 4096 x 512 | 2,356 / 4,096 | 7,438 / 8,192 | 11,157 / 12,288 | 18,595 / 20,480 | 29,752 / 32,768 | 59,504 / 65,536 | 148,760 / 163,840 |
| 4099 x 1536 | 2,281 / 4,099 | 7,290 / 8,198 | 10,935 / 12,297 | 18,225 / 20,495 | 29,160 / 32,792 | 58,320 / 65,584 | all |
| 48 x 2816 | 30 / 48 | 88 / 96 | 132 / 144 | 220 / 240 | 352 / 384 | all | all |
| 40 x 64 | 38 / 40 | 76 / 80 | 114 / 120 | 190 / 200 | 304 / 320 | 608 / 640 | 1,520 / 1,600 |
