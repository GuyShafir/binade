# A BF16 product with a bias on MLX 0.33.0, Apple M4 Max

`scripts/addmm_rounding.py` @ `fd9cf6f`. `mx.addmm(bias, x, W.T)` on weights and biases that show the order of the sum and the place of the rounding (`_bias_stress` in `tests/test_r4_moe.py`), an input of ones, at 1 to 40 input rows. Each cell: the outputs equal to `addmm`'s, bit for bit.

The R4 layer with the bias:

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
| 37 x 132 | 33 / 37 | 66 / 74 | 99 / 111 | 165 / 185 | 264 / 296 | 528 / 592 | 1,320 / 1,480 |
| 96 x 704 | 87 / 96 | 174 / 192 | 261 / 288 | 435 / 480 | 696 / 768 | 1,392 / 1,536 | 3,480 / 3,840 |
| 512 x 2048 | 462 / 512 | 924 / 1,024 | 1,386 / 1,536 | 2,310 / 2,560 | 3,696 / 4,096 | 7,392 / 8,192 | 18,480 / 20,480 |
| 4096 x 512 | 3,719 / 4,096 | 7,438 / 8,192 | 11,157 / 12,288 | 18,595 / 20,480 | 29,752 / 32,768 | 59,504 / 65,536 | 148,760 / 163,840 |
| 4099 x 1536 | 3,645 / 4,099 | 7,290 / 8,198 | 10,935 / 12,297 | 18,225 / 20,495 | 29,160 / 32,792 | 58,320 / 65,584 | 145,800 / 163,960 |
| 48 x 2816 | 44 / 48 | 88 / 96 | 132 / 144 | 220 / 240 | 352 / 384 | 704 / 768 | 1,760 / 1,920 |
| 40 x 64 | 38 / 40 | 76 / 80 | 114 / 120 | 190 / 200 | 304 / 320 | 608 / 640 | 1,520 / 1,600 |

One row on Metal: the R4 matvec adds the bias in float32, before the sum is rounded to BF16 (`kernel.BIAS_BEFORE_ROUNDING = True`, set from the MLX version). With the bias added the other way round it equals `addmm` at 33 / 37 (37 x 132), 87 / 96 (96 x 704), 462 / 512 (512 x 2048), 3,719 / 4,096 (4096 x 512), 3,645 / 4,099 (4099 x 1536).
