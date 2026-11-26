# Entropy floor of lossless BF16: Qwen/Qwen3.5-9B

`scripts/entropy_floor.py` @ `1aa16c1`: 207 linear tensors, 7,122M of 7,122M weights (whole tensors), bits per weight averaged over the weights measured, Miller-Madow corrected.

| quantity | bits per weight |
|---|---|
| H(word) | 10.507 |
| H(exp) | 2.581 |
| H(sign|exp) | 1.000 |
| H(mant|exp) | 6.926 |
| H(exp|left) | 2.580 |
| H(exp|above) | 2.580 |
| H(word|left exp) | 10.505 |
| format 2 file, linear class (roundtrip_v2) | 10.720 |
| **gap: file minus H(word)** | **0.214** |

The sign and mantissa carry 7.926 of their 8 bits given the exponent: storing the raw byte verbatim wastes 0.074 bits per weight. Knowing the left neighbour's exponent lowers the exponent's entropy by 0.001 bits, the one above by 0.000: a first-order context model would gain at most that, before its own cost.
