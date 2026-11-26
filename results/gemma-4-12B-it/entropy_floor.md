# Entropy floor of lossless BF16: google/gemma-4-12B-it

`scripts/entropy_floor.py` @ `c855389 (dirty)`: 328 linear tensors, 10,900M of 10,900M weights (whole tensors), bits per weight averaged over the weights measured, Miller-Madow corrected.

| quantity | bits per weight |
|---|---|
| H(word) | 10.539 |
| H(exp) | 2.611 |
| H(sign|exp) | 1.000 |
| H(mant|exp) | 6.928 |
| H(exp|left) | 2.608 |
| H(exp|above) | 2.610 |
| H(word|left exp) | 10.536 |
| format 2 file, linear class (roundtrip_v2) | 10.750 |
| **gap: file minus H(word)** | **0.210** |

The sign and mantissa carry 7.928 of their 8 bits given the exponent: storing the raw byte verbatim wastes 0.072 bits per weight. Knowing the left neighbour's exponent lowers the exponent's entropy by 0.003 bits, the one above by 0.001: a first-order context model would gain at most that, before its own cost.
