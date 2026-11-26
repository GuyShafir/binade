# Entropy floor of lossless BF16: google/gemma-4-E4B-it

`scripts/entropy_floor.py` @ `1aa16c1`: 379 linear tensors, 4,028M of 4,028M weights (whole tensors), bits per weight averaged over the weights measured, Miller-Madow corrected.

| quantity | bits per weight |
|---|---|
| H(word) | 10.539 |
| H(exp) | 2.611 |
| H(sign|exp) | 1.000 |
| H(mant|exp) | 6.928 |
| H(exp|left) | 2.607 |
| H(exp|above) | 2.609 |
| H(word|left exp) | 10.533 |
| format 2 file, linear class (roundtrip_v2) | 10.754 |
| **gap: file minus H(word)** | **0.214** |

The sign and mantissa carry 7.928 of their 8 bits given the exponent: storing the raw byte verbatim wastes 0.072 bits per weight. Knowing the left neighbour's exponent lowers the exponent's entropy by 0.004 bits, the one above by 0.002: a first-order context model would gain at most that, before its own cost.
