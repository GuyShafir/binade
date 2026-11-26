# Entropy floor of lossless BF16: unsloth/Llama-3.1-8B-Instruct

`scripts/entropy_floor.py` @ `1aa16c1`: 224 linear tensors, 6,979M of 6,979M weights (whole tensors), bits per weight averaged over the weights measured, Miller-Madow corrected.

| quantity | bits per weight |
|---|---|
| H(word) | 10.423 |
| H(exp) | 2.582 |
| H(sign|exp) | 1.000 |
| H(mant|exp) | 6.841 |
| H(exp|left) | 2.581 |
| H(exp|above) | 2.580 |
| H(word|left exp) | 10.420 |
| format 2 file, linear class (roundtrip_v2) | 10.725 |
| **gap: file minus H(word)** | **0.303** |

The sign and mantissa carry 7.841 of their 8 bits given the exponent: storing the raw byte verbatim wastes 0.159 bits per weight. Knowing the left neighbour's exponent lowers the exponent's entropy by 0.002 bits, the one above by 0.002: a first-order context model would gain at most that, before its own cost.
