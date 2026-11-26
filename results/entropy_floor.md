# How far the file sits from the entropy floor

`scripts/entropy_floor.py` on every linear tensor (whole tensors, Miller-Madow corrected), against the format 2 file size of the linear class from each model's `roundtrip_v2`. Bits per weight.

| model | linear weights | H(word): zero-order floor | H(exp) | H(mant, sign given exp) | H(exp given left neighbour) | format 2 file | gap |
|---|---|---|---|---|---|---|---|
| google/gemma-4-12B-it | 10.90B | 10.539 | 2.611 | 7.928 | 2.608 | 10.750 | 0.210 (2.0%) |
| unsloth/Llama-3.1-8B-Instruct | 6.98B | 10.423 | 2.582 | 7.841 | 2.581 | 10.725 | 0.303 (2.8%) |
| Qwen/Qwen3.5-9B | 7.12B | 10.507 | 2.581 | 7.926 | 2.580 | 10.720 | 0.214 (2.0%) |
| google/gemma-4-E4B-it | 4.03B | 10.539 | 2.611 | 7.928 | 2.607 | 10.754 | 0.214 (2.0%) |

The file is 0.21 to 0.30 bits per weight (2.0 to 2.8%) above the entropy of the whole 16-bit pattern, the floor for any code that treats weights as independent. Of that gap, 0.07 to 0.16 bits sit in the sign and mantissa, which Binade stores verbatim; the rest is the Rice code's distance from the exponent entropy plus the per-tile meta byte. Conditioning the exponent on its left neighbour saves 0.001 to 0.004 bits, on the one above about the same (`results/*/entropy_floor.md`): a context model has nothing to work with, as the locality and mutual-information results already said (`results/comparison.md`, `results/*/mutual_info.md`).

Sources: `results/gemma-4-12B-it/entropy_floor.md`, `results/Llama-3.1-8B-Instruct/entropy_floor.md`, `results/Qwen3.5-9B/entropy_floor.md`, `results/gemma-4-E4B-it/entropy_floor.md`.
