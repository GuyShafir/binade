# Exactness at scale: google/gemma-4-26B-A4B-it

`scripts/exactness_scale.py` @ `1dc96e5`, MLX 0.32.2, NVIDIA RTX PRO 6000 Blackwell Server Edition. 32 windows of 512 tokens from the WikiText-2 test set (raw), logits at every position in one forward pass; 32 prompts of 48 tokens from later text, 128 greedy tokens each. Each variant in its own process.

| variant | positions with bit-identical logits | argmax agreement | perplexity | generations identical (tokens and log-probs) | tokens identical | peak GB |
|---|---|---|---|---|---|---|
| BF16 (reference) | 16352 / 16352 | 100.0000% | 17321.0717 | 32 / 32 | 100.00% | 53.1 |
| Binade (R4 runtime) | 16352 / 16352 | 100.0000% | 17321.0717 | 32 / 32 | 100.00% | 42.2 |
| MLX 8-bit affine (lossy) | 0 / 16352 | 77.2750% | 16696.3714 | 0 / 32 | 16.89% | 29.8 |
