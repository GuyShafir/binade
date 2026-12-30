# Ergo in MLX against transformers' ErgoForCausalLM

`scripts/ergo_port_check.py` @ `86d4d87`: `binade.mlx.ergo` (MLX 0.32.2) against `ErgoForCausalLM` (transformers 5.27.0.dev0, PyTorch 2.15.0, CPU) on a random six-layer Ergo in Amazon's checkpoint layout, loaded by transformers through its own conversion table. One forward pass over 48 tokens (the window is 16), then 12 decode steps through the cache on the same tokens. Differences are the largest absolute difference over the largest absolute value.

| checkpoint | each layer alone, on the reference's input: tokens routed to the same experts | each layer alone: largest difference where the experts are the same | end to end: hidden state after any layer | end to end: tokens routed to the same experts | logits | logits, same top token | decode steps | decode steps, same top token | correlation of logits |
|---|---|---|---|---|---|---|---|---|---|
| float32 | 100.0% | 6.6e-07 | 2.2e-06 | 100.0% | 1.6e-06 | 100.0% | 1.0e-06 | 100.0% | 1.000000 |
| BF16 | 100.0% | 5.2e-03 | 3.7e-01 | 98.3% | 3.6e-01 | 93.8% | 1.3e-02 | 92.3% | 0.994811 |

In float32 the two frameworks compute the same function up to the order of their sums. In BF16 every branch output is rounded to 8 bits of mantissa (a relative step of 0.4%), the frameworks round at slightly different values, and a router whose scores are nearly tied can then pick a different expert for a token: the differences between the frameworks are that rounding where the experts are the same, and whole experts where they are not. Random weights have no trained margins, so they show this at its largest.
