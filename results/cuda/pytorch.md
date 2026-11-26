# Lossless decoding on one GPU: Binade, DFloat11 and the two BF16 baselines

NVIDIA RTX PRO 6000 Blackwell Server Edition, Llama 3.1 8B Instruct, 2026-11-23. Greedy decoding at batch 1 of the same chat-templated prompt, 256 tokens timed after a 16-token warm-up.

| runtime | framework | lossless | tok/s | against its own framework's BF16 | peak GPU GB |
|---|---|---|---|---|---|
| BF16 | PyTorch 2.15.0+cu132, transformers 4.57.6 | reference | 68.3 | 1.00x | 16.1 |
| DFloat11 (`DFloat11/Llama-3.1-8B-Instruct-DF11`) | PyTorch 2.15.0+cu132, transformers 4.57.6 | yes | 25.8 | 0.38x | 12.0 |
| BF16 | MLX 0.32.2, CUDA backend | reference | 89.6 | 1.00x | 16.2 |
| **Binade** (R4 runtime) | MLX 0.32.2, CUDA backend | yes | **101.5** | **1.13x** | 12.6 |

Binade decodes 3.9 times as fast as DFloat11 on this GPU at batch 1, in about the same memory (12.6 against 12.0 GB). The two differ in kind: DFloat11 decompresses a block's weights to BF16 before each forward pass and runs PyTorch's own matmul, a fixed cost per pass that it amortizes over larger batches; Binade's kernels compute from the compressed layout and never build the BF16 weight at batch 1. They also run in different frameworks, so each is lossless against its own framework's BF16 (the last-but-one column), and the frameworks' BF16 baselines differ by 1.31x here. Batched serving, where DFloat11's overhead shrinks and Binade's multi-row kernels are slower than cuBLAS, is not measured in this table.

How the numbers were taken:

- PyTorch rows: `scripts/torch_bench.py` in a separate environment (torch 2.15.0+cu132, transformers 4.57.6, `dfloat11[cuda12]` from PyPI), three runs in one process, the median shown (BF16: 68.11, 68.32, 68.36; DFloat11: 25.81, 25.83, 25.82); each token is timestamped after `torch.cuda.synchronize()`; peak is `torch.cuda.max_memory_allocated`. With transformers 5.24.0, which DFloat11 does not import under, PyTorch BF16 ran 69.4 tok/s.
- MLX rows: [`decode_speed.md`](Llama-3.1-8B-Instruct/decode_speed.md) (`scripts/decode_speed.py` @ `1dc96e5`), three fresh processes each, the median shown; peak is MLX's peak memory.
- The PyTorch runs were made from scratch copies of the scripts now committed as `scripts/torch_bench.py`, `scripts/torch_products_mlx.py` and `scripts/torch_products_cmp.py`.

## Is PyTorch's BF16 linear layer bit-identical to MLX's on CUDA?

`x @ W.T` in BF16 for the same inputs, MLX's CUDA backend against `torch.nn.functional.linear` (both reach cuBLAS for most row counts; MLX runs its own kernel for one row). Each cell: order-sensitive data / random data (`scripts/torch_products_mlx.py`, `scripts/torch_products_cmp.py`).

| N x K | 1 row | 2 rows | 4 rows | 16 rows | 40 rows | 128 rows | 512 rows | 2048 rows |
|---|---|---|---|---|---|---|---|---|
| 1024x4096 | differs / same | differs / same | differs / same | differs / same | differs / same | differs / same | differs / same | same / same |
| 4096x4096 | differs / same | differs / same | differs / same | differs / same | differs / same | differs / same | same / same | same / same |
| 4096x14336 | differs / same | differs / same | differs / same | differs / same | differs / same | differs / same | differs / same | differs / same |
| 14336x4096 | differs / same | differs / same | differs / same | differs / same | differs / same | same / same | same / same | same / same |

**Correction, 2026-11-26.** The "same" entries for random data in this table are empty: the test helper that built the random weights planted +infinity every 1,999 weights, so every output of these layers was infinite or NaN whatever the order of the sum. On data where the order shows (rows of 2^25, ones and -2^25), the two differ at most row counts, as the table says. [`torch_order.md`](torch_order.md) has the full comparison on finite data: PyTorch's cuBLAS (13.4.1) and MLX's (CUDA 12) agree only where both sum in order, from 128 to 2048 rows depending on the shape; below that PyTorch's plans split K in interleaved chunks over several accumulators, which Binade's kernels, mirroring MLX's order, do not reproduce. A PyTorch runtime has two exact options: rebuild BF16 and call PyTorch's matmul (the R4 decode kernel writes 650 to 740 GB/s of BF16 on this GPU, about 23 ms for this model's linear weights, which is why that route costs a forward pass or more at batch 1), or mirror the order of PyTorch's cuBLAS build, plan by plan.
