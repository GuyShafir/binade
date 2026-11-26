# Which order does PyTorch's BF16 linear layer sum in, and do Binade's kernels reproduce it?

NVIDIA RTX PRO 6000 Blackwell Server Edition, 2026-11-26. PyTorch 2.15.0+cu132 (its own cuBLAS, 13.4.1), against MLX 0.32.2's CUDA backend (cuBLAS from the CUDA 12 wheels). Llama 3.1 8B's four linear shapes, 15 row counts from 1 to 2048, three kinds of data. Scripts: `scripts/torch_order_mlx.py`, `scripts/torch_order_probe.py`, `scripts/torch_order_map.py`, `scripts/torch_order_map2.py`, `scripts/linear_chain_time.py`, `scripts/cuda_exact_finite.py`. Data: `torch_order.json`, `torch_order_binade.json`, `torch_order_map.npz`, `torch_order_map2.npz`, `linear_chain_torch.json`, `linear_chain_mlx.json`, `exact_finite.json`.

## Answer

Not as the kernels are. At 1 to 64 rows, where a model decodes, PyTorch's cuBLAS sums in orders the fused R4 kernels do not reproduce: 0 of 40 cases match on the `cancel` data below. From 128 to 2048 rows, depending on the shape, cuBLAS runs a plain in-order kernel and the fused R4 GEMM is bit-identical to it (11 of 60 cases on the `cancel` data). The orders are deterministic and can be mapped (below), but they belong to one cuBLAS build: MLX's cuBLAS 12 and PyTorch's cuBLAS 13 already differ from each other on the same GPU.

## What PyTorch calls

Read from PyTorch 2.15.0's source and confirmed by calling cuBLAS through ctypes on the library PyTorch loaded: `F.linear` in BF16 without bias is `cublasGemmEx` with the weight as the transposed A operand (m = N, n = rows, k = K, float32 compute type, `CUBLAS_GEMM_DEFAULT_TENSOR_OP`), one row included; there is no gemv. In all 180 cases:

- `F.linear` on 2-D input, on 3-D input and `x @ W.t()` return the same bits, and so does `cublasGemmEx` called directly, with or without PyTorch's 32 MiB workspace.
- The result equals `cublasLtMatmul` under the first algorithm cuBLASLt's heuristic returns at a 32 MiB workspace. So PyTorch's plan can be read from cuBLASLt, as `binade/mlx/cublas_plan.py` does for MLX.
- `torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False` changes nothing here (the plans already keep float32 partials).

PyTorch is not bit-identical to itself across its own routes on order-sensitive data: with `preferred_blas_library("cublaslt")` the product matches the default route in 13 of 60 `cancel` cases, with a zero bias (which PyTorch sends to cuBLASLt with a bias epilogue) in 2 of 60 (a zero bias can also turn a -0 output into +0, which this count does not separate), and at 16 rows on 4096 x 4096 identical input rows come out different from one another.

## The plans, and what the existing kernels reproduce

`cancel` data: each weight row's second half is the negation of its first half, permuted, and the input repeats likewise, so every exact sum is 0 and every output is the rounding residue of the float32 sum. Any change of order shows in nearly every output.

| | 1 to 64 rows (10 row counts) | 128 rows | 256 rows | 512 rows | 1024 rows | 2048 rows |
|---|---|---|---|---|---|---|
| 4096 x 4096 | split-K 3 to 10 (no split at 40 rows, two accumulators): none match | split-K 4: no | split-K 4: no | in order: **match** | in order: **match** | in order: **match** |
| 1024 x 4096 | split-K 8 to 16: none match | split-K 8: no | split-K 8: no | split-K 4: no | split-K 4: no | in order: **match** |
| 14336 x 4096 | split-K 4 to 16 (no split at 1 row, three accumulators): none match | in order: **match** | in order: **match** | in order: **match** | in order: **match** | in order: **match** |
| 4096 x 14336 | split-K 2 to 16: none match | split-K 7: no | split-K 4: no | split-K 2: no | in order: **match** | in order: **match** |

"Match": the fused R4 GEMM, run with the split-K count and reduction scheme cuBLASLt reports, returns `F.linear`'s bits (`torch_order_binade.json`). Every plan is cuBLASLt algorithm 67 (MLX's cuBLAS 12 picks algorithm 21 for the same multi-row products, and MLX runs its own gemv at one row); split-K partials are float32 (reduction scheme 2) throughout. MLX's own BF16 product equals PyTorch's in 9 of 60 `cancel` cases, the large row counts where both libraries run in order.

## The order cuBLAS 13 uses, as far as mapped

Absorption probes (`torch_order_map*.py`): a weight row holds +2^25 at one position, -2^25 at another and 0.5 at a third, against an all-ones input; the 0.5 survives unless it meets an accumulator that holds 2^25 at that moment. One product carries thousands of probes, one per output row.

- **Split-K is interleaved.** K is dealt to the S partitions round-robin in chunks of 64: partition j sums the chunks j, j + S, j + 2S, ... and the float32 partials are added in partition order. This rule explains every probe whose two large values fall in different partitions: 3,840 of 3,840 maps at 1 row on 4096 x 4096 (S = 6), 4,288 of 4,288 on 1024 x 4096 (S = 16), 4,080 of 4,080 on 4096 x 14336 (S = 9), and all maps at 2, 4 and 8 rows on 4096 x 4096. cuBLAS 12, which MLX runs, splits K into contiguous partitions instead.
- **Inside a partition there are several accumulators.** Without split-K: two accumulators alternating by 16-wide step at 40 rows on 4096 x 4096; three in the pattern A B C A per four steps, merged as (A + B) + C, at 1 row on 14336 x 4096 (probed at the first position of each step); one, in order, at the large row counts. With split-K at 1 row there are at least four, one per 16-wide step of a chunk, and how they merge is not mapped yet (`torch_order_map2.npz` holds all pairs among the first 96 steps for eight cases).
- At 16 rows on 4096 x 4096 the order depends on the row's position.

## Speed: what a PyTorch-order kernel has to beat

One product inside a dependent chain (each input depends on the previous output), 8 weights per shape in turn, median of 9, one row, microseconds (`scripts/linear_chain_time.py`; the Binade columns use Gaussian weights with a model-like escape rate, 0.015%):

| N x K | PyTorch BF16 (cuBLAS 13) | MLX BF16 (gemv) | Binade matvec (MLX's order) | fused R4 GEMM, in order |
|---|---|---|---|---|
| 4096 x 4096 | 20.6 | 24.4 | 23.0 | 59.1 |
| 1024 x 4096 | 9.2 | 5.4 | 16.0 | 48.2 |
| 14336 x 4096 | 74.0 | 78.4 | 71.6 | 99.2 |
| 4096 x 14336 | 75.8 | 80.4 | 69.7 | 150.5 |
| Llama 3.1 8B's linear products per token, summed | 9.73 ms | 10.20 ms | 9.95 ms | 18.92 ms |

PyTorch's cuBLAS moves 1.6 TB/s of BF16 weights at one row on the large shapes and is faster than MLX's gemv there. Summed as a chain, Binade's matvec is 2% slower than PyTorch's BF16 products and 2.5% faster than MLX's; the model itself runs some of these products side by side, where Binade measured 1.13x MLX's BF16 end to end ([`Llama-3.1-8B-Instruct/decode_speed.md`](Llama-3.1-8B-Instruct/decode_speed.md)). PyTorch decodes this model at 14.6 ms per token ([`pytorch.md`](pytorch.md)), so about a third of its step is outside the linear products: a kernel reading 12.07 instead of 16 bits per weight at cuBLAS's pace would bound the gain near 1.2x. The kernel that sums in order, which is what the large-row plans need, takes 1.3 to 5 times cuBLAS's time at one row.

## A correction, and a stronger test

The 2026-11-23 note in [`pytorch.md`](pytorch.md) said random data agreed between PyTorch and MLX at every shape. That comparison was empty: the test helper `_weights` planted the bit pattern 0x7F80, which is +infinity, every 1,999 weights, so every output of a layer wider than that was infinite or NaN and no summation order could change it. The helper now plants 2^16 (`tests/test_r4_moe.py`). With finite data:

- Mac (Metal): 1016 tests pass, 241 skipped.
- CUDA: `tests/test_cuda_gemm.py` and `tests/test_r4_moe.py`, 122 pass, 29 skipped.
- `scripts/cuda_exact_finite.py`: the R4 runtime against MLX's BF16 product on `cancel`, `adv` and finite random data, four shapes, 15 row counts: 180 of 180 cases bit-identical, 292,727,808 outputs, all finite ([`exact_finite.json`](exact_finite.json)).

How it was run: the MLX side and the PyTorch side in their own environments on the same GPU, data passed as files; `torch_order_mlx.py` (data), `torch_order_probe.py` (plans), `torch_order_mlx.py --verify` (fused GEMM under those plans).
