# PyTorch, weights held packed and rebuilt for each product: Llama-3.1-8B-Instruct

`scripts/torch_packed_bench.py` @ `7d22821`, NVIDIA RTX PRO 6000 Blackwell Server Edition, PyTorch 2.15.0+cu132 (CUDA 13.2). Each model in a process of its own. For a batch of B rows: a prompt of 64 tokens a row in one pass, then 48 single-token steps through the cache, run twice; the second run is timed. Tokens per second is B over the median step. A pass has the reference's bits when its logits hash the same as the stock BF16 model's in its own process.

| model | weights in GPU memory, GB | load, s | transformers |
|---|---|---|---|
| PyTorch BF16 (stock) | 16.06 | 0.9 | 4.57.6 |
| Binade, packed weights rebuilt per product (stock load, then convert) | 13.17 | 2.0 | 4.57.6 |
| DFloat11 | 10.91 | 14.9 | 4.57.6 |

| batch | model | tokens/s | against stock BF16 | step, ms | prompt pass, s | peak GB | passes with the stock model's bits | passes differing between its two runs |
|---|---|---|---|---|---|---|---|---|
| 1 | PyTorch BF16 (stock) | 71.3 | 1.00x | 14.02 | 0.017 | 16.12 | 49 / 49 | 0 |
| 1 | Binade, packed weights rebuilt per product (stock load, then convert) | 35.0 | 0.49x | 28.58 | 0.032 | 13.23 | 49 / 49 | 0 |
| 1 | DFloat11 | 26.4 | 0.37x | 37.90 | 0.040 | 12.02 | 49 / 49 | 0 |
| 8 | PyTorch BF16 (stock) | 540.8 | 1.00x | 14.79 | 0.028 | 16.30 | 49 / 49 | 0 |
| 8 | Binade, packed weights rebuilt per product (stock load, then convert) | 276.6 | 0.51x | 28.92 | 0.048 | 13.41 | 49 / 49 | 0 |
| 8 | DFloat11 | 207.0 | 0.38x | 38.65 | 0.051 | 12.20 | 49 / 49 | 0 |
| 32 | PyTorch BF16 (stock) | 1995.5 | 1.00x | 16.04 | 0.096 | 16.91 | 49 / 49 | 0 |
| 32 | Binade, packed weights rebuilt per product (stock load, then convert) | 1015.1 | 0.51x | 31.52 | 0.117 | 14.01 | 49 / 49 | 0 |
| 32 | DFloat11 | 803.0 | 0.40x | 39.85 | 0.119 | 12.81 | 49 / 49 | 0 |
| 128 | PyTorch BF16 (stock) | 6648.5 | 1.00x | 19.25 | 0.402 | 19.34 | 49 / 49 | 0 |
| 128 | Binade, packed weights rebuilt per product (stock load, then convert) | 3524.8 | 0.53x | 36.31 | 0.428 | 16.45 | 49 / 49 | 0 |
| 128 | DFloat11 | 2992.7 | 0.45x | 42.77 | 0.426 | 15.24 | 49 / 49 | 0 |

Binade, packed weights rebuilt per product (stock load, then convert): the decode kernel alone rebuilds the model's 225 packed linear weights (15.01 GB of BF16) in 18.6 ms, 808 GB/s of BF16 written; a pass pays this once whatever the batch. Everything packed (the embedding table too) takes 12.12 GB where BF16 takes 16.06.
