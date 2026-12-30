# PyTorch, weights held packed and rebuilt for each product: Llama-3.1-8B-Instruct

`scripts/torch_packed_bench.py` @ `7d22821`, NVIDIA RTX PRO 6000 Blackwell Server Edition, PyTorch 2.15.0+cu132 (CUDA 13.2). Each model in a process of its own. For a batch of B rows: a prompt of 64 tokens a row in one pass, then 48 single-token steps through the cache, run twice; the second run is timed. Tokens per second is B over the median step. A pass has the reference's bits when its logits hash the same as the stock BF16 model's in its own process.

| model | weights in GPU memory, GB | load, s | transformers |
|---|---|---|---|
| PyTorch BF16 (stock) | 16.06 | 2.1 | 5.26.0 |
| Binade, packed weights rebuilt per product | 13.17 | 15.6 | 5.26.0 |
| Binade, packed weights rebuilt per product (stock load, then convert) | 13.17 | 3.4 | 5.26.0 |

| batch | model | tokens/s | against stock BF16 | step, ms | prompt pass, s | peak GB | passes with the stock model's bits | passes differing between its two runs |
|---|---|---|---|---|---|---|---|---|
| 1 | PyTorch BF16 (stock) | 80.6 | 1.00x | 12.40 | 0.015 | 16.12 | 49 / 49 | 0 |
| 1 | Binade, packed weights rebuilt per product | 37.6 | 0.47x | 26.61 | 0.030 | 13.23 | 49 / 49 | 0 |
| 1 | Binade, packed weights rebuilt per product (stock load, then convert) | 37.0 | 0.46x | 27.00 | 0.030 | 13.23 | 49 / 49 | 0 |
| 8 | PyTorch BF16 (stock) | 619.1 | 1.00x | 12.92 | 0.026 | 16.30 | 49 / 49 | 0 |
| 8 | Binade, packed weights rebuilt per product | 298.0 | 0.48x | 26.85 | 0.043 | 13.41 | 49 / 49 | 0 |
| 8 | Binade, packed weights rebuilt per product (stock load, then convert) | 295.3 | 0.48x | 27.09 | 0.043 | 13.41 | 49 / 49 | 0 |
| 32 | PyTorch BF16 (stock) | 2281.8 | 1.00x | 14.02 | 0.090 | 16.91 | 49 / 49 | 0 |
| 32 | Binade, packed weights rebuilt per product | 1098.5 | 0.48x | 29.13 | 0.109 | 14.02 | 49 / 49 | 0 |
| 32 | Binade, packed weights rebuilt per product (stock load, then convert) | 1095.3 | 0.48x | 29.22 | 0.109 | 14.01 | 49 / 49 | 0 |
| 128 | PyTorch BF16 (stock) | 7517.4 | 1.00x | 17.03 | 0.348 | 19.34 | 49 / 49 | 0 |
| 128 | Binade, packed weights rebuilt per product | 3839.4 | 0.51x | 33.34 | 0.370 | 16.45 | 49 / 49 | 0 |
| 128 | Binade, packed weights rebuilt per product (stock load, then convert) | 3831.6 | 0.51x | 33.41 | 0.370 | 16.45 | 49 / 49 | 0 |

Binade, packed weights rebuilt per product: the decode kernel alone rebuilds the model's 225 packed linear weights (15.01 GB of BF16) in 18.5 ms, 812 GB/s of BF16 written; a pass pays this once whatever the batch. Everything packed (the embedding table too) takes 12.12 GB where BF16 takes 16.06.

Binade, packed weights rebuilt per product (stock load, then convert): the decode kernel alone rebuilds the model's 225 packed linear weights (15.01 GB of BF16) in 18.6 ms, 807 GB/s of BF16 written; a pass pays this once whatever the batch. Everything packed (the embedding table too) takes 12.12 GB where BF16 takes 16.06.
