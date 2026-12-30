# PyTorch, weights held packed and rebuilt for each product: Llama-3.1-8B-Instruct

`scripts/torch_packed_bench.py` @ `7d22821`, NVIDIA L4, PyTorch 2.15.0+cu132 (CUDA 13.2). Each model in a process of its own. For a batch of B rows: a prompt of 64 tokens a row in one pass, then 48 single-token steps through the cache, run twice; the second run is timed. Tokens per second is B over the median step. A pass has the reference's bits when its logits hash the same as the stock BF16 model's in its own process.

| model | weights in GPU memory, GB | load, s | transformers |
|---|---|---|---|
| PyTorch BF16 (stock) | 16.06 | 3.9 | 4.57.6 |
| Binade, packed weights rebuilt per product (stock load, then convert) | 13.17 | 12.7 | 4.57.6 |
| DFloat11 | 10.91 | 8.7 | 4.57.6 |

| batch | model | tokens/s | against stock BF16 | step, ms | prompt pass, s | peak GB | passes with the stock model's bits | passes differing between its two runs |
|---|---|---|---|---|---|---|---|---|
| 1 | PyTorch BF16 (stock) | 15.9 | 1.00x | 63.02 | 0.075 | 16.09 | 49 / 49 | 0 |
| 1 | Binade, packed weights rebuilt per product (stock load, then convert) | 5.9 | 0.37x | 170.11 | 0.188 | 13.20 | 49 / 49 | 0 |
| 1 | DFloat11 | 5.0 | 0.31x | 201.01 | 0.217 | 11.99 | 49 / 49 | 0 |
| 8 | PyTorch BF16 (stock) | 119.4 | 1.00x | 66.98 | 0.174 | 16.27 | 49 / 49 | 0 |
| 8 | Binade, packed weights rebuilt per product (stock load, then convert) | 44.4 | 0.37x | 180.05 | 0.279 | 13.38 | 49 / 49 | 0 |
| 8 | DFloat11 | 38.9 | 0.33x | 205.92 | 0.326 | 12.17 | 49 / 49 | 0 |
| 32 | PyTorch BF16 (stock) | 420.8 | 1.00x | 76.05 | 0.614 | 16.88 | 49 / 49 | 0 |
| 32 | Binade, packed weights rebuilt per product (stock load, then convert) | 171.1 | 0.41x | 186.97 | 0.750 | 13.99 | 49 / 49 | 0 |
| 32 | DFloat11 | 150.4 | 0.36x | 212.76 | 0.783 | 12.78 | 49 / 49 | 0 |
| 128 | PyTorch BF16 (stock) | 1364.5 | 1.00x | 93.81 | 2.599 | 19.31 | 49 / 49 | 0 |
| 128 | Binade, packed weights rebuilt per product (stock load, then convert) | 606.8 | 0.44x | 210.94 | 2.733 | 16.42 | 49 / 49 | 0 |
| 128 | DFloat11 | 558.5 | 0.41x | 229.17 | 2.710 | 15.21 | 49 / 49 | 0 |

Binade, packed weights rebuilt per product (stock load, then convert): the decode kernel alone rebuilds the model's 225 packed linear weights (15.01 GB of BF16) in 121.7 ms, 123 GB/s of BF16 written; a pass pays this once whatever the batch. Everything packed (the embedding table too) takes 12.12 GB where BF16 takes 16.06.
