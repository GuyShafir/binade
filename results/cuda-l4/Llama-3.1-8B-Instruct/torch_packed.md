# PyTorch, weights held packed and rebuilt for each product: Llama-3.1-8B-Instruct

`scripts/torch_packed_bench.py` @ `7d22821`, NVIDIA L4, PyTorch 2.15.0+cu132 (CUDA 13.2). Each model in a process of its own. For a batch of B rows: a prompt of 64 tokens a row in one pass, then 48 single-token steps through the cache, run twice; the second run is timed. Tokens per second is B over the median step. A pass has the reference's bits when its logits hash the same as the stock BF16 model's in its own process.

| model | weights in GPU memory, GB | load, s | transformers |
|---|---|---|---|
| PyTorch BF16 (stock) | 16.06 | 6.2 | 5.26.0 |
| Binade, packed weights rebuilt per product | 13.17 | 48.9 | 5.26.0 |
| Binade, packed weights rebuilt per product (stock load, then convert) | 13.17 | 14.9 | 5.26.0 |

| batch | model | tokens/s | against stock BF16 | step, ms | prompt pass, s | peak GB | passes with the stock model's bits | passes differing between its two runs |
|---|---|---|---|---|---|---|---|---|
| 1 | PyTorch BF16 (stock) | 16.3 | 1.00x | 61.45 | 0.073 | 16.09 | 49 / 49 | 0 |
| 1 | Binade, packed weights rebuilt per product | 5.9 | 0.37x | 168.30 | 0.184 | 13.20 | 49 / 49 | 0 |
| 1 | Binade, packed weights rebuilt per product (stock load, then convert) | 5.9 | 0.37x | 168.11 | 0.184 | 13.20 | 49 / 49 | 0 |
| 8 | PyTorch BF16 (stock) | 122.9 | 1.00x | 65.09 | 0.159 | 16.27 | 49 / 49 | 0 |
| 8 | Binade, packed weights rebuilt per product | 44.9 | 0.37x | 178.06 | 0.267 | 13.38 | 49 / 49 | 0 |
| 8 | Binade, packed weights rebuilt per product (stock load, then convert) | 44.9 | 0.37x | 178.00 | 0.269 | 13.38 | 49 / 49 | 0 |
| 32 | PyTorch BF16 (stock) | 434.8 | 1.00x | 73.60 | 0.549 | 16.88 | 49 / 49 | 0 |
| 32 | Binade, packed weights rebuilt per product | 173.4 | 0.40x | 184.54 | 0.685 | 13.99 | 49 / 49 | 0 |
| 32 | Binade, packed weights rebuilt per product (stock load, then convert) | 172.7 | 0.40x | 185.27 | 0.688 | 13.99 | 49 / 49 | 0 |
| 128 | PyTorch BF16 (stock) | 1427.2 | 1.00x | 89.68 | 2.219 | 19.31 | 49 / 49 | 0 |
| 128 | Binade, packed weights rebuilt per product | 620.0 | 0.43x | 206.46 | 2.417 | 16.42 | 49 / 49 | 0 |
| 128 | Binade, packed weights rebuilt per product (stock load, then convert) | 621.1 | 0.44x | 206.08 | 2.418 | 16.42 | 49 / 49 | 0 |

Binade, packed weights rebuilt per product: the decode kernel alone rebuilds the model's 225 packed linear weights (15.01 GB of BF16) in 121.6 ms, 123 GB/s of BF16 written; a pass pays this once whatever the batch. Everything packed (the embedding table too) takes 12.12 GB where BF16 takes 16.06.

Binade, packed weights rebuilt per product (stock load, then convert): the decode kernel alone rebuilds the model's 225 packed linear weights (15.01 GB of BF16) in 121.6 ms, 123 GB/s of BF16 written; a pass pays this once whatever the batch. Everything packed (the embedding table too) takes 12.12 GB where BF16 takes 16.06.
