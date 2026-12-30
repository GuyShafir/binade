# mlx-lm's batched path against its one-at-a-time path: Binade/Llama-3.1-8B-Instruct, Binade, MLX's own attention kernels (MLX_CUDA_USE_CUDNN_SDPA=0)

`scripts/batched_path_check.py` @ `3450b5b`, MLX 0.32.2, mlx-lm 0.31.3, NVIDIA RTX PRO 6000 Blackwell Server Edition. A window of WikiText-2: a prompt of 256 tokens (all but the last in one pass, then the last), then 32 single tokens of the text through the cache, 33 passes whose logits are compared with those of the same tokens on mlx-lm's one-at-a-time cache. The batch generator's cache is what mlx-lm's server holds for a request without a seed; it gives attention a mask array on every pass. The logits of a pass have a standard deviation of 2.25.

| cache | passes | passes whose logits differ | passes whose top token differs | largest difference of a logit |
|---|---|---|---|---|
| the one-at-a-time cache, a second run | 33 | 0 | 0 | 0 |
| the batch generator's cache | 33 | 33 | 0 | 0.348 |
| the batch generator's cache with the one-at-a-time masks | 33 | 0 | 0 | 0 |

`mx.fast.scaled_dot_product_attention` alone, one query of 4 heads of 64 dimensions on random values: no mask against a mask array that hides nothing, and each one's largest error against the product in float64, over the largest value.

| values | keys | outputs that differ | error with no mask | error with the mask |
|---|---|---|---|---|
| bfloat16 | 7 | 123 of 256 | 2.1e-03 | 2.8e-03 |
| bfloat16 | 300 | 140 of 256 | 2.0e-03 | 3.5e-03 |
| bfloat16 | 4000 | 187 of 256 | 2.3e-03 | 6.9e-03 |
| float32 | 7 | 216 of 256 | 9.7e-08 | 1.1e-07 |
| float32 | 300 | 221 of 256 | 1.2e-07 | 1.7e-07 |
| float32 | 4000 | 233 of 256 | 1.3e-07 | 2.1e-07 |
