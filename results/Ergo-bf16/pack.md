# Ergo-bf16: packed shard by shard, every file checked against the Hub's SHA-256

[Amazon-FMR/Ergo-bf16](https://huggingface.co/Amazon-FMR/Ergo-bf16/tree/f47e685ec4b5095a0880e05cc514a4026859f9ed) at revision `f47e685ec4b5`, 65 weight files, packed by `scripts/stream_pack.py` (Binade format 2, commit `48369a5`) on a c2d-standard-112 Spot VM (112 vCPUs, local SSD scratch). Each shard was downloaded, packed, decoded again with the numpy decoder, compared and deleted, 44 at a time.

| | |
|---|---|
| source | 2,215.7 GB |
| pack | **1,515.8 GB (68.4%)**, 700.0 GB less |
| packed weights | 1.1031 trillion at 10.924 bits per weight (16 in the source) |
| full-size shards | 67.1% (model-00041) to 76.9% (model-00003) of their source |

## Checks

| check | result |
|---|---|
| each source shard, hashed as it was packed | 65 / 65 equal the SHA-256 the Hub lists |
| each packed shard decoded again with the numpy decoder and hashed | 65 / 65 equal the same SHA-256 |
| the finished pack decoded on 4 x Tesla T4 (8 processes), `binade unpack --check` | 65 / 65 files hash to the source's SHA-256; 2,215.7 GB in 31.0 min (1,191 MB/s) ([gpu_check](gpu_check.json)) |
| 8 shards restored to disk on 4 x Tesla T4 (8 processes), then `sha256sum` | 8 / 8 equal the Hub's; 279.6 GB in 342 s (817 MB/s) ([gpu_restore](gpu_restore.json)) |

All equal: **yes**. Per shard: [shards.csv](shards.csv), [stream_pack.json](stream_pack.json).

## What codes at what rate

| tensors (layer number left out) | count | weights | bits per weight | range over the layers |
|---|---|---|---|---|
| `layers.*.feed_forward.down_proj` | 63 | 541.17 B | 10.883 | 10.71 to 12.17 |
| `layers.*.feed_forward.up_proj` | 63 | 541.17 B | 10.969 | 10.74 to 12.48 |
| `layers.*.attention.wqkv.weight` | 64 | 5.37 B | 10.719 | 10.69 to 10.75 |
| `layers.*.attention.wo.weight` | 64 | 4.29 B | 10.715 | 10.70 to 10.74 |
| `layers.*.feed_forward.shared_down_proj` | 63 | 4.23 B | 10.922 | 10.70 to 11.49 |
| `layers.*.feed_forward.shared_up_proj` | 63 | 4.23 B | 11.057 | 10.71 to 11.96 |
| `output.weight` | 1 | 2.15 B | 10.695 | |
| `layers.*.feed_forward.down.weight` | 1 | 0.27 B | 10.697 | |
| `layers.*.feed_forward.up.weight` | 1 | 0.27 B | 10.704 | |

Stored as it was: 9.47 GB (tensors that are not BF16 matrices, and the files' headers).

## Time

Per shard, 44 in flight: download 1495 s, pack 4885 s, decode and hash 1943 s (medians). The last run of the driver took 239 min (a rerun skips the shards already done).
