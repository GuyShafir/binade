# Llama-3.2-3B-Instruct: packed again with its source headers

[unsloth/Llama-3.2-3B-Instruct](https://huggingface.co/unsloth/Llama-3.2-3B-Instruct/tree/006f5dcd1393c3add266de40994ba96225e9689d) at revision `006f5dcd1393`, packed again by `binade pack` @ `c974a8a` (format 2, classes linear, embed) and compared with the pack it replaces ([Binade/Llama-3.2-3B-Instruct](https://huggingface.co/Binade/Llama-3.2-3B-Instruct/tree/eaa2b46f082f8c7df055ece1d34625d7d986780d), packed @ `75147d5`) by `scripts/repack_check.py` @ `c974a8a`.

**PASS**: the new pack is the earlier one with each source file's header and SHA-256 added, and its files restore to the source's.

| check | result |
|---|---|
| tensors of the earlier pack that are in the new one with the same dtype, shape and bytes | 1,042 / 1,042 (4.31 GB compared) |
| tensors only the new pack holds | 0 |
| entries added to each file's metadata | `binade_source_header`, `binade_source_sha256` |
| entries removed or changed | 0 |
| `binade unpack --check` with the numpy decoder: restored files with the SHA-256 the pack recorded for the source | 2 / 2 |
| restored files with the SHA-256 the Hub lists for the source file | 2 / 2 |

| file | restored bytes | SHA-256 of the restored file |
|---|---|---|
| model-00001-of-00002.safetensors | 4,965,799,096 | `13cbd6d16e927a0c5bad54102514e6e18b4a47b3a6eb911e39d678d328d19f55` |
| model-00002-of-00002.safetensors | 1,459,729,952 | `7b770216613ac5c34d7c54bdff1fa616bc4e338a9d0b20af6303e48c295ee23c` |

Pack size 4,309,653,092 -> 4,309,657,748 bytes (+4,656: the headers). Compare 12 s, decode and hash 244 s.
