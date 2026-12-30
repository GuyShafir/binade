# Qwen3.5-9B: packed again with its source headers

[Qwen/Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B/tree/c202236235762e1c871ad0ccb60c8ee5ba337b9a) at revision `c20223623576`, packed again by `binade pack` @ `c974a8a` (format 2, classes linear, embed) and compared with the pack it replaces ([Binade/Qwen3.5-9B](https://huggingface.co/Binade/Qwen3.5-9B/tree/9209017e4470cbb07b59151eeec67de3efb72c80), packed @ `2096638`) by `scripts/repack_check.py` @ `c974a8a`.

**PASS**: the new pack is the earlier one with each source file's header and SHA-256 added, and its files restore to the source's.

| check | result |
|---|---|
| tensors of the earlier pack that are in the new one with the same dtype, shape and bytes | 1,611 / 1,611 (13.27 GB compared) |
| tensors only the new pack holds | 0 |
| entries added to each file's metadata | `binade_source_header`, `binade_source_sha256` |
| entries removed or changed | 0 |
| `binade unpack --check` with the numpy decoder: restored files with the SHA-256 the pack recorded for the source | 4 / 4 |
| restored files with the SHA-256 the Hub lists for the source file | 4 / 4 |

| file | restored bytes | SHA-256 of the restored file |
|---|---|---|
| model.safetensors-00001-of-00004.safetensors | 5,276,436,216 | `db6f444b43d318c92f360a13a25561a6a65b10c0631b8ed305a426dbaa6c380e` |
| model.safetensors-00002-of-00004.safetensors | 5,335,161,512 | `31c7d7e2dd5d207840b31cc59083c8f4c4718959149e0358c0364052bb9a0330` |
| model.safetensors-00003-of-00004.safetensors | 5,368,717,440 | `7ec36ba3a4176a44c3c0876ad80c56a2f70c84bf008d82e9501df642f17dadec` |
| model.safetensors-00004-of-00004.safetensors | 3,325,995,712 | `b62b0c4cd7e44edee103ee8f4fe225f246d5e768e07bfd5f25b63a8aa1fdd0c6` |

Pack size 13,265,457,736 -> 13,265,470,952 bytes (+13,216: the headers). Compare 37 s, decode and hash 253 s.
