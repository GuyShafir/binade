# gemma-4-E4B-it: packed again with its source headers

[google/gemma-4-E4B-it](https://huggingface.co/google/gemma-4-E4B-it/tree/ee0ef6023621cff504d758262d4e04895a5af4a2) at revision `ee0ef6023621`, packed again by `binade pack` @ `c974a8a` (format 2, classes linear, embed, ple, mm) and compared with the pack it replaces ([Binade/gemma-4-E4B-it](https://huggingface.co/Binade/gemma-4-E4B-it/tree/1ee827545dd594618f4920dba7cff258d76401ff), packed @ `d0315fd`) by `scripts/repack_check.py` @ `c974a8a`.

**PASS**: the new pack is the earlier one with each source file's header and SHA-256 added, and its files restore to the source's.

| check | result |
|---|---|
| tensors of the earlier pack that are in the new one with the same dtype, shape and bytes | 4,654 / 4,654 (10.70 GB compared) |
| tensors only the new pack holds | 0 |
| entries added to each file's metadata | `binade_source_header`, `binade_source_sha256` |
| entries removed or changed | 0 |
| `binade unpack --check` with the numpy decoder: restored files with the SHA-256 the pack recorded for the source | 1 / 1 |
| restored files with the SHA-256 the Hub lists for the source file | 1 / 1 |

| file | restored bytes | SHA-256 of the restored file |
|---|---|---|
| model.safetensors | 15,992,595,884 | `cfbd3d2f1cd71bd471c37fe2bf8546d5028d41e5736f64e1ca6c6b8893125503` |

Pack size 10,699,914,548 -> 10,699,943,892 bytes (+29,344: the headers). Compare 31 s, decode and hash 711 s.
