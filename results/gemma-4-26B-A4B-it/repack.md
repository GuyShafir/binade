# gemma-4-26B-A4B-it: packed again with its source headers

[google/gemma-4-26B-A4B-it](https://huggingface.co/google/gemma-4-26B-A4B-it/tree/4d7ae4984b7db7de8f8457170b3f1a419ee76d52) at revision `4d7ae4984b7d`, packed again by `binade pack` @ `c974a8a` (format 2, classes linear, embed) and compared with the pack it replaces ([Binade/gemma-4-26B-A4B-it](https://huggingface.co/Binade/gemma-4-26B-A4B-it/tree/75afdfce7eca62aaaa342e4ea02d58ea4d8d138b), packed @ `74a5799`) by `scripts/repack_check.py` @ `c974a8a`.

**PASS**: the new pack is the earlier one with each source file's header and SHA-256 added, and its files restore to the source's.

| check | result |
|---|---|
| tensors of the earlier pack that are in the new one with the same dtype, shape and bytes | 2,077 / 2,077 (35.05 GB compared) |
| tensors only the new pack holds | 0 |
| entries added to each file's metadata | `binade_source_header`, `binade_source_sha256` |
| entries removed or changed | 0 |
| `binade unpack --check` with the numpy decoder: restored files with the SHA-256 the pack recorded for the source | 2 / 2 |
| restored files with the SHA-256 the Hub lists for the source file | 2 / 2 |

| file | restored bytes | SHA-256 of the restored file |
|---|---|---|
| model-00001-of-00002.safetensors | 49,907,246,508 | `1127684971bbca40465435a5cad69d67ad603bf5e61c6dfd5561fae4a3bcfdb3` |
| model-00002-of-00002.safetensors | 1,704,763,408 | `aab47033e1e8a492ef8e581efae1cf36478d0433567e7729b3c1728bc8970db7` |

Pack size 35,051,774,176 -> 35,051,790,920 bytes (+16,744: the headers). Compare 94 s, decode and hash 2272 s.
