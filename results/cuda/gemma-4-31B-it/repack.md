# gemma-4-31B-it: packed again with its source headers

[google/gemma-4-31B-it](https://huggingface.co/google/gemma-4-31B-it/tree/842da3794eaa0b77d5f08bae87a17459d91ff475) at revision `842da3794eaa`, packed again by `binade pack` @ `c974a8a` (format 2, classes linear, embed) and compared with the pack it replaces ([Binade/gemma-4-31B-it](https://huggingface.co/Binade/gemma-4-31B-it/tree/827528ffd9fd0741abf719b116ebdcc57fa54f19), packed @ `4d2376c`) by `scripts/repack_check.py` @ `c974a8a`.

**PASS**: the new pack is the earlier one with each source file's header and SHA-256 added, and its files restore to the source's.

| check | result |
|---|---|
| tensors of the earlier pack that are in the new one with the same dtype, shape and bytes | 2,832 / 2,832 (42.30 GB compared) |
| tensors only the new pack holds | 0 |
| entries added to each file's metadata | `binade_source_header`, `binade_source_sha256` |
| entries removed or changed | 0 |
| `binade unpack --check` with the numpy decoder: restored files with the SHA-256 the pack recorded for the source | 2 / 2 |
| restored files with the SHA-256 the Hub lists for the source file | 2 / 2 |

| file | restored bytes | SHA-256 of the restored file |
|---|---|---|
| model-00001-of-00002.safetensors | 49,784,788,364 | `eeef8791537bc04f110967c513149e037d2a9ae97d49add7291ebfa62806bbfa` |
| model-00002-of-00002.safetensors | 12,761,549,884 | `018912220f559f7025d60333e0996183cd538aa77ad6f4988a89ce47be681f10` |

Pack size 42,303,346,396 -> 42,303,365,980 bytes (+19,584: the headers). Compare 127 s, decode and hash 2093 s.
