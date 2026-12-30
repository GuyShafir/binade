# gemma-4-12B-it: packed again with its source headers

[google/gemma-4-12B-it](https://huggingface.co/google/gemma-4-12B-it/tree/707f0a3b8a3c7ad586ed01e27eafbad8a27dd0f7) at revision `707f0a3b8a3c`, packed again by `binade pack` @ `c974a8a` (format 2, classes linear, embed) and compared with the pack it replaces ([Binade/gemma-4-12B-it](https://huggingface.co/Binade/gemma-4-12B-it/tree/1677b17e79cd77340b96fc5b7e810be87726a7fb), packed @ `bd1ba8b`) by `scripts/repack_check.py` @ `c974a8a`.

**PASS**: the new pack is the earlier one with each source file's header and SHA-256 added, and its files restore to the source's.

| check | result |
|---|---|
| tensors of the earlier pack that are in the new one with the same dtype, shape and bytes | 1,993 / 1,993 (16.10 GB compared) |
| tensors only the new pack holds | 0 |
| entries added to each file's metadata | `binade_source_header`, `binade_source_sha256` |
| entries removed or changed | 0 |
| `binade unpack --check` with the numpy decoder: restored files with the SHA-256 the pack recorded for the source | 1 / 1 |
| restored files with the SHA-256 the Hub lists for the source file | 1 / 1 |

| file | restored bytes | SHA-256 of the restored file |
|---|---|---|
| model.safetensors | 23,919,549,408 | `5a84cb313260ac447237b890387116dfa8682e49a6b44bc585ae8353abbff18d` |

Pack size 16,100,646,688 -> 16,100,657,368 bytes (+10,680: the headers). Compare 47 s, decode and hash 1029 s.
