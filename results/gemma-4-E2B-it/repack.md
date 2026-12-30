# gemma-4-E2B-it: packed again with its source headers

[google/gemma-4-E2B-it](https://huggingface.co/google/gemma-4-E2B-it/tree/3e22461f65e89153144f8adb70e3b8c2cc9845a7) at revision `3e22461f65e8`, packed again by `binade pack` @ `4c17b91` (format 2, classes linear, embed, ple, mm) and compared with the pack it replaces (`models/gemma-4-E2B-it-binade`, packed @ `d0315fd`) by `scripts/repack_check.py` @ `c974a8a`.

**PASS**: the new pack is the earlier one with each source file's header and SHA-256 added, and its files restore to the source's.

| check | result |
|---|---|
| tensors of the earlier pack that are in the new one with the same dtype, shape and bytes | 4,283 / 4,283 (6.84 GB compared) |
| tensors only the new pack holds | 0 |
| entries added to each file's metadata | `binade_source_header`, `binade_source_sha256` |
| entries removed or changed | 0 |
| `binade unpack --check` with the GPU kernel: restored files with the SHA-256 the pack recorded for the source | 1 / 1 |
| restored files with the SHA-256 the Hub lists for the source file | 1 / 1 |

| file | restored bytes | SHA-256 of the restored file |
|---|---|---|
| model.safetensors | 10,246,621,918 | `2db5482b20d746879bb3ef79b5203e9075a2e2b98f54ec7c2f281c1477ddc550` |

Pack size 6,843,499,190 -> 6,843,526,862 bytes (+27,672: the headers). Compare 2 s, decode and hash 4 s.
