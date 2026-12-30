# Qwen3.5-4B: packed again with its source headers

[Qwen/Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B/tree/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a) at revision `851bf6e806ef`, packed again by `binade pack` @ `c974a8a` (format 2, classes linear, embed, ple, mm) and compared with the pack it replaces ([Binade/Qwen3.5-4B](https://huggingface.co/Binade/Qwen3.5-4B/tree/98d66f26c712b82635a9a5794f80548d70e00153), packed @ `d0315fd`) by `scripts/repack_check.py` @ `c974a8a`.

**PASS**: the new pack is the earlier one with each source file's header and SHA-256 added, and its files restore to the source's.

| check | result |
|---|---|
| tensors of the earlier pack that are in the new one with the same dtype, shape and bytes | 1,966 / 1,966 (6.27 GB compared) |
| tensors only the new pack holds | 0 |
| entries added to each file's metadata | `binade_source_header`, `binade_source_sha256` |
| entries removed or changed | 0 |
| `binade unpack --check` with the numpy decoder: restored files with the SHA-256 the pack recorded for the source | 2 / 2 |
| restored files with the SHA-256 the Hub lists for the source file | 2 / 2 |

| file | restored bytes | SHA-256 of the restored file |
|---|---|---|
| model.safetensors-00001-of-00002.safetensors | 5,329,398,688 | `26a93f066e1916adb13453dae5a0c707c0fbc71299ed98779571a907b8e74c61` |
| model.safetensors-00002-of-00002.safetensors | 3,990,429,408 | `cb544bd9bfae93dc59b0f22b292f5933573854a7f9b97835c67060d7d910e188` |

Pack size 6,270,982,000 -> 6,270,993,856 bytes (+11,856: the headers). Compare 22 s, decode and hash 254 s.
