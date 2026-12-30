# Llama-3.1-8B-Instruct: packed again with its source headers

[unsloth/Llama-3.1-8B-Instruct](https://huggingface.co/unsloth/Llama-3.1-8B-Instruct/tree/4699cc75b550f9c6f3173fb80f4703b62d946aa5) at revision `4699cc75b550`, packed again by `binade pack` @ `c974a8a` (format 2, classes linear, embed) and compared with the pack it replaces ([Binade/Llama-3.1-8B-Instruct](https://huggingface.co/Binade/Llama-3.1-8B-Instruct/tree/90650f79aaf5d0137ae22c2e9e0922e5d8114a96), packed @ `2096638`) by `scripts/repack_check.py` @ `c974a8a`.

**PASS**: the new pack is the earlier one with each source file's header and SHA-256 added, and its files restore to the source's.

| check | result |
|---|---|
| tensors of the earlier pack that are in the new one with the same dtype, shape and bytes | 1,195 / 1,195 (10.77 GB compared) |
| tensors only the new pack holds | 0 |
| entries added to each file's metadata | `binade_source_header`, `binade_source_sha256` |
| entries removed or changed | 0 |
| `binade unpack --check` with the numpy decoder: restored files with the SHA-256 the pack recorded for the source | 4 / 4 |
| restored files with the SHA-256 the Hub lists for the source file | 4 / 4 |

| file | restored bytes | SHA-256 of the restored file |
|---|---|---|
| model-00001-of-00004.safetensors | 4,976,698,672 | `2b1879f356aed350030bb40eb45ad362c89d9891096f79a3ab323d3ba5607668` |
| model-00002-of-00004.safetensors | 4,999,802,720 | `09d433f650646834a83c580877bd60c6d1f88f7755305c12576b5c7058f9af15` |
| model-00003-of-00004.safetensors | 4,915,916,176 | `fc1cdddd6bfa91128d6e94ee73d0ce62bfcdb7af29e978ddcab30c66ae9ea7fa` |
| model-00004-of-00004.safetensors | 1,168,138,808 | `92ecfe1a2414458b4821ac8c13cf8cb70aed66b5eea8dc5ad9eeb4ff309d6d7b` |

Pack size 10,766,652,080 -> 10,766,657,872 bytes (+5,792: the headers). Compare 31 s, decode and hash 249 s.
