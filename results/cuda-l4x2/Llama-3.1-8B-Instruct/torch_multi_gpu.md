# binade.torch.load(device_map=...) against from_pretrained on several GPUs

`Binade/Llama-3.1-8B-Instruct` loaded with `binade.torch.load` and `unsloth/Llama-3.1-8B-Instruct` loaded with `LlamaForCausalLM.from_pretrained(dtype=torch.bfloat16)`, the same `device_map` and `max_memory` given to both, on 2 x NVIDIA L4 (PyTorch 2.15.0+cu132, transformers 5.25.0, accelerate 1.16.0). The reference is loaded, recorded and freed before the pack is loaded. `scripts/torch_multi_gpu.py`.

| device_map | max_memory | devices used | same module -> device map | parameters differing (device, dtype or bits) | same buffers | same greedy tokens | same generation config | Hub kernels (reference / pack) | load, files in memory |
|---|---|---|---|---|---|---|---|---|---|
| auto | - | cuda:0, cuda:1 | yes | 0 of 291 | yes | yes (48) | yes | on / on | 4.6 s from_pretrained, 33.8 s pack |
| balanced | - | cuda:0, cuda:1 | yes | 0 of 291 | yes | yes (48) | yes | on / on | 3.4 s from_pretrained, 22.5 s pack |
| sequential | 0: 6 GiB, 1: 20 GiB | cuda:0, cuda:1 | yes | 0 of 291 | yes | yes (48) | yes | on / on | 3.4 s from_pretrained, 22.7 s pack |
| auto | 0: 6 GiB, 1: 20 GiB | cuda:0, cuda:1 | yes | 0 of 291 | yes | yes (48) | yes | on / on | 3.4 s from_pretrained, 22.8 s pack |

Result: **PASS**. The pack saves the download and the disk; with the files already in memory its load is slower than from_pretrained's, because the decode passes through host memory.

`balanced_low_0` is not in the table: transformers 5.25.0's own `from_pretrained` raises on it.
