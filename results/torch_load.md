# binade.torch.load against transformers' own load of the source checkpoint

`scripts/torch_load_bench.py`, 2026-11-26. `binade.torch.load(pack)` decodes the pack into the source checkpoint's tensors and gives them to the checkpoint's own transformers class; the reference is that class's `from_pretrained(source, dtype=torch.bfloat16)`. Compared: every tensor of the two models' state dicts, bit for bit, and one greedy generation.

## The same model

Apple M4 Max, PyTorch 2.15.0 on the CPU device, transformers 5.24.1 (`results/<model>/torch_load_mac.json`):

| source checkpoint | class | tensors | values compared | tensors differing | greedy generation | source GB | pack GB | `load`, files in memory |
|---|---|---|---|---|---|---|---|---|
| unsloth/Llama-3.2-3B-Instruct | `LlamaForCausalLM` | 255 | 3,606,752,256 | 0 | identical (32 tokens) | 6.43 | 4.31 (67.1%) | 1.3 s |
| unsloth/Llama-3.1-8B-Instruct | `LlamaForCausalLM` | 291 | 8,030,261,248 | 0 | identical (32 tokens) | 16.06 | 10.77 (67.0%) | 4.9 s |
| google/gemma-4-E2B-it | `Gemma4ForConditionalGeneration` | 1,952 | 5,506,951,651 | 0 | identical (32 tokens) | 10.25 | 6.84 (66.8%) | 2.8 s |
| Qwen/Qwen3.5-4B | `Qwen3_5ForConditionalGeneration` | 724 | 5,174,964,736 | 0 | identical (32 tokens) | 9.32 | 6.27 (67.3%) | 2.7 s |

NVIDIA RTX PRO 6000 Blackwell, PyTorch 2.15.0+cu132 on CUDA, Llama 3.1 8B (`results/cuda/Llama-3.1-8B-Instruct/torch_load_*.json`): 291 tensors, 8,030,261,248 values, 0 differing; greedy generation identical (64 tokens). MLX's CUDA backend (the pack's decoder) and PyTorch run in one process there.

Gemma 4 E2B and Qwen3.5 4B hold tensors their transformers class has no place for (60 and 15); `from_pretrained` skips them and so does `load`, with a warning. Qwen3.5 stores 48 tensors in float32; `from_pretrained(dtype=torch.bfloat16)` casts them to BF16 and so does `load` (`binade.torch.state_dict` returns them as stored).

## Load time

What the pack shortens is the read: 10.77 GB instead of 16.06 for Llama 3.1 8B. Decoding adds a fixed cost. Seconds until the model is on the GPU, three runs each (`from_pretrained` with `device_map="cuda"` against `load(device="cuda")`):

| RTX PRO 6000 VM, Llama 3.1 8B | from_pretrained on the source | binade.torch.load on the pack |
|---|---|---|
| files not in the page cache (dropped before every load) | 41.6, 42.1, 41.9 | 38.6, 33.7, 34.0 |
| files in the page cache | 41.8, 1.4, 1.3 | 38.2, 8.0, 8.0 |

The first run of the second row started with a cold cache. From a cold disk, which on this VM reads about 0.4 GB/s, the pack loads in 34.0 s against 41.9 (median), 1.23x; with the files in memory the source checkpoint is memory-mapped and copied in 1.4 s while the pack takes 8.0 s to decode. So the loader pays off where bytes are slow (a download, a network volume, a cold cloud disk: every source slower than about 0.8 GB/s here) and costs a few seconds where they are already in memory. On the Mac's CPU device `from_pretrained` only maps the file (0.03 to 0.3 s) and the pack's load times are the last column of the first table.

The loaded model is BF16: this path does not reduce GPU memory. The decode runs MLX's kernel and passes through host memory on its way to PyTorch; a decode that stays on the GPU would cut the fixed cost.
