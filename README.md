<p align="center"><img src="https://raw.githubusercontent.com/GuyShafir/binade/main/docs/social-preview.png" width="100%" alt="binade: lossless LLM weights, outputs bit-identical. Below the words, a band of exponent ranks from real Gemma 4 12B weights, one square per weight."></p>

# Binade

Bit-exact compression of BF16 LLM weights that runs compressed: on NVIDIA GPUs (through MLX's CUDA backend) and on Apple Silicon (MLX). A model larger than one GPU runs as stages on several.

A BF16 weight keeps its sign and mantissa as one raw byte. Its 8-bit exponent (the weight's binade) is replaced by its frequency rank in a per-tensor table, stored on disk in Rice codes at about 10.75 bits per weight instead of 16. At load, the ranks become a 4-bit runtime layout that CUDA and Metal kernels read directly during inference.

The outputs are bit-identical to the original model, not merely close. The kernels reproduce the summation order of MLX's own BF16 kernels, so prompt logits and generated tokens match the uncompressed model exactly.

## Results on NVIDIA GPUs

RTX PRO 6000 (96 GB), MLX 0.32.2's CUDA backend, greedy decoding at batch 1, median of three fresh processes. Every number comes from a script in `scripts/`; its output is in `results/`.

| | BF16 | Binade | |
|---|---|---|---|
| Llama 3.1 8B | 89.6 tok/s, 16.2 GB | 101.5 tok/s, 12.6 GB | **1.13x** ([decode_speed](results/cuda/Llama-3.1-8B-Instruct/decode_speed.md)) |
| Qwen3.5 9B | 82.2 tok/s, 18.4 GB | 97.6 tok/s, 14.4 GB | **1.19x** ([decode_speed](results/cuda/Qwen3.5-9B/decode_speed.md)) |
| Gemma 4 12B | 55.5 tok/s, 24.1 GB | 63.4 tok/s, 18.8 GB | **1.14x** ([decode_speed](results/cuda/gemma-4-12B-it/decode_speed.md)) |
| Gemma 4 31B | 22.9 tok/s, 62.1 GB | 27.4 tok/s, 47.5 GB | **1.20x** ([decode_speed](results/cuda/gemma-4-31B-it/decode_speed.md)) |
| Gemma 4 26B-A4B (MoE) | 132.3 tok/s, 51.9 GB | 133.8 tok/s, 39.1 GB | **1.01x** ([decode_speed](results/cuda/gemma-4-26B-A4B-it/decode_speed.md)) |

Exactness: logits at all 16,352 WikiText-2 positions per model identical to BF16, and 32 of 32 greedy generations ([summary](results/cuda/summary.md)); for Gemma 4 12B and 26B-A4B on every GPU listed below, also with the fused prompt kernels forced onto every prompt length.

**Against the other lossless runtime.** Llama 3.1 8B on the same GPU and prompt: DFloat11 decodes 25.8 tok/s in 12.0 GB, Binade 101.5 tok/s in 12.6 GB, 3.9 times as fast at batch 1. Each is bit-identical to its own framework's BF16: DFloat11 runs at 0.38x PyTorch's (68.3 tok/s), Binade at 1.13x MLX's (89.6 tok/s). DFloat11 rebuilds BF16 weights before each forward pass, a cost it amortizes over larger batches; Binade computes from the compressed layout ([pytorch](results/cuda/pytorch.md)). Inside PyTorch, where Binade has to rebuild weights too (`load(..., packed=True)`, below), both run at about half the stock model's speed at batches of 1 to 128: Binade 1.18 to 1.34 times as fast as DFloat11, in 13.2 GB against 12.0 ([torch_packed_dfloat11](results/cuda/Llama-3.1-8B-Instruct/torch_packed_dfloat11.md)).

Where BF16 does not fit:

| GPU | model | BF16 | Binade | first token after 40 tokens |
|---|---|---|---|---|
| L4 (24 GB) | Gemma 4 12B | out of memory | 20.0 GB peak, 11.1 tok/s, identical to BF16 streamed from disk ([results/cuda-l4](results/cuda-l4/gemma-4-12B-it)) | 0.257 s (8-bit: 0.148 s) |
| A100 (40 GB) | Gemma 4 26B-A4B | out of memory | 40.0 GB peak, 46.5 tok/s, identical to BF16 streamed from disk ([results/cuda-a100](results/cuda-a100/gemma-4-26B-A4B-it)) | 0.101 s (8-bit: 0.084 s; Binade is faster from 128 tokens on) |

On the RTX PRO 6000 the first token after a 40-token prompt takes 0.059 s for the 12B (BF16 0.045) and 0.053 s for the 26B (BF16 0.041).

Multi-row products in MLX's CUDA backend go to cuBLAS, which is closed. Its BF16 GEMM order can still be reproduced: each output is a sequence of tensor-core MMA steps along K, split-K partitions follow a fixed rule, and cuBLASLt reports which algorithm and split it chose. The algorithms differ by GPU (one of them, on the A100 and L4, sums K in two slices), so the fused prompt kernels run only for algorithms verified on that GPU (`binade/mlx/cublas_plan.py`, `tests/test_cuda_gemm.py`); anything else rebuilds BF16 weights for cuBLAS, which is exact by construction.

## Results on several GPUs

A model larger than one GPU runs in stages: consecutive layers on each GPU, one process per GPU, every stage computing from the compressed layout with the kernels above, and the hidden state crossing from one to the next as its bits (`binade serve --stages`, below). 4 x L4 (24 GB each), MLX 0.32.2: logits at all 16,352 WikiText-2 positions and 32 greedy generations of 128 tokens, compared with BF16.

| | BF16 | Binade | |
|---|---|---|---|
| Gemma 4 26B-A4B (MoE) | 3 GPUs, 20.8 tok/s | **2 GPUs**, 22.1 tok/s | identical at every position and in 32 of 32 generations ([pipeline_check](results/cuda-l4x4/gemma-4-26B-A4B-it/pipeline_check.md), [speed](results/cuda-l4x4/gemma-4-26B-A4B-it/pipeline_speed.md)) |
| Gemma 4 31B | 3 GPUs with 21.8 to 22.1 GB on each, or 4; 3.8 tok/s in four stages | 3 GPUs with 16.6 to 19.3 GB on each, 4.4 tok/s | identical ([pipeline_check](results/cuda-l4x4/gemma-4-31B-it/pipeline_check.md), [BF16 in three stages](results/cuda-l4x4/gemma-4-31B-it/bf16_three_stages.md), [speed](results/cuda-l4x4/gemma-4-31B-it/pipeline_speed.md)) |
| Llama 3.1 8B | 1 GPU, 17.1 tok/s | 1 GPU, 16.4 tok/s; in 4 stages, 15.8 tok/s | identical; three hand-offs cost 4% ([pipeline_check](results/cuda-l4x4/Llama-3.1-8B-Instruct/pipeline_check.md), [speed](results/cuda-l4x4/Llama-3.1-8B-Instruct/pipeline_speed.md)) |

The 26B-A4B's 51.6 GB of BF16 weights do not lie on two 24 GB GPUs; the pack's 39.6 GB do. The 31B needs three L4s either way; from the pack each has 3 to 5 GB more free. Speeds are medians over 9 prompts of 48 tokens with 128 generated tokens each. `binade plan <model> --gpu-gib N` gives the number of GPUs of a size and the layers of each, for the pack and for BF16, from the file headers.

A stage process compiles each kernel when it first uses it. The decoding kernels compile in the warm-up at start. The prompt kernels compile once for each class of prompt length (lengths that take the same tile and the same cuBLAS plan), in every stage: on the 26B-A4B in two stages the first prompt took 46 s and the first of 49 tokens 35 s, prompts of 50 and 64 tokens then took 0.17 and 0.19 s, and the first of 100, 200 and 400 tokens 46, 29 and 12 s. A length seen before takes 0.16 to 0.20 s; BF16 takes 0.15 to 0.31 s at any length ([prompt_lengths](results/cuda-l4x4/gemma-4-26B-A4B-it/prompt_lengths.md), [BF16](results/cuda-l4x4/gemma-4-26B-A4B-it/prompt_lengths_bf16.md); before the number of rows became a kernel input every new length compiled, [12 to 50 s each](results/cuda-l4x4/gemma-4-26B-A4B-it/prompt_lengths_before.md)). A server pays these seconds in its first requests; compiling every class at start is not built. MLX's kernel cache on disk does not spare them: it keeps the element-wise kernels MLX generates itself (in `/tmp/mlx`, or where `MLX_PTX_CACHE_DIR` says), not those of `mx.fast.cuda_kernel`. On Qwen3.5 9B in one process on an RTX PRO 6000 the first prompt took 26 s with that cache empty and 7 s with it filled, and the first prompts of 49, 100 and 200 tokens 4.6, 6.9 and 4.8 s with it filled ([empty](results/cuda/Qwen3.5-9B/prompt_lengths_kernel_cache_first.md), [filled](results/cuda/Qwen3.5-9B/prompt_lengths_kernel_cache.md); BF16 takes 0.06 to 0.50 s after its first prompt, [BF16](results/cuda/Qwen3.5-9B/prompt_lengths_bf16.md)).

## Amazon Ergo, 1.1 trillion parameters

[Amazon-FMR/Ergo-bf16](https://huggingface.co/Amazon-FMR/Ergo-bf16) (a mixture of experts, 256 experts per layer, 65 weight files) is 2,215.7 GB in BF16. Packed it is **1,515.8 GB (68.4%)**: 700 GB less to download and keep, at 10.92 bits per weight. `binade unpack` writes the 65 files back byte for byte, each with the SHA-256 Amazon's repository lists for it, so whatever serves the original serves the restored directory. The pack is on the Hub as [Binade/Ergo-bf16](https://huggingface.co/Binade/Ergo-bf16):

```
pip install "binade[cuda]"            # Linux with NVIDIA GPUs; plain `binade` and --cpu anywhere else
binade unpack Binade/Ergo-bf16 --out Ergo-bf16 --stream
```

| check | result |
|---|---|
| each of the 65 shards decoded again right after packing (numpy decoder) and hashed | 65 / 65 equal the SHA-256 the Hub lists |
| the finished pack decoded on 4 x T4, 8 processes (`binade unpack --check`) | 65 / 65; 2,215.7 GB in 31.0 min (1.19 GB/s) |
| 8 shards restored to local SSD on 4 x T4, then hashed with `sha256sum` | 8 / 8 equal the Hub's; 279.6 GB in 342 s (817 MB/s) |
| one shard streamed back from the Hub repository by the PyPI release (`binade unpack Binade/Ergo-bf16 --check --stream --only`) | equal to the SHA-256 of Amazon's file ([hub_check](results/Ergo-bf16/hub_check.json)) |

The pack was made without ever holding the checkpoint: `scripts/stream_pack.py` downloads, packs, checks and deletes one shard at a time (4.0 hours on one 112-vCPU Spot VM, 44 shards in flight). The first expert layer codes worst (12.17 and 12.48 bits per weight for its two expert stacks); layers 21 to 50 code at 10.71 to 10.82, the layers before and after them in between. Per file and per tensor kind: [results/Ergo-bf16/pack.md](results/Ergo-bf16/pack.md).

### Running Ergo from the pack

Ergo's layers also compute from the pack. `binade/mlx/ergo.py` is the model in MLX (mlx-lm has no definition of it; `scripts/ergo_port_check.py` compares it with transformers' on random checkpoints), and the stages above put consecutive layers on each GPU. One expert layer is 32.55 GiB in BF16 and 24.55 GiB in the runtime layout before its escapes, so a GPU of 80 to 96 GB holds three of them from the pack and two in BF16: `binade plan Binade/Ergo-bf16 --gpu-gib 80` cuts the 64 layers into **22 stages where BF16 needs 32**. On 48 GB GPUs both take one expert layer a GPU and the pack saves none.

**The whole model has run in those stages, and its outputs are BF16's bit for bit.** Twenty-two GPUs were not available to this project, so the stages ran one at a time on one RTX PRO 6000 (96 GB), each in its own process and each handing its hidden states to the next as it would to the next GPU: the pack in the plan's 22 stages, BF16 in its 32 (`scripts/ergo_layers_check.py --fetch`, which downloads each stage's files before it runs and deletes them after; 2 windows, each a prompt of 256 tokens and 32 single-token steps):

| | BF16, 32 stages | Binade, 22 stages |
|---|---|---|
| logits of the whole model | | bit-identical to BF16's at 576 / 576 positions |
| hidden states where the two cuts meet (after layers 7, 13, 19, 25, 31, 37, 43, 49, 55, 61) | | bit-identical to BF16's at 576 / 576 positions, at each of the 10 |
| a stage of expert layers | two layers: 69.9 GB of weights, 70.7 at peak | three layers: 79.1 to 81.9 GB of weights, 82.0 to 85.1 at peak |
| the fullest stage | layers 62 to 63 with the head: 82.9 GB at peak | **layers 59 to 61: 85.1 GB at peak** |
| loading, all stages | 1.37 h | 3.41 h |
| a single-token step, the stages' medians added up | 161 ms | 104 ms |

([whole_check](results/cuda/Ergo-bf16/whole_check.md), every stage's memory and times). What this run is not:

- **Not 22 GPUs at once.** One stage was on the GPU at a time, so nothing here measures the hops between GPUs or a token's whole latency, and no token has been generated from the model: the single-token steps were given the text's own tokens.
- **Not an 80 GB GPU, where three expert layers are a tight fit.** `binade plan` does not count a packed matrix's escapes (below), and Ergo's last expert layers have the most: loaded, the stage of layers 59 to 61 held 76.3 GiB of weights where the plan says 73.7. On an 80 GiB GPU that leaves 3.7 GiB free of weights, not the 4 the plan keeps, and the stage reached 79.3 GiB while it loaded. The 96 GB card the stages ran on had 16 GiB or more to spare at every stage's peak (for that card the plan is 21 stages against 32).
- **Slower to load.** A stage's weights are decoded into the runtime layout as it loads: 3.41 hours for the 22 stages against 1.37 for BF16's 32.

Both sides ran MLX's own attention kernels (`MLX_CUDA_USE_CUDNN_SDPA=0`): with cuDNN's attention, MLX's default on CUDA, a single-token step does not always give the same bits twice, for BF16 as for the pack (Limitations), and a comparison of layers 0 to 5 and the last stage found 519 of 576 positions identical with it where it found 576 without ([layers_check_cudnn_attention](results/cuda/Ergo-bf16/layers_check_cudnn_attention.md), [layers_check](results/cuda/Ergo-bf16/layers_check.md)). The real weights also met three limits of MLX's CUDA backend, described in [DESIGN.md](DESIGN.md), section 11.

## Results on Apple Silicon

Apple M4 Max, 48 GB, MLX 0.32.2.

| | BF16 | Binade | |
|---|---|---|---|
| Gemma 4 12B checkpoint | 23.92 GB | 16.10 GB | 10.746 bits per packed weight, bit-exact round trip ([roundtrip_v2](results/gemma-4-12B-it/roundtrip_v2.md)) |
| Gemma 4 12B greedy decode | 19.15 tok/s | 24.66 tok/s | **1.29x**, identical tokens ([decode_speed](results/gemma-4-12B-it/decode_speed.md)) |
| Gemma 4 12B exactness | | | prompt logits over the full vocabulary and 256 greedy tokens identical ([generate_check](results/gemma-4-12B-it/generate_check_r4_v2_binade_first.md)) |
| Gemma 4 12B decode with its self-draft | 18.74 tok/s | 32.19 tok/s | **1.72x**: the pack verifies a 4-bit draft of itself, 3 tokens per step; 25.0 GB resident; tokens identical to BF16 run with the same draft ([self_draft](results/gemma-4-12B-it/self_draft.md)) |
| Gemma 4 26B-A4B checkpoint | 51.61 GB | 35.05 GB | BF16 does not load on a 48 GB Mac ([roundtrip_v2](results/gemma-4-26B-A4B-it/roundtrip_v2.md)) |
| Gemma 4 E4B checkpoint | 15.99 GB | 10.70 GB | every tensor packed: the 2.8B-weight per-layer embedding table and the vision and audio towers too; Google's 4-bit QAT checkpoint (w4a16, that table left in 16-bit) is 11.51 GB ([roundtrip_v2](results/gemma-4-E4B-it/roundtrip_v2.md)) |
| Gemma 4 E4B resident after load | 14.93 GB | 10.79 GB | the per-layer table stays in its Rice coding in memory; logits at all 16,352 positions and 32 of 32 generations identical ([fit_probe](results/gemma-4-E4B-it/fit_probe.md), [exactness_scale](results/gemma-4-E4B-it/exactness_scale.md)) |
| Gemma 4 E2B checkpoint | 10.25 GB | 6.84 GB | 6.59 GB resident, decode 1.18x, identical at 16,352 positions and 32 of 32 generations ([roundtrip_v2](results/gemma-4-E2B-it/roundtrip_v2.md), [exactness_scale](results/gemma-4-E2B-it/exactness_scale.md), [decode_speed](results/gemma-4-E2B-it/decode_speed.md)) |
| Llama 3.1 8B decode with its self-draft | 30.4 tok/s | 59.6 tok/s | **1.96x**, 17.3 GB resident (BF16 with the same draft: 54.0 tok/s in 20.8 GB), identical tokens in every mode ([self_draft](results/Llama-3.1-8B-Instruct/self_draft.md)) |
| Llama 3.2 3B decode with its self-draft | 67.2 tok/s | 118.0 tok/s | **1.76x**, 7.2 GB resident, identical tokens in every mode ([self_draft](results/Llama-3.2-3B-Instruct/self_draft.md)) |
| Qwen3.5 4B checkpoint | 9.32 GB | 6.27 GB | 6.35 GB resident, decode 1.27x, identical at 16,352 positions and 32 of 32 generations ([roundtrip_v2](results/Qwen3.5-4B/roundtrip_v2.md), [exactness_scale](results/Qwen3.5-4B/exactness_scale.md), [decode_speed](results/Qwen3.5-4B/decode_speed.md)) |
| Gemma 4 26B-A4B decode | n/a | 58.8 tok/s | 40-token prompt in 0.32 s, logits and 64 tokens identical to BF16 ([decode_speed](results/gemma-4-26B-A4B-it/decode_speed.md), [generate_check](results/gemma-4-26B-A4B-it/generate_check_r4_v2_streamed_binade_first.md)) |

The 26B exactness check compares against a BF16 reference that reads one layer at a time from disk, since BF16 does not fit in memory.

- **Matvec kernel.** Batch-1 matvec on the 12B's shapes runs at 100% of BF16's bandwidth efficiency, 1.33x BF16 per token ([kernel test](results/kernel/gemma-4-12B-it.md)).
- **Distance to the floor.** The file is 0.21 to 0.30 bits per weight (2 to 3%) above the entropy of the whole BF16 pattern on four models, and a first-order context model of the exponents could save at most 0.004 bits more ([entropy_floor](results/entropy_floor.md)).
- **Prompt processing (12B matmuls).** 1.30x BF16 at 16 prompt rows, 0.77 to 0.90x at 32 to 128, and 0.95x at 2048 ([prefill_bench](results/gemma-4-12B-it/prefill_bench.md)).

## How it works

- **No exponent locality.** Neighbouring weights do not share exponents: per-tile palettes gain only 0.011 to 0.027 bits per weight over a shuffled tensor on four models ([comparison](results/comparison.md)). Binade therefore codes frequency ranks from one table per tensor.
- **Two file formats.** Format 1 uses fixed width per 128-weight tile with escapes (11.27 bits per weight). Format 2, the default, uses Rice codes (10.75 bits per weight).
- **Runtime layout.** At load a GPU kernel turns either format into R4: every rank in 4 bits, with rare escapes. R4 takes 12.07 bits per weight in memory, and its matvec streams at full bandwidth. A table that only ever feeds lookups (Gemma 4 E-models' per-layer embedding table) stays in its Rice coding in memory, and the Rice kernel decodes the rows each lookup asks for.
- **Exactness.** The matvec, the MoE expert gather and the GEMM mirror MLX's own kernels step for step. Where they cannot, the runtime rebuilds the BF16 weight and calls MLX, which is exact by construction.

[DESIGN.md](DESIGN.md) has the formats, the runtime layout and the exactness argument.

## Install

Python 3.11 or newer on Apple Silicon (or Linux with CUDA 12). Exactness depends on MLX's own kernels, so MLX and mlx-lm are pinned (0.32.2 and 0.31.3).

```
pip install binade               # Apple Silicon
pip install "binade[cuda]"       # Linux + CUDA 12
pip install "binade[torch]"      # adds PyTorch, for binade.torch.load
```

To run the tests or reproduce the results, install from a clone with the extras (`requirements.lock` has the exact versions the results used):

```
git clone https://github.com/GuyShafir/binade && cd binade
pip install -e ".[dev,eval,figures]"                  # add cuda on Linux: ".[dev,eval,figures,cuda]"
```

## Use

Load a published Binade model straight from the Hugging Face Hub: the [Binade](https://huggingface.co/Binade) organization has Gemma 4 E2B, E4B, 12B, 26B-A4B and 31B, Qwen3.5 4B and 9B, and Llama 3.1 8B and 3.2 3B Instruct (and Amazon Ergo as a storage pack, above). Or pack one yourself from the Hugging Face cache or a local directory:

```
hf download google/gemma-4-12B-it
binade pack google/gemma-4-12B-it --out models/gemma-4-12B-it-binade
```

Run it with mlx-lm:

```python
from mlx_lm import generate
from binade.mlx.r4 import load

model, tokenizer, _ = load("Binade/gemma-4-12B-it")      # or a local packed directory
messages = [{"role": "user", "content": "Why is the sky blue?"}]
prompt = tokenizer.apply_chat_template(messages, add_generation_prompt=True)
print(generate(model, tokenizer, prompt, max_tokens=200))
```

`binade unpack <packed-dir or Hub repo id> --out DIR` writes the original checkpoint back. A pack holds each source file's header and SHA-256, so the weight files come back byte for byte, with the `sha256sum` of the files the publisher uploaded, and unpack refuses a file whose hash differs (`--check` verifies a pack that way without writing it; a pack made by a release before 0.1.4 holds no source header and comes back tensor for tensor). The eight packs under [Binade](https://huggingface.co/Binade) that were made before 0.1.4 have been packed again and replaced: each new pack is the earlier one tensor for tensor plus its source headers, and each was then checked from the Hub with `binade unpack --check` (`repack.md` and `repack_hub_check.json` in each model's results directory). `--jobs N` decodes N files at a time, by default one process per NVIDIA GPU; `--cpu` uses the numpy decoder, one process per core; `--stream` fetches a Hub pack one shard at a time and deletes each shard once restored, so the disk holds one copy. A rerun goes on where the last one stopped: restored files are left alone, and a `--check` continues from its `--report` file. A pack whose weight files are not all there (a repository still being uploaded) is refused.

### On several GPUs

A model larger than one GPU runs as a pipeline of stages, one process per GPU, each holding a run of consecutive layers in the compressed layout:

```python
from mlx_lm import generate
from binade.mlx.pipeline import load

model, tokenizer = load("Binade/gemma-4-31B-it")         # one stage per NVIDIA GPU of the machine
print(generate(model, tokenizer, prompt, max_tokens=200))
```

```
binade serve --model Binade/gemma-4-31B-it --stages auto   # the OpenAI-compatible server over the same pipeline
```

`--stages N` sets the number of stages and `--stage-bounds 0-20,20-41,41-60` the cut; by default the layers are cut so that the fullest GPU holds as little as possible. `binade plan` says how many GPUs of a size a model needs and which layers go on each, for the pack and for its BF16 checkpoint. It reads only the headers of the weight files (for a Hub repository, by range requests), so the 1.5 TB Ergo pack is planned without downloading it:

```
binade plan Binade/Ergo-bf16 --gpu-gib 80       # Binade: 22 stages, BF16: 32 stages, and the layers of each
```

The plan counts what the headers tell. A packed matrix's escapes, one byte for each weight whose exponent is not among its tensor's 15 most frequent, are known only once the tensor is decoded, and are left out: a loaded stage of Llama 3.2 3B or Gemma 4 26B-A4B holds within 0.05% of its plan, and a stage of Ergo up to 2.6 GiB more (its first two expert layers and its last ones have the most: layers 59 to 61 held 76.3 GiB where the plan says 73.7). `--reserve-gib`, 4 by default, is the room a plan keeps on each GPU for them and for keys, values and activations: give it more for a model whose escapes are many.

Stages can run on other machines. On each machine, start one stage per GPU, then give the server their addresses in the order of the layers:

```
binade stage --port 7000 --authkey-file key --all-gpus                      # on machines a, b, ...: ports 7000, 7001, ...
binade serve --model Binade/Ergo-bf16 --stage-hosts a:7000,a:7001,b:7000 --stage-authkey-file key --stage-partial
```

With `--stage-partial` each machine downloads only the files of its own layers, and the serving machine only the config and the tokenizer. Stages talk in Python pickles authenticated with the shared key, so this is for machines and a network you control. With stages, requests are served one at a time and without a draft model.

### In PyTorch: the pack as the original weights

```python
from binade.torch import load            # pip install "binade[torch]"

model, tokenizer = load("Binade/Llama-3.1-8B-Instruct", device="cuda")   # the stock transformers model, in BF16
```

The pack is decoded at load into the tensors the source checkpoint held, bit for bit, and given to the checkpoint's own transformers class. Everything computed afterwards is PyTorch's own arithmetic on the original weights, so the outputs are the original model's in PyTorch. This saves the download and the disk (a third of BF16), not GPU memory: the loaded model is BF16. Computing from the compressed layout, which saves memory without costing speed, is the MLX runtime above; why that runtime is not in PyTorch yet is measured in [results/cuda/torch_order.md](results/cuda/torch_order.md). `binade.torch.state_dict(path)` gives the tensors without transformers. Checked against `from_pretrained` on the source checkpoint ([torch_load](results/torch_load.md)): every tensor identical and the same greedy generation on Llama 3.2 3B, Llama 3.1 8B, Gemma 4 E2B and Qwen3.5 4B.

A model that needs several GPUs loads the way `from_pretrained` loads it: `load("Binade/Llama-3.1-8B-Instruct", device_map="auto")`, with `max_memory` if wanted. The map is computed by transformers' own code, each tensor is decoded onto the device its module was given, and the model is dispatched as `from_pretrained` dispatches it. On two L4s, for four `device_map` / `max_memory` settings: the same map, every one of 291 parameters on the same device with the same bits, and the same greedy generation as `from_pretrained` ([torch_multi_gpu](results/cuda-l4x2/Llama-3.1-8B-Instruct/torch_multi_gpu.md)). The loader also ends as `from_pretrained` ends: the checkpoint's generation config, and the Hub kernels transformers 5.25 turns on by default.

`load(..., packed=True)` keeps the weights packed on the GPU instead. Every linear layer and the embedding table hold the R4 layout (about 12 bits a weight), and a layer rebuilds its weight as BF16 in a scratch buffer just before PyTorch's own product reads it (`binade.torch.packed`; `convert(model)` does the same to a model that is already loaded). The outputs are still the stock model's: for Llama 3.1 8B the logits of 49 of 49 passes hash the same as `from_pretrained`'s at batches of 1, 8, 32 and 128, on an RTX PRO 6000 and on an L4. The model holds 13.2 GB where BF16 holds 16.1 (12.1 GB of packed weights and a scratch buffer the size of the largest one). It pays for that in speed. Every pass writes all 15 GB of BF16 weights again before it reads them, 18.5 ms on the RTX PRO 6000 whatever the batch, so single-token steps run at 0.47 to 0.51 times the stock model's speed for 1 to 128 rows (0.37 to 0.43 on the L4), and a pass comes near the stock model's time only when it carries thousands of rows (0.94 for a prompt pass of 8,192 rows). DFloat11, which also rebuilds before each pass, runs at 0.37 to 0.45 in the same environment and holds 12.0 GB. So in PyTorch the pack can fit a model where BF16 does not fit, at about half the decoding speed; it does not make one faster ([torch_packed](results/cuda/Llama-3.1-8B-Instruct/torch_packed.md), [against DFloat11](results/cuda/Llama-3.1-8B-Instruct/torch_packed_dfloat11.md), [on the L4](results/cuda-l4/Llama-3.1-8B-Instruct/torch_packed.md)).

Or serve it over mlx-lm's OpenAI-compatible HTTP API, for any chat client:

```
binade serve --model Binade/gemma-4-12B-it --port 8080
```

`binade serve` takes every `mlx_lm.server` option; a stock (unpacked) model name loads as mlx-lm would, so one server can switch between the two.

### Faster on a Mac: the pack verifies a draft of itself

Speculative decoding needs a fast draft model with the same tokenizer. The pack supplies one from its own weights, quantized to 4-bit at load, so nothing else is downloaded; the exact model then checks the draft's tokens a few at a time in one pass over its weights. Greedy output is the exact model's output; the draft only sets the pace.

```python
from binade.mlx.draft import load
from mlx_lm import generate

model, draft, tokenizer = load("Binade/gemma-4-12B-it")
print(generate(model, tokenizer, prompt, max_tokens=200, draft_model=draft, num_draft_tokens=4))
```

```
binade serve --model Binade/gemma-4-12B-it --draft-model self --num-draft-tokens 4
```

Up to four draft tokens keep every verify pass on the wide kernel (`results/*/self_draft.md`). Resident memory grows by about 4.5 bits per weight for the draft, still below BF16's 16. mlx-lm's speculative loop needs a trimmable cache, so models with linear-attention layers (Qwen3.5's `ArraysCache`) decode without a draft; MoE experts are not drafted yet.

## Verify and reproduce

- `scripts/roundtrip_test.py`: every tensor of a packed model against the original, bit for bit.
- `scripts/generate_check.py`: greedy decoding against the BF16 model (`--reference streamed` for models that do not fit).
- `scripts/exactness_scale.py`: logits at 16,352 positions and 32 generations against BF16 (resident or streamed), optionally with the fused kernels forced.
- `scripts/decode_speed.py`, `scripts/torch_bench.py` (PyTorch BF16 and DFloat11 on the same prompt), `scripts/self_draft_bench.py`, `scripts/matvec_bench.py`, `scripts/prefill_bench.py`, `scripts/prompt_speed.py`, `scripts/cuda_gemm_bench.py`: speed.
- `scripts/cuda_exact_finite.py`: the CUDA runtime against MLX's BF16 product on data where every output shows the order of the sum; `scripts/torch_order_*.py`, `scripts/linear_chain_time.py`: which order PyTorch's BF16 linear layer sums in and how fast ([results/cuda/torch_order.md](results/cuda/torch_order.md)).
- `scripts/torch_load_bench.py`: `binade.torch.load` against `from_pretrained` on the source checkpoint (tensors, generation, load time).
- `scripts/torch_multi_gpu.py`: `binade.torch.load(device_map=...)` against `from_pretrained(device_map=...)` on several GPUs (the map, every parameter's device and bits, generation).
- `scripts/torch_packed_bench.py`: `binade.torch.load(packed=True)` against the stock model and DFloat11 at several batch sizes (speed, memory, the logits' hashes); `tests/test_torch_packed.py` compares the decode kernel with an array decoder on the GPU.
- `scripts/stream_pack.py`: pack a Hub checkpoint too large to hold twice, one shard at a time, each decoded again and compared with the SHA-256 the Hub lists for the source file; `scripts/restore_check.py`: restore shards on this machine's GPUs and compare `sha256sum` with the Hub's; `scripts/storage_summary.py`: the results page of such a pack from its own records; `scripts/repack_check.py`: a pack made again from the same source against the pack it replaces (every tensor byte for byte, each restored file with the SHA-256 the Hub lists for the source's), the record on which `scripts/hf_publish.py` replaces a pack made before 0.1.4 with one that restores byte for byte.
- `scripts/pipeline_check.py`: a model in stages on several GPUs against BF16 (in one process, or itself in stages when it does not fit one GPU): logits at every position, generations, memory per stage, speed. `scripts/ergo_port_check.py`: the MLX definition of Amazon Ergo against transformers' on random checkpoints; `scripts/ergo_layers_check.py`: the first layers of real Ergo and its last stage, the pack against BF16, one stage on the GPU at a time. `scripts/prompt_lengths.py`: the seconds a prompt pass takes at a prompt length seen for the first time and again. `scripts/step_reproducibility.py`: whether a model's passes give the same bits in every run (on CUDA, with cuDNN's attention or MLX's own). `tests/test_plan.py`: what `binade plan` computes from headers against what a loaded stage holds.
- `scripts/fit_probe.py`: which variants load on a GPU; `scripts/reference_check.py`: MLX against the reference implementation.
- `scripts/histogram.py`, `scripts/mutual_info.py`, `scripts/iid_model.py`, `scripts/entropy_floor.py`, `scripts/compare.py`, `scripts/exponent_patch.py`: the exponent statistics and how far the file sits from the entropy floor.
- `pytest`: unit and kernel tests, including order-sensitive data that exposes any change in summation order.

Result files record the commit of the development repository that produced them; that history is not published. Early result files use the project's working name, `xp`.

## Limitations

- **Tied to MLX's internals.** Exactness relies on MLX 0.32.2's kernels and dispatch rules. A different MLX version or GPU generation can change the summation order, and the tests would catch it. MLX 0.33.0 on an M4 Max changed one thing the tests cover, the rounding of a one-row product with a bias ([0.32.2](results/kernel/addmm_rounding_mlx-0.32.2.md), [0.33.0](results/kernel/addmm_rounding_mlx-0.33.0.md)); with the kernel following it the suite passes on both. On an RTX PRO 6000 MLX 0.33.0 changed nothing the tests cover: the suite passes under it as under 0.32.2 (309 tests run there), a product with a bias gives the same bits under both ([0.32.2](results/cuda/addmm_rounding_mlx-0.32.2.md), [0.33.0](results/cuda/addmm_rounding_mlx-0.33.0.md)), and Llama 3.1 8B's logits are BF16's at 16,352 of 16,352 positions, with 32 of 32 generations identical ([exactness_scale](results/cuda/mlx-0.33.0/Llama-3.1-8B-Instruct/exactness_scale.md)). The pin is still 0.32.2: every other result here was measured under it. The fused GEMM is enabled only on M3 and M4 GPUs.
- **Validated models.** Gemma 4 12B, E2B, E4B and 26B-A4B, Llama 3.1 8B, Llama 3.2 3B, Qwen3.5 4B and 9B: bit-identical to BF16 at every one of 16,352 WikiText-2 positions per model, and in greedy generation (`results/*/exactness_scale.md`). Gemma 4 31B the same on NVIDIA (`results/cuda/gemma-4-31B-it/exactness_scale.md`).
- **Layers with a bias.** A packed linear layer that has a bias (the attention projections of Qwen2 and Qwen2.5) adds it inside the fused kernels on a Mac, rounded as MLX's `addmm` rounds it: before the sum is rounded to BF16 for several input rows, and for one row after it on MLX 0.32 and before it on MLX 0.33 (the kernel follows the installed MLX; `scripts/addmm_rounding.py`). On NVIDIA such a layer's weight is rebuilt as BF16 for each product, which gives the same bits and is slow. Before 0.2.0 the fast runtime left the bias out and such a model's logits were wrong; the text models of the packs on the Hub have no such layer. A stack of expert matrices with a bias is refused at load.
- **Vision and audio.** Their weights are packed in the file (and restored by `binade unpack`), but the runtime loads the text model through mlx-lm, so it serves text.
- **Prompt processing.** Prefill at 32 to 128 prompt rows runs at 0.77 to 0.90x BF16. On long prompts, a model without memory headroom for rebuilding weights runs the fused GEMM at 0.75x the speed of MLX's.
- **Quantization is faster.** Lossy 8-bit quantization is faster and smaller; Binade's case is exactness.
- **Speculative decoding and ties.** With a draft, the exact model checks several tokens in one multi-row pass, and MLX sums a multi-row product in a different order than a single-row one. Both are exact BF16 arithmetic, but a near-tie between two tokens can resolve differently, so speculative greedy output can differ from sequential greedy output at a few positions. The pack behaves exactly as BF16 does in both modes: `results/*/self_draft.md` compares the pack against BF16 with the same draft, token for token, and reports speculative against sequential separately.
- **CUDA.** Decoding runs at 1.01 to 1.20x BF16 (the MoE model, bound by the CPU, at 1.01x); prompts take longer (1.3x BF16's time to the first token after 40 tokens on the RTX PRO 6000). The fused prompt kernels cover dense products up to 128 rows and every expert product, on the RTX PRO 6000, L4 and A100; longer dense prompts, and dense prompts on other GPUs, rebuild BF16 weights for cuBLAS. The runtime is MLX's CUDA backend, not PyTorch: PyTorch's BF16 linear layer sums in a different order ([pytorch](results/cuda/pytorch.md)), so a PyTorch runtime needs its own exact path.
- **CUDA: no speculative decoding yet.** MLX's CUDA backend pays a setup cost on a multi-row pass each time the cache length is new, so the self-draft loses to sequential decoding there (0.76x BF16 in fresh processes, [self_draft](results/cuda/Llama-3.1-8B-Instruct/self_draft.md)); it is a Mac feature for now. Single-token steps on that backend are also not always reproducible run to run, for BF16 as for the pack, so exactness there is checked on the logits of prompt passes for the same inputs (`scripts/exactness_scale.py`). The cause found so far is attention, which MLX runs through cuDNN: on real Ergo's first layer the stock BF16 stage, run eight times on one window, gave two results at 3 of its 32 steps, one BF16 value of the attention output one unit in the last place apart. With `MLX_CUDA_USE_CUDNN_SDPA=0`, MLX's own attention kernels, the eight runs agreed at every step, and the pack's steps are BF16's bit for bit (Ergo, above). `scripts/step_reproducibility.py` measures this for a model. On a whole model the differences carry from layer to layer and from step to step: on Llama 3.1 8B on an RTX PRO 6000, two runs of the same 33 single-token passes gave different logits at 28 of them under cuDNN's attention (26 for stock BF16, by up to 0.3 where a pass's logits have a standard deviation of 2.25) and at none with MLX's own ([cuDNN](results/cuda/Llama-3.1-8B-Instruct/batched_path.md), [MLX's](results/cuda/Llama-3.1-8B-Instruct/batched_path_mlx_attention.md)). mlx-lm's batched path is a second source, with either attention: its batch generator, which a server takes for a request that carries no seed, gives attention a mask array on every pass, and on this backend attention for one query does not round with a mask as it does without one (both are within rounding of the product in float64). On Llama 3.1 8B all 33 passes then differ from the one-at-a-time path's, by up to 0.35 for BF16 and for the pack alike, with the same top token in all 33 ([BF16](results/cuda/Llama-3.1-8B-Instruct/batched_path_bf16_mlx_attention.md), [the pack](results/cuda/Llama-3.1-8B-Instruct/batched_path_mlx_attention.md)); on Qwen3.5 9B the two paths give the same bits ([batched_path](results/cuda/Qwen3.5-9B/batched_path_mlx_attention.md)). On a Mac the two paths gave the same bits (Llama 3.2 3B). `scripts/batched_path_check.py` measures it.
- **Several GPUs.** Requests are served one at a time and without a draft model, so on CUDA a server in stages answers as a one-process server answers a request that carries a seed, which mlx-lm also serves one at a time, and not always as it answers one without (mlx-lm's batched path, above); a stage process serves one pipeline and exits with it; stages talk in pickles, for a network you control. Each stage compiles its prompt kernels at the first prompt of each class of length (10 to 46 s on L4s, above). A stage holds whole layers, so a GPU is saved only where the layers are small against the GPU: Gemma 4 31B takes three L4s either way, and Ergo one expert layer per 48 GB GPU either way. Ergo as a whole has run one stage at a time on one GPU, not on its 22 at once (above).
- **PyTorch.** The kernels that compute from the packed layout exist for MLX only. In PyTorch a packed model rebuilds each weight as BF16 before the product that uses it, which keeps the stock model's bits and costs about half the decoding speed (0.47 to 0.51x on the RTX PRO 6000, 0.37 to 0.43x on the L4, batches of 1 to 128); expert stacks (`gate_up_proj`, `down_proj`) are not packed there yet, so a mixture-of-experts model saves little.

## Related work

Binade codes the same exponent redundancy as:
- DFloat11 (Huffman, arXiv 2504.11651; measured side by side in [results/cuda/pytorch.md](results/cuda/pytorch.md));
- ZipServ (fixed-width exponent windows fused into GEMM, arXiv 2603.17435);
- Unweight (per-tensor palettes, Cloudflare);
- ENEC (frequency ranks, arXiv 2604.03298);
- NeuZip (arXiv 2410.20650) and ZipNN (arXiv 2411.05239).

We found no public implementation of lossless compressed inference on Metal.

## Paper

[paper/binade.pdf](paper/binade.pdf): the exponent statistics behind the format, the exactness argument, and the evaluation on Apple Silicon and NVIDIA GPUs. The LaTeX source is in `paper/latex`; `paper/latex/make_assets.py` generates its tables and figures from `results/`.

## License

Apache-2.0 ([LICENSE](LICENSE)). Model weights keep their own licenses.
