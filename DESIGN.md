# Binade design

How Binade stores BF16 weights, how the formats were chosen, and how the runtime reproduces the reference model's outputs bit for bit. Result files under `results/` hold the measurements referred to here.

## 1. BF16 layout

A BF16 weight is bit 15 sign, bits 14..7 exponent, bits 6..0 mantissa. Binade splits it into a raw byte, stored verbatim, and the exponent, which is compressed:

```
raw = ((w >> 8) & 0x80) | (w & 0x7F)    # uint8: sign in bit 7, mantissa in bits 6..0
exp = (w >> 7) & 0xFF                    # uint8
w   = (raw & 0x80) << 8 | exp << 7 | (raw & 0x7F)
```

Every BF16 bit pattern, including NaN, infinities, zeros and subnormals, round-trips (`tests/test_bf16.py`). Only linear and embedding weights are packed; everything else stays BF16.

## 2. Tiles

A linear weight is `[N, K]` (output rows, reduction dimension K), row-major. A tile is T contiguous weights along K within one row. Binade uses T = 128, the best T for almost every coding studied (`results/*/summary.md`). A row's last tile may be partial when K is not a multiple of 128. Fused expert stacks `[E, N, K]` are treated as `[E * N, K]`.

## 3. Per-tile palette encodings (the starting hypothesis)

The initial design gave every tile its own palette: `k_t` distinct exponents, a palette of up to `2^b_t` of them, and `b_t`-bit indices, with three ways to handle tiles whose exponents do not fit:

- **bump**: `b_t = ceil(log2 k_t)`, verbatim if `k_t > 16`;
- **escape**: `b_t` in 1..4, the top `2^b_t - 1` exponents in the palette, the last code escaping to a byte in a side stream;
- **verbatim**: 8-bit exponents.

"Best-of" picks the cheapest per tile. A v0 file layout stored a zero-padded `[ntiles, 16]` palette per tensor (reported as "v0 padded palette"). This design pays off only if exponents cluster along K, which section 5 tests.

## 4. Bit accounting

Bits per weight count everything a file stores for a weight: the 8-bit raw byte, index bits, palette or table bytes, per-tile meta bytes, escaped bytes and any offsets, divided by the number of weights. Baselines are computed by the same scanner on the same tensors:

- per-block Huffman over exponents (the granularity of DFloat11);
- a 7-exponent window with 3-bit codes and outliers stored as BF16 (the ZipServ layout);
- a 16-exponent palette with fixed 4-bit indices (Unweight's 4-bit mode).

These are our accounting of each layout, not the other systems' reported numbers.

## 5. Locality test

For every linear tensor the scanner computes each encoding's cost on the real exponents and after shuffling them within the tensor, which keeps the distribution and destroys any locality. The difference is the locality gain. A row-shuffled control shuffles within each row. Decision bands, fixed before measuring:

- gain of at least 0.7 bits per weight: per-tile palettes are worth building;
- 0.2 to 0.7: a speed story at about 11.5 bits, smaller formats exist;
- below 0.2: stop, and model a Rice-style code over frequency ranks before anything else.

All four models measured (Gemma 4 12B and E4B, Llama-3.1-8B, Qwen3.5-9B) land below 0.2: 0.011 to 0.027 bits per weight (`results/comparison.md`). An iid Gaussian model predicts this (`results/iid_model.md`), and the mutual information between an exponent and its row or column index bounds what any reordering could gain (`results/*/mutual_info.md`).

## 6. Format 1: per-tensor ranks, fixed width with escapes

One table per tensor lists its exponents by descending frequency (rank 0 is the most common). Each weight stores its rank. Per tile, a width `b` in 0..8 and a mode:

- **fixed**: every weight stores its rank in b bits, b = bit length of the tile's largest rank;
- **escape** (b in 1..4): ranks below `2^b - 1` are stored directly; code `2^b - 1` escapes to the exponent byte in `.esc`.

The packer takes the cheaper per tile.

| name | dtype | shape | content |
|---|---|---|---|
| `{name}.raw` | uint8 | `[N, K]` | sign + mantissa |
| `{name}.table` | uint8 | `[256]` | exponent at each frequency rank, zero padded |
| `{name}.meta` | uint8 | `[ntiles]` | bits 0..3 = b, bit 4 = escape mode |
| `{name}.idx` | uint32 | `[4 * sum_t b_t]` | 128 b-bit codes per tile, LSB first within little-endian words; tile t is exactly 4 b_t words |
| `{name}.esc` | uint8 | `[n_escapes]` | escaped exponents, tile order |

No offsets are stored: tile t starts at word 4 x (sum of b over earlier tiles), and its escapes after the escape codes of earlier tiles. `quantization_config.version` is "1". Cost: 11.265 to 11.292 bits per weight on the four models.

## 7. Format 2: Rice over the same ranks (default)

Same tiles, table and raw bytes. Each tile's ranks are Rice coded with a parameter k in 0..3 chosen per tile, q = rank >> k:

- a low plane of `n k` bits (weight i's low bits at `i k`), n being the tile's weight count (the last tile of a row codes only its real weights);
- unary planes j = 0 .. qmax - 1, each holding one bit for every weight whose q is at least j, in weight order: 1 if q > j. A weight with q = qmax has no closing 0.

A tile costs `n k + sum(min(q + 1, qmax))` bits. Rows start on a 32-bit word, so rows decode independently.

| name | dtype | shape | content |
|---|---|---|---|
| `{name}.raw` | uint8 | `[N, K]` | sign + mantissa |
| `{name}.table` | uint8 | `[256]` | as format 1 |
| `{name}.meta` | uint8 | `[ntiles]` | k in bits 0..1, qmax in bits 2..7 (at most 63; k >= 2 always meets that) |
| `{name}.bits` | uint32 | `[words]` | tile streams, LSB first within little-endian words, rows word aligned |
| `{name}.roff` | uint32 | `[rows]` | first word of each row |

Plane j's length is the number of weights still alive after plane j - 1, so a row's tiles decode in order. The decoder reports where each row ends and rejects a stream that does not end where the next row starts. `quantization_config.version` is "2". Cost: 10.746 bits per weight on Gemma 4 12B and 10.747 on 26B-A4B, a Gemma 4 12B checkpoint of 16.10 GB against 23.92 GB in BF16 (`results/gemma-4-12B-it/roundtrip_v2.md`).

Rice's plane-by-plane decode depends on data loaded in the previous plane, which is slow inside a matrix-vector kernel (section 9). Format 2 is therefore a file format only: at load, a GPU kernel decodes it (one SIMD group or warp per row, one prefix sum per plane) into the R4 runtime layout.

## 8. R4 runtime layout

Both file formats are transcoded at load into R4:

- every weight's rank in 4 bits, four per lane in one uint16, in the lane order of the matvec kernel (lane i owns weights 4i..4i+3 of each 128-weight tile);
- code 15 escapes: the exponent comes from a per-tensor escape stream (0.026% of Gemma 4 12B weights, in 3.1% of tiles);
- a flag per tile that has escapes, and each row's first escape.

R4 takes 12.07 bits per weight in memory (`results/gemma-4-12B-it/layout_stats.md`). Its addresses are all known in advance except an escape's, so a kernel can prefetch tiles ahead.

## 9. Kernels and exactness

The runtime does not only restore the weights exactly; its outputs are bit-identical to the framework's own BF16 kernels for the same inputs. Each kernel reproduces the floating-point summation order of the MLX kernel it replaces:

- **Batch-1 matvec (Metal `gemv`)**: one SIMD group per output row, lane i accumulating weights 4i..4i+3 of every 128-weight block in float, K in order, then a shuffle-down reduction. A partial last block adds 0 x 0 on idle lanes as MLX's tail does. MLX uses this layout for 64 < K < 16 N; elsewhere the runtime rebuilds the BF16 weight and calls MLX.
- **Two to five rows (Metal `gemv_wide`, one pass)**: on M3 and M4 GPUs MLX streams the weight once for up to five input vectors before it considers gemv or a GEMM, for any K (a multiple of 4) and N. Lane ownership is gemv's, but the sum is grouped: eight 128-weight tiles at a time, each tile's four-term `dot` summed from zero into a group total that is then added to the row's result; tiles after the last whole group of eight and a partial last tile add straight to the result, and lanes past K add nothing. The R4 wide kernel reproduces this, so speculative decoding's verify pass (k + 1 rows) and batches of up to five sequences cost about one weight stream and need no BF16 rebuild. The input rows, not the weights, are its bandwidth problem: each weight row reads all of x (6.6 times the row's R4 bytes at five rows), and read per simdgroup from cache that traffic held the kernel at BF16's pace. It therefore stages each group's slice of x (M x 1024 values) in threadgroup memory once for the threadgroup's rows, double-buffered with the next slice loaded a group ahead and one barrier per group; rows past N compute on a clamped row and skip the store so every thread reaches every barrier. Six to fifteen rows run MLX's two- and three-pass layout with 16 lanes per row, which the runtime does not mirror yet (it rebuilds BF16 there).
- **Expert gather (Metal `gemv_gather`)**: the same per-row order, one matvec per (token, expert) slot. mlx-lm's MoE uses it for every decode step.
- **GEMM (Metal steel GEMM and sorted `gather_mm`)**: MLX accumulates each output in float `simdgroup_multiply_accumulate` steps of 8 along K, in order, whatever its tile sizes, when K is a multiple of its K block and no split-K applies. The R4 GEMM runs the same steps, so its tiling is free: in a 64 x 64 threadgroup tile, four SIMD groups each own 32 x 32 outputs, and K is staged in chunks of 32 while two threads per weight row decode it (smaller tiles for short inputs, `r4.gemm_tile`).
- **CUDA (MLX's CUDA backend)**: `gemv_impl` runs one warp per row, thread t owning n consecutive weights of every block of 32 n (n = 4, 2 or 1 by K), then `cooperative_groups::reduce`. The CUDA kernels mirror it and call the same reduce. How the weights reach the warp is free, and on an RTX PRO 6000 it decides the speed: a warp waits for every global load it issues, and the memory system serves requests per 128-byte line, so a decode step's pace follows load instructions and lines touched, not bytes or arithmetic (removing the tensor-core steps, the shuffles, the table lookups or the escape path from the few-row kernel changed nothing; neither did loading further ahead into registers). The matvec therefore copies each tile's 128 raw bytes and 32 code words with `cp.async`, two tiles ahead, into a small shared ring (one whole line and one half line per tile, the two misses overlapping), reads its inputs in one load and keeps the 16 exponents a code can name in two registers; the few-row GEMM (up to 8 rows) reads its inputs in place and stages weights the same way in units of 256 per row, four rows' whole lines per copy instruction (`cuda_kernels.MV_STAGES`, `REGS_WSTAGE`). Llama 3.1 8B greedy decode: 96.5 to 103.5 tok/s (BF16 89.8); a 4-row product on 4096 x 4096 in a batch: 42.7 to 28.2 us (cuBLAS BF16 28.6). In a dependent chain, as a model runs them, a single few-row product is still bound by its one warp per 8 weight rows decoding in series (67 us against cuBLAS's 35 on 4096 x 4096): decoding in parallel warps ahead of an in-order accumulate is the open design.
- **Multi-row products on CUDA (cuBLASLt, closed)**: without split-K each output is tensor-core `mma.sync m16n8k16` steps along K, in order, from zero, then one rounding to BF16. With split-K into S partitions, partitions are ceil(K / S) rounded up to a multiple of 64; each is summed the same way and its partial rounded to BF16 (`OUTPUT_TYPE`) or kept in float32 (`COMPUTE_TYPE`), and partials are added in float32 in partition order; with `INPLACE`, partition s adds its float32 sum to the BF16 output so far and rounds again. One algorithm (cuBLASLt's 31, on the A100 and L4) sums each output in two accumulators over alternating 32-wide slices of K, added at the end. `binade/mlx/cublas_plan.py` asks cuBLASLt which algorithm, split and reduction it picks for MLX's descriptors; the fused R4 GEMMs follow that plan for up to 128 rows when the algorithm is one verified on that GPU (`ALGO_SLICES`: RTX PRO 6000, L4, A100), and the runtime rebuilds BF16 for cuBLAS otherwise. MoE prompts mirror MLX's CUTLASS grouped GEMM (per expert, in-order m16n8k16 steps, no split-K).

For multi-row inputs (prompts), the runtime picks per call, every path exact:

- the fused R4 GEMM for up to 128 rows, or whenever a BF16 rebuild would crowd GPU memory;
- otherwise the weight rebuilt in BF16 and MLX's own matmul.

The dispatch conditions follow MLX 0.32.2 (`mlx/backend/metal/matmul.cpp`, `mlx/backend/cuda/gemms/gemv.cu`). Exactness is specific to that version and GPU generation, and the tests check it. Random test data cannot confirm a summation order, because float differences rarely survive rounding to BF16. The tests therefore also use rows of 2^25, ones that vanish against it, and -2^25, whose result depends on the order of the sum (`tests/test_r4_moe.py`).

## 10. Packer, unpack and runtimes

- `binade pack` streams a BF16 safetensors model one tensor at a time and writes packed tensors next to copied config and tokenizer files. `quantization_config.quant_method` is "binade", because mlx-lm reads that key.
- `binade unpack` rebuilds the BF16 checkpoint. `scripts/roundtrip_test.py` checks every tensor bit for bit.
- **Byte-identical files.** A safetensors file is an 8-byte length, a JSON header (padded as its writer chose) and the tensors' bytes back to back. The packer keeps what the tensors do not determine: each packed shard's `__metadata__` holds `binade_source_header` (the source header's bytes, zlib then base64) and `binade_source_sha256` (the source file's SHA-256, hashed from the bytes as they are packed), and the pack keeps the source's `model.safetensors.index.json` as `binade_source_index.json`. Unpack writes length, header and tensors in the stored order, hashes as it writes, and refuses a file whose hash differs, so the restored files have the hashes their publisher's files have. A source file with gaps between tensors gets no stored header and comes back tensor for tensor. Files are independent, so unpack decodes several at a time in separate processes, one NVIDIA GPU per process in turn, and each chunk of rows reads only its own words of the Rice stream (rows start on word boundaries, `roff`).
- **Checkpoints larger than the disk.** `pack_shard` packs one file and `finish_pack` writes the index and report, so `scripts/stream_pack.py` packs a Hub checkpoint shard by shard: download, pack, decode again, compare with the SHA-256 the Hub lists for the source file, delete the source shard. `binade unpack --stream` restores a Hub pack the same way round. Both go on where they stopped: the packer from a marker per finished shard, unpack from the restored files themselves (a file gets its name only once its hash matched) or, checking, from its report.
- The slow runtime (`binade/mlx/slow_linear.py`, format 1 only) rebuilds each weight with MLX array operations for every call. It is the kernel-free reference.
- The R4 runtime (`binade/mlx/r4.py`) is the fast path: `binade.mlx.r4.load(path)` returns an mlx-lm model and tokenizer.
- **Self-draft** (`binade.mlx.draft`): speculative decoding needs a fast proposer with the same tokenizer; the pack supplies one from itself. At load, every R4 weight is rebuilt and quantized to 4-bit affine (group 64, mlx's `QuantizedLinear` / `QuantizedEmbedding`), norms and small tensors are shared, and gather-only tables are the same `RiceEmbedding` object. mlx-lm's `speculative_generate_step` then lets the draft propose k tokens and the exact model check them in one wide-kernel pass; greedy output is the exact model's output, so the lossy draft sets the pace and never the answer. Nothing extra is downloaded; resident memory grows by about 4.5 bits per weight. `binade serve --draft-model self` and `scripts/self_draft_bench.py` use it; `results/*/self_draft.md` hold the numbers.
- A gather-only table (Gemma 4 E-models' `embed_tokens_per_layer`, the `ple` class and the E4B's largest tensor) never enters a matmul, so the R4 runtime keeps a format 2 table in its Rice coding in memory (`r4.RiceEmbedding`, about 10.7 bits per weight resident) and runs the Rice decode kernel on just the rows a lookup asks for, lazily. Format 1 tables take the R4 layout like any embedding.
- The loader wraps mlx-lm's model class rather than patching it. It runs the model's own `sanitize` on placeholders to find which module each packed weight belongs to, and drops checkpoint tensors that have no model parameter (recorded in the result files).

## 11. Several GPUs: stages

A model larger than one GPU is cut into runs of consecutive layers, one run per GPU (`binade/mlx/pipeline.py`, `binade/mlx/stage.py`). The logits stay the one-GPU model's bit for bit, and so BF16's.

- **A stage is a process that sees one GPU.** MLX's CUDA backend computes on one device, so each stage is its own process and `CUDA_VISIBLE_DEVICES` names its GPU while it starts. A stage loads the model lazily, as the one-GPU runtime does, and transcodes only its own layers into R4; the arrays of the other layers are never read from disk.
- **The model's own forward pass, with portals.** A stage does not reimplement the model. It calls the model's `__call__` with stand-ins where the layers it does not hold were: a layer before the stage's first returns the hidden state the previous stage sent in place of whatever it was given, and the layer after its last ends the pass and hands over the hidden state that reached it. Masks, positions, caches, the scaling of the embedding, the final norm and the head are the model's code, and every layer runs the kernels and the summation order it runs in one process, on the same inputs. A model reads its masks from the caches of particular layers, so the cache of a layer held elsewhere is advanced with keys of width zero and still counts the tokens. The first stage holds the token embedding, the last one the norm and the head (and the embedding again when the head is tied to it).
- **Bits on the wire.** A hidden state crosses as its bytes, dtype and shape; nothing is converted on the way. It is hidden_size values per token (32 KB a token for Ergo in float32), small against a stage's work.
- **The pipeline** is the object mlx-lm drives: it sends each stage its input and takes its output, in order. With `last_only` the last stage runs the norm and the head on the last position alone, the row generation reads. Prompt caches stay in the stages under a session id; mlx-lm holds a handle. A deep copy of the handle copies the keys and values in every stage (mlx-lm's server continues a cached conversation from a copy), and a handle that is collected is dropped in the stages before the pipeline's next message. `binade serve --stages` serves a pipeline over mlx-lm's HTTP server.
- **The cut** (`binade/mlx/plan.py`, `binade plan`). Each layer is weighed by what it holds on a GPU once loaded, from the headers of the weight files alone: the model is built as the loader builds it, with placeholders for its arrays, and each module is asked for its bytes. A packed matrix counts its R4 arrays (per row of K weights: K bytes of signs and mantissas, 64 bytes of codes and a flag per 128 weights, a 4-byte offset; its escapes are known only after decoding and are left out, 0.03% of a loaded stage on Llama 3.2 3B), a weight decoded once its decoded array, anything else its bytes. The cut minimizes the largest stage (the embedding counts with the first, the head with the last), and for a GPU size the plan is the fewest stages that fit. The same walk at two bytes a weight is the BF16 checkpoint, so one command says how many GPUs each needs. For a Hub repository the headers are fetched by range requests: Ergo's 1.5 TB pack is planned from 65 small requests. `bounds` sets the cut by hand.
- **Other machines.** `python -m binade.mlx.stage --port P` waits for a pipeline; `Pipeline(remotes=[(host, port), ...])` connects, names the model and the layers, and each machine loads them from its own files. With `partial` a machine holds only the shards of its layers: given a Hub repo id, a stage finds them in the model's index and downloads the ones its cache lacks, and it refuses to start when a parameter it runs is not in its files. Messages are pickles over `multiprocessing.connection` with a shared key: for machines and a network you control.
- **Kernels compile in every stage process.** `mx.fast.cuda_kernel` compiles a kernel for every set of template values (about 9 s for a fused GEMM). The number of input rows is therefore a kernel input, not a template value: as a template value it compiled each kernel of a model again for every prompt length (about 47 s a new length for Gemma 4 26B-A4B in two stages on L4s). What still compiles per prompt is one set of kernels for each class of length, since the tile and cuBLAS's plan change with the number of rows: on the same model the first prompt took 46 s, the first of 49 tokens 35 s, 50 and 64 tokens then 0.17 and 0.19 s, the first of 100 tokens 46 s (`scripts/prompt_lengths.py`, [prompt_lengths](results/cuda-l4x4/gemma-4-26B-A4B-it/prompt_lengths.md)). The decoding kernels compile in the pipeline's warm-up; compiling every prompt class at start is not built. MLX's kernel cache on disk (`/tmp/mlx`, or `MLX_PTX_CACHE_DIR`) does not help here: it holds the element-wise kernels MLX generates itself (32 of them after these runs), not those of `mx.fast.cuda_kernel`. On Qwen3.5 9B in one process on an RTX PRO 6000 it took the first prompt from 26 s (the cache empty) to 7 s, and a class of length cost the same either way: 4.6, 1.6, 6.9 and 4.8 s for the first prompts of 49, 64, 100 and 200 tokens with the cache filled, 4.6, 1.6, 7.0 and 4.8 s with it empty ([empty](results/cuda/Qwen3.5-9B/prompt_lengths_kernel_cache_first.md), [filled](results/cuda/Qwen3.5-9B/prompt_lengths_kernel_cache.md)).
- **BF16 in stages.** `reference=True` runs the stock checkpoint through the same stages, which is how a model too large for one GPU in BF16 is compared with its pack (`scripts/pipeline_check.py`; `scripts/ergo_layers_check.py` for a model too large for the machine, one stage in memory at a time).

**A model mlx-lm does not define: Amazon Ergo** (`binade/mlx/ergo.py`, a port of transformers' `ErgoForCausalLM`). The residual stream is float32 and each branch computes in BF16; norms run in float32; a learned gate scales each branch and its residual; attention has one projection for queries, keys and values, a 512-token window with rotary positions in most layers and the whole context without positions in every fourth; from layer 1 on, a sigmoid router picks 8 of 256 experts per token and a shared expert runs beside them, each expert's output through its own norm; the head multiplies BF16 operands and sums in float32. `scripts/ergo_port_check.py` compares the port with transformers on random checkpoints in Amazon's layout: in float32 every layer agrees to 1e-6 and the routers pick the same experts; in BF16 each layer, given the reference's input, is within one rounding step ([port_check](results/Ergo-bf16/port_check.md)). Three things the pack needed:

- **Matrices stored transposed.** Ergo's checkpoint stores the expert stacks and the shared experts as [in, out]. The pack keeps the file's layout, since unpack must give the file back byte for byte, and its rank tables are per stored row. At load, `r4.transcode` decodes the ranks and transposes them on the GPU, reads the raw bytes from the file and transposes them on the host, and uploads R4 rows of the transposed matrix once, so the GPU never holds two copies of a 16 GiB stack.
- **Expert stacks as mlx-lm's `SwitchLinear`.** The R4 expert kernels mirror the two paths `mx.gather_mm` takes (unsorted up to 63 slots, sorted from 64), so Ergo's experts are laid out as [experts, out, in] like Gemma 4's and take the same kernels.
- **A head that sums in float32.** Its weight is decoded once to float32 (`BinadeDense`): the product is then MLX's float32 matmul on both sides.

One Ergo layer is 17.47 billion weights: 32.55 GiB in BF16 and 24.55 GiB in R4 before its escapes. Stages hold whole layers, so the saving shows where one more layer fits: three per 80 GiB GPU instead of two (`binade plan Binade/Ergo-bf16 --gpu-gib 80`: 22 stages instead of 32 for the 64 layers), and none on 40 or 48 GB GPUs, which hold one layer either way.

**What the real weights showed.** The plan's 22 stages want 22 GPUs, which this project did not have, so the stages ran one at a time on one RTX PRO 6000 (96 GB), each in its own process and each handing its hidden states to the next: the pack in its 22 stages, BF16 in its 32 (`scripts/ergo_layers_check.py --fetch`, which keeps a few stages of the files on disk at a time; 2 windows, each a prompt of 256 tokens and 32 single-token steps). The logits of the whole model are bit-identical at 576 of 576 positions, and so are the hidden states at each of the 10 layers where the two cuts meet (after layers 7, 13, 19, 25, 31, 37, 43, 49, 55 and 61) ([whole_check](results/cuda/Ergo-bf16/whole_check.md)). A stage of three expert layers held 79.1 to 81.9 GB from the pack (82.0 to 85.1 at peak) where BF16's stage of two held 69.9 (70.7 at peak). The plan counts no escapes, and here they show: layers 59 to 61 held 76.3 GiB, 2.6 more than planned, which on an 80 GiB GPU is 0.3 GiB into the 4 the plan keeps free of weights, and the stage reached 79.3 GiB while it loaded. An 80 GB card is a tight fit for three of Ergo's last expert layers, and none was used. Loading the 22 stages took 3.41 hours against 1.37 for BF16's 32: the pack is decoded into the runtime layout as it loads. The stages have not run at once, so nothing measures the hops between GPUs, and no token has been generated from the model. Four limits of MLX's CUDA backend appeared on the way:

- **MLX's sorted expert product faults on a stack this large.** On the CUDA backend `mx.gather_mm(..., sorted_indices=True)`, the product a prompt's slots run, ends in an illegal memory access on a BF16 stack of Ergo's matrices: the whole stack is 16 GiB, a stack of 63 of its experts (4.2 GB) faults and one of 33 runs; the product for unsorted slots (a decode step) runs on the whole stack. So the stock BF16 model cannot process an Ergo prompt on this backend whatever the memory. The BF16 reference holds each stack in pieces of 16 experts and gives each piece the slots of its experts (`ergo.StoredTransposedSwitchLinear.in_pieces`): the same kernel on the same matrices, run by run. The R4 expert kernels index with 64-bit offsets and take the whole stack.
- **MLX's shape dimensions are 32-bit.** The R4 code words of one expert stack are exactly 2^31 uint16 values, one more than a dimension can be, so from that many on they stay [tiles, 32] instead of one row (`r4._code_words`). The kernels read them through a pointer either way.
- **MLX's CUDA memory is unified.** `nvidia-smi` counts a stage's weights once kernels have touched them: 2.9 GB right after a 36 GB stage loaded, 27.6 GB after a short run that reached only the experts its tokens were routed to. A stage's size is what MLX holds, not what `nvidia-smi` shows.
- **cuDNN's attention does not give one query the same bits every time.** MLX's CUDA backend runs scaled dot-product attention through cuDNN unless `MLX_CUDA_USE_CUDNN_SDPA=0`. The first six-layer comparison found 519 of 576 positions identical ([layers_check_cudnn_attention](results/cuda/Ergo-bf16/layers_check_cudnn_attention.md)). Layer by layer on the same inputs, no prompt position differed in any of the six layers and a few single-token steps did, different ones from run to run; the stock BF16 stage of layer 0, run eight times on one window in one process, gave two results at 3 of its 32 steps, and at those steps the first value that differed was one BF16 value of the attention output, one unit in the last place apart, on identical queries, keys and values. With MLX's own attention kernels the eight runs agreed at every step, single-token steps took the same time (5.6 against 5.7 ms for BF16's three-layer stage), and the comparison above is bit-identical at steps as at prompt positions. So a check of steps on CUDA sets that variable on both sides (`scripts/ergo_layers_check.py` does; `scripts/step_reproducibility.py` counts the passes of a model that come out differently from run to run). The runtime leaves MLX's default in place. On a whole model the differences carry on through the layers and the cache: on Llama 3.1 8B two runs of the same 33 single-token passes gave different logits at 28 (the pack) and 26 (BF16) of them, by up to 0.3 against a standard deviation of 2.25, and at none with MLX's own attention kernels; on Qwen3.5 9B no pass differed under either.
- **mlx-lm's batched path does not round as its one-at-a-time path does.** A server in stages gave another answer than the one-process server on the test model, the same one every time, under either attention, and so did the one-process server with stock BF16 weights when its request carried a seed. mlx-lm's server sends a request without a seed through its batch generator, whose caches (`BatchKVCache`) give attention a mask array on every pass; a request with a seed, and every request of a pipeline (its cache is a handle that cannot be merged into a batch), is served one at a time, on caches that give a single token no mask. On this backend `mx.fast.scaled_dot_product_attention` for one query takes another path with a mask array than without one: on random values half to three quarters of the BF16 outputs differ, both within rounding of the product in float64 (largest error over the largest value: 2 parts in a thousand without a mask and 3 to 7 with one in BF16, 1 part in ten million against 1 to 2 in float32). On Llama 3.1 8B with MLX's own attention kernels all 33 single-token passes under the batch generator's cache differ from the one-at-a-time cache's, by up to 0.35, for BF16 and the pack alike, with the same top token in all 33; given the one-at-a-time masks, the batch generator's cache gives the one-at-a-time bits (`scripts/batched_path_check.py`, [batched_path](results/cuda/Llama-3.1-8B-Instruct/batched_path_mlx_attention.md), [BF16](results/cuda/Llama-3.1-8B-Instruct/batched_path_bf16_mlx_attention.md)). Qwen3.5 9B gives the same bits on both paths, and so does Llama 3.2 3B on a Mac. So on CUDA a server in stages is compared with a one-process server through requests that carry a seed (`tests/test_serve.py`).

## 12. Lossy dial (reported, not implemented)

For each tile and m in 2..7 mantissa bits kept (round to nearest even, exponent exact), the scanner reports relative Frobenius and elementwise errors. It is the starting point for a lossy mode, not part of the formats.
