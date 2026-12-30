"""Where a model's layers go: the bytes each layer holds on a GPU once it is loaded, and the cut
into stages (binade.mlx.pipeline) that a GPU size allows.

    binade plan Binade/Ergo-bf16 --gpu-gib 80
    binade plan Binade/gemma-4-31B-it --stages 3

Nothing is read but the headers of the weight files; for a Hub repository whose weights are
not in the cache the headers alone are fetched, so a 1.5 TB pack is planned from a few
megabytes. The model is built as the loader builds it, with placeholders for its arrays
(loader.skeleton), and every module is asked what it holds on the GPU:

- a packed matrix, the runtime layout (R4): per row of K weights, K bytes of signs and
  mantissas, 64 bytes of 4-bit codes and one flag for every 128 weights, and a 4-byte offset.
  Its escapes (a byte for each weight whose exponent is not among the tensor's 15 most
  frequent) are known only once the tensor is decoded and are not counted: a loaded stage of
  Llama 3.2 3B or Gemma 4 26B-A4B holds within 0.05% of what is planned for it, and a stage
  of Amazon Ergo up to 2.6 GiB more (76.3 GiB for layers 59 to 61, planned at 73.7:
  results/cuda/Ergo-bf16/whole_check.md). --reserve-gib has to cover them;
- a table that only feeds lookups, its file coding; a packed weight that its module decodes
  once and keeps whole (Amazon Ergo's head, in float32), that array;
- anything else, its bytes in the dtype the model keeps it in.

The same walk with every packed matrix at two bytes a weight is the BF16 checkpoint in the
same stages, which is what the plan compares with.
"""

import argparse
import itertools
import math
import sys

from mlx.utils import tree_flatten
from mlx_lm.utils import load_config

from .. import st
from ..format import TILE
from ..pack import pack_meta
from .loader import skeleton
from .moe import BinadeSwitchGLU, BinadeSwitchLinear, holders
from .slow_linear import BinadeDense, BinadeEmbedding, BinadeLinear
from .stage import check_splittable, layers_prefix

GIB = 1 << 30


def r4_bytes(shape: tuple, transposed: bool = False) -> int:
    """Bytes of the R4 arrays of a packed weight of this shape on file, its escapes aside.
    transposed: the rows the kernels read run along the file's second-to-last axis."""
    K = shape[-2] if transposed else shape[-1]
    R = math.prod(shape) // K
    T = -(-K // TILE)
    return R * (K + 65 * T + 4) + 256


def _packed_bytes(m, bf16: bool) -> int:
    shape = tuple(m.weight["raw"].shape)
    if isinstance(m, BinadeDense):
        return math.prod(shape) * m._module.weight.dtype.size
    if bf16:
        return 2 * math.prod(shape)
    if isinstance(m, BinadeEmbedding) and m.gather_only and "bits" in m.weight:
        return sum(a.nbytes for a in m.weight.values())
    return r4_bytes(shape, getattr(m, "transposed", False))


def held(model, bf16: bool = False) -> list[tuple[str, int]]:
    """(parameter path, bytes on the GPU once loaded) for every weight of a model built by the
    loader and not yet converted. bf16: every packed matrix as the BF16 checkpoint holds it."""
    out, packed = [], []
    for path, m in model.named_modules():
        if isinstance(m, BinadeSwitchGLU):
            parts = [(f"{path}.{role}", h) for role, h in zip(("gate_up_proj", "down_proj"), holders(m))]
        elif isinstance(m, (BinadeLinear, BinadeEmbedding, BinadeSwitchLinear, BinadeDense)):
            parts = [(f"{path}.weight", m)]
        else:
            continue
        for key, h in parts:
            packed.append(key + ".")
            out.append((key, _packed_bytes(h, bf16)))
    packed = tuple(packed)
    return out + [(k, a.nbytes) for k, a in tree_flatten(model.parameters()) if not k.startswith(packed)]


def weigh(model, reference: bool = False, bf16: bool = False, revision: str | None = None, headers: tuple | None = None) -> tuple[list[int], int, int, dict]:
    """(bytes each layer holds on a GPU, bytes before the layers, bytes after them, config) for
    a Binade model or, with reference, a stock BF16 checkpoint: a directory or a Hub repo id.
    Before: the embeddings. After: the norm and the head, and the embedding again when the head
    is tied to it. bf16: a Binade model weighed as the checkpoint it was packed from. headers:
    what st.headers gave for the model, when the caller has it."""
    base, tensors = headers or st.headers(str(model), revision)
    config = load_config(base)
    m = skeleton(config, tensors, reference)
    prefix = layers_prefix(m) + "."
    items = held(m, bf16)
    tied = not any(".lm_head." in f".{k}" for k, _ in items)
    per, before, after = [0] * len(m.layers), 0, 0
    for k, size in items:
        if k.startswith(prefix):
            per[int(k[len(prefix) :].split(".", 1)[0])] += size
        elif "embed" in k:
            before += size
            after += size if tied else 0
        else:
            after += size
    return per, before, after, config


def sizes(bounds: list, per: list[int], before: int, after: int) -> list[int]:
    """Bytes of each stage of a cut."""
    return [sum(per[a:b]) + (before if k == 0 else 0) + (after if k == len(bounds) - 1 else 0) for k, (a, b) in enumerate(bounds)]


def split(per: list[int], before: int, after: int, stages: int) -> list[tuple[int, int]]:
    """Cut the layers into `stages` consecutive runs so that the largest stage (its layers,
    plus `before` in the first and `after` in the last) is as small as it can be."""
    n = len(per)
    if not 1 <= stages <= n:
        raise ValueError(f"{stages} stages for {n} layers")
    acc = list(itertools.accumulate(per, initial=0))

    def size(a, b, k):
        return acc[b] - acc[a] + (before if k == 0 else 0) + (after if k == stages - 1 else 0)

    # best[k][b]: the smallest possible largest stage when layers 0..b-1 fill stages 0..k
    best = [[None] * (n + 1) for _ in range(stages)]
    cut = [[0] * (n + 1) for _ in range(stages)]
    for b in range(1, n + 1):
        best[0][b] = size(0, b, 0)
    for k in range(1, stages):
        for b in range(k + 1, n + 1):
            for a in range(k, b):
                v = max(best[k - 1][a], size(a, b, k))
                if best[k][b] is None or v < best[k][b]:
                    best[k][b], cut[k][b] = v, a
    bounds, b = [], n
    for k in range(stages - 1, -1, -1):
        a = cut[k][b] if k else 0
        bounds.append((a, b))
        b = a
    return bounds[::-1]


def fit(per: list[int], before: int, after: int, budget: int) -> list[tuple[int, int]]:
    """The cut into the fewest stages of at most `budget` bytes each, the largest of them as
    small as that number of stages allows."""
    for stages in range(1, len(per) + 1):
        bounds = split(per, before, after, stages)
        if max(sizes(bounds, per, before, after)) <= budget:
            return bounds
    worst = max(sizes(split(per, before, after, len(per)), per, before, after))
    raise ValueError(f"one layer to a stage still needs {worst / GIB:.1f} GiB in a stage, over the {budget / GIB:.1f} GiB given")


def main() -> None:
    ap = argparse.ArgumentParser(prog="binade plan", description="The stages a model needs: how many GPUs of a size, and which layers on each. Reads file headers only.")
    ap.add_argument("model", help="a Binade model (directory or Hub repo id), or a BF16 checkpoint directory")
    ap.add_argument("--gpu-gib", type=float, help="memory of one GPU in GiB (nvidia-smi's MiB / 1024): the fewest stages that fit are planned")
    ap.add_argument("--reserve-gib", type=float, default=4.0, help="GiB of each GPU kept free of the weights the plan counts, for keys and values, activations, buffers and the packed matrices' escapes, which the plan cannot count (default 4)")
    ap.add_argument("--stages", type=int, help="plan this many stages instead, cut as evenly as the layers allow")
    ap.add_argument("--revision")
    args = ap.parse_args()
    if (args.gpu_gib is None) == (args.stages is None):
        sys.exit("binade plan: give --gpu-gib or --stages")
    headers = st.headers(args.model, args.revision)
    packed = pack_meta(headers[0]) is not None
    views = {"Binade": dict(bf16=False), "BF16": dict(bf16=True)} if packed else {"BF16": dict(reference=True)}
    weights = {name: weigh(args.model, headers=headers, **kw) for name, kw in views.items()}
    config = next(iter(weights.values()))[3]
    budget = int((args.gpu_gib - args.reserve_gib) * GIB) if args.gpu_gib else None
    plans = {}
    for name, (per, before, after, _) in weights.items():
        try:
            bounds = fit(per, before, after, budget) if budget else split(per, before, after, args.stages)
        except ValueError as e:
            bounds = None
            print(f"{name}: {e}")
        if bounds and len(bounds) > 1:
            check_splittable(config)
        plans[name] = bounds

    def g(x):
        return f"{x / GIB:.2f}"

    print(f"{args.model}: {len(next(iter(weights.values()))[0])} layers")
    for name, (per, before, after, _) in weights.items():
        print(f"  {name}: {g(sum(per) + before + after)} GiB on the GPUs: layers of {g(min(per))} to {g(max(per))} GiB, {g(before)} GiB before them, {g(after)} GiB after")
    if budget:
        print(f"GPUs of {args.gpu_gib:g} GiB, {args.reserve_gib:g} GiB of each kept free of weights:")
    for name, bounds in plans.items():
        if bounds:
            print(f"  {name}: {len(bounds)} stage{'s' if len(bounds) != 1 else ''}")
    for name, bounds in plans.items():
        if not bounds:
            continue
        per, before, after, _ = weights[name]
        print(f"\n{name}\nstage  layers      GiB")
        for k, ((a, b), size) in enumerate(zip(bounds, sizes(bounds, per, before, after))):
            print(f"{k:5d}  {f'{a}-{b - 1}':10s}  {g(size)}")
        print("--stage-bounds " + ",".join(f"{a}-{b}" for a, b in bounds))
    if packed:
        print("\nBinade's sizes leave out each packed matrix's escapes, which are known only once it is decoded: loaded, a stage has held up to 2.6 GiB more (Amazon Ergo, layers 59 to 61).")


if __name__ == "__main__":
    main()
