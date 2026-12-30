"""binade serve: mlx-lm's OpenAI-compatible HTTP server (mlx_lm.server) with Binade models on
the R4 runtime.

    binade serve --model Binade/gemma-4-12B-it [--port 8080] [any mlx_lm.server option]

A model path that is a Binade pack (a local directory or a Hub repo id, downloaded if needed)
loads through binade.mlx.r4.load; any other model loads as mlx-lm would, so one server can
switch between packed and stock models by name. Adapters are mlx-lm's and apply to stock
models; a Binade model given an adapter is refused (its modules are not nn.Linear).

    binade serve --model Binade/gemma-4-12B-it --draft-model self --num-draft-tokens 4

`--draft-model self` runs speculative decoding with the pack's self-draft (binade.mlx.draft:
its own weights quantized to 4-bit at load, nothing else downloaded), the pack verifying.
Any other draft model loads as usual. Up to 4 draft tokens keep every verify pass on the
wide kernel; more fall back to BF16 rebuilds per step. On MLX's CUDA backend a draft slows
decoding down today (a multi-row pass pays a setup cost for every new cache length there),
so the server warns and serves sequentially faster without one.

    binade serve --model Binade/gemma-4-31B-it --stages auto

A model larger than one GPU: `--stages` serves it from a pipeline of stages
(binade.mlx.pipeline), one process per GPU, each holding a run of consecutive layers in the
compressed layout; the answers are the one-GPU model's bit for bit. `--stages auto` is one
stage per GPU of this machine, `--stages N` is N of them, `--stage-bounds 0-20,20-41,41-60`
sets the cut by hand. Stages on other machines:

    python -m binade.mlx.stage --port 7001 --authkey-file key          # on each machine, per GPU
    binade serve --model Binade/Ergo-bf16 --stage-hosts a:7001,a:7002,b:7001 --stage-authkey-file key --stage-partial

`--stage-partial`: each machine holds only the files of its own layers (and this one the
config and the tokenizer), downloaded from the Hub where the cache lacks them. Without
`--stage-bounds` the layers are cut evenly over the stages by what each layer holds on a GPU,
read from the headers of the weight files (`binade plan` prints that cut, and the number of
GPUs of a given size a model needs). With stages, requests are served one at a time and
speculative decoding is off. On MLX's CUDA backend the answers are therefore those of a
one-process server for a request that carries a seed, which mlx-lm also serves one at a time:
its batched path, taken for a request without one, gives attention a mask array for a single
token, which does not round there as attention without a mask does, with stock BF16 weights
too (scripts/batched_path_check.py).
"""

import argparse
import logging
import sys

from mlx_lm.utils import load as load_stock

from .. import st
from ..pack import pack_meta

SELF = "self"
_last_pack = None  # (path, model, tokenizer) of the pack loaded last, the target of a self-draft
_stages = None  # with --stages and its companions: the arguments of binade.mlx.pipeline.load


def load(model_path, tokenizer_config=None, adapter_path=None, **kwargs):
    """mlx_lm.utils.load's signature: (model, tokenizer), Binade packs on the R4 runtime."""
    global _last_pack
    if str(model_path) == SELF:
        if _last_pack is None:
            raise ValueError("--draft-model self needs a Binade model loaded first")
        from .draft import build_draft

        path, model, tokenizer = _last_pack
        return build_draft(model, path), tokenizer
    try:
        # stages over partial directories: this machine holds the config and the tokenizer, and is not to download the model
        path = st.fetch_part(str(model_path)) if _stages and _stages.get("partial") else st.fetch(str(model_path))
    except FileNotFoundError:
        path = None
    if path is None or pack_meta(path) is None:
        return load_stock(model_path, tokenizer_config=tokenizer_config, adapter_path=adapter_path, **kwargs)
    if adapter_path is not None:
        raise ValueError(f"{model_path} is a Binade model; adapters are not supported on the R4 runtime")
    if _stages is not None:
        from .pipeline import load as load_stages

        # stages elsewhere, or over partial directories, get the model as it was named: each finds it in its own files
        return load_stages(str(model_path) if _stages.get("remotes") or _stages.get("partial") else path, tokenizer_config=tokenizer_config, log=logging.info, **_stages)
    from .r4 import load as load_r4

    model, tokenizer, _ = load_r4(path, tokenizer_config=tokenizer_config)
    _last_pack = (path, model, tokenizer)
    return model, tokenizer


def stage_options(argv: list) -> tuple[dict | None, list]:
    """The pipeline's arguments from the command line (None without any), and what is left of
    the command line for mlx_lm.server."""
    ap = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    ap.add_argument("--stages")
    ap.add_argument("--stage-bounds")
    ap.add_argument("--stage-hosts")
    ap.add_argument("--stage-authkey-file")
    ap.add_argument("--stage-partial", action="store_true")
    o, rest = ap.parse_known_args(argv)
    if not (o.stages or o.stage_bounds or o.stage_hosts):
        if o.stage_partial or o.stage_authkey_file:
            sys.exit("--stage-partial and --stage-authkey-file go with --stage-hosts or --stages")
        return None, rest
    if any(a == "--draft-model" or a.startswith("--draft-model=") for a in rest):
        sys.exit("--draft-model is not served in stages")
    kw = {}
    if o.stages and o.stages != "auto":
        if not o.stages.isdigit() or int(o.stages) < 1:
            sys.exit(f"--stages {o.stages}: a number of stages, or auto for one per GPU")
        kw["stages"] = int(o.stages)
    if o.stage_bounds:
        try:
            kw["bounds"] = [tuple(int(x) for x in piece.split("-")) for piece in o.stage_bounds.split(",")]
            assert all(len(b) == 2 for b in kw["bounds"])
        except (ValueError, AssertionError):
            sys.exit(f"--stage-bounds {o.stage_bounds}: first-end pairs of layers, as in 0-20,20-41,41-60")
    if o.stage_hosts:
        try:
            kw["remotes"] = [(h.rsplit(":", 1)[0], int(h.rsplit(":", 1)[1])) for h in o.stage_hosts.split(",")]
        except (ValueError, IndexError):
            sys.exit(f"--stage-hosts {o.stage_hosts}: host:port of each stage in order, as in a:7001,a:7002,b:7001")
        if o.stage_authkey_file:
            from pathlib import Path

            kw["authkey"] = Path(o.stage_authkey_file).read_bytes().strip()
    elif o.stage_authkey_file:
        sys.exit("--stage-authkey-file goes with --stage-hosts")
    if o.stage_partial:
        kw["partial"] = True
    return kw, rest


def main():
    global _stages
    _stages, sys.argv[1:] = stage_options(sys.argv[1:])
    import mlx_lm.server as server

    from .r4 import WIDE_MAX_ROWS

    argv = sys.argv[1:]
    for i, a in enumerate(argv):
        n = a.split("=", 1)[1] if a.startswith("--num-draft-tokens=") else argv[i + 1] if a == "--num-draft-tokens" and i + 1 < len(argv) else None
        if n is not None and n.isdigit() and int(n) > WIDE_MAX_ROWS - 1:
            logging.warning(f"--num-draft-tokens {n}: Binade's wide kernel verifies up to {WIDE_MAX_ROWS - 1} draft tokens per step; more rebuild BF16 weights every step")
    from .cuda_kernels import available as cuda_available

    if cuda_available() and any(a == "--draft-model" or a.startswith("--draft-model=") for a in argv):
        logging.warning("--draft-model on MLX's CUDA backend: multi-row verify passes pay a setup cost for every new cache length, so speculative decoding is slower than sequential decoding here")
    server.load = load
    server.main()
