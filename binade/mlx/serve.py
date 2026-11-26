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
"""

import logging
import sys

from mlx_lm.utils import load as load_stock

from .. import st
from ..pack import pack_meta

SELF = "self"
_last_pack = None  # (path, model, tokenizer) of the pack loaded last, the target of a self-draft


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
        path = st.fetch(str(model_path))
    except FileNotFoundError:
        path = None
    if path is None or pack_meta(path) is None:
        return load_stock(model_path, tokenizer_config=tokenizer_config, adapter_path=adapter_path, **kwargs)
    if adapter_path is not None:
        raise ValueError(f"{model_path} is a Binade model; adapters are not supported on the R4 runtime")
    from .r4 import load as load_r4

    model, tokenizer, _ = load_r4(path, tokenizer_config=tokenizer_config)
    _last_pack = (path, model, tokenizer)
    return model, tokenizer


def main():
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
