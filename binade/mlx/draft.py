"""Self-draft: a lossy 4-bit copy of a packed model, derived at load time from its exact
weights, for mlx-lm's speculative decoding with the pack as the verifier.

    model, tokenizer, _ = r4.load(path)
    draft = build_draft(model, path)            # 4-bit affine, group 64, from the R4 weights
    stream_generate(model, tokenizer, prompt, draft_model=draft, num_draft_tokens=4)

Nothing else is downloaded: every draft weight is quantized from the BF16 weight the R4
decode kernel rebuilds, one tensor at a time. The draft proposes a few tokens per step and
the exact model checks them in one pass over its weights (two to five rows run the wide
kernel, bit-identical to MLX's gemv_wide), so greedy output is the exact model's output
and the draft only sets the pace. Resident memory adds about 4.5 bits per weight.

Gather-only tables (Gemma 4 E-models' per-layer embeddings, RiceEmbedding) are shared with
the draft as they are: a lookup is cheap and exact. MoE experts are not drafted yet.
"""

from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten
from mlx_lm.utils import load_config

from .loader import _set, model_classes
from .moe import R4SwitchGLU
from .r4 import R4Embedding, R4Linear, RiceEmbedding


def build_draft(target: nn.Module, path, bits: int = 4, group_size: int = 64, log=None) -> nn.Module:
    """A quantized draft of `target` (an R4 model loaded from `path`, which supplies config.json).
    Linear and embedding weights that the target holds in R4 are quantized (affine, `bits`,
    `group_size`); every other parameter (norms, unpacked small tensors) is the target's own
    array, shared. Evaluated as it is built, so peak memory stays near the draft's size."""
    config = load_config(Path(path))
    cls, args_cls = model_classes(None, [])(config)
    draft = cls(args_cls.from_dict(config))
    mods = {p: m for p, m in target.named_modules() if p}
    packed = {p for p, m in mods.items() if isinstance(m, (R4Linear, R4Embedding))}
    for p, m in mods.items():
        if isinstance(m, R4SwitchGLU):
            raise NotImplementedError(f"{p}: drafts of MoE experts are not supported yet")
    nn.quantize(draft, group_size, bits, class_predicate=lambda p, m: p in packed and hasattr(m, "to_quantized"))
    weights = dict(tree_flatten(target.parameters()))
    for i, p in enumerate(sorted(packed), 1):
        w = mods[p].dense()
        q, s, b = mx.quantize(w, group_size, bits)
        mx.eval(q, s, b)
        del w
        mx.clear_cache()
        weights.update({f"{p}.weight": q, f"{p}.scales": s, f"{p}.biases": b})
        if log and (i % 50 == 0 or i == len(packed)):
            log(f"draft {i}/{len(packed)}")
    for p, m in mods.items():
        if isinstance(m, RiceEmbedding):
            _set(draft, p, m)
    draft.load_weights(list(weights.items()), strict=True)
    mx.eval(draft.parameters())
    return draft


def load(path, bits: int = 4, group_size: int = 64, log=None, **kwargs):
    """(model, draft, tokenizer): the R4 model and its self-draft."""
    from . import r4

    model, tokenizer, _ = r4.load(path, log=log, **kwargs)
    return model, build_draft(model, path, bits, group_size, log), tokenizer


def speculative_greedy(prompt: mx.array, model: nn.Module, draft: nn.Module, num_draft_tokens: int = 3, max_tokens: int = 256, times: dict | None = None):
    """Greedy speculative decoding: yields (token, from_draft). The draft proposes
    `num_draft_tokens` tokens, the exact model scores them in one pass of that many rows plus
    one, and the longest agreeing prefix plus the exact model's next token are emitted.

    Same tokens as mlx-lm's speculative_generate_step with its default sampler; it exists to
    time the phases (`times` accumulates seconds under "draft", "verify" and "rewind") and
    feeds the draft one token per step (after a fully accepted round mlx-lm hands it two).

    On MLX's CUDA backend a multi-row pass costs about three times as much the first time a
    cache length is seen (Llama 3.1 8B, RTX PRO 6000, 4 rows, BF16: 35 ms against 12.5 ms on a
    repeated length; single-row passes are 11.8 ms either way), so on a fresh prompt either
    loop verifies at the slow rate there and speculative decoding loses to sequential decoding."""
    import time

    from mlx_lm.models import cache

    mc, dc = cache.make_prompt_cache(model), cache.make_prompt_cache(draft)
    if not cache.can_trim_prompt_cache(mc):
        raise ValueError("speculative decoding needs a trimmable prompt cache")
    tick = time.perf_counter
    prompt = prompt.astype(mx.uint32)
    if prompt.size > 1:
        model(prompt[None, :-1], cache=mc)
        draft(prompt[None, :-1], cache=dc)
        mx.eval([c.state for c in mc], [c.state for c in dc])
    y = prompt[-1:]  # the last emitted token: not yet seen by the exact model
    pending = [y]  # tokens the draft has not seen yet, oldest first
    n_out = 0
    while n_out < max_tokens:
        k = min(num_draft_tokens, max_tokens - n_out)
        t0 = tick()
        drafts = []
        for tok in pending[:-1]:  # catch the draft up, one row at a time
            draft(tok[None], cache=dc)
        d = pending[-1]
        for _ in range(k):
            d = mx.argmax(draft(d[None], cache=dc)[0, -1:], axis=-1).astype(mx.uint32)
            mx.async_eval(d)
            drafts.append(d)
        dt = mx.concatenate(drafts) if drafts else mx.array([], mx.uint32)
        mx.eval(dt)
        t1 = tick()
        tokens = mx.argmax(model(mx.concatenate([y, dt])[None], cache=mc)[0], axis=-1).astype(mx.uint32)
        mx.eval(tokens)
        t2 = tick()
        want, got = tokens.tolist(), dt.tolist()
        n = 0
        while n < k and want[n] == got[n]:
            n += 1
        for i in range(n):
            n_out += 1
            yield want[i], True
        if n_out < max_tokens:
            n_out += 1
            yield want[n], False
        cache.trim_prompt_cache(mc, k - n)
        cache.trim_prompt_cache(dc, max(k - n - 1, 0))
        y = mx.array([want[n]], mx.uint32)
        pending = [dt[-1:], y] if n == k and k > 0 else [y]
        if times is not None:
            t3 = tick()
            for key, v in (("draft", t1 - t0), ("verify", t2 - t1), ("rewind", t3 - t2)):
                times[key] = times.get(key, 0.0) + v

