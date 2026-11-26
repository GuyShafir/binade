"""Self-draft: a quantized copy built from the R4 weights drives mlx-lm's speculative decoding
with the pack verifying; greedy output equals the BF16 model's."""

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import pytest
from mlx.utils import tree_flatten
from mlx_lm.generate import generate_step, speculative_generate_step
from mlx_lm.utils import load_model

from binade.mlx.cuda_kernels import available as cuda_available
from binade.mlx.draft import build_draft
from binade.mlx.loader import load_packed_model
from binade.mlx.r4 import convert
from binade.pack import pack_model
from test_runtime import _tiny_llama


@pytest.mark.parametrize("tied", [False, True])
def test_draft_is_quantized_and_shares_the_rest(tmp_path, tied):
    src = _tiny_llama(tmp_path, tied)
    out = tmp_path / "packed"
    pack_model(src, out, log=lambda *_: None, version="2")
    model, _ = load_packed_model(out)
    convert(model)
    draft = build_draft(model, out, bits=4, group_size=32)
    kinds = {type(m).__name__ for _, m in draft.named_modules()}
    assert "QuantizedLinear" in kinds and "QuantizedEmbedding" in kinds
    assert not any(isinstance(m, (nn.Linear,)) and not isinstance(m, nn.QuantizedLinear) and m.weight.shape[0] >= 256 and m.weight.shape[1] >= 256 for _, m in draft.named_modules())
    tp, dp = dict(tree_flatten(model.parameters())), dict(tree_flatten(draft.parameters()))
    for k, v in tp.items():  # every parameter the target still holds is the same array in the draft
        assert k in dp and dp[k] is v, k
    ref, _ = load_model(src)
    x = mx.array([[1, 5, 77, 300]])
    a, b = ref(x), draft(x)
    mx.eval(a, b)
    assert a.shape == b.shape and not np.array_equal(np.array(a.view(mx.uint16)), np.array(b.view(mx.uint16)))  # lossy, as a draft should be


@pytest.mark.skipif(cuda_available(), reason="the wide kernel is Metal; CUDA verifies through the fused GEMM")
@pytest.mark.parametrize("k", [1, 2, 4])
def test_speculative_decode_matches_greedy(tmp_path, k):
    src = _tiny_llama(tmp_path, True)
    out = tmp_path / "packed"
    pack_model(src, out, log=lambda *_: None, version="2")
    ref, _ = load_model(src)
    model, _ = load_packed_model(out)
    convert(model)
    draft = build_draft(model, out, bits=8, group_size=32)
    prompt = mx.array([3, 1, 4, 1, 5, 9, 2, 6])
    greedy = [int(t) for t, _ in generate_step(prompt, ref, max_tokens=24)]
    spec = [(int(t), d) for t, _, d in speculative_generate_step(prompt, model, draft, num_draft_tokens=k, max_tokens=24)]
    assert [t for t, _ in spec] == greedy
    assert any(d for _, d in spec)  # the draft contributed tokens
    # the verify pass itself: k + 1 rows through the pack equal the BF16 model bit for bit
    from mlx_lm.models.cache import make_prompt_cache

    ca, cb = make_prompt_cache(ref), make_prompt_cache(model)
    mx.eval(ref(prompt[None], cache=ca), model(prompt[None], cache=cb))
    step = mx.array([greedy[: k + 1]])
    a, b = ref(step, cache=ca), model(step, cache=cb)
    mx.eval(a, b)
    assert np.array_equal(np.array(a.view(mx.uint16)), np.array(b.view(mx.uint16)))


@pytest.mark.parametrize("k", [1, 3, 4])
def test_speculative_greedy_matches_mlx_lm_loop(tmp_path, k):
    """binade's loop (the draft fed one row per step) emits mlx-lm's tokens with the same draft flags."""
    from binade.mlx.draft import speculative_greedy

    src = _tiny_llama(tmp_path, True)
    out = tmp_path / "packed"
    pack_model(src, out, log=lambda *_: None, version="2")
    model, _ = load_packed_model(out)
    convert(model)
    draft = build_draft(model, out, bits=8, group_size=32)
    prompt = mx.array([3, 1, 4, 1, 5, 9, 2, 6])
    theirs = [(int(t), bool(d)) for t, _, d in speculative_generate_step(prompt, model, draft, num_draft_tokens=k, max_tokens=40)]
    times = {}
    ours = list(speculative_greedy(prompt, model, draft, num_draft_tokens=k, max_tokens=40, times=times))
    assert [t for t, _ in ours] == [t for t, _ in theirs]
    assert ours == theirs
    assert set(times) == {"draft", "verify", "rewind"}

