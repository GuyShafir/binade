"""R4 runtime end to end: prompt pass (multi-row) and token-by-token decode (kernel) match BF16."""

import mlx.core as mx
import numpy as np
import pytest
from mlx_lm.generate import generate_step
from mlx_lm.utils import load_model

from binade.mlx.loader import load_packed_model
from binade.mlx.r4 import R4Embedding, R4Linear, convert
from binade.pack import pack_model
from test_runtime import _tiny_llama


@pytest.mark.parametrize("version", ["1", "2"])
@pytest.mark.parametrize("tied", [False, True])
def test_r4_runtime_matches_bf16(tmp_path, tied, version):
    src = _tiny_llama(tmp_path, tied)
    out = tmp_path / f"packed_{tied}"
    pack_model(src, out, log=lambda *_: None, version=version)
    ref, _ = load_model(src)
    model, _ = load_packed_model(out)
    assert convert(model) >= 6
    kinds = [type(m).__name__ for _, m in model.named_modules()]
    assert "R4Linear" in kinds and "R4Embedding" in kinds and "BinadeLinear" not in kinds

    prompt = mx.array([[1, 5, 77, 300, 42, 511, 0, 9]])
    a, b = ref(prompt), model(prompt)  # multi-row path
    mx.eval(a, b)
    assert np.array_equal(np.array(a.view(mx.uint16)), np.array(b.view(mx.uint16)))

    toks_ref = [int(t) for t, _ in generate_step(prompt[0], ref, max_tokens=12)]
    toks_r4 = [int(t) for t, _ in generate_step(prompt[0], model, max_tokens=12)]  # single-row steps use the kernel
    assert toks_ref == toks_r4


@pytest.mark.parametrize("version", ["1", "2"])
def test_r4_step_logits_bit_identical(tmp_path, version):
    """One decode step (single row through every projection and the lm_head) is bit-identical."""
    from mlx_lm.models.cache import make_prompt_cache

    src = _tiny_llama(tmp_path, True)
    out = tmp_path / "packed"
    pack_model(src, out, log=lambda *_: None, version=version)
    ref, _ = load_model(src)
    model, _ = load_packed_model(out)
    convert(model)
    prompt = mx.array([[3, 1, 4, 1, 5, 9, 2, 6]])
    ca, cb = make_prompt_cache(ref), make_prompt_cache(model)
    mx.eval(ref(prompt, cache=ca), model(prompt, cache=cb))
    step = mx.array([[271]])
    a, b = ref(step, cache=ca), model(step, cache=cb)
    mx.eval(a, b)
    assert np.array_equal(np.array(a.view(mx.uint16)), np.array(b.view(mx.uint16)))


@pytest.mark.parametrize("version", ["1", "2"])
def test_r4_decode_kernel_rebuilds_original(tmp_path, version):
    """The R4 decode kernel returns the original BF16 bits for every packed tensor."""
    from binade import st
    from binade.mlx.loader import packed_specs
    from binade.mlx.slow_linear import BinadeEmbedding, BinadeLinear
    from binade.mlx.r4 import R4Linear, transcode

    src = _tiny_llama(tmp_path, True)
    out = tmp_path / "packed"
    pack_model(src, out, log=lambda *_: None, version=version)
    orig = {i.name: i for i in st.list_tensors(src)}
    arrays = mx.load(str(out / "model.safetensors"))
    for name, spec in packed_specs(out).items():
        m = BinadeEmbedding(spec) if "embed" in name else BinadeLinear(spec)
        m.update({"weight": {p: arrays[f"{name}.{p}"] for p in spec}})
        got = np.array(R4Linear(transcode(m)).dense().view(mx.uint16))
        assert np.array_equal(got, st.read(orig[name])), name


def test_slow_runtime_refuses_rice(tmp_path):
    src = _tiny_llama(tmp_path, False)
    out = tmp_path / "packed"
    pack_model(src, out, log=lambda *_: None, version="2")
    model, _ = load_packed_model(out)
    with pytest.raises(RuntimeError, match="R4 runtime"):
        model(mx.array([[1, 2, 3]]))


def _tiny_qwen2(tmp_path):
    """A 2-layer Qwen2 model whose packed q/k/v projections carry non-zero BF16 biases."""
    import json

    from mlx.utils import tree_flatten
    from mlx_lm.models import qwen2

    config = {
        "model_type": "qwen2",
        "hidden_size": 256,
        "num_hidden_layers": 2,
        "intermediate_size": 640,
        "num_attention_heads": 4,
        "num_key_value_heads": 4,  # 256 >= MIN_DIM so q_proj, k_proj and v_proj are all packed
        "rms_norm_eps": 1e-6,
        "vocab_size": 512,
        "rope_theta": 1000000.0,
        "tie_word_embeddings": True,
    }
    mx.random.seed(0)
    model = qwen2.Model(qwen2.ModelArgs.from_dict(config))
    weights = {
        k: (v * 40 if v.ndim >= 2 else mx.random.normal(v.shape) * 0.5).astype(mx.bfloat16)
        for k, v in tree_flatten(model.parameters())
    }
    src = tmp_path / "src_qwen2"
    src.mkdir()
    mx.save_safetensors(str(src / "model.safetensors"), weights)
    (src / "config.json").write_text(json.dumps(config))
    return src


@pytest.mark.parametrize("version", ["1", "2"])
def test_r4_runtime_preserves_linear_bias(tmp_path, version):
    """Linear biases survive convert() and stay bit-identical to BF16 across prompts, cached
    decode steps, greedy generation and (format 2) self-draft speculative decoding."""
    from mlx.utils import tree_flatten
    from mlx_lm.generate import speculative_generate_step
    from mlx_lm.models.cache import make_prompt_cache

    from binade.mlx.draft import build_draft

    src = _tiny_qwen2(tmp_path)
    out = tmp_path / f"packed_v{version}"
    pack_model(src, out, log=lambda *_: None, version=version)
    ref, _ = load_model(src)
    model, _ = load_packed_model(out)
    convert(model)

    for layer in model.model.layers:
        for proj in ("q_proj", "k_proj", "v_proj"):
            mod = getattr(layer.self_attn, proj)
            assert isinstance(mod, R4Linear) and "bias" in mod

    for length in (1, 3, 5, 8, 20):
        prompt = mx.array([list(range(1, length + 1))])
        ca, cb = make_prompt_cache(ref), make_prompt_cache(model)
        a, b = ref(prompt, cache=ca), model(prompt, cache=cb)
        mx.eval(a, b)
        assert np.array_equal(np.array(a.view(mx.uint16)), np.array(b.view(mx.uint16))), length
        a, b = ref(mx.array([[42]]), cache=ca), model(mx.array([[42]]), cache=cb)
        mx.eval(a, b)
        assert np.array_equal(np.array(a.view(mx.uint16)), np.array(b.view(mx.uint16))), length

    p = mx.array([3, 1, 4, 1, 5, 9, 2, 6])
    toks_ref = [int(t) for t, _ in generate_step(p, ref, max_tokens=16)]
    assert [int(t) for t, _ in generate_step(p, model, max_tokens=16)] == toks_ref

    if version == "2":
        draft = build_draft(model, out, bits=8, group_size=32)
        tp, dp = dict(tree_flatten(model.parameters())), dict(tree_flatten(draft.parameters()))
        bias_keys = [k for k in tp if k.endswith(".bias")]
        assert len(bias_keys) == 6 and all(dp.get(k) is tp[k] for k in bias_keys)
        spec = [(int(t), d) for t, _, d in speculative_generate_step(p, model, draft, num_draft_tokens=3, max_tokens=16)]
        assert [t for t, _ in spec] == toks_ref and any(d for _, d in spec)


def test_loader_refuses_a_module_whose_parameter_it_would_drop():
    """A packed module must hold every parameter of the module it replaces. mlx-lm's SwitchLinear
    has a bias unless told otherwise and BinadeSwitchLinear has no place for one: the checkpoint's
    bias would be dropped at load as a tensor without a parameter, and the model would compute
    without it."""
    import mlx.nn as nn
    from mlx_lm.models.switch_layers import SwitchLinear

    from binade.mlx.loader import swap_modules

    class Experts(nn.Module):
        def __init__(self, bias: bool):
            super().__init__()
            self.proj = SwitchLinear(16, 8, 4, bias=bias)

    spec = {"proj.weight": {"raw": ([4, 8, 16], "uint8")}}
    assert swap_modules(Experts(False), spec) == []
    with pytest.raises(TypeError, match="no place for its bias"):
        swap_modules(Experts(True), spec)


def test_convert_refuses_a_parameter_it_cannot_carry():
    """convert() carries a linear layer's bias to R4Linear; any other parameter beside the file
    arrays stops it before a weight is transcoded."""
    import mlx.nn as nn

    from binade.mlx.slow_linear import BinadeLinear

    class Holder(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = BinadeLinear({"raw": ([8, 16], "uint8")}, bias=True)
            self.proj.scale = mx.ones((8,))

    with pytest.raises(NotImplementedError, match="no place for the scale of a BinadeLinear"):
        convert(Holder())
