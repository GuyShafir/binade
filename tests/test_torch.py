"""binade.torch: a pack decoded into PyTorch tensors and into a transformers model, bit for bit."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from binade import st  # noqa: E402
from binade.pack import pack_model  # noqa: E402
from binade.torch import load, state_dict, tensors  # noqa: E402
from test_pack import _model  # noqa: E402


def _bits(t):
    return t.contiguous().view(torch.int16).numpy().view(np.uint16) if t.dtype == torch.bfloat16 else t.numpy()


@pytest.mark.parametrize("version,gpu", [("1", True), ("2", True), ("2", False)])
def test_tensors_are_the_source_bits(tmp_path, version, gpu):
    src = _model(tmp_path)
    out = tmp_path / "packed"
    pack_model(src, out, chunk=5000, log=lambda *_: None, version=version)
    orig = {i.name: i for i in st.list_tensors(src)}
    got = dict(tensors(out, gpu=gpu))
    assert sorted(got) == sorted(orig)
    for name, info in orig.items():
        t = got[name]
        assert t.dtype == (torch.bfloat16 if info.dtype == "BF16" else torch.from_numpy(st.read(info)).dtype), name
        assert tuple(t.shape) == info.shape, name
        assert np.array_equal(_bits(t), st.read(info), equal_nan=info.dtype != "BF16"), name
    assert list(state_dict(out)) == [n for n, _ in tensors(out)]


@pytest.mark.parametrize("tied", [False, True])
def test_load_gives_the_source_model(tmp_path, tied):
    transformers = pytest.importorskip("transformers")
    torch.manual_seed(0)
    config = transformers.LlamaConfig(vocab_size=320, hidden_size=64, intermediate_size=192, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64, tie_word_embeddings=tied)
    src = tmp_path / "src"
    m = transformers.LlamaForCausalLM(config).to(torch.bfloat16)
    m.model.norm.weight.data = m.model.norm.weight.data.float() * 1.2345678  # a tensor stored in float32: the stock load casts it to BF16
    m.generation_config.max_new_tokens = 7  # a generation parameter only generation_config.json holds
    m.save_pretrained(src)
    dtype = {"dtype" if int(transformers.__version__.split(".")[0]) >= 5 else "torch_dtype": torch.bfloat16}
    ref = transformers.LlamaForCausalLM.from_pretrained(src, **dtype).eval()  # the stock load is the reference
    out = tmp_path / "packed"
    report = pack_model(src, out, log=lambda *_: None)
    assert report["packed_numel"] > 0
    model, tok = load(out, tokenizer=False)
    assert tok is None and not model.training
    a, b = ref.state_dict(), model.state_dict()
    assert sorted(a) == sorted(b)
    bufs = dict(ref.named_buffers())
    for name, buf in model.named_buffers():  # buffers the model derives at construction, too
        assert buf.dtype == bufs[name].dtype and torch.equal(buf, bufs[name]), name
    for name in a:
        assert a[name].dtype == b[name].dtype and np.array_equal(_bits(a[name]), _bits(b[name])), name
    assert (model.lm_head.weight is model.get_input_embeddings().weight) == tied
    assert model.generation_config.to_dict() == ref.generation_config.to_dict()  # the checkpoint's generation_config.json
    assert getattr(model, "use_kernels", False) == getattr(ref, "use_kernels", False)
    ids = torch.randint(0, 320, (2, 12))
    with torch.no_grad():
        assert torch.equal(ref(ids).logits.view(torch.int16), model(ids).logits.view(torch.int16))


def test_load_rejects_a_pack_that_does_not_fill_the_model(tmp_path):
    transformers = pytest.importorskip("transformers")
    config = transformers.LlamaConfig(vocab_size=320, hidden_size=64, intermediate_size=192, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64)
    ref = transformers.LlamaForCausalLM(config).to(torch.bfloat16)
    src = tmp_path / "src"
    ref.save_pretrained(src)
    out = tmp_path / "packed"
    pack_model(src, out, log=lambda *_: None)
    bigger = transformers.LlamaConfig(**{**config.to_dict(), "num_hidden_layers": 3})
    bigger.save_pretrained(out)  # the pack now claims a layer it does not hold
    with pytest.raises(ValueError, match="does not fill"):
        load(out, tokenizer=False)


def test_load_with_a_device_map(tmp_path):
    """One device here; the tensors, the map left on the model and the placement function. (Several
    GPUs: scripts/torch_multi_gpu.py, against from_pretrained(device_map="auto").)"""
    transformers = pytest.importorskip("transformers")
    pytest.importorskip("accelerate")
    from binade.torch import _placer

    torch.manual_seed(0)
    config = transformers.LlamaConfig(vocab_size=320, hidden_size=64, intermediate_size=192, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64)
    src = tmp_path / "src"
    transformers.LlamaForCausalLM(config).to(torch.bfloat16).save_pretrained(src)
    ref = transformers.LlamaForCausalLM.from_pretrained(src, dtype=torch.bfloat16, device_map="cpu").eval()
    out = tmp_path / "packed"
    pack_model(src, out, log=lambda *_: None)
    model, _ = load(out, tokenizer=False, device_map="cpu")
    assert model.hf_device_map == {"": torch.device("cpu")} and not model.training
    a, b = ref.state_dict(), model.state_dict()
    assert sorted(a) == sorted(b) and all(np.array_equal(_bits(a[n]), _bits(b[n])) for n in a)
    place = _placer({"model.embed_tokens": 0, "model.layers.0": 0, "model.layers.1": 1, "model.layers.10": 2, "model.norm": 1, "lm_head": "cpu"})
    assert [place(n) for n in ("model.layers.1.mlp.up_proj.weight", "model.layers.10.self_attn.q_proj.weight", "model.layers.0.x", "lm_head.weight", "model.norm.weight")] == [1, 2, 0, "cpu", 1]
