"""binade.torch.packed: weights held in the R4 layout in PyTorch and rebuilt as BF16 for each
product. The arrays, the array-operation decoder, the modules and both ways of getting a packed
model run anywhere; the CUDA kernel is compared with the array decoder where there is a GPU."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from binade.torch import packed as pk  # noqa: E402


def _bits(t):
    return t.contiguous().view(torch.int16).numpy().view(np.uint16)


def _weight(N, K, seed=0, wide=False):
    """BF16 [N, K]: Gaussian rows; with `wide`, a scale per row over many binades (so many
    exponents fall past rank 14) and the special values."""
    rng = np.random.default_rng(seed)
    w = rng.standard_normal((N, K)) * 0.02
    if wide:
        w *= np.exp(rng.standard_normal((N, 1)) * 6)
        special = [np.nan, np.inf, -np.inf, 0.0, -0.0, 1e-40]
        w.reshape(-1)[: min(6, w.size)] = special[: min(6, w.size)]
        w[N // 2] = 0.5  # a row with one exponent
    return torch.from_numpy(w.astype(np.float32)).to(torch.bfloat16)


CASES = [(40, 256, False), (37, 260, True), (9, 4, True), (300, 128, True), (5, 1000, True), (64, 132, False)]


@pytest.mark.parametrize("N,K,wide", CASES)
def test_arrays_decode_to_the_source_bits(N, K, wide):
    w = _weight(N, K, seed=N + K, wide=wide)
    a = pk.encode(w)
    T = -(-K // 128)
    assert a["raw"].shape == (N, K) and a["codes"].shape == (N * T, 32) and a["flags"].shape == (N * T,)
    if wide and N * K > 1000:
        assert a["esc"].numel() > 1  # the escape stream is exercised
    assert np.array_equal(_bits(pk.decode_rows(a)), _bits(w))
    rows = torch.tensor([N - 1, 0, N // 2, 0])
    assert np.array_equal(_bits(pk.decode_rows(a, rows)), _bits(w[rows]))


def test_encode_in_chunks(monkeypatch):
    w = _weight(50, 260, wide=True)
    whole = pk.encode(w)
    monkeypatch.setattr(pk, "CHUNK", 260 * 7)
    parts = pk.encode(w)
    for k in pk.ARRAYS:
        assert torch.equal(whole[k], parts[k]), k
    assert np.array_equal(_bits(pk.decode_rows(parts)), _bits(w))


def test_encode_refuses_what_r4_cannot_hold():
    for w in (torch.zeros(4, 6, dtype=torch.bfloat16), torch.zeros(4, 8), torch.zeros(8, dtype=torch.bfloat16)):
        with pytest.raises(ValueError):
            pk.encode(w)


def test_packed_linear_and_embedding_are_the_stock_modules():
    torch.manual_seed(0)
    lin = torch.nn.Linear(260, 37).to(torch.bfloat16)
    lin.weight.data = _weight(37, 260, wide=False)
    p = pk.PackedLinear(pk.encode(lin.weight.data), lin.bias)
    x = torch.randn(3, 5, 260).to(torch.bfloat16)
    with torch.no_grad():
        assert torch.equal(_as_int(lin(x)), _as_int(p(x)))
    assert np.array_equal(_bits(p.weight), _bits(lin.weight.data))
    assert [n for n, _ in p.named_parameters()] == ["bias"] and not p.state_dict().keys() - {"bias"}
    emb = torch.nn.Embedding(300, 128).to(torch.bfloat16)
    emb.weight.data = _weight(300, 128, wide=True)
    q = pk.PackedEmbedding(pk.encode(emb.weight.data))
    ids = torch.tensor([[0, 299, 7], [7, 150, 0]])
    assert np.array_equal(_bits(q(ids)), _bits(emb.weight.data[ids]))  # bits: the table holds a NaN


def _as_int(t):
    return t.contiguous().view(torch.int16)


def _llama(tied):
    transformers = pytest.importorskip("transformers")
    torch.manual_seed(0)
    config = transformers.LlamaConfig(vocab_size=320, hidden_size=64, intermediate_size=192, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64, tie_word_embeddings=tied)
    return transformers, transformers.LlamaForCausalLM(config).to(torch.bfloat16).eval()


@pytest.mark.parametrize("tied", [False, True])
def test_convert_gives_the_stock_logits(tied):
    _, model = _llama(tied)
    ids = torch.randint(0, 320, (2, 12))
    with torch.no_grad():
        ref = model(ids).logits
        before = sum(p.numel() for p in model.parameters())
        n = pk.convert(model)
        got = model(ids).logits
    assert n == 2 * 7 + 2  # seven products a layer, the table and the head
    assert torch.equal(_as_int(ref), _as_int(got))
    assert not [m for m in model.modules() if type(m) in (torch.nn.Linear, torch.nn.Embedding)]
    assert sum(p.numel() for p in model.parameters()) < before / 20  # the norms are what is left as parameters
    assert (model.lm_head.raw is model.get_input_embeddings().raw) == tied
    held, bf16 = pk.packed_bytes(model)
    assert bf16 == 2 * (before - sum(p.numel() for p in model.parameters())) and held > 0


def test_a_packed_weight_takes_twelve_bits_a_weight():
    p = pk.PackedLinear(pk.encode(_weight(64, 1024)))  # rows of whole tiles, as a model's are
    assert 12.0 < 8 * p.nbytes() / (64 * 1024) < 12.3


@pytest.mark.parametrize("tied", [False, True])
def test_load_packed_gives_the_stock_logits(tmp_path, tied):
    pytest.importorskip("mlx.core")
    from binade.pack import pack_model
    from binade.torch import load

    transformers, m = _llama(tied)
    src = tmp_path / "src"
    m.save_pretrained(src)
    dtype = {"dtype" if int(transformers.__version__.split(".")[0]) >= 5 else "torch_dtype": torch.bfloat16}
    ref = transformers.LlamaForCausalLM.from_pretrained(src, **dtype).eval()
    out = tmp_path / "packed"
    pack_model(src, out, log=lambda *_: None)
    model, _ = load(out, tokenizer=False, packed=True)
    assert not [m for m in model.modules() if type(m) in (torch.nn.Linear, torch.nn.Embedding)]
    assert (model.lm_head.raw is model.get_input_embeddings().raw) == tied
    ids = torch.randint(0, 320, (2, 12))
    with torch.no_grad():
        assert torch.equal(_as_int(ref(ids).logits), _as_int(model(ids).logits))
        a = ref.generate(ids[:1], max_new_tokens=8, do_sample=False)
        b = model.generate(ids[:1], max_new_tokens=8, do_sample=False)
    assert torch.equal(a, b)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="the decode kernel needs CUDA")
@pytest.mark.parametrize("N,K,wide", CASES + [(4099, 4096, True)])
def test_kernel_decodes_what_the_arrays_hold(N, K, wide):
    w = _weight(N, K, seed=N + K, wide=wide).cuda()
    p = pk.PackedLinear(pk.encode(w))
    assert torch.equal(_as_gpu_int(p.dense()), _as_gpu_int(w))
    assert torch.equal(_as_gpu_int(p.dense()), _as_gpu_int(w))  # the cached launch, again
    r0, n = N // 3, max(1, N // 2)
    assert torch.equal(_as_gpu_int(p.dense(r0, n)), _as_gpu_int(w[r0 : r0 + n]))
    x = torch.randn(3, K, device="cuda").to(torch.bfloat16)
    if not wide:
        assert torch.equal(_as_gpu_int(p(x)), _as_gpu_int(torch.nn.functional.linear(x, w)))


def _as_gpu_int(t):
    return t.contiguous().view(torch.int16)
