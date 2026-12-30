"""Amazon Ergo (binade.mlx.ergo): a checkpoint in Ergo's layout packs, and the pack computes the
logits of the BF16 checkpoint bit for bit, in one process and in stages."""

import json

import mlx.core as mx
import numpy as np
import pytest
from mlx_lm.generate import generate_step
from mlx_lm.models.cache import make_prompt_cache
from mlx_lm.utils import load_model

from binade import st
from binade.mlx import r4
from binade.mlx.loader import load_packed_model, model_classes
from binade.mlx.pipeline import Pipeline
from binade.pack import pack_model

CONFIG = {
    "architectures": ["ErgoForCausalLM"],
    "model_type": "ergo",
    "vocab_size": 512,
    "hidden_size": 256,
    "num_hidden_layers": 6,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 64,
    "first_dense_intermediate_size": 640,
    "num_dense_blocks": 1,
    "moe_intermediate_size": 320,
    "intermediate_size": 320,
    "shared_intermediate_size": 384,
    "num_experts": 8,
    "num_experts_per_tok": 2,
    "moe_routed_scaling_factor": 2.0**0.5,
    "moe_routing_method": "sigmoid_topk",
    "moe_expert_output_rms_norm": True,
    "moe_latent_size": 0,
    "rms_norm_eps": 1e-12,
    "rope_theta": 1000000.0,
    "local_attention_window": 16,
    "global_attention_every_n_layers": 4,
    "global_attention_scale": None,
    "max_position_embeddings": 4096,
    "bos_token_id": 2,
    "eos_token_id": 1,
    "pad_token_id": 0,
    "tie_word_embeddings": False,
    "torch_dtype": "bfloat16",
}


def ergo_checkpoint(config: dict, seed: int = 0, dtype=mx.bfloat16) -> dict:
    """Random weights under the names and in the layouts of Amazon's checkpoint: expert stacks
    and shared experts as [.., in, out], the router as [hidden, experts]. Rows differ in scale by
    powers of two, so a tensor holds many exponents and some weights take the escape path."""
    mx.random.seed(seed)
    D, V, E = config["hidden_size"], config["vocab_size"], config["num_experts"]
    hd = D // config["num_attention_heads"]
    n, shared, dense = config["moe_intermediate_size"], config["shared_intermediate_size"], config["first_dense_intermediate_size"]

    def mat(*shape):
        spread = mx.power(2.0, mx.random.randint(-9, 3, (*shape[:-1], 1)).astype(mx.float32))
        return (mx.random.normal(shape) * 0.05 * spread).astype(dtype)

    def vec(*shape, around=1.0):
        return around + 0.2 * mx.random.normal(shape)

    w = {"tok_embeddings.weight": mx.random.normal((V, D)), "norm.weight": vec(D), "output.weight": mat(V, D)}
    for i in range(config["num_hidden_layers"]):
        p = f"layers.{i}."
        w[p + "attention.wqkv.weight"] = mat((config["num_attention_heads"] + 2 * config["num_key_value_heads"]) * hd, D)
        w[p + "attention.wo.weight"] = mat(D, D)
        w[p + "attention.q_norm.weight"] = vec(hd)
        w[p + "attention.k_norm.weight"] = vec(hd)
        for name in ("attention_norm", "post_attention_norm", "ffn_norm", "post_ffn_norm"):
            w[p + name + ".weight"] = vec(D)
        w[p + "post_attention_residual.scale"] = vec(D, around=0.0)
        w[p + "post_ffn_residual.scale"] = vec(D, around=0.0)
        if i < config["num_dense_blocks"]:
            w[p + "feed_forward.up.weight"] = mat(dense, D)
            w[p + "feed_forward.down.weight"] = mat(D, dense)
            continue
        w[p + "feed_forward.up_proj"] = mat(E, D, n)
        w[p + "feed_forward.down_proj"] = mat(E, n, D)
        w[p + "feed_forward.gate_kernel"] = (mx.random.normal((D, E)) * 0.3).astype(dtype)
        w[p + "feed_forward.router_bias"] = vec(E, around=0.0)
        w[p + "feed_forward.expert_output_norm.scale"] = vec(E, D)
        w[p + "feed_forward.shared_up_proj"] = mat(D, shared)
        w[p + "feed_forward.shared_down_proj"] = mat(shared, D)
        w[p + "feed_forward.shared_expert_output_norm.scale"] = vec(D)
    return w


def _bits(a: mx.array) -> np.ndarray:
    return np.array(a.view(mx.uint16) if a.dtype == mx.bfloat16 else a.view(mx.uint32))


@pytest.fixture(scope="module")
def ergo(tmp_path_factory):
    """(source dir, packed dir) of a six-layer Ergo: a dense layer, five with experts, layers 3
    full attention and the others a 16-token window."""
    root = tmp_path_factory.mktemp("ergo")
    src, out = root / "src", root / "packed"
    src.mkdir()
    mx.save_safetensors(str(src / "model.safetensors"), ergo_checkpoint(CONFIG))
    (src / "config.json").write_text(json.dumps(CONFIG))
    pack_model(src, out, log=lambda *_: None)
    return src, out


def _reference(src):
    return load_model(src, get_model_classes=model_classes(None, []))[0]


def _packed(out):
    model, _ = load_packed_model(out)
    r4.convert(model)
    return model


def test_the_pack_holds_every_matrix_and_gives_the_file_back(ergo):
    src, out = ergo
    packed = {t.name for t in st.list_tensors(out)}
    for name in ("layers.0.feed_forward.up.weight", "layers.1.feed_forward.up_proj", "layers.1.feed_forward.down_proj",
                 "layers.1.feed_forward.shared_up_proj", "layers.2.attention.wqkv.weight", "output.weight"):
        assert f"{name}.raw" in packed and name not in packed, name
    for name in ("tok_embeddings.weight", "layers.1.feed_forward.gate_kernel", "layers.1.feed_forward.expert_output_norm.scale"):
        assert name in packed, name


def test_the_r4_rows_of_a_stored_transposed_stack_are_the_transposed_matrices(ergo):
    src, out = ergo
    ref, model = _reference(src), _packed(out)
    for i in (1, 5):
        a, b = ref.model.layers[i].mlp, model.model.layers[i].mlp
        for name in ("up_proj", "down_proj"):
            want, got = getattr(a.experts, name).weight, getattr(b.experts, name)._w.dense()
            assert want.shape == got.shape and np.array_equal(_bits(want), _bits(got)), (i, name)
            want, got = getattr(a.shared_experts, name).weight, getattr(b.shared_experts, name).dense()
            assert want.shape == got.shape and np.array_equal(_bits(want), _bits(got)), (i, name)
    assert np.array_equal(_bits(ref.lm_head.weight), _bits(model.lm_head.weight))


def _same_run(a, b, tokens: np.ndarray, chunks: tuple, steps: int = 4) -> None:
    ca, cb = make_prompt_cache(a), make_prompt_cache(b)
    at = 0
    for n in (*chunks, *([1] * steps)):
        piece = mx.array(tokens[None, at : at + n])
        x, y = a(piece, cache=ca), b(piece, cache=cb)
        mx.eval(x, y)
        assert x.dtype == y.dtype == mx.float32 and x.shape == y.shape
        assert np.array_equal(_bits(x), _bits(y)), (at, n)
        at += n


def test_the_pack_computes_the_bf16_logits(ergo):
    src, out = ergo
    ref, model = _reference(src), _packed(out)
    tokens = np.random.default_rng(1).integers(0, 512, size=160)
    for n in (1, 5, 24, 31, 32, 40, 100):  # 2 expert slots a token: unsorted up to 31 tokens, sorted by expert from 32
        x = mx.array(tokens[None, :n])
        a, b = ref(x), model(x)
        mx.eval(a, b)
        assert a.shape == (1, n, 512) and np.isfinite(np.array(a)).all()
        assert np.array_equal(_bits(a), _bits(b)), n
    _same_run(ref, model, tokens, chunks=(9, 20, 3, 40))  # past the 16-token window, in pieces
    p = mx.array(tokens[:11])
    want = [(int(t), _bits(lp).tobytes()) for t, lp in generate_step(p, ref, max_tokens=24)]
    got = [(int(t), _bits(lp).tobytes()) for t, lp in generate_step(p, model, max_tokens=24)]
    assert got == want


def test_the_logits_depend_on_every_part(ergo):
    """The comparison above would pass on a forward pass that ignored its experts or its
    window: here each part changes the output."""
    src, _ = ergo
    ref = _reference(src)
    tokens = np.random.default_rng(2).integers(0, 512, size=40)
    x = mx.array(tokens[None])
    base = np.array(ref(x))
    layer = ref.model.layers[2]
    for change in ("experts", "shared", "router", "window", "gate"):
        other = _reference(src)
        target = other.model.layers[2]
        if change == "experts":
            target.mlp.experts.down_proj.weight = -target.mlp.experts.down_proj.weight  # a norm follows each expert: a change of scale would not show
        elif change == "shared":
            target.mlp.shared_experts.norm.weight = target.mlp.shared_experts.norm.weight * 2
        elif change == "router":
            target.mlp.gate.weight = -target.mlp.gate.weight
        elif change == "window":
            other.model.window_size = 8
        else:
            target.feedforward_residual_gate.weight = target.feedforward_residual_gate.weight + 1
        assert not np.array_equal(base, np.array(other(x))), change
    assert layer.layer_type == "sliding_attention" and ref.model.layers[3].layer_type == "full_attention"


def test_ergo_in_stages_is_the_one_process_model(ergo):
    src, out = ergo
    ref, model = _reference(src), _packed(out)
    tokens = np.random.default_rng(3).integers(0, 512, size=120)
    for bounds in ([(0, 1), (1, 4), (4, 6)], [(0, 3), (3, 6)], [(0, 5), (5, 6)]):  # the dense layer alone; the full-attention layer first or last in its stage
        pipe = Pipeline(out, bounds=bounds)
        x = mx.array(tokens[None, :40])
        a, b = model(x), pipe(x)
        mx.eval(a, b)
        assert np.array_equal(_bits(a), _bits(b)), bounds
        _same_run(model, pipe, tokens, chunks=(10, 20, 3, 25))
        pipe.close()
    pipe = Pipeline(out, stages=3)
    _same_run(ref, pipe, tokens, chunks=(40,))
    pipe.last_only = True
    p = mx.array(tokens[:11])
    want = [(int(t), _bits(lp).tobytes()) for t, lp in generate_step(p, ref, max_tokens=12)]
    got = [(int(t), _bits(lp).tobytes()) for t, lp in generate_step(p, pipe, max_tokens=12)]
    assert got == want
    pipe.close()
    pipe = Pipeline(src, stages=2, reference=True)  # the BF16 checkpoint through the same stages
    _same_run(ref, pipe, tokens, chunks=(17, 9))
    pipe.close()


def test_a_stage_loads_from_the_shards_of_its_layers(tmp_path):
    """A machine that runs some layers of a model holds those layers' files only."""
    import shutil

    from binade.mlx.stage import Stage, to_wire

    w = ergo_checkpoint(CONFIG, seed=4)
    late = {k: v for k, v in w.items() if k.startswith("layers.") and int(k.split(".")[1]) >= 3}
    src, out = tmp_path / "src", tmp_path / "packed"
    src.mkdir()
    mx.save_safetensors(str(src / "model-00001-of-00002.safetensors"), {k: v for k, v in w.items() if k not in late})
    mx.save_safetensors(str(src / "model-00002-of-00002.safetensors"), late)
    (src / "config.json").write_text(json.dumps(CONFIG))
    pack_model(src, out, log=lambda *_: None)
    part, part_src = tmp_path / "part", tmp_path / "part_src"
    index = {"metadata": {}, "weight_map": {t.name: t.file.name for t in st.list_tensors(out)}}
    (out / "model.safetensors.index.json").write_text(json.dumps(index))  # as a published pack has: it names both files
    for d, whole, names in ((part, out, ("config.json", "binade_pack.json", "model.safetensors.index.json")), (part_src, src, ("config.json",))):
        d.mkdir()
        for name in (*names, "model-00002-of-00002.safetensors"):
            shutil.copy(whole / name, d / name)
    tokens = to_wire(mx.array(np.random.default_rng(6).integers(0, 512, size=(1, 40)).astype(np.int32)))
    h = to_wire(mx.random.normal((1, 40, 256)))
    want = Stage(out, 3, 5).run(None, tokens, h, False)
    assert Stage(part, 3, 5, partial=True).run(None, tokens, h, False) == want
    assert Stage(part_src, 3, 5, reference=True, partial=True).run(None, tokens, h, False) == want
    with pytest.raises(FileNotFoundError):
        Stage(part, 2, 5, partial=True)
    with pytest.raises(FileNotFoundError):
        Stage(part_src, 0, 4, reference=True, partial=True)
    with pytest.raises(FileNotFoundError):
        Stage(part, 3, 5)  # without partial, a directory that lacks files is an error
    with pytest.raises(ValueError):
        Stage(part_src, 3, 5, reference=True)


def test_a_stage_downloads_the_files_of_its_layers(tmp_path, monkeypatch):
    """Given a repo id, a stage over partial directories asks the Hub for the files of its layers
    and the files that are not weights; the pipeline's own process for the latter only."""
    import fnmatch
    import shutil

    import huggingface_hub

    from binade.mlx.stage import Stage, to_wire

    w = ergo_checkpoint(CONFIG, seed=5)
    late = {k: v for k, v in w.items() if k.startswith("layers.") and int(k.split(".")[1]) >= 3}
    src, out, cache = tmp_path / "src", tmp_path / "packed", tmp_path / "cache"
    src.mkdir()
    mx.save_safetensors(str(src / "model-00001-of-00002.safetensors"), {k: v for k, v in w.items() if k not in late})
    mx.save_safetensors(str(src / "model-00002-of-00002.safetensors"), late)
    (src / "config.json").write_text(json.dumps(CONFIG))
    pack_model(src, out, log=lambda *_: None)
    weight_map = {t.name: t.file.name for t in st.list_tensors(out)}
    (out / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": weight_map}))
    one, two = "model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"
    assert st.layer_files(weight_map, 0, 3, 6) == [one] and st.layer_files(weight_map, 3, 5, 6) == [two]
    assert st.layer_files(weight_map, 3, 6, 6) == [one, two]  # the last stage also runs the norm and the head
    asked = []

    def snapshot_download(repo, revision=None, allow_patterns=None, ignore_patterns=None):
        """The Hub repo "Binade/tiny" is the packed directory; the cache one directory per repo."""
        assert repo == "Binade/tiny"
        asked.append((allow_patterns, ignore_patterns))
        cache.mkdir(exist_ok=True)
        for f in out.iterdir():
            if allow_patterns is not None and not any(fnmatch.fnmatch(f.name, p) for p in allow_patterns):
                continue
            if ignore_patterns is not None and any(fnmatch.fnmatch(f.name, p) for p in ignore_patterns):
                continue
            shutil.copy(f, cache / f.name)
        return str(cache)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", snapshot_download)
    base = st.fetch_part("Binade/tiny")
    assert base == cache and not list(cache.glob("*.safetensors")) and (cache / "config.json").exists() and (cache / "binade_pack.json").exists()
    got = st.fetch_part("Binade/tiny", (3, 5))
    assert sorted(f.name for f in got.glob("*.safetensors")) == [two] and asked[-1] == ([two], None)
    tokens = to_wire(mx.array(np.random.default_rng(6).integers(0, 512, size=(1, 40)).astype(np.int32)))
    h = to_wire(mx.random.normal((1, 40, 256)))
    assert Stage(got, 3, 5, partial=True).run(None, tokens, h, False) == Stage(out, 3, 5).run(None, tokens, h, False)
    assert st.fetch_part(str(out), (0, 1)) == out.resolve()  # a directory is used as it is

    # a pipeline named by the repo id: its process fetches what is not weights, each stage's files follow
    from binade.mlx.pipeline import Pipeline

    shutil.rmtree(cache)
    del asked[:]
    pipe = Pipeline("Binade/tiny", bounds=[(0, 3), (3, 6)], partial=True)
    assert [a for a, _ in asked if a] == [[one], [one, two]]
    kind, logits = Stage(out, 0, 6).run(None, tokens, None, False)
    assert kind == "logits" and to_wire(pipe(mx.array(np.frombuffer(tokens[0], np.int32).reshape(tokens[2])))) == logits
    pipe.close()

    # without bounds the cut comes from the headers of the weight files, which are fetched alone
    from types import SimpleNamespace

    from binade.mlx import plan

    def header(self, repo, filename, revision=None):
        assert repo == "Binade/tiny"
        fetched.append(filename)
        tensors = {t.name: SimpleNamespace(dtype=t.dtype, shape=list(t.shape), data_offsets=(0, t.nbytes)) for t in st.file_tensors(out / filename)}
        return SimpleNamespace(tensors=tensors)

    fetched = []
    monkeypatch.setattr(huggingface_hub.HfApi, "parse_safetensors_file_metadata", header)
    shutil.rmtree(cache)
    want = plan.weigh(out)
    assert plan.weigh("Binade/tiny")[:3] == want[:3] and sorted(fetched) == [one, two] and not list(cache.glob("*.safetensors"))
    pipe = Pipeline("Binade/tiny", stages=2, partial=True)
    assert pipe.bounds == plan.split(*want[:3], 2) and pipe.planned == plan.sizes(pipe.bounds, *want[:3])
    assert to_wire(pipe(mx.array(np.frombuffer(tokens[0], np.int32).reshape(tokens[2])))) == logits
    pipe.close()
    with pytest.raises(ValueError):  # a directory that lacks weight files has no headers to cut by
        Pipeline(_without_weights(out, tmp_path / "bare"), stages=2, partial=True)


def _without_weights(packed, to):
    import shutil

    to.mkdir()
    for f in packed.iterdir():
        if f.suffix != ".safetensors":
            shutil.copy(f, to / f.name)
    return to


def test_a_stack_in_pieces_gives_the_products_of_the_whole_stack():
    """The BF16 reference of the real model holds each stack of experts in pieces (MLX's sorted
    product faults on a 16 GiB stack on CUDA): the same bits as the whole stack, on a decode
    step's slots and on a prompt's slots sorted by expert."""
    from mlx.utils import tree_flatten

    from binade.mlx.ergo import StoredTransposedSwitchLinear

    mx.random.seed(3)
    E, D, n = 8, 256, 128
    whole = StoredTransposedSwitchLinear(D, n, E, bias=False)
    whole.weight = (mx.random.normal((E, n, D)) * 0.1).astype(mx.bfloat16)
    parts = StoredTransposedSwitchLinear(D, n, E, bias=False)
    parts.in_pieces([whole.weight[e : e + 3] for e in range(0, E, 3)])  # 3, 3 and 2 experts
    assert [k for k, _ in tree_flatten(parts.parameters())] == ["pieces.0", "pieces.1", "pieces.2"]
    rng = np.random.default_rng(0)
    x = mx.random.normal((2, 5, 1, 1, D)).astype(mx.bfloat16)
    idx = mx.array(rng.integers(0, E, size=(2, 5, 4)).astype(np.uint32))
    a, b = whole(x, idx), parts(x, idx)
    assert a.shape == b.shape == (2, 5, 4, 1, n) and np.array_equal(_bits(a), _bits(b))
    for slots in (64, 96, 1000):
        xs = mx.random.normal((slots, 1, D)).astype(mx.bfloat16)
        for experts in (E, 2):  # every piece, then one
            si = mx.array(np.sort(rng.integers(0, experts, size=slots)).astype(np.uint32))
            a, b = whole(xs, si, sorted_indices=True), parts(xs, si, sorted_indices=True)
            assert a.shape == b.shape == (slots, 1, n) and np.array_equal(_bits(a), _bits(b))


def test_code_words_left_in_two_dimensions_compute_the_same(ergo, monkeypatch):
    """MLX's shape dimensions are 32-bit, and one of the real model's expert stacks has 2^31 R4
    code words: from that many on the runtime keeps them [tiles, 32] instead of one row. With
    the limit lowered so that every weight is held that way, the logits are still BF16's."""
    from binade.mlx import r4

    src, out = ergo
    monkeypatch.setattr(r4, "DIM_LIMIT", 1)
    ref, model = _reference(src), _packed(out)
    shapes = {m._a["codes"].ndim for _, m in model.named_modules() if hasattr(m, "_a")} | {m._w._a["codes"].ndim for _, m in model.named_modules() if hasattr(m, "_w")}
    assert shapes == {2}
    tokens = np.random.default_rng(2).integers(0, 512, size=120)
    for n in (1, 24, 40, 100):
        x = mx.array(tokens[None, :n])
        assert np.array_equal(_bits(ref(x)), _bits(model(x))), n
    _same_run(ref, model, tokens, chunks=(9, 40))
