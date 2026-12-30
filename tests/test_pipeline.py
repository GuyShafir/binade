"""A model in stages (binade.mlx.pipeline): the logits are the one-process model's, bit for bit."""

import json

import mlx.core as mx
import numpy as np
import pytest
from mlx.utils import tree_flatten
from mlx_lm.generate import generate_step
from mlx_lm.models import gemma4_text, llama
from mlx_lm.models.cache import make_prompt_cache
from mlx_lm.utils import load_model

from binade.mlx.loader import load_packed_model
from binade.mlx.pipeline import Pipeline, split
from binade.mlx.r4 import convert
from binade.pack import pack_model


def _bits(a: mx.array) -> np.ndarray:
    return np.array(a.view(mx.uint16) if a.dtype == mx.bfloat16 else a)


def _llama(tmp_path, tied: bool, layers: int = 5):
    config = {
        "model_type": "llama",
        "hidden_size": 256,
        "num_hidden_layers": layers,
        "intermediate_size": 640,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "rms_norm_eps": 1e-5,
        "vocab_size": 512,
        "rope_theta": 10000.0,
        "tie_word_embeddings": tied,
    }
    mx.random.seed(0)
    model = llama.Model(llama.ModelArgs.from_dict(config))
    weights = {k: (v * 40).astype(mx.bfloat16) for k, v in tree_flatten(model.parameters())}
    src = tmp_path / "src"
    src.mkdir()
    mx.save_safetensors(str(src / "model.safetensors"), weights)
    (src / "config.json").write_text(json.dumps(config))
    return src


def _gemma_moe(tmp_path, per_layer: int = 0):
    """Five Gemma 4 layers with experts: sliding and full attention (two kinds of cache and of
    mask), layers that return a tuple, and a head tied to the embedding."""
    config = {
        "model_type": "gemma4_text",
        "hidden_size": 256,
        "num_hidden_layers": 5,
        "intermediate_size": 336,
        "num_attention_heads": 2,
        "head_dim": 64,
        "global_head_dim": 128,
        "num_key_value_heads": 2,
        "num_global_key_value_heads": 1,
        "attention_k_eq_v": True,
        "hidden_size_per_layer_input": per_layer,
        "num_kv_shared_layers": 0,
        "vocab_size": 512,
        "vocab_size_per_layer_input": 512,
        "enable_moe_block": True,
        "num_experts": 8,
        "top_k_experts": 2,
        "moe_intermediate_size": 320,
        "use_double_wide_mlp": False,
        "sliding_window": 16,
        "layer_types": ["sliding_attention", "sliding_attention", "full_attention", "sliding_attention", "full_attention"],
        "tie_word_embeddings": True,
    }
    mx.random.seed(1)
    model = gemma4_text.Model(gemma4_text.ModelArgs.from_dict(config))
    flat = dict(tree_flatten(model.parameters()))
    weights = {}
    for k, v in flat.items():
        v = (v * 8).astype(mx.bfloat16) if v.ndim >= 2 else v.astype(mx.bfloat16)
        if ".switch_glu.gate_proj.weight" in k:
            up = (flat[k.replace("gate_proj", "up_proj")] * 8).astype(mx.bfloat16)
            weights[k.replace(".switch_glu.gate_proj.weight", ".gate_up_proj")] = mx.concatenate([v, up], axis=1)
        elif ".switch_glu.down_proj.weight" in k:
            weights[k.replace(".switch_glu.down_proj.weight", ".down_proj")] = v
        elif ".switch_glu.up_proj.weight" not in k:
            weights[k] = v
    src = tmp_path / "src"
    src.mkdir()
    mx.save_safetensors(str(src / "model.safetensors"), weights)
    (src / "config.json").write_text(json.dumps(config))
    return src


def _one_process(out):
    model, _ = load_packed_model(out)
    convert(model)
    return model


def _same_run(a, b, tokens: np.ndarray, chunks: tuple, steps: int = 4) -> None:
    """Models a and b fed the same prompt in the same chunks, then token by token: every call's
    logits are equal bit for bit."""
    ca, cb = make_prompt_cache(a), make_prompt_cache(b)
    at = 0
    for n in (*chunks, *([1] * steps)):
        piece = mx.array(tokens[None, at : at + n])
        x, y = a(piece, cache=ca), b(piece, cache=cb)
        mx.eval(x, y)
        assert x.dtype == y.dtype and x.shape == y.shape
        assert np.array_equal(_bits(x), _bits(y)), (at, n)
        at += n


def test_split_balances_the_largest_stage():
    assert split([10] * 6, 0, 0, 3) == [(0, 2), (2, 4), (4, 6)]
    b = split([10] * 6, 20, 0, 3)  # the embedding takes most of the first stage
    assert b[0] == (0, 1) and max(20 + 10, *(10 * (y - x) for x, y in b[1:])) == 30
    assert split([10, 10, 10, 10, 40], 0, 0, 2) == [(0, 4), (4, 5)]
    assert split([5, 5], 0, 0, 1) == [(0, 2)]
    for stages in (1, 2, 3, 4):
        b = split([3, 9, 2, 7, 7, 1, 8], 4, 6, stages)
        assert b[0][0] == 0 and b[-1][1] == 7 and all(x[1] == y[0] and x[0] < x[1] for x, y in zip(b, b[1:]))
    with pytest.raises(ValueError):
        split([1, 2], 0, 0, 3)


@pytest.mark.parametrize("tied", [False, True])
def test_llama_in_stages_is_the_one_process_model(tmp_path, tied):
    src = _llama(tmp_path, tied)
    out = tmp_path / "packed"
    pack_model(src, out, log=lambda *_: None)
    ref, _ = load_model(src)
    one = _one_process(out)
    pipe = Pipeline(out, stages=3)
    assert len(pipe.bounds) == 3 and pipe.bounds[0][0] == 0 and pipe.bounds[-1][1] == 5
    pipe.warm()  # a token through every stage before the first request; nothing of it stays
    tokens = np.random.default_rng(3).integers(0, 512, size=64)
    full = mx.array(tokens[None, :24])
    a, b, c = ref(full), one(full), pipe(full)
    mx.eval(a, b, c)
    assert np.array_equal(_bits(a), _bits(c)) and np.array_equal(_bits(b), _bits(c))
    _same_run(one, pipe, tokens, chunks=(9, 20, 1, 7))
    _same_run(ref, pipe, tokens, chunks=(30,))

    # generation reads the last position only, and the head then runs on one row
    last = pipe(full[:, :1], last_only=True)
    assert last.shape == (1, 1, 512) and np.array_equal(_bits(last), _bits(one(full[:, :1])))
    assert pipe(full, last_only=True).shape == (1, 1, 512)
    pipe.last_only = True
    p = mx.array(tokens[:11])
    want = [(int(t), _bits(lp).tobytes()) for t, lp in generate_step(p, one, max_tokens=12)]
    got = [(int(t), _bits(lp).tobytes()) for t, lp in generate_step(p, pipe, max_tokens=12)]
    assert got == want
    mem = pipe.memory()
    assert len(mem) == 3 and all(m["active"] > 0 for m in mem)
    pipe.close()


def test_gemma_moe_in_stages_is_the_one_process_model(tmp_path):
    src = _gemma_moe(tmp_path)
    out = tmp_path / "packed"
    pack_model(src, out, log=lambda *_: None)
    ref, _ = load_model(src)
    one = _one_process(out)
    tokens = np.random.default_rng(5).integers(0, 512, size=96)
    for bounds in ([(0, 1), (1, 3), (3, 5)], [(0, 2), (2, 5)], [(0, 4), (4, 5)]):  # the first sliding and the first full layer in a different stage each time
        pipe = Pipeline(out, bounds=bounds)
        full = mx.array(tokens[None, :40])  # longer than the sliding window
        a, b = one(full), pipe(full)
        mx.eval(a, b)
        assert np.array_equal(_bits(a), _bits(b)), bounds
        _same_run(one, pipe, tokens, chunks=(10, 20, 3, 25))
        pipe.close()
    pipe = Pipeline(out, stages=3)
    _same_run(ref, pipe, tokens, chunks=(40,))
    pipe.close()


def test_the_bf16_checkpoint_in_stages_is_the_stock_model(tmp_path):
    src = _llama(tmp_path, tied=True)
    ref, _ = load_model(src)
    pipe = Pipeline(src, stages=2, reference=True)
    tokens = np.random.default_rng(7).integers(0, 512, size=48)
    _same_run(ref, pipe, tokens, chunks=(17, 9))
    pipe.close()


def test_a_model_with_per_layer_embeddings_is_not_split(tmp_path):
    src = _gemma_moe(tmp_path, per_layer=64)
    out = tmp_path / "packed"
    pack_model(src, out, log=lambda *_: None)
    with pytest.raises(NotImplementedError):
        Pipeline(out, stages=2)
    pipe = Pipeline(out, stages=1)  # one stage is the whole model
    one = _one_process(out)
    full = mx.array(np.random.default_rng(9).integers(0, 512, size=(1, 12)))
    a, b = one(full), pipe(full)
    mx.eval(a, b)
    assert np.array_equal(_bits(a), _bits(b))
    pipe.close()


def test_stages_waiting_on_ports_are_the_one_process_model(tmp_path):
    """Stages started on their own (as on other machines) and reached over TCP, each holding
    only the files of its layers."""
    import shutil
    import subprocess
    import sys

    src = _llama(tmp_path, tied=False, layers=4)
    out = tmp_path / "packed"
    pack_model(src, out, log=lambda *_: None)
    one = _one_process(out)
    key = tmp_path / "key"
    key.write_bytes(b"a shared secret")
    procs, remotes = [], []
    try:
        for _ in range(2):
            p = subprocess.Popen([sys.executable, "-m", "binade.mlx.stage", "--port", "0", "--host", "127.0.0.1", "--authkey-file", str(key)], stdout=subprocess.PIPE, text=True)
            procs.append(p)
            host, port = p.stdout.readline().strip().rsplit(" ", 1)[-1].rsplit(":", 1)
            remotes.append((host, int(port)))
        pipe = Pipeline(out, bounds=[(0, 3), (3, 4)], remotes=remotes, authkey=b"a shared secret")
        tokens = np.random.default_rng(13).integers(0, 512, size=64)
        _same_run(one, pipe, tokens, chunks=(9, 20, 1, 7))
        assert len(pipe.memory()) == 2
        pipe.close()
        assert [p.wait(timeout=30) for p in procs] == [0, 0]
    finally:
        for p in procs:
            if p.poll() is None:
                p.kill()
    with pytest.raises(Exception):  # nothing listens there any more
        Pipeline(out, bounds=[(0, 3), (3, 4)], remotes=remotes, authkey=b"a shared secret")


def test_a_copied_session_goes_on_alone(tmp_path):
    """mlx-lm's server keeps a conversation's cache and continues from deep copies of it. A copy
    of a pipeline's session has the original's keys and values in every stage, then its own."""
    import copy

    src = _llama(tmp_path, False)
    out = tmp_path / "packed"
    pack_model(src, out, log=lambda *_: None)
    one = _one_process(out)
    pipe = Pipeline(out, stages=3)
    tokens = np.random.default_rng(5).integers(0, 512, size=48)

    def same(piece, ca, cb):
        piece = mx.array(piece[None])
        assert np.array_equal(_bits(one(piece, cache=ca)), _bits(pipe(piece, cache=cb)))

    ca, cb = make_prompt_cache(one), make_prompt_cache(pipe)
    assert cb[0].nbytes == 0
    same(tokens[:20], ca, cb)
    held = cb[0].nbytes
    assert held > 0
    ca2, cb2 = copy.deepcopy(ca), copy.deepcopy(cb)
    assert cb2[0].id != cb[0].id and cb2[0].nbytes == held
    same(tokens[20:31], ca2, cb2)  # the copy and the original go different ways
    same(tokens[31:40], ca, cb)
    same(tokens[40:41], ca2, cb2)
    same(tokens[41:42], ca, cb)
    gone = cb2[0].id
    del cb2
    assert pipe._held(gone) == 0 and cb[0].nbytes > 0  # a handle that is gone is dropped in the stages
    pipe.close()


def test_one_stage_for_each_gpu_of_a_machine(tmp_path):
    """binade stage --all-gpus: a stage process for each GPU the machine has, on consecutive ports."""
    import os
    import socket
    import subprocess
    import sys

    from binade.mlx import cuda_kernels

    if cuda_kernels.available():  # the two stages take GPUs 0 and 1: with one NVIDIA GPU the second never starts, and its line is waited for without end
        r = subprocess.run(["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"], capture_output=True, text=True)
        if len(r.stdout.split()) < 2:
            pytest.skip("on a CUDA machine this test needs two GPUs")
    src = _llama(tmp_path, tied=True, layers=4)
    out = tmp_path / "packed"
    pack_model(src, out, log=lambda *_: None)
    one = _one_process(out)
    for _ in range(20):  # two free ports in a row
        with socket.socket() as a, socket.socket() as b:
            a.bind(("127.0.0.1", 0))
            port = a.getsockname()[1]
            try:
                b.bind(("127.0.0.1", port + 1))
                break
            except OSError:
                continue
    p = subprocess.Popen([sys.executable, "-c", "from binade.cli import main; main()", "stage", "--port", str(port), "--host", "127.0.0.1", "--all-gpus"],
                         stdout=subprocess.PIPE, text=True, env={**os.environ, "CUDA_VISIBLE_DEVICES": "0,1"})
    try:
        said = sorted(p.stdout.readline().strip() for _ in range(2))
        assert said == [f"stage listening on 127.0.0.1:{port}", f"stage listening on 127.0.0.1:{port + 1}"]
        pipe = Pipeline(out, remotes=[("127.0.0.1", port), ("127.0.0.1", port + 1)])
        assert len(pipe.bounds) == 2
        _same_run(one, pipe, np.random.default_rng(17).integers(0, 512, size=40), chunks=(9, 12))
        pipe.close()
        assert p.wait(timeout=30) == 0
    finally:
        if p.poll() is None:
            p.kill()
