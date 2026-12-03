import json
import subprocess
import sys

import mlx.core as mx
import numpy as np
import pytest
from safetensors import safe_open

from binade import st
from binade.pack import pack_meta, pack_model, quant
from binade.unpack import PackedModel


def _model(tmp_path):
    rng = np.random.default_rng(0)
    bf = lambda a: mx.array(a.astype(np.float32)).astype(mx.bfloat16)
    emb = rng.standard_normal((512, 256)) * 0.02
    emb[3, :5] = [np.nan, np.inf, -np.inf, 0.0, -0.0]
    down = rng.standard_normal((256, 300)) * 0.02
    down[7] = 0.5  # a row with one exponent
    tensors = {
        "model.embed_tokens.weight": bf(emb),
        "model.layers.0.self_attn.q_proj.weight": bf(rng.standard_normal((300, 260)) * np.exp(rng.standard_normal((300, 1)))),
        "model.layers.0.experts.gate_up_proj": bf(rng.standard_normal((4, 256, 256)) * 0.01),
        "model.layers.0.mlp.down_proj.weight": bf(down),
        "model.layers.0.input_layernorm.weight": bf(rng.standard_normal(256)),
        "model.layers.0.linear_attn.A_log": mx.array(rng.standard_normal(32).astype(np.float32)),
        "lm_head.weight": bf(rng.standard_normal((512, 256)) * 0.05),
    }
    src = tmp_path / "src"
    src.mkdir()
    mx.save_safetensors(str(src / "model.safetensors"), tensors)
    (src / "config.json").write_text(json.dumps({"model_type": "test", "hidden_size": 256}))
    (src / "tokenizer.json").write_text("{}")
    return src


@pytest.mark.parametrize("version,gpu", [("1", True), ("2", True), ("2", False)])
def test_pack_roundtrip_bit_exact(tmp_path, version, gpu):
    src = _model(tmp_path)
    out = tmp_path / "packed"
    report = pack_model(src, out, chunk=5000, log=lambda *_: None, version=version)
    pm = PackedModel(out, gpu=gpu)
    orig = {i.name: i for i in st.list_tensors(src)}
    assert sorted(pm.names()) == sorted(orig)
    assert set(pm.packed) == {
        "model.embed_tokens.weight",
        "model.layers.0.self_attn.q_proj.weight",
        "model.layers.0.experts.gate_up_proj",
        "model.layers.0.mlp.down_proj.weight",
        "lm_head.weight",
    }
    for name, info in orig.items():
        assert np.array_equal(pm.tensor(name), st.read(info)), name
    assert report["packed_bits"] < 16 * report["packed_numel"]

    # the files are valid safetensors for both readers mlx_lm and HF use
    with safe_open(str(out / "model.safetensors"), framework="numpy") as f:
        keys = set(f.keys())
    assert f"model.layers.0.experts.gate_up_proj.{'idx' if version == '1' else 'bits'}" in keys
    loaded = mx.load(str(out / "model.safetensors"))
    assert loaded["model.layers.0.experts.gate_up_proj.raw"].shape == (4, 256, 256)
    # config.json is the original's; the marker is in binade_pack.json, and older packs that carry it
    # in config.json's quantization_config are still recognized
    assert (out / "config.json").read_bytes() == (src / "config.json").read_bytes()
    assert pack_meta(out) == quant(version)
    old = tmp_path / "old_style"
    old.mkdir()
    (old / "config.json").write_text(json.dumps({**json.loads((src / "config.json").read_text()), "quantization_config": quant(version)}))
    assert pack_meta(old) == quant(version) and pack_meta(src) is None
    index = json.loads((out / "model.safetensors.index.json").read_text())
    assert set(index["weight_map"]) == keys
    assert (out / "tokenizer.json").exists() and (out / "binade_pack.json").exists()


@pytest.mark.parametrize("version", ["1", "2"])
def test_unpack_cli_restores_original_bytes(tmp_path, version):
    src = _model(tmp_path)
    out = tmp_path / "packed"
    pack_model(src, out, chunk=5000, log=lambda *_: None, version=version)
    back = tmp_path / "back"
    subprocess.run([sys.executable, "-m", "binade.unpack", str(out), "--out", str(back)], check=True)
    restored = {i.name: i for i in st.list_tensors(back)}
    for info in st.list_tensors(src):
        r = restored[info.name]
        assert (r.dtype, r.shape) == (info.dtype, info.shape)
        assert np.array_equal(st.read(r), st.read(info)), info.name
    assert "quantization_config" not in json.loads((back / "config.json").read_text())


def _bf16_bits(a):
    """float array -> uint16 BF16 bit patterns (the top half of the float32)."""
    return (np.ascontiguousarray(a, np.float32).view(np.uint32) >> 16).astype(np.uint16)


def _ergo_like(tmp_path, reserve=8192):
    """Two shards named and shaped like Amazon Ergo's (bare expert stacks, wqkv / wo, a float32
    embedding, a scalar), each with a header padded far past its JSON, plus the index and config."""
    rng = np.random.default_rng(1)
    src = tmp_path / "ergo"
    src.mkdir()
    scale = np.exp2(rng.integers(-18, 0, (1, 300, 1)))  # every hidden unit at its own scale
    shards = {
        "model-00001-of-00002.safetensors": [
            ("norm.weight", "F32", rng.standard_normal(256).astype(np.float32)),
            ("output.weight", "BF16", _bf16_bits(rng.standard_normal((512, 256)) * 0.05)),
            ("tok_embeddings.weight", "F32", rng.standard_normal((512, 256)).astype(np.float32)),
        ],
        "model-00002-of-00002.safetensors": [
            ("layers.1.attention.q_norm.weight", "F32", rng.standard_normal(128).astype(np.float32)),
            ("layers.1.attention.wo.weight", "BF16", _bf16_bits(rng.standard_normal((256, 256)) * 0.02)),
            ("layers.1.attention.wqkv.weight", "BF16", _bf16_bits(rng.standard_normal((320, 256)) * 0.02)),
            ("layers.1.feed_forward.down_proj", "BF16", _bf16_bits(rng.standard_normal((4, 300, 256)) * 0.02 * scale)),
            ("layers.1.feed_forward.gate_kernel", "BF16", _bf16_bits(rng.standard_normal((256, 4)))),
            ("layers.1.feed_forward.router_scale", "F32", np.float32(1.5).reshape(())),
            ("layers.1.feed_forward.shared_up_proj", "BF16", _bf16_bits(rng.standard_normal((256, 256)) * 0.02)),
            ("layers.1.feed_forward.up_proj", "BF16", _bf16_bits(rng.standard_normal((4, 256, 300)) * 0.02)),
        ],
    }
    weight_map = {}
    for fname, tensors in shards.items():
        w = st.Writer(src / fname, reserve, {"format": "pt"})
        for name, dtype, a in tensors:
            w.add(name, a, dtype)
            weight_map[name] = fname
        w.close()
    (src / "model.safetensors.index.json").write_text(json.dumps({"metadata": {"total_size": 123}, "weight_map": weight_map}, indent=2))
    (src / "config.json").write_text('{"architectures":["ErgoForCausalLM"],\n "model_type":"ergo"}')
    (src / "tokenizer.json").write_text("{}")
    return src


def _same_files(a, b, names):
    for n in names:
        assert (a / n).read_bytes() == (b / n).read_bytes(), n


@pytest.mark.parametrize("flags", [[], ["--cpu"], ["--cpu", "--jobs", "2"]])
def test_unpack_restores_every_file_byte_for_byte(tmp_path, flags):
    src = _ergo_like(tmp_path)
    out = tmp_path / "packed"
    report = pack_model(src, out, chunk=5000, log=lambda *_: None)
    pm = PackedModel(out)
    assert set(pm.packed) == {
        "output.weight",
        "layers.1.attention.wo.weight",
        "layers.1.attention.wqkv.weight",
        "layers.1.feed_forward.down_proj",
        "layers.1.feed_forward.shared_up_proj",
        "layers.1.feed_forward.up_proj",
    }
    files = sorted(f.name for f in src.iterdir())
    import hashlib

    for f in files:
        if f.endswith(".safetensors"):
            assert report["source_files"][f] == {"bytes": (src / f).stat().st_size, "sha256": hashlib.sha256((src / f).read_bytes()).hexdigest()}
    back = tmp_path / "back"
    subprocess.run([sys.executable, "-m", "binade.unpack", str(out), "--out", str(back), *flags], check=True)
    assert sorted(f.name for f in back.iterdir()) == files
    _same_files(src, back, files)
    r = subprocess.run([sys.executable, "-m", "binade.unpack", str(out), "--check", *flags], capture_output=True, text=True)
    assert r.returncode == 0 and r.stdout.count("matches the source") == 2, r.stdout + r.stderr


def test_unpack_refuses_a_damaged_pack(tmp_path):
    src = _ergo_like(tmp_path)
    out = tmp_path / "packed"
    pack_model(src, out, chunk=5000, log=lambda *_: None)
    shard = out / "model-00002-of-00002.safetensors"
    raw = PackedModel(shard).infos["layers.1.feed_forward.up_proj.raw"]
    with open(shard, "r+b") as f:  # one mantissa bit of one weight
        f.seek(raw.offset + 1000)
        b = f.read(1)
        f.seek(raw.offset + 1000)
        f.write(bytes([b[0] ^ 1]))
    r = subprocess.run([sys.executable, "-m", "binade.unpack", str(out), "--check", "--cpu"], capture_output=True, text=True)
    assert r.returncode != 0 and "the source file's is" in r.stderr
    back = tmp_path / "back"
    r = subprocess.run([sys.executable, "-m", "binade.unpack", str(out), "--out", str(back), "--cpu"], capture_output=True, text=True)
    assert r.returncode != 0 and not (back / shard.name).exists() and not list(back.glob("*.partial"))


def test_a_file_with_a_gap_is_restored_tensor_by_tensor(tmp_path):
    """A data section that is not the tensors back to back cannot be given back byte for byte:
    the pack then holds no source header and unpack writes the tensors under its own."""
    import struct

    src = tmp_path / "src"
    src.mkdir()
    a = _bf16_bits(np.random.default_rng(2).standard_normal((256, 256)) * 0.02)
    b = np.arange(8, dtype=np.float32)
    header = json.dumps({"lm_head.weight": {"dtype": "BF16", "shape": [256, 256], "data_offsets": [0, a.nbytes]}, "b": {"dtype": "F32", "shape": [8], "data_offsets": [a.nbytes + 16, a.nbytes + 16 + b.nbytes]}}).encode()
    (src / "model.safetensors").write_bytes(struct.pack("<Q", len(header)) + header + a.tobytes() + b"\0" * 16 + b.tobytes())
    (src / "config.json").write_text("{}")
    out = tmp_path / "packed"
    report = pack_model(src, out, log=lambda *_: None)
    assert report["source_files"]["model.safetensors"]["sha256"] is None
    back = tmp_path / "back"
    subprocess.run([sys.executable, "-m", "binade.unpack", str(out), "--out", str(back)], check=True)
    restored = {i.name: i for i in st.list_tensors(back)}
    assert np.array_equal(st.read(restored["lm_head.weight"]), a) and np.array_equal(st.read(restored["b"]), b)
    r = subprocess.run([sys.executable, "-m", "binade.unpack", str(out), "--check"], capture_output=True, text=True)
    assert r.returncode != 0 and "no source hash" in r.stderr


def test_pack_cli_reports_a_model_with_nothing_to_pack(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    w = st.Writer(src / "model.safetensors", 1024)
    w.add("some.unknown.matrix", _bf16_bits(np.ones((256, 256))), "BF16")
    w.close()
    (src / "config.json").write_text("{}")
    r = subprocess.run([sys.executable, "-m", "binade.pack", str(src), "--out", str(tmp_path / "p")], capture_output=True, text=True)
    assert r.returncode == 0 and "no tensor in the classes" in r.stdout
    r = subprocess.run([sys.executable, "-m", "binade.cli", "pack", str(src), "--out", str(tmp_path / "q"), "--classes", "linear,other"], capture_output=True, text=True)
    assert r.returncode == 0 and "bits/weight" in r.stdout


def test_unpack_only_and_report(tmp_path):
    src = _ergo_like(tmp_path)
    out = tmp_path / "packed"
    pack_model(src, out, chunk=5000, log=lambda *_: None)
    back, report = tmp_path / "back", tmp_path / "r" / "report.json"
    subprocess.run([sys.executable, "-m", "binade.unpack", str(out), "--out", str(back), "--cpu", "--only", "model-00002-*", "--report", str(report)], check=True)
    assert sorted(f.name for f in back.iterdir()) == ["model-00002-of-00002.safetensors"]  # the one file, and none of the checkpoint's other files
    _same_files(src, back, ["model-00002-of-00002.safetensors"])
    r = json.loads(report.read_text())
    assert r["files"] == 1 and r["all_match_source_sha256"] and r["mode"] == "restore" and r["decoder"] == "numpy"
    assert r["results"][0]["sha256"] == json.loads((out / "binade_pack.json").read_text())["source_files"]["model-00002-of-00002.safetensors"]["sha256"]


def test_unpack_goes_on_where_it_stopped(tmp_path):
    from binade.unpack import unpack

    src = _ergo_like(tmp_path)
    out = tmp_path / "packed"
    pack_model(src, out, chunk=5000, log=lambda *_: None)
    names = ["model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"]
    quiet = lambda *a, **k: None  # noqa: E731

    # restore: the first run stops after one file; the rerun leaves that file alone and writes the other
    back = tmp_path / "back"
    unpack(str(out), back, 1, False, only="model-00001-*", log=quiet)
    (back / (names[1] + ".partial")).write_bytes(b"cut off")  # what an interrupted file leaves
    stamp = (back / names[0]).stat().st_mtime_ns
    results = unpack(str(out), back, 1, False, log=quiet)
    assert [r.get("resumed", False) for r in results] == [True, False]
    assert (back / names[0]).stat().st_mtime_ns == stamp
    _same_files(src, back, names + ["config.json", "model.safetensors.index.json"])
    assert not (back / (names[1] + ".partial")).exists()
    # a file of the wrong size is not taken for a restored one
    (back / names[0]).write_bytes(b"short")
    assert [r.get("resumed", False) for r in unpack(str(out), back, 1, False, log=quiet)] == [False, True]
    _same_files(src, back, names)

    # check: the report is written after every file, and a rerun decodes only what it does not list
    report = tmp_path / "check.json"
    cmd = [sys.executable, "-m", "binade.unpack", str(out), "--check", "--cpu", "--jobs", "1", "--report", str(report)]
    subprocess.run(cmd, check=True)
    first = json.loads(report.read_text())
    assert first["complete"] and first["runs"] == 1 and first["files"] == 2 and first["all_match_source_sha256"]
    first["results"] = first["results"][:1]  # as if the run had stopped after one file
    first["complete"] = False
    report.write_text(json.dumps(first))
    done = subprocess.run(cmd, check=True, capture_output=True, text=True).stdout
    assert "1 of 2 files checked by an earlier run" in done
    second = json.loads(report.read_text())
    assert second["complete"] and second["runs"] == 2 and second["files"] == 2 and second["all_match_source_sha256"]
    assert [r.get("resumed", False) for r in second["results"]] == [True, False]
    # another run's report is not continued
    assert subprocess.run([sys.executable, "-m", "binade.unpack", str(out / names[0]), "--check", "--cpu", "--report", str(report)], capture_output=True).returncode != 0


def test_unpack_refuses_an_incomplete_pack(tmp_path):
    from binade.unpack import unpack

    src = _ergo_like(tmp_path)
    out = tmp_path / "packed"
    pack_model(src, out, chunk=5000, log=lambda *_: None)
    (out / "model-00002-of-00002.safetensors").unlink()  # as if the pack were still being uploaded
    with pytest.raises(ValueError, match="1 of the pack's 2 weight files are not there"):
        unpack(str(out), tmp_path / "back", 1, False, log=lambda *a, **k: None)
    assert not (tmp_path / "back" / "config.json").exists()
    # one file on request is still served
    r = unpack(str(out), None, 1, False, only="model-00001-*", log=lambda *a, **k: None)
    assert len(r) == 1 and r[0]["exact"]
