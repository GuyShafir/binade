"""binade serve: mlx_lm.server's model provider loads Binade packs onto the R4 runtime and stock
models as mlx-lm does."""

from argparse import Namespace

import mlx.core as mx
import numpy as np
from mlx_lm.generate import generate_step

from binade.mlx import serve
from binade.pack import pack_model
from test_runtime import _tiny_llama


def _with_tokenizer(src):
    """A word-level tokenizer over the tiny model's 512-token vocabulary, so mlx-lm's loaders find one."""
    from tokenizers import Tokenizer, models

    Tokenizer(models.WordLevel(vocab={f"t{i}": i for i in range(512)}, unk_token="t0")).save(str(src / "tokenizer.json"))
    (src / "tokenizer_config.json").write_text('{"eos_token": "t1", "model_max_length": 512}')
    return src


def _provider(model, draft=None):
    import mlx_lm.server as server

    server.load = serve.load
    args = Namespace(model=str(model), adapter_path=None, draft_model=draft, trust_remote_code=False, chat_template=None,
                     use_default_chat_template=False, pipeline=False)
    return server.ModelProvider(args)


def test_provider_loads_pack_and_stock(tmp_path):
    src = _with_tokenizer(_tiny_llama(tmp_path, True))
    out = tmp_path / "packed"
    pack_model(src, out, log=lambda *_: None)
    p = _provider(out)
    model, tok = p.load("default_model")
    kinds = [type(m).__name__ for _, m in model.named_modules()]
    assert "R4Linear" in kinds and "BinadeLinear" not in kinds
    ref, _ = p.load(str(src))  # switching to the stock model by path
    assert "R4Linear" not in [type(m).__name__ for _, m in ref.named_modules()]
    prompt = mx.array([1, 5, 77, 300, 42, 511, 0, 9])
    a = [int(t) for t, _ in generate_step(prompt, model, max_tokens=8)]
    b = [int(t) for t, _ in generate_step(prompt, ref, max_tokens=8)]
    assert a == b


def test_adapter_refused_on_pack(tmp_path):
    import pytest

    src = _tiny_llama(tmp_path, False)
    out = tmp_path / "packed"
    pack_model(src, out, log=lambda *_: None)
    with pytest.raises(ValueError, match="adapters"):
        serve.load(str(out), adapter_path=str(tmp_path))


def test_self_draft_in_provider(tmp_path):
    """--draft-model self: the provider's draft is a 4-bit copy built from the loaded pack."""
    src = _with_tokenizer(_tiny_llama(tmp_path, True))
    out = tmp_path / "packed"
    pack_model(src, out, log=lambda *_: None)
    p = _provider(out, draft="self")
    p.load("default_model", None, "default_model")
    assert p.draft_model is not None and "QuantizedLinear" in {type(m).__name__ for _, m in p.draft_model.named_modules()}
    assert p.is_batchable is False  # mlx-lm serves speculative requests one at a time
    from mlx_lm.generate import speculative_generate_step

    prompt = mx.array([1, 5, 77, 300, 42, 511, 0, 9])
    a = [int(t) for t, _ in generate_step(prompt, p.model, max_tokens=12)]
    b = [int(t) for t, _, _ in speculative_generate_step(prompt, p.model, p.draft_model, num_draft_tokens=3, max_tokens=12)]
    assert a == b


def test_self_draft_needs_a_pack_first(monkeypatch):
    import pytest

    monkeypatch.setattr(serve, "_last_pack", None)
    with pytest.raises(ValueError, match="loaded first"):
        serve.load("self")


def test_stage_options():
    import pytest

    assert serve.stage_options(["--model", "m", "--port", "1"]) == (None, ["--model", "m", "--port", "1"])
    assert serve.stage_options(["--model", "m", "--stages", "auto"]) == ({}, ["--model", "m"])
    assert serve.stage_options(["--stages", "3", "--model", "m"]) == ({"stages": 3}, ["--model", "m"])
    kw, rest = serve.stage_options(["--stage-hosts", "a:7001,b.example:7002", "--stage-bounds", "0-3,3-6", "--stage-partial", "--max-tokens", "9"])
    assert kw == {"remotes": [("a", 7001), ("b.example", 7002)], "bounds": [(0, 3), (3, 6)], "partial": True} and rest == ["--max-tokens", "9"]
    for bad in (["--stages", "0"], ["--stages", "2", "--draft-model", "self"], ["--stage-hosts", "a"], ["--stage-bounds", "0:3"], ["--stage-partial"]):
        with pytest.raises(SystemExit):
            serve.stage_options(bad)


def test_serve_in_stages_answers_as_one_process(tmp_path):
    """binade serve --stages over HTTP: two turns of a conversation (the second continues from a
    copy of the first one's cache, in the stages) give the text the one-process server gives when
    it too serves one request at a time. The requests carry a seed for that: without one mlx-lm
    sends a one-process server's requests through its batch generator, whose caches give attention
    a mask array even for one token, and on MLX's CUDA backend that pass does not round as the
    one without a mask does, with stock BF16 weights too (scripts/batched_path_check.py)."""
    import json
    import socket
    import subprocess
    import sys
    import time
    import urllib.request

    from tokenizers import Tokenizer, models, pre_tokenizers

    src = _tiny_llama(tmp_path, False)
    tok = Tokenizer(models.WordLevel(vocab={f"t{i}": i for i in range(512)}, unk_token="t0"))
    tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tok.save(str(src / "tokenizer.json"))
    (src / "tokenizer_config.json").write_text('{"eos_token": "t1", "model_max_length": 512}')
    out = tmp_path / "packed"
    pack_model(src, out, log=lambda *_: None)

    def conversation(extra: list) -> list:
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        log = open(tmp_path / f"server_{len(extra)}.log", "w")
        server = subprocess.Popen([sys.executable, "-c", "from binade.cli import main; main()", "serve", "--model", str(out), "--port", str(port), *extra], stdout=log, stderr=log)
        url = f"http://127.0.0.1:{port}/v1/"

        def post(prompt):
            req = urllib.request.Request(url + "completions", json.dumps({"prompt": prompt, "max_tokens": 10, "temperature": 0.0, "seed": 0}).encode(), {"Content-Type": "application/json"})
            return json.loads(urllib.request.urlopen(req, timeout=300).read())

        try:
            for _ in range(600):
                try:
                    urllib.request.urlopen(url + "models", timeout=5).read()
                    break
                except OSError:
                    assert server.poll() is None, (tmp_path / f"server_{len(extra)}.log").read_text()[-3000:]
                    time.sleep(0.2)
            first = "t5 t77 t300 t42 t511 t9"
            a = post(first)
            second = f"{first} {a['choices'][0]['text'].strip()} t33 t120 t7"
            b = post(second)
            return [a["choices"][0]["text"], b["choices"][0]["text"], a["usage"]["completion_tokens"], b["usage"]["prompt_tokens_details"]["cached_tokens"]]
        finally:
            server.terminate()
            server.wait(timeout=30)
            log.close()

    want = conversation([])
    got = conversation(["--stages", "2"])
    assert got == want
    assert want[2] == 10 and want[3] == 16  # the second turn reused the first one's prompt and answer

    # the same with the stages started on their own and waiting on ports, as on other machines
    key = tmp_path / "key"
    key.write_bytes(b"a shared secret")
    stages, hosts = [], []
    try:
        for _ in range(2):
            p = subprocess.Popen([sys.executable, "-m", "binade.mlx.stage", "--port", "0", "--host", "127.0.0.1", "--authkey-file", str(key)], stdout=subprocess.PIPE, text=True)
            stages.append(p)
            hosts.append(p.stdout.readline().strip().rsplit(" ", 1)[-1])
        assert conversation(["--stage-hosts", ",".join(hosts), "--stage-authkey-file", str(key), "--stage-bounds", "0-1,1-2", "--stage-partial"]) == want
        assert [p.wait(timeout=30) for p in stages] == [0, 0]  # a stage ends when its server goes
    finally:
        for p in stages:
            if p.poll() is None:
                p.kill()
