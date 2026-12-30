"""One stage of a pipeline (binade.mlx.pipeline): the process that holds a run of consecutive
layers on one GPU.

A stage loads the model as every Binade model is loaded, lazily, and keeps only the layers
first..last-1. It then runs the model's own forward pass, unchanged, with portals in the places
of the layers it does not hold:

- a layer before `first` returns the hidden state the stage was sent (what the previous stage's
  last layer put out, bit for bit) in place of whatever it was given;
- the layer at `last` ends the pass: the hidden state that reached it goes to the next stage.

So every layer runs the code, the kernels and the summation order it runs in one process, on
the same inputs, and the masks, positions and caches come from the model's own code. The last
stage runs on through the final norm and the output head and returns logits.

Layers a stage does not hold are never read from disk: their arrays are lazy and are dropped
with the layer. Outside the layers, the first stage holds the token embedding and the last
stage the norm and the head (and the embedding again when the head is tied to it).

A stage on another machine waits for its pipeline on a port:

    CUDA_VISIBLE_DEVICES=3 binade stage --port 7003 --authkey-file key
    binade stage --port 7000 --authkey-file key --all-gpus      # one per GPU: ports 7000, 7001, ...

The pipeline connects (Pipeline(remotes=[(host, port), ...])), names the model and the layers,
and the stage loads them from that machine's own copy of the model's files and serves until the
connection closes. Messages are Python pickles authenticated with the shared key
(multiprocessing.connection): for machines and a network you control.
"""

import argparse
import copy
import traceback
from multiprocessing.connection import Listener
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx.utils import tree_flatten
from mlx_lm.models.cache import KVCache, RotatingKVCache, _BaseCache, make_prompt_cache
from mlx_lm.utils import load_model

from . import r4
from .loader import _set, load_packed_model, model_classes
from .slow_linear import BinadeEmbedding

BITS = {mx.bfloat16: mx.uint16}  # numpy has no bfloat16: such an array crosses as its bits


def to_wire(a: mx.array) -> tuple:
    """(bytes, dtype name, shape) of an evaluated array, its bits unchanged."""
    u = a.view(BITS[a.dtype]) if a.dtype in BITS else a
    return np.asarray(u).tobytes(), str(a.dtype).rsplit(".", 1)[-1], tuple(a.shape)


def from_wire(w: tuple) -> mx.array:
    data, dtype, shape = w
    if dtype == "bfloat16":
        return mx.array(np.frombuffer(data, np.uint16).reshape(shape)).view(mx.bfloat16)
    return mx.array(np.frombuffer(data, getattr(np, dtype)).reshape(shape))


class Handoff(Exception):
    """Raised by the portal at a stage's end; carries the hidden state for the next stage."""

    def __init__(self, h):
        self.h = h


class Portal(nn.Module):
    """Stands where a layer the stage does not hold was. Keeps the layer's plain attributes
    (layer_type, use_sliding, is_linear: what a model's forward pass reads to pick a mask)."""

    def __init__(self, layer, stage, end: bool, tuple_result: bool):
        super().__init__()
        for k, v in vars(layer).items():
            if not k.startswith("_") and isinstance(v, (bool, int, float, str, type(None))):
                setattr(self, k, v)
        self._stage, self._end, self._tuple = stage, end, tuple_result

    def __call__(self, h, *args, **kwargs):
        if self._end:
            raise Handoff(h)
        # a model takes its masks from the caches of particular layers (the first of each
        # kind), so the cache of a layer held elsewhere still has to count the tokens: it is
        # given keys and values of width zero
        cache = kwargs.get("cache")
        if cache is None:
            cache = next((a for a in args if isinstance(a, _BaseCache)), None)
        if isinstance(cache, (KVCache, RotatingKVCache)):
            z = mx.zeros((h.shape[0], 1, h.shape[1], 0), dtype=h.dtype)
            cache.update_and_fetch(z, z)
        h = self._stage.inbox
        return (h, None, None) if self._tuple else h


class LastPosition(nn.Module):
    """The model's last layer, returning only the last position when the stage is asked for the
    last position's logits: the norm and the head then run on one row, as they do in a decode
    step, instead of on every row of a prompt whose logits nobody reads."""

    def __init__(self, layer, stage):
        super().__init__()
        for k, v in vars(layer).items():
            if not k.startswith("_") and isinstance(v, (bool, int, float, str, type(None))):
                setattr(self, k, v)
        self.inner = layer
        self._stage = stage

    def __call__(self, h, *args, **kwargs):
        out = self.inner(h, *args, **kwargs)
        if not self._stage.last_only:
            return out
        if isinstance(out, tuple):
            return (out[0][:, -1:, :], *out[1:])
        return out[:, -1:, :]


class Blank(nn.Module):
    """A token embedding the stage has no use for: the first portal replaces its output."""

    def __init__(self, dims: int):
        super().__init__()
        self._dims = dims

    def __call__(self, ids):
        return mx.zeros((*ids.shape, self._dims), dtype=mx.bfloat16)


def load_lazy(path, reference: bool, strict: bool = True):
    """(model, config) with nothing read yet: a packed model, or the stock BF16 one. strict=False
    accepts a directory that holds only some of the model's files."""
    if reference:
        return load_model(Path(path), lazy=True, strict=strict, get_model_classes=model_classes(None, []))
    return load_packed_model(path, lazy=True, strict=strict)


def layers_prefix(model) -> str:
    """The module path of the model's list of layers."""
    first = model.layers[0]
    return next(name for name, m in model.named_modules() if m is first).rsplit(".", 1)[0]


def check_splittable(config: dict) -> None:
    c = config.get("text_config") or config
    if c.get("num_kv_shared_layers") or c.get("hidden_size_per_layer_input"):
        raise NotImplementedError("a model whose layers share keys and values or take per-layer embeddings (Gemma 4 E2B, E4B) runs in one stage")


class Stage:
    def __init__(self, path, first: int, last: int, reference: bool = False, cache_limit_gb: float | None = 2, log=None, partial: bool = False):
        """partial: `path` may hold only the files of this stage's layers (a machine that runs
        layers 3 to 5 of a 2 TB model downloads their shards, not the model); every parameter the
        stage runs must still come from the files."""
        if cache_limit_gb is not None:
            mx.set_cache_limit(int(cache_limit_gb * (1 << 30)))
        model, config = load_lazy(path, reference, strict=not partial)
        layers = model.layers
        n = len(layers)
        if not 0 <= first < last <= n:
            raise ValueError(f"stage {first}..{last} of a model with {n} layers")
        whole = first == 0 and last == n
        if not whole:
            check_splittable(config)
        prefix = layers_prefix(model)
        if partial:
            names = [k for k, _ in tree_flatten(model.parameters())]
            tied = not any(".lm_head." in f".{k}" for k in names)

            def runs(k: str) -> bool:
                if k.startswith(prefix + "."):
                    return first <= int(k[len(prefix) + 1 :].split(".", 1)[0]) < last
                return (first == 0 or (last == n and tied)) if "embed" in k else last == n

            missing = sorted(k for k in names if runs(k) and k not in model._loaded)
            if missing:
                raise FileNotFoundError(f"layers {first} to {last - 1}: {len(missing)} of their parameters are not in the files of {path} ({missing[0]}, ...)")
        tuple_result = str(config.get("model_type", "")).startswith("gemma4")  # its layers return (h, keys and values, offset)
        self.model, self.first, self.last, self.n = model, first, last, n
        self.inbox, self.last_only, self.sessions = None, False, {}
        for i in range(n):
            if not first <= i < last:
                layers[i] = Portal(layers[i], self, end=i == last, tuple_result=tuple_result)
        if last == n:
            layers[n - 1] = LastPosition(layers[n - 1], self)
        if not reference:
            outside = [(p, m) for p, m in model.named_modules() if not p.startswith(prefix + ".")]
            tied = not any(p.rsplit(".", 1)[-1] == "lm_head" for p, _ in outside)
            for p, m in outside:
                if isinstance(m, BinadeEmbedding) and not (first == 0 or (last == n and tied)):
                    _set(model, p, Blank(m.weight["raw"].shape[-1]))
            # outside the layers: the embedding where it is still there, the rest in the last stage
            keep = {p for p, m in model.named_modules() if p.startswith(prefix + ".") or last == n or isinstance(m, BinadeEmbedding)}
            r4.convert(model, log, only=keep.__contains__)
            mx.clear_cache()

    def run(self, session, tokens: tuple, h: tuple | None, last_only: bool) -> tuple:
        """Run the stage's layers on `tokens` (the first stage) or on the hidden state `h` the
        previous stage sent. Returns ("hidden" | "logits", array on the wire)."""
        cache = None
        if session is not None:
            cache = self.sessions.get(session)
            if cache is None:
                cache = self.sessions[session] = make_prompt_cache(self.model)
        self.inbox = from_wire(h) if h is not None else None
        self.last_only = last_only
        try:
            out, kind = self.model(from_wire(tokens), cache=cache), "logits"
        except Handoff as e:
            out, kind = e.h, "hidden"
        # the caches of the layers past this stage's end were not touched and hold nothing yet
        mx.eval(out, [c.state for c in cache[: self.last]] if cache else [])
        self.inbox = None
        return kind, to_wire(out)

    def copy(self, session, new) -> None:
        """Session `new` starts as a copy of `session`: the same keys and values, then its own
        (a server keeps a conversation's cache and continues from copies of it)."""
        cache = self.sessions.get(session)
        if cache is not None:
            self.sessions[new] = copy.deepcopy(cache)

    def held(self, session) -> int:
        """Bytes of keys and values this stage holds for a session."""
        return sum(c.nbytes for c in self.sessions.get(session, ()) if not c.empty())

    def memory(self) -> dict:
        return {"active": mx.get_active_memory(), "peak": mx.get_peak_memory(), "cache": mx.get_cache_memory()}


def serve(conn, path, first: int, last: int, reference: bool, cache_limit_gb, partial: bool = False) -> None:
    """The stage process: build the stage, then answer the pipeline's messages until it closes."""
    try:
        stage = Stage(path, first, last, reference, cache_limit_gb, partial=partial)
        conn.send(("ready", stage.memory()))
    except Exception:
        conn.send(("error", traceback.format_exc()))
        return
    while True:
        try:
            msg = conn.recv()
        except EOFError:
            return
        op = msg[0]
        if op == "stop":
            return
        if op == "drop":
            stage.sessions.pop(msg[1], None)
            continue
        try:
            conn.send(("ok", stage.run(*msg[1:]) if op == "run" else stage.copy(*msg[1:]) if op == "copy" else stage.held(msg[1]) if op == "held" else stage.memory()))
        except Exception:
            conn.send(("error", traceback.format_exc()))


def listen(port: int, host: str = "0.0.0.0", authkey: bytes | None = None, announce=print) -> None:
    """Wait for one pipeline on host:port (port 0: any free port, announced), then be the stage
    it asks for: its first message is ("load", model path or repo id, first layer, end layer,
    reference, cache limit in GB, partial). The model is found on this machine: a directory, or a
    repo id, downloaded if it is not in the cache (with partial, the files of the stage's layers
    only: st.fetch_part)."""
    from .. import st

    with Listener((host, port), authkey=authkey) as listener:
        announce(f"stage listening on {listener.address[0]}:{listener.address[1]}")
        conn = listener.accept()
    op, path, first, last, reference, cache_limit_gb, partial = conn.recv()
    if op != "load":
        raise ValueError(f"expected a load message, got {op}")
    path = st.fetch_part(path, (first, last)) if partial else st.resolve(path) if reference else st.fetch(path)
    serve(conn, str(path), first, last, reference, cache_limit_gb, partial)


def main() -> None:
    ap = argparse.ArgumentParser(prog="binade stage", description="One stage of a Binade pipeline on this machine's GPU, or with --all-gpus one on each (binade serve --stage-hosts, binade.mlx.pipeline.Pipeline(remotes=...)).")
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--authkey-file", type=Path, help="a file whose bytes both ends share; without it any client that reaches the port can drive the stage")
    ap.add_argument("--all-gpus", action="store_true", help="one stage for each NVIDIA GPU this process may use, on --port, --port + 1, ... in the order nvidia-smi lists them")
    args = ap.parse_args()
    if args.all_gpus:
        import os
        import subprocess
        import sys

        from ..unpack import gpus

        devices = gpus()
        if not devices:
            sys.exit("--all-gpus: no NVIDIA GPU found")
        cmd = [sys.executable, "-m", "binade.mlx.stage", "--host", args.host] + (["--authkey-file", str(args.authkey_file)] if args.authkey_file else [])
        procs = [subprocess.Popen([*cmd, "--port", str(args.port + i)], env={**os.environ, "CUDA_VISIBLE_DEVICES": d}) for i, d in enumerate(devices)]
        sys.exit(max(p.wait() for p in procs))
    listen(args.port, args.host, args.authkey_file.read_bytes().strip() if args.authkey_file else None, announce=lambda s: print(s, flush=True))


if __name__ == "__main__":
    main()
