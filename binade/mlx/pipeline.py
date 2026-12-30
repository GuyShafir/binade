"""A Binade model on several GPUs: consecutive layers in stages, one process per GPU.

    from mlx_lm import generate
    from binade.mlx.pipeline import load

    model, tokenizer = load("Binade/gemma-4-31B-it")       # one stage per NVIDIA GPU of the machine
    print(generate(model, tokenizer, prompt, max_tokens=200))

The model is cut into runs of consecutive layers of about equal size. Each run is a stage
(binade.mlx.stage): a process that sees one GPU, holds its layers in the compressed runtime
layout and computes from them with the kernels the one-GPU runtime uses. A forward pass goes
through the stages in order, and the hidden state crosses from one to the next as its bits.
Nothing else changes, so the logits are the one-GPU model's bit for bit, and so the BF16
model's: tests/test_pipeline.py, scripts/pipeline_check.py.

`Pipeline` is called like an mlx-lm model (tokens and a prompt cache from make_cache) and
returns logits, so mlx_lm.generate and stream_generate drive it. The caches stay in the stages;
the object mlx-lm holds is a handle. With last_only (what `load` sets) the output head runs on
the last position only, which is the one generation reads: a prompt's other rows of logits are
never computed or sent. reference=True runs the stock BF16 checkpoint through the same stages,
which is how a model too large for one GPU in BF16 is compared with its pack.
"""

import collections
import itertools
import multiprocessing
import os
import threading
import weakref
from multiprocessing.connection import Client
from pathlib import Path

import mlx.core as mx
from mlx_lm.models.cache import _BaseCache
from mlx_lm.utils import load_config, load_tokenizer

from .. import st
from ..unpack import gpus as visible_gpus
from . import stage as stage_module
from .plan import sizes, split, weigh
from .stage import check_splittable, from_wire, to_wire


class Session(_BaseCache):
    """What mlx-lm holds as the prompt cache of a pipeline: a handle. The keys and values are in
    the stages, under this id, and are dropped there once the handle is gone. A deep copy (how
    mlx-lm's server continues a conversation it has cached) is a new handle whose keys and
    values the stages copy from this one's."""

    _ids = itertools.count(1)

    def __init__(self, pipeline):
        self.id = next(Session._ids)
        self._pipeline = pipeline
        # the handle can go at any moment, in any thread: only note the id; the pipeline tells
        # the stages before its next message
        self._drop = weakref.finalize(self, pipeline._dropped.append, self.id)

    def __deepcopy__(self, memo):
        return self._pipeline._copy_session(self)

    @property
    def state(self):
        return []

    def is_trimmable(self):
        return False

    def empty(self):
        return self.nbytes == 0

    @property
    def nbytes(self):
        return self._pipeline._held(self.id)


class Pipeline:
    def __init__(self, path, stages: int | None = None, gpus: list | None = None, bounds: list | None = None, reference: bool = False,
                 last_only: bool = False, cache_limit_gb: float | None = 2, log=None, remotes: list | None = None, authkey: bytes | None = None,
                 partial: bool = False):
        """path: a Binade model (directory, or a Hub repo id), or with reference=True a stock BF16
        checkpoint directory. gpus: the CUDA devices to use, one stage on each in turn (default:
        every GPU this process may use; on a Mac the stages share its GPU). stages: how many
        (default: one per GPU). bounds: [(first layer, end layer), ...] to set the cut by hand.

        remotes: [(host, port), ...], one per stage: stages already waiting on other machines
        (python -m binade.mlx.stage --port ...), each given `path` as it was passed here, to find
        in its own files. partial: every stage's directory may hold only the files of its layers,
        and so may this process's (it then needs config.json and the tokenizer). Given a repo
        id, each stage downloads the files of its layers that its machine's cache lacks, and
        this process the files that are not weights (st.fetch_part) and, to cut the layers, the
        headers of the weight files (binade.mlx.plan); a directory that lacks weight files
        needs `bounds`."""
        self.path = st.fetch_part(str(path)) if partial else Path(path) if reference else st.fetch(str(path))
        self.gpus = [str(g) for g in gpus] if gpus is not None else visible_gpus()
        self.last_only = last_only
        if partial and bounds is not None:  # nothing to cut: no header is asked for
            per, self.config = None, load_config(self.path)
        else:  # from the headers of the weight files: this process reads no weight, and with partial may hold none
            try:
                per, before, after, self.config = weigh(str(path) if partial else self.path, reference)
            except FileNotFoundError:
                raise ValueError("a pipeline over a directory that lacks some of the model's weight files needs bounds") from None
        self.n = len(per) if per else (self.config.get("text_config") or self.config)["num_hidden_layers"]
        if bounds is None:
            bounds = split(per, before, after, stages or len(remotes or ()) or max(1, len(self.gpus)))
        self.planned = sizes(bounds, per, before, after) if per else None  # bytes of weights each stage is to hold
        if len(bounds) > 1:
            check_splittable(self.config)
        if [a for a, _ in bounds] != [0] + [b for _, b in bounds[:-1]] or bounds[-1][1] != self.n:
            raise ValueError(f"stages {bounds} do not cover layers 0..{self.n - 1} in order")
        if remotes is not None and len(remotes) != len(bounds):
            raise ValueError(f"{len(remotes)} remote stages for {len(bounds)} stages")
        self.bounds = [tuple(b) for b in bounds]
        self.remotes = [tuple(r) for r in remotes] if remotes else None
        self._conns, self._procs = [], []
        self._lock = threading.Lock()  # one exchange with the stages at a time
        self._dropped = collections.deque()  # sessions whose handles are gone, not yet dropped in the stages
        if self.remotes:
            for (a, b), address in zip(self.bounds, self.remotes):
                conn = Client(address, authkey=authkey)
                conn.send(("load", str(path), a, b, reference, cache_limit_gb, partial))
                self._conns.append(conn)
                self._procs.append(None)
        else:
            ctx = multiprocessing.get_context("spawn")
            saved = os.environ.get("CUDA_VISIBLE_DEVICES")
            try:
                for k, (a, b) in enumerate(self.bounds):
                    # a stage sees one GPU from its first instruction: the variable is set while it starts
                    if self.gpus:
                        os.environ["CUDA_VISIBLE_DEVICES"] = self.gpus[k % len(self.gpus)]
                    here, there = ctx.Pipe()
                    where = st.fetch_part(str(path), (a, b)) if partial else self.path  # a repo id: the files of the stage's layers, if the cache lacks them
                    p = ctx.Process(target=stage_module.serve, args=(there, str(where), a, b, reference, cache_limit_gb, partial), daemon=True)
                    p.start()
                    there.close()
                    self._conns.append(here)
                    self._procs.append(p)
            finally:
                if saved is None:
                    os.environ.pop("CUDA_VISIBLE_DEVICES", None)
                else:
                    os.environ["CUDA_VISIBLE_DEVICES"] = saved
        self._close = weakref.finalize(self, Pipeline._shutdown, self._conns, self._procs)
        self.loaded = []  # each stage's memory once its weights are in place
        for k in range(len(self.bounds)):
            self.loaded.append(self._answer(k, "ready"))
            if log:
                a, b = self.bounds[k]
                where = f" at {self.remotes[k][0]}:{self.remotes[k][1]}" if self.remotes else f" on GPU {self.gpus[k % len(self.gpus)]}" if self.gpus else ""
                log(f"stage {k}: layers {a} to {b - 1}{where}, {self.loaded[-1]['active'] / 1e9:.2f} GB")

    @property
    def layers(self):
        return [None] * self.n

    def make_cache(self):
        return [Session(self)]

    def _answer(self, k: int, want: str = "ok"):
        try:
            kind, value = self._conns[k].recv()
        except EOFError:
            how = f"exit code {self._procs[k].exitcode}" if self._procs[k] is not None else f"the connection to {self.remotes[k][0]}:{self.remotes[k][1]} closed"
            raise RuntimeError(f"stage {k} (layers {self.bounds[k][0]} to {self.bounds[k][1] - 1}) stopped: {how}") from None
        if kind != want:
            raise RuntimeError(f"stage {k} failed:\n{value}")
        return value

    def __call__(self, inputs: mx.array, cache=None, last_only: bool | None = None) -> mx.array:
        """Logits for token ids [batch, tokens]: every position's, or with last_only the last
        position's ([batch, 1, vocabulary])."""
        session = cache[0].id if cache else None
        last_only = self.last_only if last_only is None else last_only
        tokens, h = to_wire(inputs.astype(mx.int32)), None
        with self._lock:
            self._forget()
            for k, conn in enumerate(self._conns):
                conn.send(("run", session, tokens, h, last_only))
                kind, h = self._answer(k)
        if kind != "logits":
            raise RuntimeError("the last stage returned a hidden state")
        return from_wire(h)

    def _ask(self, *message) -> list:
        """One message to every stage; their answers in order."""
        out = []
        with self._lock:
            self._forget()
            for k, conn in enumerate(self._conns):
                conn.send(message)
                out.append(self._answer(k))
        return out

    def memory(self) -> list[dict]:
        """Each stage's MLX memory now: active, peak and cache bytes."""
        return self._ask("memory")

    def warm(self) -> None:
        """One token through every stage, so that each stage's decode kernels are compiled before
        the first request (on MLX's CUDA backend a kernel compiles on first use, in every
        process). The first stage runs on a token; the others then run at the same time, each on
        the first stage's output, a hidden state of the right shape whatever its values."""
        session = Session(self)
        tokens = to_wire(mx.zeros((1, 1), dtype=mx.int32))
        with self._lock:
            self._forget()
            self._conns[0].send(("run", session.id, tokens, None, True))
            _, h = self._answer(0)
            for conn in self._conns[1:]:
                conn.send(("run", session.id, tokens, h, True))
            for k in range(1, len(self._conns)):
                self._answer(k)

    def _copy_session(self, session: "Session") -> "Session":
        new = Session(self)
        self._ask("copy", session.id, new.id)
        return new

    def _held(self, session: int) -> int:
        return sum(self._ask("held", session))

    def _forget(self) -> None:
        """Drop, in the stages, the sessions whose handles are gone. Called with the lock held."""
        while self._dropped:
            session = self._dropped.popleft()
            for conn in self._conns:
                conn.send(("drop", session))

    @staticmethod
    def _shutdown(conns, procs) -> None:
        for conn in conns:
            try:
                conn.send(("stop",))
                conn.close()
            except (OSError, ValueError):
                pass
        for p in procs:
            if p is None:  # a stage on another machine ends when its connection closes
                continue
            p.join(timeout=10)
            if p.is_alive():
                p.terminate()

    def close(self) -> None:
        self._close()


def load(path, stages: int | None = None, gpus: list | None = None, bounds: list | None = None, tokenizer_config: dict | None = None, log=None, warm: bool = True,
         **kwargs):
    """(model, tokenizer) for generation with mlx-lm: a Pipeline that returns the last position's
    logits, and the pack's tokenizer. warm: one token goes through the stages first (Pipeline.warm)."""
    model = Pipeline(path, stages, gpus, bounds, last_only=True, log=log, **kwargs)
    if warm:
        model.warm()
    tokenizer = load_tokenizer(Path(model.path), tokenizer_config, eos_token_ids=model.config.get("eos_token_id", None))
    return model, tokenizer
