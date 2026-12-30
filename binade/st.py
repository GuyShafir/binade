"""Streaming safetensors access: parse headers, read one tensor (or row range) at a time.

safetensors 0.8.0 `safe_open` raises on BF16 for both the numpy and mlx frameworks
("data type 'bfloat16' not understood"), so tensors are read as raw bytes at their
header offsets. BF16 tensors come back as uint16 bit patterns.
"""

import json
import math
import re
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np

NP_DTYPE = {
    "BOOL": np.bool_,
    "U8": np.uint8,
    "I8": np.int8,
    "U16": np.uint16,
    "I16": np.int16,
    "F16": np.float16,
    "BF16": np.uint16,  # bit patterns
    "U32": np.uint32,
    "I32": np.int32,
    "F32": np.float32,
    "U64": np.uint64,
    "I64": np.int64,
    "F64": np.float64,
}


@dataclass(frozen=True)
class TensorInfo:
    name: str
    dtype: str
    shape: tuple[int, ...]
    file: Path
    offset: int  # absolute byte offset of the data in `file`
    nbytes: int

    @property
    def numel(self) -> int:
        return math.prod(self.shape)

    @property
    def rows(self) -> int:
        """Rows of the 2-D view [prod(shape[:-1]), shape[-1]]."""
        return math.prod(self.shape[:-1]) if self.shape else 1


def read_header(path) -> tuple[dict, int]:
    """Return (header dict, byte offset where the data section starts)."""
    with open(path, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(n))
    return header, 8 + n


def shard_files(model_dir) -> list[Path]:
    model_dir = Path(model_dir)
    index = model_dir / "model.safetensors.index.json"
    if index.exists():
        names = sorted(set(json.loads(index.read_text())["weight_map"].values()))
    else:
        names = sorted(p.name for p in model_dir.glob("*.safetensors"))
    if not names:
        raise FileNotFoundError(f"no safetensors files in {model_dir}")
    return [model_dir / n for n in names]


def raw_header(path) -> bytes:
    """The header bytes as stored (JSON and its padding), without the 8-byte length before them."""
    with open(path, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        return f.read(n)


def file_metadata(path) -> dict:
    return read_header(path)[0].get("__metadata__") or {}


def file_tensors(path) -> list[TensorInfo]:
    """The tensors of one safetensors file, in the order their data lies in the file."""
    path = Path(path)
    header, start = read_header(path)
    out = []
    for name, v in header.items():
        if name == "__metadata__":
            continue
        b, e = v["data_offsets"]
        out.append(TensorInfo(name, v["dtype"], tuple(v["shape"]), path, start + b, e - b))
    return sorted(out, key=lambda t: t.offset)


def list_tensors(model_dir) -> list[TensorInfo]:
    """Every tensor of a model directory (or of one safetensors file), by file, then by offset."""
    if Path(model_dir).is_file():
        return file_tensors(model_dir)
    return [t for path in shard_files(model_dir) for t in file_tensors(path)]


def read(info: TensorInfo, rows: tuple[int, int] | None = None) -> np.ndarray:
    """Read a whole tensor, or rows [r0, r1) of its 2-D view, from disk (no mmap)."""
    dt = np.dtype(NP_DTYPE[info.dtype])
    if rows is None:
        a = np.fromfile(info.file, dtype=dt, count=info.numel, offset=info.offset)
        return a.reshape(info.shape)
    r0, r1 = rows
    k = info.shape[-1]
    a = np.fromfile(info.file, dtype=dt, count=(r1 - r0) * k, offset=info.offset + r0 * k * dt.itemsize)
    return a.reshape(r1 - r0, k)


def read_flat(info: TensorInfo, a: int, b: int) -> np.ndarray:
    """Elements [a, b) of the flattened tensor."""
    dt = np.dtype(NP_DTYPE[info.dtype])
    return np.fromfile(info.file, dtype=dt, count=b - a, offset=info.offset + a * dt.itemsize)


_SNAPSHOT = re.compile(r"models--(?P<org>[^/]+?)--(?P<name>[^/]+)/snapshots/(?P<rev>[0-9a-f]{40})")


def resolve(model: str, revision: str | None = None) -> Path:
    """Local directory, or an HF repo id already present in the local cache (never downloads).

    Reads the cache index directly: downloads pinned to a commit have no refs/main, and
    downloads filtered with --include are partial snapshots, which
    snapshot_download(local_files_only=True) rejects in huggingface_hub 1.x.
    """
    p = Path(model).expanduser()
    if p.is_dir():
        return p.resolve()
    from huggingface_hub import scan_cache_dir

    snaps = [
        s
        for r in scan_cache_dir().repos
        if r.repo_id == model and r.repo_type == "model"
        for s in r.revisions
        if revision is None or s.commit_hash.startswith(revision) or revision in s.refs
    ]
    if len(snaps) != 1:
        raise FileNotFoundError(f"{model}: {len(snaps)} matching cached snapshots; download it or pass --revision")
    return Path(snaps[0].snapshot_path)


def fetch(model: str, revision: str | None = None) -> Path:
    """Like resolve, but an HF repo id that is not cached is downloaded (huggingface_hub), so a
    published Binade model loads by name: load("Binade/gemma-4-12B-it")."""
    try:
        return resolve(model, revision)
    except FileNotFoundError:
        if Path(model).expanduser().exists() or model.count("/") != 1:
            raise
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(model, revision=revision))


_LAYER = re.compile(r"(?:^|\.)layers\.(\d+)\.")


def layer_files(weight_map: dict, first: int, last: int, n: int) -> list[str]:
    """The weight files that layers first..last-1 of an n-layer model are in, from an index's
    weight_map (tensor name -> file): the files of the tensors named `layers.<i>.` for those
    layers, and for the first and the last layers also the files of the tensors outside the
    layers (embedding, norm, head)."""
    out = set()
    for name, file in weight_map.items():
        m = _LAYER.search(name)
        if (first <= int(m.group(1)) < last) if m else (first == 0 or last == n):
            out.add(file)
    return sorted(out)


def fetch_part(model: str, layers: tuple[int, int] | None = None, revision: str | None = None) -> Path:
    """A directory holding part of a model. A local directory is returned as it is. For an HF
    repo id: its files other than weights (config, tokenizer, a pack's records and index),
    and with layers = (first, end) the weight files of those layers, each downloaded unless it
    is cached. Without a connection, what the cache holds."""
    p = Path(model).expanduser()
    if p.is_dir():
        return p.resolve()
    if p.exists() or model.count("/") != 1:
        raise FileNotFoundError(f"{model}: not a directory or an HF repo id")
    from huggingface_hub import snapshot_download

    try:
        base = Path(snapshot_download(model, revision=revision, ignore_patterns=["*.safetensors"]))
        if layers is None:
            return base
        index = base / "model.safetensors.index.json"
        if not index.exists():  # one weight file
            return Path(snapshot_download(model, revision=revision))
        config = json.loads((base / "config.json").read_text())
        n = (config.get("text_config") or config)["num_hidden_layers"]
        files = layer_files(json.loads(index.read_text())["weight_map"], *layers, n)
        return Path(snapshot_download(model, revision=revision, allow_patterns=files))
    except Exception as e:
        try:
            return resolve(model, revision)
        except FileNotFoundError:
            raise e from None


def remote_tensors(model: str, filename: str, revision: str | None = None) -> list[TensorInfo]:
    """The tensors of a weight file in a Hub repository, from its header alone (one or two range
    requests). `file` is the file's name in the repository and `offset` counts from the start of
    its data: the tensors are there to be measured, not read."""
    from huggingface_hub import HfApi

    meta = HfApi().parse_safetensors_file_metadata(model, filename, revision=revision)
    out = [TensorInfo(name, t.dtype, tuple(t.shape), Path(filename), t.data_offsets[0], t.data_offsets[1] - t.data_offsets[0]) for name, t in meta.tensors.items()]
    return sorted(out, key=lambda t: t.offset)


def headers(model: str, revision: str | None = None) -> tuple[Path, list[TensorInfo]]:
    """(the directory with the model's files other than weights, every tensor of the model),
    without reading or downloading a weight: a directory's weight files are read where they
    are (their headers), and for a Hub repo id the headers of the weight files that its cache
    lacks are fetched alone."""
    base = fetch_part(model, revision=revision)
    index = base / "model.safetensors.index.json"
    if index.exists():
        names = sorted(set(json.loads(index.read_text())["weight_map"].values()))
    else:
        names = sorted(f.name for f in base.glob("*.safetensors")) or ["model.safetensors"]
    local = Path(model).expanduser().is_dir()
    revision = revision or provenance(base).get("revision")  # the headers of the snapshot whose index this is
    missing = [name for name in names if not (base / name).exists()]
    if missing and local:
        raise FileNotFoundError(f"{model}: {len(missing)} of its {len(names)} weight files are not there ({missing[0]}, ...)")
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(8) as pool:
        remote = dict(zip(missing, pool.map(lambda name: remote_tensors(model, name, revision), missing)))
    return base, [t for name in names for t in (remote[name] if name in remote else file_tensors(base / name))]


_REPO = Path(__file__).resolve().parents[1]


def display_path(p) -> str:
    """A path for result files: relative to the repository when inside it, ~/... under the
    home directory, so results record no machine- or user-specific prefix."""
    s = str(p)
    try:
        q = Path(s).expanduser().resolve()
    except (OSError, RuntimeError):
        return s
    for base, prefix in ((_REPO, ""), (Path.home().resolve(), "~/")):
        try:
            return prefix + str(q.relative_to(base))
        except ValueError:
            continue
    return s


def display_args(args: dict) -> dict:
    """argparse values for result files, paths through display_path."""
    return {k: display_path(v) if isinstance(v, Path) else v for k, v in args.items()}


def provenance(model_dir: Path) -> dict:
    """Repo id and revision when the directory is an HF cache snapshot."""
    m = _SNAPSHOT.search(str(model_dir))
    if not m:
        return {"path": display_path(model_dir)}
    return {
        "path": display_path(model_dir),
        "repo_id": f"{m['org']}/{m['name']}",
        "revision": m["rev"],
    }


ST_DTYPE = {np.dtype(np.uint8): "U8", np.dtype(np.uint32): "U32", np.dtype(np.uint16): "U16", np.dtype(np.float32): "F32"}


class Writer:
    """Streaming safetensors writer.

    Tensors are appended back to back; the header goes into space reserved at the start
    of the file and is padded with spaces, which the format allows. Nothing is held in
    memory beyond the chunk being written.
    """

    def __init__(self, path, reserve: int, metadata: dict | None = None):
        self.path = Path(path)
        self.reserve = (reserve + 7) // 8 * 8
        self.metadata = metadata or {}
        self.entries = {}
        self.f = open(self.path, "wb")
        self.f.write(b"\0" * (8 + self.reserve))
        self.pos = 0
        self.open = None

    def begin(self, name: str, dtype: str, shape) -> None:
        assert self.open is None and name not in self.entries, name
        self.open = (name, dtype, [int(s) for s in shape], self.pos)

    def write(self, data: np.ndarray) -> None:
        b = np.ascontiguousarray(data).tobytes()
        self.f.write(b)
        self.pos += len(b)

    def end(self) -> None:
        name, dtype, shape, start = self.open
        itemsize = np.dtype(NP_DTYPE[dtype]).itemsize
        if self.pos - start != math.prod(shape) * itemsize:
            raise ValueError(f"{name}: wrote {self.pos - start} bytes, shape {shape} {dtype} needs {math.prod(shape) * itemsize}")
        self.entries[name] = {"dtype": dtype, "shape": shape, "data_offsets": [start, self.pos]}
        self.open = None

    def add(self, name: str, a: np.ndarray, dtype: str | None = None) -> None:
        self.begin(name, dtype or ST_DTYPE[a.dtype], a.shape)
        self.write(a)
        self.end()

    def close(self) -> None:
        header = dict(self.entries)
        if self.metadata:
            header["__metadata__"] = self.metadata
        h = json.dumps(header, separators=(",", ":")).encode()
        if len(h) > self.reserve:
            self.f.close()
            raise ValueError(f"{self.path}: header needs {len(h)} bytes, reserved {self.reserve}")
        self.f.seek(0)
        self.f.write(struct.pack("<Q", self.reserve) + h + b" " * (self.reserve - len(h)))
        self.f.close()
