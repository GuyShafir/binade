"""Binade packer: BF16 safetensors model -> Binade model (DESIGN.md 10, 6, 7).

    binade pack <model-dir | cached-hf-repo-id> --out DIR [--format 2|1] [--revision REV] [--classes linear,embed,ple,mm]

Streams one tensor at a time. A packed weight `name` becomes name.raw (sign + mantissa,
original shape), name.table and the exponent coding: format 1 (binade/format.py)
name.meta, name.idx, name.esc; format 2, Rice (binade/rice.py), name.meta, name.bits,
name.roff. Everything else is copied byte for byte. Shard names follow the input, so the
input index maps one to one.

Each packed shard also carries its source file's header (binade_source_header) and SHA-256
(binade_source_sha256), and the pack the source's index (binade_source_index.json), so
`binade unpack` writes the source checkpoint back byte for byte and checks the hash.
"""

import argparse
import base64
import hashlib
import json
import shutil
import struct
import subprocess
import time
import zlib
from pathlib import Path

import numpy as np

from . import bf16, st
from .classify import MIN_DIM, classify
from . import rice
from .format import TILE, encode, rank_table

VERSION = "2"  # default format: Rice (smaller, faster to load); "1" for the slow runtime
CLASSES = ("linear", "embed", "ple", "mm")  # packed by default: the text decode path and the vision/audio towers (binade/classify.py); the runtime serves text, so mm tensors are only ever unpacked
CHUNK = 1 << 24  # weights per read
PARTS = {"1": ("raw", "table", "meta", "idx", "esc"), "2": ("raw", "table", "meta", "bits", "roff")}
SUFFIXES = PARTS[VERSION]
ALL_SUFFIXES = tuple(dict.fromkeys(PARTS["1"] + PARTS["2"]))


def quant(version: str = VERSION) -> dict:
    return {"quant_method": "binade", "version": version, "tile": TILE}


QUANT = quant()


def pack_meta(path) -> dict | None:
    """The Binade marker of a packed directory ({"quant_method": "binade", "version", "tile"}): the
    "binade" entry of binade_pack.json, else the quantization_config that packs before binade 0.1.1
    wrote into config.json; None for a directory that is not a Binade pack."""
    path = Path(path)
    report = path / "binade_pack.json"
    if report.exists():
        meta = json.loads(report.read_text()).get("binade")
        if meta and meta.get("quant_method") == "binade":
            return meta
    config = path / "config.json"
    q = json.loads(config.read_text()).get("quantization_config", {}) if config.exists() else {}
    return q if q.get("quant_method") == "binade" else None
REPO = Path(__file__).resolve().parents[1]


def packable(info: st.TensorInfo, classes) -> bool:
    """BF16, 2-D or 3-D, in a requested class. Vision/audio tensors (mm) are packed only at
    linear-weight sizes: a depthwise 1-D convolution such as [1024, 1, 5] codes at over 16 bits
    per weight (a table and a tile header per 5-weight row)."""
    k = classify(info.name, info.shape, info.dtype)
    if info.dtype != "BF16" or len(info.shape) not in (2, 3) or k.cls not in classes:
        return False
    return k.cls != "mm" or min(info.shape[-2:]) >= MIN_DIM


def spans(info: st.TensorInfo, chunk: int = CHUNK):
    step = max(1, chunk // info.shape[-1])
    return [(r, min(info.rows, r + step)) for r in range(0, info.rows, step)]


def pack_tensor(w: st.Writer, info: st.TensorInfo, chunk: int = CHUNK, version: str = VERSION, seen=None) -> dict:
    """`seen(array)` is called with every block of the tensor, in file order (the source hash)."""
    hist = np.zeros(256, np.int64)
    for span in spans(info, chunk):
        hist += np.bincount(bf16.exponent(st.read(info, span)).ravel(), minlength=256)
    table, rank = rank_table(hist)
    code = encode if version == "1" else rice.encode
    parts = []
    w.begin(info.name + ".raw", "U8", info.shape)
    for span in spans(info, chunk):
        u = st.read(info, span)
        if seen:
            seen(u)
        w.write(bf16.raw(u))
        parts.append(code(bf16.exponent(u), table, rank))
    w.end()
    w.add(info.name + ".table", table)
    out = {"numel": info.numel, "distinct": int((hist > 0).sum())}
    if version == "1":
        meta, idx, esc = (np.concatenate([getattr(p, k) for p in parts]) for k in ("meta", "idx", "esc"))
        w.add(info.name + ".meta", meta)
        w.add(info.name + ".idx", idx)
        w.add(info.name + ".esc", esc)
        bits = 8 * info.numel + 8 * table.size + 8 * meta.size + 32 * idx.size + 8 * esc.size
        return {**out, "ntiles": int(meta.size), "escapes": int(esc.size), "bits": bits}
    base = np.cumsum([0] + [p.bits.size for p in parts[:-1]])
    nwords = sum(p.bits.size for p in parts)
    meta = np.concatenate([p.meta for p in parts])
    roff = np.concatenate([p.roff.astype(np.uint64) + int(b) for p, b in zip(parts, base)])
    if nwords >= 1 << 32:
        raise ValueError(f"{info.name}: {nwords} words overflow uint32 row offsets")
    w.add(info.name + ".meta", meta)
    w.begin(info.name + ".bits", "U32", [nwords])  # block by block: an 8.6 billion weight stack has a 4 GB stream
    for i, p in enumerate(parts):
        w.write(p.bits)
        parts[i] = None
    w.end()
    w.add(info.name + ".roff", roff.astype(np.uint32))
    bits = 8 * info.numel + 8 * table.size + 8 * meta.size + 32 * nwords + 32 * roff.size
    return {**out, "ntiles": int(meta.size), "bits": bits}


def blocks(info: st.TensorInfo, chunk: int = CHUNK):
    """A stored tensor's data in file order, in blocks of at most about `chunk` elements."""
    if len(info.shape) < 2:
        yield st.read(info)
    else:
        for span in spans(info, chunk):
            yield st.read(info, span)


def copy_tensor(w: st.Writer, info: st.TensorInfo, chunk: int = CHUNK, seen=None) -> None:
    w.begin(info.name, info.dtype, info.shape)
    for a in blocks(info, chunk):
        if seen:
            seen(a)
        w.write(a)
    w.end()


def contiguous(infos, path: Path) -> bool:
    """Whether the file is its header followed by the tensors' bytes back to back in offset order
    and nothing else (what safetensors writers produce): then the header and the tensors give the
    file back byte for byte."""
    pos = st.read_header(path)[1]
    for i in infos:
        if i.offset != pos:
            return False
        pos += i.nbytes
    return pos == path.stat().st_size


def _reserve(infos, classes, metadata) -> int:
    n = sum((len(i.name) + 160) * (len(SUFFIXES) if packable(i, classes) else 1) for i in infos)  # same count in both formats
    return n + len(json.dumps(metadata)) + 4096


def pack_shard(shard: Path, out_file: Path, classes=CLASSES, chunk: int = CHUNK, log=print, version: str = VERSION) -> dict:
    """Pack one safetensors file into `out_file`. Returns the shard's part of the pack report:
    file, weight_map, tensors, input_bytes, output_bytes and source_sha256 (the SHA-256 of the
    source file, hashed from the bytes as they were packed; None for a file whose data section
    is not contiguous, which unpack then rewrites tensor by tensor under a new header)."""
    shard, out_file = Path(shard), Path(out_file)
    infos = st.file_tensors(shard)
    packed = {i.name: list(i.shape) for i in infos if packable(i, classes)}
    metadata = {"format": "binade", "binade_version": version, "binade_tile": str(TILE), "binade_tensors": json.dumps(packed)}
    digest = None
    if contiguous(infos, shard):
        header = st.raw_header(shard)
        digest = hashlib.sha256(struct.pack("<Q", len(header)) + header)
        metadata["binade_source_header"] = base64.b64encode(zlib.compress(header, 9)).decode()
        metadata["binade_source_sha256"] = "0" * 64  # reserves the space; set once the data is read
    seen = digest.update if digest else None
    w = st.Writer(out_file, _reserve(infos, classes, metadata), metadata)
    weight_map, tensors = {}, {}
    for i in infos:
        ts = time.perf_counter()
        if i.name in packed:
            tensors[i.name] = pack_tensor(w, i, chunk, version, seen)
            names = [f"{i.name}.{s}" for s in PARTS[version]]
            log(f"packed {i.name} {i.shape}: {tensors[i.name]['bits'] / i.numel:.3f} bits/weight, {time.perf_counter() - ts:.1f}s")
        else:
            copy_tensor(w, i, chunk, seen)
            names = [i.name]
        weight_map.update({n: out_file.name for n in names})
    if digest:
        w.metadata["binade_source_sha256"] = digest.hexdigest()
    w.close()
    return {
        "file": shard.name,
        "weight_map": weight_map,
        "tensors": tensors,
        "input_bytes": shard.stat().st_size,
        "output_bytes": out_file.stat().st_size,
        "source_sha256": digest.hexdigest() if digest else None,
    }


SOURCE_INDEX = "binade_source_index.json"  # the source's model.safetensors.index.json, as stored


def finish_pack(src: Path, out: Path, shards: list[dict], classes=CLASSES, version: str = VERSION, seconds: float = 0.0, source: dict | None = None) -> dict:
    """Write what a pack holds besides its shards: the source's other files, the index of the
    packed tensors, the source's own index under SOURCE_INDEX, and binade_pack.json (returned).
    `shards`: pack_shard's results. `source`: provenance when `src` is not an HF cache snapshot."""
    # config.json stays the original model's: the Binade marker lives in binade_pack.json (pack_meta),
    # so the Hugging Face Hub does not take a Binade checkpoint for a quantization of its base model
    for f in src.iterdir():
        if f.is_file() and not f.name.endswith(".safetensors") and f.name != "model.safetensors.index.json":
            shutil.copy(f, out / f.name)
    if (src / "model.safetensors.index.json").exists():
        shutil.copy(src / "model.safetensors.index.json", out / SOURCE_INDEX)
    shards = sorted(shards, key=lambda r: r["file"])
    weight_map = {n: f for r in shards for n, f in r["weight_map"].items()}
    tensors = {n: t for r in shards for n, t in r["tensors"].items()}
    total = sum(r["output_bytes"] for r in shards)
    (out / "model.safetensors.index.json").write_text(json.dumps({"metadata": {"total_size": total}, "weight_map": weight_map}, indent=1) + "\n")

    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True).stdout.strip()
    report = {
        "source": source or st.provenance(src),
        "binade": quant(version),
        "classes": list(classes),
        "git": commit,
        "seconds": seconds,
        "input_bytes": sum(r["input_bytes"] for r in shards),
        "output_bytes": total,
        "packed_numel": sum(t["numel"] for t in tensors.values()),
        "packed_bits": sum(t["bits"] for t in tensors.values()),
        "source_files": {r["file"]: {"bytes": r["input_bytes"], "sha256": r["source_sha256"]} for r in shards},
        "tensors": tensors,
    }
    (out / "binade_pack.json").write_text(json.dumps(report, indent=1) + "\n")
    return report


def pack_model(src: Path, out: Path, classes=CLASSES, chunk: int = CHUNK, log=print, version: str = VERSION) -> dict:
    if version not in PARTS:
        raise ValueError(f"unknown Binade format {version!r}")
    t0 = time.perf_counter()
    out.mkdir(parents=True, exist_ok=True)
    files = st.shard_files(src)
    need = sum(f.stat().st_size for f in files)
    free = shutil.disk_usage(out).free
    if free < need:
        raise OSError(f"{out}: {free / 1e9:.1f} GB free, packing may need up to {need / 1e9:.1f} GB")
    shards = [pack_shard(f, out / f.name, classes, chunk, log, version) for f in files]
    return finish_pack(src, out, shards, classes, version, time.perf_counter() - t0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--revision")
    ap.add_argument("--classes", default=",".join(CLASSES))
    ap.add_argument("--format", default=VERSION, choices=sorted(PARTS), help="1: fixed width with escapes; 2: Rice (smaller, decoded to R4 at load)")
    args = ap.parse_args()
    r = pack_model(st.resolve(args.model, args.revision), args.out, tuple(args.classes.split(",")), version=args.format)
    rate = f"packed weights {r['packed_bits'] / r['packed_numel']:.3f} bits/weight" if r["packed_numel"] else f"no tensor in the classes {args.classes} (add `other` to pack every BF16 matrix)"
    print(f"{r['input_bytes'] / 1e9:.2f} GB -> {r['output_bytes'] / 1e9:.2f} GB ({r['output_bytes'] / r['input_bytes']:.1%}); {rate}; {r['seconds'] / 60:.1f} min")


if __name__ == "__main__":
    main()
