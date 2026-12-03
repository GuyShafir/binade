"""Reconstruct the source checkpoint from a Binade model (DESIGN.md 10).

    binade unpack <packed-dir | hub id> --out DIR [--jobs N] [--cpu] [--stream]
    binade unpack <packed-dir | hub id> --check [--jobs N] [--cpu] [--stream]

A pack holds each source file's header and SHA-256, so every weight file comes back byte for
byte (the same `sha256sum` as the file the publisher uploaded) and unpack refuses a file whose
hash differs. --check decodes and compares the hashes without writing anything. A pack made
before binade 0.1.4 holds no source header: its tensors come back bit for bit under a new one.

Decodes in row chunks, so memory stays bounded whatever the tensor's size: format 1 with
running word and escape cursors, format 2 (Rice) from the per-row word offsets, on the GPU by
default (the numpy reference decoder, --cpu, runs at about 20 M weights/s per process).
Files are independent: --jobs N decodes N at a time in separate processes, by default one per
NVIDIA GPU (each process takes one GPU in turn), so a multi-GPU machine restores a large
checkpoint at the speed of its disks. --stream fetches a Hub pack one shard at a time and
deletes each shard once restored: the disk then holds the restored checkpoint, not both.
A rerun goes on where the last one stopped: a restored file is left alone (it gets its name
only once its hash matched), and a --check continues from its --report file.
"""

import argparse
import base64
import fnmatch
import functools
import hashlib
import json
import math
import multiprocessing
import os
import queue
import shutil
import struct
import subprocess
import sys
import threading
import time
import zlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from . import bf16, rice, st
from .format import TILE, decode_tiles
from .pack import ALL_SUFFIXES, CHUNK, SOURCE_INDEX, blocks

INDEX = "model.safetensors.index.json"


@functools.cache
def gpu_decoder() -> bool:
    """Whether the kernel decoder can run here: Metal on a Mac, MLX's CUDA backend elsewhere."""
    try:
        import mlx.core as mx

        if sys.platform == "darwin":
            return bool(mx.metal.is_available())
        return bool(hasattr(mx, "cuda") and mx.cuda.is_available())
    except Exception:
        return False


class PackedModel:
    """A packed model directory, or one packed safetensors file of it."""

    def __init__(self, path, gpu: bool = True):
        self.path = Path(path)
        self.gpu = gpu
        self.infos = {t.name: t for t in st.list_tensors(self.path)}
        self.packed = sorted(
            n[: -len(".raw")] for n in self.infos if n.endswith(".raw") and (f"{n[:-4]}.idx" in self.infos or f"{n[:-4]}.bits" in self.infos)
        )

    def names(self) -> list[str]:
        """Original tensor names, in file order."""
        members = {f"{p}.{s}" for p in self.packed for s in ALL_SUFFIXES}
        out = []
        for n in self.infos:
            if n.endswith(".raw") and n[:-4] in self.packed:
                out.append(n[:-4])
            elif n not in members:
                out.append(n)
        return out

    def files(self) -> dict[str, list[str]]:
        """File name -> the original tensors it holds, in the order the source file stored them."""
        out = {}
        for n in self.names():
            out.setdefault(self.info(n).file.name, []).append(n)
        return out

    def info(self, name: str) -> st.TensorInfo:
        return self.infos[f"{name}.raw"] if name in self.packed else self.infos[name]

    def rows(self, name: str, chunk: int = CHUNK):
        """Yield (r0, r1, uint16 [r1 - r0, K]) of a packed tensor's 2-D view."""
        if f"{name}.bits" in self.infos:
            yield from self._rice_rows(name, chunk)
            return
        raw = self.infos[f"{name}.raw"]
        table, meta, idx, esc = (st.read(self.infos[f"{name}.{s}"]) for s in ("table", "meta", "idx", "esc"))
        R, K = raw.rows, raw.shape[-1]
        per_row = math.ceil(K / TILE)
        step = max(1, chunk // K)
        wpos = epos = 0
        for r0 in range(0, R, step):
            r1 = min(R, r0 + step)
            m = meta[r0 * per_row : r1 * per_row]
            nw = 4 * int((m & 0x0F).astype(np.int64).sum())
            e, n = decode_tiles(m, idx[wpos : wpos + nw], esc[epos:], table)
            wpos += nw
            epos += n
            yield r0, r1, bf16.join(st.read(raw, (r0, r1)), e.reshape(r1 - r0, -1)[:, :K])
        if wpos != idx.size or epos != esc.size:
            raise ValueError(f"{name}: consumed {wpos}/{idx.size} words, {epos}/{esc.size} escapes")

    def _rice_rows(self, name: str, chunk: int):
        """Rows decode independently, so each chunk reads only its own words of the bit stream:
        memory and GPU memory follow the chunk, not the tensor (an expert stack of 8.6 billion
        weights has a 4 GB stream)."""
        raw, stream = self.infos[f"{name}.raw"], self.infos[f"{name}.bits"]
        table, meta, roff = (st.read(self.infos[f"{name}.{s}"]) for s in ("table", "meta", "roff"))
        R, K = raw.rows, raw.shape[-1]
        per_row = math.ceil(K / TILE)
        nwords = stream.numel
        if meta.size != R * per_row or roff.size != R:
            raise ValueError(f"{name}: {meta.size} tiles and {roff.size} row offsets for {R} x {K}")
        step = max(1, chunk // K)
        roff = roff.astype(np.int64)
        nxt = np.append(roff[1:], nwords)
        gpu = self.gpu and gpu_decoder()
        if gpu:
            import mlx.core as mx

            from .mlx.rice_kernel import rice_ranks

            mt = mx.array(table)
        for r0 in range(0, R, step):
            r1 = min(R, r0 + step)
            m = meta[r0 * per_row : r1 * per_row]
            w0, w1 = int(roff[r0]), int(nxt[r1 - 1])
            if not 0 <= w0 <= w1 <= nwords:
                raise ValueError(f"{name}: rows {r0}..{r1} point outside the bit stream")
            words = st.read_flat(stream, w0, min(w1 + 1, nwords))  # one word past the chunk, when there is one: a decoder may touch it
            rel = (roff[r0:r1] - w0).astype(np.uint32)
            if gpu:  # ranks, the table lookup and the join on the GPU: one uint16 array comes back
                ranks, rend = rice_ranks(mx.array(m), mx.array(words if words.size else np.zeros(1, np.uint32)), mx.array(rel), K)
                r = mx.array(st.read(raw, (r0, r1))).astype(mx.uint16)
                e = mx.take(mt, ranks[:, :K].astype(mx.uint32)).astype(mx.uint16)
                u = np.array(((r & 0x80) << 8) | (e << 7) | (r & 0x7F))
                rend = np.array(rend).astype(np.int64)
            else:
                ranks, end = rice.decode_ranks(m, words, rel, K)
                rend = (end + 31) >> 5
                u = bf16.join(st.read(raw, (r0, r1)), table[ranks])
            if np.any(rend + w0 != nxt[r0:r1]):
                raise ValueError(f"{name}: rows {r0}..{r1} do not end where the next row starts")
            yield r0, r1, u

    def tensor(self, name: str) -> np.ndarray:
        """Whole tensor: uint16 BF16 bit patterns for packed weights, stored dtype otherwise."""
        if name not in self.packed:
            return st.read(self.infos[name])
        return np.concatenate([u for _, _, u in self.rows(name)]).reshape(self.info(name).shape)


def rebuild(packed_file, out: Path | None = None, gpu: bool = True, chunk: int = CHUNK) -> dict:
    """Decode one packed safetensors file back into its source file at `out`, or with out=None
    only hash what would be written. Returns {"file", "bytes", "sha256", "exact"}; raises when the
    result's SHA-256 is not the one the pack recorded for the source file."""
    packed_file = Path(packed_file)
    pm = PackedModel(packed_file, gpu)
    names = pm.files().get(packed_file.name, [])
    meta = st.file_metadata(packed_file)
    stash = meta.get("binade_source_header")
    if stash is None:
        if out is None:
            raise ValueError(f"{packed_file.name}: packed without its source header (before binade 0.1.4), so there is no source hash to compare with")
        w = st.Writer(out, sum(len(n) + 160 for n in names) + 4096)
        for n in names:
            info = pm.info(n)
            w.begin(n, "BF16" if n in pm.packed else info.dtype, info.shape)
            for a in (u for _, _, u in pm.rows(n, chunk)) if n in pm.packed else blocks(info, chunk):
                w.write(a)
            w.end()
        w.close()
        return {"file": packed_file.name, "bytes": Path(out).stat().st_size, "sha256": None, "exact": False}

    header = zlib.decompress(base64.b64decode(stash))
    digest = hashlib.sha256()
    tmp = Path(str(out) + ".partial") if out is not None else None
    f = open(tmp, "wb") if tmp else None
    size = 0
    # the hash and the write each run on their own thread (both release the GIL), next to the decode:
    # SHA-256 alone is 0.4 GB/s on a core without SHA extensions, half a GPU's decode rate
    sinks = [digest.update] + ([f.write] if f else [])
    queues = [queue.Queue(4) for _ in sinks]
    errors = []
    threads = [threading.Thread(target=_drain, args=(q, fn, errors), daemon=True) for q, fn in zip(queues, sinks)]
    for t in threads:
        t.start()
    try:
        for a in _stream(pm, names, header, chunk):
            size += len(a) if isinstance(a, bytes) else a.nbytes
            for q in queues:
                q.put(a)
            if errors:
                break
    finally:
        for q in queues:
            q.put(None)
        for t in threads:
            t.join()
        if f:
            f.close()
    if errors:
        if tmp:
            tmp.unlink(missing_ok=True)
        raise errors[0]
    want = meta.get("binade_source_sha256")
    if digest.hexdigest() != want:
        if tmp:
            tmp.unlink()
        raise ValueError(f"{packed_file.name}: decoded to SHA-256 {digest.hexdigest()}, the source file's is {want}")
    if tmp:
        os.replace(tmp, out)
    return {"file": packed_file.name, "bytes": size, "sha256": digest.hexdigest(), "exact": True}


def _drain(q, fn, errors: list) -> None:
    """Apply fn to every block put on q, in order, until None; after an error, only empty the queue."""
    while (a := q.get()) is not None:
        if not errors:
            try:
                fn(a)
            except BaseException as e:  # reported by the producer
                errors.append(e)


def _stream(pm: PackedModel, names, header: bytes, chunk: int):
    """The source file, piece by piece: length, header, then every tensor's bytes in order."""
    yield struct.pack("<Q", len(header)) + header
    for n in names:
        if n in pm.packed:
            for _, _, u in pm.rows(n, chunk):
                yield np.ascontiguousarray(u)
        else:
            for a in blocks(pm.info(n), chunk):
                yield np.ascontiguousarray(a)


def finish_unpack(packed: Path, out: Path, files: list[str]) -> None:
    """The source checkpoint's other files: config.json and the rest as stored, and the source's
    index (kept in the pack as SOURCE_INDEX; written from the restored files for a pack without)."""
    config = packed / "config.json"
    if config.exists():
        c = json.loads(config.read_text())
        if (c.get("quantization_config") or {}).get("quant_method") == "binade":  # packs before binade 0.1.1 marked config.json
            c.pop("quantization_config")
            (out / "config.json").write_text(json.dumps(c, indent=2) + "\n")
        else:
            shutil.copy(config, out / "config.json")
    for f in packed.iterdir():
        if f.is_file() and not f.name.endswith(".safetensors") and f.name not in ("config.json", "binade_pack.json", INDEX, SOURCE_INDEX):
            shutil.copy(f, out / f.name)
    if (packed / SOURCE_INDEX).exists():
        shutil.copy(packed / SOURCE_INDEX, out / INDEX)
    elif len(files) > 1 or (packed / INDEX).exists():
        infos = [t for f in sorted(files) for t in st.file_tensors(out / f)]
        index = {"metadata": {"total_size": sum(t.nbytes for t in infos)}, "weight_map": {t.name: t.file.name for t in infos}}
        (out / INDEX).write_text(json.dumps(index, indent=2) + "\n")


def gpus() -> list[str]:
    """The NVIDIA GPUs this process may use (CUDA_VISIBLE_DEVICES, else nvidia-smi's list)."""
    env = os.environ.get("CUDA_VISIBLE_DEVICES")
    if env is not None:
        return [g for g in env.split(",") if g.strip()]
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"], capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return []
    return [line.strip() for line in r.stdout.splitlines() if line.strip()] if r.returncode == 0 else []


def take_gpu(counter, devices) -> None:
    """Worker start: this process takes the next GPU in turn, before any GPU library loads."""
    with counter.get_lock():
        i = counter.value
        counter.value += 1
    if devices:
        os.environ["CUDA_VISIBLE_DEVICES"] = devices[i % len(devices)]


def workers(jobs: int, devices: list[str]) -> ProcessPoolExecutor:
    """`jobs` fresh processes, GPU i % len(devices) for the i-th."""
    ctx = multiprocessing.get_context("spawn")
    return ProcessPoolExecutor(jobs, mp_context=ctx, initializer=take_gpu, initargs=(ctx.Value("i", 0), devices))


def _one(source: str, revision, fname: str, out, gpu: bool, stream) -> dict:
    """One file, in a worker. `stream`: the directory a Hub shard is fetched into and deleted from."""
    t0 = time.perf_counter()
    if stream:
        from huggingface_hub import hf_hub_download

        path = Path(hf_hub_download(source, fname, revision=revision, local_dir=stream))
    else:
        path = Path(source) / fname
    try:
        r = rebuild(path, Path(out) / fname if out else None, gpu)
    finally:
        if stream:
            path.unlink(missing_ok=True)
    return {**r, "seconds": time.perf_counter() - t0, "gpu": os.environ.get("CUDA_VISIBLE_DEVICES") if gpu else None}


def unpack(packed: str, out: Path | None, jobs: int | None = None, gpu: bool = True, stream: bool = False, revision: str | None = None, log=print, only: str | None = None, earlier: dict | None = None, on_result=None) -> list[dict]:
    """Restore (or with out=None check) every weight file of a pack, or those whose name matches
    the pattern `only`. Returns one result per file.

    A rerun takes up where the last one stopped. Restoring, a file already in `out` is left alone:
    a file gets its name only once its SHA-256 matched (until then it is <name>.partial).
    Checking, `earlier` gives the results of a previous run (file -> result) and those files are
    not decoded again. `on_result(results)` is called after every file, to keep a report current."""
    devices = gpus() if gpu else []
    work = None
    if stream:
        from huggingface_hub import HfApi, snapshot_download

        info = HfApi().model_info(packed, revision=revision)
        revision = info.sha
        files = sorted(s.rfilename for s in info.siblings if s.rfilename.endswith(".safetensors"))
        root = Path(snapshot_download(packed, revision=revision, ignore_patterns=["*.safetensors"]))
        work = Path(out if out else root) / ".binade-stream"
        work.mkdir(parents=True, exist_ok=True)
        source = packed
    else:
        root = st.fetch(packed, revision)
        files = [f.name for f in st.shard_files(root)]
        source = str(root)
    if only:
        files = [f for f in files if fnmatch.fnmatch(f, only)]
    if out:
        out.mkdir(parents=True, exist_ok=True)
    known = json.loads((root / "binade_pack.json").read_text()).get("source_files", {}) if (root / "binade_pack.json").exists() else {}
    present = set(files) if stream else {f for f in files if (root / f).exists()}
    absent = sorted((set(known) | set(files)) - present) if not only else []
    if absent:  # a pack still being uploaded or downloaded would otherwise restore as a smaller checkpoint
        raise ValueError(f"{packed}: {len(absent)} of the pack's {len(set(known) | set(files))} weight files are not there ({absent[0]}{', ...' if len(absent) > 1 else ''}): an upload or a download that has not finished?")
    kept = {}
    for f in files:
        k = known.get(f) or {}
        if out is None:
            r = (earlier or {}).get(f)
            if r and r.get("exact") and r.get("sha256") and r["sha256"] == k.get("sha256", r["sha256"]):
                kept[f] = {**r, "resumed": True}
        elif k.get("sha256") and (out / f).exists() and (out / f).stat().st_size == k["bytes"]:
            kept[f] = {"file": f, "bytes": k["bytes"], "sha256": k["sha256"], "exact": True, "seconds": 0.0, "gpu": None, "resumed": True}
    todo = [f for f in files if f not in kept]
    if kept:
        log(f"{len(kept)} of {len(files)} files {'already restored' if out else 'checked by an earlier run'}; {len(todo)} to go", flush=True)
    if jobs is None:
        jobs = max(1, len(devices)) if gpu else (os.cpu_count() or 1)
    jobs = max(1, min(jobs, len(todo)))
    t0 = time.perf_counter()
    results = list(kept.values())

    def done(r):
        results.append(r)
        state = f"sha256 {r['sha256'][:16]} matches the source" if r["exact"] else "tensors restored under a new header (no source hash in this pack)"
        log(f"{r['file']}: {r['bytes'] / 1e9:.2f} GB, {r['seconds']:.0f} s, {state}", flush=True)
        if on_result:
            on_result(sorted(results, key=lambda r: r["file"]))

    args = [(source, revision, f, str(out) if out else None, gpu, str(work) if work else None) for f in todo]
    if jobs == 1:
        for a in args:
            done(_one(*a))
    else:
        with workers(jobs, devices) as pool:
            for fut in as_completed([pool.submit(_one, *a) for a in args]):
                done(fut.result())
    if work:
        shutil.rmtree(work, ignore_errors=True)
    if out and not only:
        finish_unpack(root, out, files)
    total = sum(r["bytes"] for r in results if not r.get("resumed"))
    secs = time.perf_counter() - t0
    how = f"{jobs} process{'es' if jobs > 1 else ''}" + (f" on {len(devices)} GPU{'s' if len(devices) > 1 else ''}" if devices else "" if gpu and gpu_decoder() else " (numpy decoder)")
    log(f"{'restored' if out else 'checked'} {len(todo)} files, {total / 1e9:.2f} GB in {secs:.0f} s ({total / 1e6 / max(secs, 1e-9):.0f} MB/s), {how}" + (f"; {len(kept)} from before" if kept else ""))
    return sorted(results, key=lambda r: r["file"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("packed", help="packed model directory, or a Binade repo id on the Hugging Face Hub")
    ap.add_argument("--out", type=Path, help="directory for the restored checkpoint")
    ap.add_argument("--check", action="store_true", help="decode and compare every file's SHA-256 with its source's; writes nothing")
    ap.add_argument("--jobs", type=int, help="files decoded at a time, each in its own process (default: one per NVIDIA GPU; with --cpu, one per core)")
    ap.add_argument("--cpu", action="store_true", help="numpy decoder instead of the GPU kernel")
    ap.add_argument("--stream", action="store_true", help="fetch a Hub pack one shard at a time and delete each once restored")
    ap.add_argument("--revision")
    ap.add_argument("--only", help="only the weight files matching this pattern (the other files of the checkpoint are then not written)")
    ap.add_argument("--report", type=Path, help="write the per-file results (bytes, SHA-256, seconds, GPU) to this JSON file")
    args = ap.parse_args()
    if (args.out is None) == (not args.check):
        ap.error("give --out DIR to restore the checkpoint, or --check to verify the pack")
    t0 = time.perf_counter()
    names = []
    if args.report and not args.cpu:
        try:
            r = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True, text=True, timeout=30)
            names = [x.strip() for x in r.stdout.splitlines() if x.strip()] if r.returncode == 0 else []
        except (OSError, subprocess.SubprocessError):
            pass
    head = {
        "packed": args.packed if not Path(args.packed).exists() else st.display_path(args.packed),
        "mode": "check" if args.check else "restore",
        "decoder": "numpy" if args.cpu else "gpu",
        "gpus": names,
        "jobs": args.jobs,
        "stream": args.stream,
    }
    # a check that stopped (a preempted VM) goes on from its report: the files it lists are not decoded again
    before = json.loads(args.report.read_text()) if args.check and args.report and args.report.exists() else {}
    if before and any(before.get(k) != head[k] for k in ("packed", "mode", "decoder")):
        ap.error(f"{args.report} is the report of another run ({before.get('mode')} of {before.get('packed')}, {before.get('decoder')} decoder): give another file, or delete it")
    earlier = {r["file"]: r for r in before.get("results", [])}

    def write(results, complete=False):
        report = {
            **head,
            "runs": before.get("runs", 0) + 1,
            "complete": complete,
            "files": len(results),
            "bytes": sum(r["bytes"] for r in results),
            "seconds": before.get("seconds", 0.0) + time.perf_counter() - t0,
            "all_match_source_sha256": all(r["exact"] for r in results),
            "results": results,
        }
        args.report.parent.mkdir(parents=True, exist_ok=True)
        tmp = args.report.with_name(args.report.name + ".tmp")
        tmp.write_text(json.dumps(report, indent=1) + "\n")
        os.replace(tmp, args.report)

    results = unpack(args.packed, args.out, args.jobs, not args.cpu, args.stream, args.revision, only=args.only, earlier=earlier, on_result=write if args.report else None)
    if args.report:
        write(results, True)


if __name__ == "__main__":
    main()
