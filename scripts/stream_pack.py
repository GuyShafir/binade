#!/usr/bin/env python3
"""Pack a Hub checkpoint too large to hold twice: one shard at a time, each checked against the
SHA-256 the Hub lists for the source file.

    python scripts/stream_pack.py Amazon-FMR/Ergo-bf16 --out /data/Ergo-bf16-binade [--work DIR]
        [--jobs N] [--revision SHA] [--cpu-check] [--only PATTERN]

Per shard, in its own process: download it, pack it (binade.pack.pack_shard), decode the packed
shard again and hash the result (binade.unpack.rebuild), then delete the source shard. The hash
of the bytes as packed and the hash of the bytes as decoded must both equal the SHA-256 the Hub
publishes for the source file, so the download, the pack and the decoder are checked at once
against a hash the model's publisher made. The decode runs on the GPU the worker was given (one
GPU per process, in turn), on the numpy decoder with --cpu-check.

A finished shard leaves <out>/.done/<shard>.json, and a rerun skips it: a preempted Spot VM
resumes where it stopped. When every shard is done the pack gets its index, binade_pack.json
and stream_pack.json (per-shard hashes and times).
"""

import argparse
import fnmatch
import json
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import as_completed
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def shard(repo: str, revision: str, fname: str, hub_sha: str, out: str, work: str, classes: tuple, gpu: bool) -> dict:
    from huggingface_hub import hf_hub_download

    from binade.pack import pack_shard
    from binade.unpack import rebuild

    out, work = Path(out), Path(work)
    done = out / ".done" / f"{fname}.json"
    if done.exists():
        r = json.loads(done.read_text())
        if (out / fname).exists() and (out / fname).stat().st_size == r["output_bytes"] and r["hub_sha256"] == hub_sha:
            return {**r, "resumed": True}
    t0 = time.perf_counter()
    src_dir = work / "src" / fname
    path = Path(hf_hub_download(repo, fname, revision=revision, local_dir=src_dir))
    t1 = time.perf_counter()
    tmp = work / "packing" / fname
    tmp.parent.mkdir(parents=True, exist_ok=True)
    r = pack_shard(path, tmp, classes, log=lambda *_: None)
    if r["source_sha256"] != hub_sha:
        raise RuntimeError(f"{fname}: the downloaded file hashes to {r['source_sha256']}, the Hub lists {hub_sha}")
    t2 = time.perf_counter()
    c = rebuild(tmp, None, gpu)  # raises unless the decoded bytes hash to the source's SHA-256
    if c["sha256"] != hub_sha or c["bytes"] != r["input_bytes"]:
        raise RuntimeError(f"{fname}: decoded to {c['sha256']} ({c['bytes']} bytes), the Hub lists {hub_sha}")
    t3 = time.perf_counter()
    shutil.rmtree(src_dir, ignore_errors=True)
    part = out / f"{fname}.partial"  # the work directory may be another filesystem (local SSDs): copy, then rename in place
    shutil.copyfile(tmp, part)
    os.replace(part, out / fname)
    tmp.unlink()
    t4 = time.perf_counter()
    r = {
        **r,
        "hub_sha256": hub_sha,
        "decoded_sha256": c["sha256"],
        "seconds": {"download": t1 - t0, "pack": t2 - t1, "check": t3 - t2, "store": t4 - t3},
        "check": f"GPU {os.environ.get('CUDA_VISIBLE_DEVICES', '0')}" if gpu else "numpy",
    }
    done.write_text(json.dumps(r) + "\n")
    return r


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("repo")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--work", type=Path, help="scratch for source shards and shards being packed (default: <out>/.work)")
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--revision")
    ap.add_argument("--classes", default=None)
    ap.add_argument("--cpu-check", action="store_true", help="decode for the check with the numpy decoder, not the GPU kernel")
    ap.add_argument("--only", help="pack only the shards matching this pattern (a trial run; the pack is then not finished)")
    args = ap.parse_args()

    from huggingface_hub import HfApi, snapshot_download

    from binade.pack import CLASSES, VERSION, finish_pack
    from binade.unpack import gpus, workers

    t0 = time.perf_counter()
    classes = tuple(args.classes.split(",")) if args.classes else CLASSES
    info = HfApi().model_info(args.repo, revision=args.revision, files_metadata=True)
    revision = info.sha
    shards = {s.rfilename: (s.lfs.sha256, s.size) for s in info.siblings if s.rfilename.endswith(".safetensors")}
    todo = {f: v for f, v in shards.items() if not args.only or fnmatch.fnmatch(f, args.only)}
    out = args.out
    work = args.work or out / ".work"
    (out / ".done").mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    files = Path(snapshot_download(args.repo, revision=revision, ignore_patterns=["*.safetensors"], local_dir=work / "files"))

    gpu = not args.cpu_check
    devices = gpus() if gpu else []
    jobs = max(1, min(args.jobs, len(todo)))
    left = [v[1] for f, v in todo.items() if not (out / ".done" / f"{f}.json").exists()]
    packed, flight = 0.75 * sum(left), sum(sorted(left)[-jobs:])  # every packed shard; the source shards in flight
    needs = {out: packed + flight} if os.stat(out).st_dev == os.stat(work).st_dev else {out: packed, work: 1.75 * flight}
    print(f"{args.repo}@{revision[:12]}: {len(todo)} shards, {sum(v[1] for v in todo.values()) / 1e9:.1f} GB; {len(left)} to do; {jobs} processes, check on {f'{len(devices)} GPUs' if devices else 'the default GPU' if gpu else 'numpy'}", flush=True)
    for d, need in needs.items():
        free = shutil.disk_usage(d).free
        if free < need:
            sys.exit(f"{d}: {free / 1e9:.0f} GB free, this run may need {need / 1e9:.0f} GB (fewer --jobs need less)")

    results, src_bytes, out_bytes = [], 0, 0
    with workers(jobs, devices) as pool:
        futs = [pool.submit(shard, args.repo, revision, f, sha, str(out), str(work), classes, gpu) for f, (sha, _) in sorted(todo.items(), key=lambda kv: -kv[1][1])]
        for fut in as_completed(futs):
            r = fut.result()
            results.append(r)
            src_bytes += r["input_bytes"]
            out_bytes += r["output_bytes"]
            s = r["seconds"]
            print(
                f"[{len(results)}/{len(todo)}] {r['file']}: {r['input_bytes'] / 1e9:.2f} -> {r['output_bytes'] / 1e9:.2f} GB ({r['output_bytes'] / r['input_bytes']:.1%}), "
                f"sha256 {r['decoded_sha256'][:16]} = Hub's; download {s['download']:.0f} s, pack {s['pack']:.0f} s, check {s['check']:.0f} s ({r['check']})"
                f"{' [resumed]' if r.get('resumed') else ''}; total {src_bytes / 1e9:.1f} -> {out_bytes / 1e9:.1f} GB, {(time.perf_counter() - t0) / 60:.1f} min",
                flush=True,
            )
    if args.only:
        print(f"trial of {len(results)} shards done: the pack is not finished (run again without --only)")
        return

    seconds = time.perf_counter() - t0
    report = finish_pack(files, out, results, classes, VERSION, seconds, source={"repo_id": args.repo, "revision": revision})
    dirty = bool(subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=REPO, capture_output=True, text=True).stdout.strip())
    summary = {
        "source": report["source"],
        "git": {"commit": report["git"], "dirty": dirty},
        "binade": report["binade"],
        "args": {"jobs": jobs, "classes": list(classes), "check": "numpy" if args.cpu_check else f"{len(devices)} GPUs" if devices else "GPU"},
        "shards": len(results),
        "input_bytes": report["input_bytes"],
        "output_bytes": report["output_bytes"],
        "packed_numel": report["packed_numel"],
        "packed_bits": report["packed_bits"],
        "seconds_this_run": seconds,
        "all_sha256_equal_hub": all(r["decoded_sha256"] == r["hub_sha256"] == r["source_sha256"] for r in results),
        "files": {r["file"]: {k: r[k] for k in ("input_bytes", "output_bytes", "hub_sha256", "decoded_sha256", "seconds", "check")} for r in sorted(results, key=lambda r: r["file"])},
    }
    (out / "stream_pack.json").write_text(json.dumps(summary, indent=1) + "\n")
    shutil.rmtree(work, ignore_errors=True)
    print(
        f"{report['input_bytes'] / 1e9:.2f} GB -> {report['output_bytes'] / 1e9:.2f} GB ({report['output_bytes'] / report['input_bytes']:.1%}); "
        f"packed weights {report['packed_bits'] / max(report['packed_numel'], 1):.3f} bits/weight; every decoded shard's SHA-256 equals the Hub's: {summary['all_sha256_equal_hub']}; {seconds / 60:.1f} min"
    )


if __name__ == "__main__":
    main()
