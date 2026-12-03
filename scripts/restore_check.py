#!/usr/bin/env python3
"""Restore shards of a pack to disk on this machine's GPUs, then hash the restored files with the
system's own sha256sum and compare with the SHA-256 the Hub lists for the source files.

    python scripts/restore_check.py <packed-dir> --out DIR [--only 'model-0000[3-6]-*'] [--jobs N]
        [--report results/<model>/gpu_restore.json] [--keep] [--source REPO --source-revision SHA]

binade unpack already refuses a file whose hash differs; this is the same comparison made by a
tool that is not Binade, on the files as they lie on disk, with the time the restore took.
"""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from binade import st  # noqa: E402
from binade.unpack import gpus, unpack  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("packed", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--only")
    ap.add_argument("--jobs", type=int)
    ap.add_argument("--report", type=Path)
    ap.add_argument("--keep", action="store_true", help="leave the restored files in --out")
    ap.add_argument("--source", help="the source repo on the Hub (default: the one binade_pack.json names; needed while a pack is still being written)")
    ap.add_argument("--source-revision")
    a = ap.parse_args()
    from huggingface_hub import HfApi

    if a.source:
        src = {"repo_id": a.source, "revision": a.source_revision}
    else:
        src = json.loads((a.packed / "binade_pack.json").read_text())["source"]
    info = HfApi().model_info(src["repo_id"], revision=src["revision"], files_metadata=True)
    src["revision"] = info.sha
    hub = {s.rfilename: s.lfs.sha256 for s in info.siblings if s.lfs is not None}
    devices = gpus()
    names = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True, text=True).stdout.split("\n")
    t0 = time.perf_counter()
    results = unpack(str(a.packed), a.out, a.jobs, True, only=a.only)
    seconds = time.perf_counter() - t0
    for r in results:
        t = time.perf_counter()
        r["sha256sum"] = subprocess.run(["sha256sum", str(a.out / r["file"])], capture_output=True, text=True, check=True).stdout.split()[0]
        r["hub_sha256"] = hub.get(r["file"])
        r["sha256sum_seconds"] = time.perf_counter() - t
        print(f"sha256sum {r['file']}: {r['sha256sum'][:16]} {'=' if r['sha256sum'] == r['hub_sha256'] else '!='} the Hub's", flush=True)
        if not a.keep:
            (a.out / r["file"]).unlink()
    total = sum(r["bytes"] for r in results)
    equal = sum(r["sha256sum"] == r["hub_sha256"] for r in results)
    report = {
        "packed": st.display_path(a.packed),
        "source": {k: src[k] for k in ("repo_id", "revision")},
        "mode": "restore",
        "gpus": [n.strip() for n in names if n.strip()],
        "jobs": a.jobs or max(1, len(devices)),
        "only": a.only,
        "files": len(results),
        "bytes": total,
        "seconds": seconds,
        "mb_per_s": total / 1e6 / seconds,
        "all_match_source_sha256": all(r["exact"] for r in results),
        "sha256sum_equal_hub": equal,
        "results": results,
    }
    if a.report:
        a.report.parent.mkdir(parents=True, exist_ok=True)
        a.report.write_text(json.dumps(report, indent=1) + "\n")
    print(f"{len(results)} files, {total / 1e9:.1f} GB restored in {seconds:.0f} s ({report['mb_per_s']:.0f} MB/s) on {len(devices)} GPUs; sha256sum equals the Hub's for {equal} / {len(results)}")
    sys.exit(0 if equal == len(results) else 1)


if __name__ == "__main__":
    main()
