#!/usr/bin/env python3
"""Check a pack made again from the same source against the pack it replaces.

    python scripts/repack_check.py <new-pack-dir> --was <old-pack-dir | Hub repo id> [--cpu] [--jobs N] [--out DIR]

A pack made before binade 0.1.4 holds no source header, so `binade unpack` gives its tensors back
under a new one. Packing the same source again with a later release adds each source file's
header and SHA-256. This script shows that the new pack is the old one plus those two entries:

- every tensor of the old pack is in the new one with the same dtype, shape and bytes, and the
  new one holds no other tensor, so what was measured on the old pack (exactness, speed, memory)
  was measured on these bytes;
- `binade unpack --check` of the new pack: every restored file has the SHA-256 the pack recorded
  for its source file, which is also the SHA-256 the Hub lists for that file at the packed revision.

Writes repack.json and repack.md next to the model's roundtrip_v2.json (results/<model>/, or a GPU
machine's results/cuda*/<model>/); scripts/hf_publish.py accepts the new pack on that record.
Exits non-zero unless everything is equal.
"""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from binade import st  # noqa: E402
from binade.unpack import gpu_decoder, unpack  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
RES = REPO / "results"
STEP = 64 << 20
ADDED = {"binade_source_header", "binade_source_sha256"}


def same_tensors(old: Path, new: Path) -> dict:
    """One weight file of each pack: the tensors only one of them holds, those whose dtype, shape
    or bytes differ, and how the files' metadata differ."""
    a = {t.name: t for t in st.file_tensors(old)}
    b = {t.name: t for t in st.file_tensors(new)}
    both = sorted(a.keys() & b.keys(), key=lambda n: a[n].offset)
    different, compared = [], 0
    with open(old, "rb") as fa, open(new, "rb") as fb:
        for n in both:
            x, y = a[n], b[n]
            if (x.dtype, x.shape, x.nbytes) != (y.dtype, y.shape, y.nbytes):
                different.append(n)
                continue
            fa.seek(x.offset)
            fb.seek(y.offset)
            left = x.nbytes
            while left:
                k = min(STEP, left)
                if fa.read(k) != fb.read(k):
                    different.append(n)
                    break
                left -= k
            compared += x.nbytes - left
    ma, mb = st.file_metadata(old), st.file_metadata(new)
    return {
        "file": old.name,
        "tensors": len(a),
        "tensor_bytes": compared,
        "only_in_old": sorted(a.keys() - b.keys()),
        "only_in_new": sorted(b.keys() - a.keys()),
        "different": sorted(different),
        "metadata_added": sorted(mb.keys() - ma.keys()),
        "metadata_removed": sorted(ma.keys() - mb.keys()),
        "metadata_changed": sorted(k for k in ma.keys() & mb.keys() if ma[k] != mb[k]),
    }


def identical(f: dict) -> bool:
    return not (f["only_in_old"] or f["only_in_new"] or f["different"] or f["metadata_removed"] or f["metadata_changed"] or set(f["metadata_added"]) - ADDED)


def results_dir(model: str) -> Path:
    """Where the model's round trip is recorded (as scripts/hf_publish.py looks for it)."""
    paths = [RES / model / "roundtrip_v2.json", *sorted(RES.glob(f"cuda*/{model}/roundtrip_v2.json"))]
    return next((p for p in paths if p.exists()), paths[0]).parent


def page(r: dict) -> str:
    src, was, now = r["source"], r["was"], r["now"]
    n = len(r["files"])
    added = sorted({k for f in r["files"] for k in f["metadata_added"]})
    how = {"numpy": "the numpy decoder"}.get(r["decoder"], "the GPU kernel")
    earlier = f"[{was['pack']}](https://huggingface.co/{was['pack']}/tree/{was['hub_revision']})" if was.get("hub_revision") else f"`{was['pack']}`"
    out = [
        f"# {src['repo_id'].split('/')[-1]}: packed again with its source headers",
        "",
        f"[{src['repo_id']}](https://huggingface.co/{src['repo_id']}/tree/{src['revision']}) at revision `{src['revision'][:12]}`, packed again by `binade pack` "
        f"@ `{now['git'][:7]}` (format {now['binade']['version']}, classes {', '.join(now['classes'])}) and compared with the pack it replaces "
        f"({earlier}, packed @ `{was['git'][:7]}`) by `scripts/repack_check.py` @ `{r['git']['commit'][:7]}{' (dirty)' if r['git']['dirty'] else ''}`.",
        "",
        f"**{'PASS' if r['all_equal'] else 'FAIL'}**: the new pack is the earlier one with each source file's header and SHA-256 added, and its files restore to the source's.",
        "",
        "| check | result |",
        "|---|---|",
        f"| tensors of the earlier pack that are in the new one with the same dtype, shape and bytes | {r['tensors'] - sum(len(f['only_in_old']) + len(f['different']) for f in r['files']):,} / {r['tensors']:,} ({r['tensor_bytes'] / 1e9:.2f} GB compared) |",
        f"| tensors only the new pack holds | {sum(len(f['only_in_new']) for f in r['files'])} |",
        f"| entries added to each file's metadata | {', '.join(f'`{k}`' for k in added) or 'none'} |",
        f"| entries removed or changed | {sum(len(f['metadata_removed']) + len(f['metadata_changed']) for f in r['files'])} |",
        f"| `binade unpack --check` with {how}: restored files with the SHA-256 the pack recorded for the source | {sum(f['restored_sha256'] is not None and f['restored_sha256'] == f['pack_sha256'] for f in r['files'])} / {n} |",
        f"| restored files with the SHA-256 the Hub lists for the source file | {r['restored_equal_hub']} / {n} |",
        "",
        "| file | restored bytes | SHA-256 of the restored file |",
        "|---|---|---|",
        *[f"| {f['file']} | {f['restored_bytes']:,} | `{f['restored_sha256']}` |" for f in r["files"]],
        "",
        f"Pack size {was['output_bytes']:,} -> {now['output_bytes']:,} bytes ({now['output_bytes'] - was['output_bytes']:+,}: the headers). "
        f"Compare {r['compare_seconds']:.0f} s, decode and hash {r['check_seconds']:.0f} s.",
        "",
    ]
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("packed", type=Path, help="the new pack")
    ap.add_argument("--was", required=True, help="the pack it replaces: a directory, or a Binade repo id on the Hub")
    ap.add_argument("--cpu", action="store_true", help="numpy decoder for the check")
    ap.add_argument("--jobs", type=int)
    ap.add_argument("--out", type=Path, help="where to write repack.json and repack.md (default: next to the model's roundtrip_v2.json)")
    a = ap.parse_args()
    from huggingface_hub import HfApi

    old = st.fetch(a.was)
    was_hub = st.provenance(old) if not Path(a.was).expanduser().is_dir() else {}
    mo, mn = json.loads((old / "binade_pack.json").read_text()), json.loads((a.packed / "binade_pack.json").read_text())
    src = {k: mn["source"][k] for k in ("repo_id", "revision")}
    if any(mo["source"].get(k) != src[k] for k in src) or mo["classes"] != mn["classes"] or mo["binade"] != mn["binade"]:
        raise SystemExit(f"{a.was} and {a.packed} are not packs of the same source revision in the same format and classes")
    names = [f.name for f in st.shard_files(a.packed)]
    if names != [f.name for f in st.shard_files(old)]:
        raise SystemExit(f"{a.was} and {a.packed} do not hold the same weight files")

    t0 = time.perf_counter()
    files = []
    for n in names:
        files.append(same_tensors(old / n, a.packed / n))
        print(f"{n}: {files[-1]['tensors']:,} tensors, {files[-1]['tensor_bytes'] / 1e9:.2f} GB compared, {len(files[-1]['different']) + len(files[-1]['only_in_old'])} not the same", flush=True)
    t1 = time.perf_counter()
    gpu = not a.cpu
    try:
        restored = {r["file"]: r for r in unpack(str(a.packed), None, a.jobs, gpu)}
    except ValueError as e:  # a file packed without its source header has no hash to come back to
        print(e)
        restored = {}
    t2 = time.perf_counter()
    info = HfApi().model_info(src["repo_id"], revision=src["revision"], files_metadata=True)
    hub = {s.rfilename: s.lfs.sha256 for s in info.siblings if s.lfs is not None}
    for f in files:
        r = restored.get(f["file"], {})
        f["restored_bytes"] = r.get("bytes", 0)
        f["restored_sha256"] = r.get("sha256")
        f["pack_sha256"] = (mn.get("source_files", {}).get(f["file"]) or {}).get("sha256")
        f["hub_sha256"] = hub.get(f["file"])

    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=REPO, capture_output=True, text=True).stdout.strip())
    side = lambda m: {"git": m["git"], "output_bytes": m["output_bytes"], "binade": m["binade"], "classes": m["classes"]}
    report = {
        "source": src,
        "was": {"pack": was_hub.get("repo_id") or st.display_path(old), "hub_revision": was_hub.get("revision"), **side(mo)},
        "now": {"pack": st.display_path(a.packed), **side(mn)},
        "git": {"commit": commit, "dirty": dirty},
        "decoder": "gpu" if gpu and gpu_decoder() else "numpy",
        "tensors": sum(f["tensors"] for f in files),
        "tensor_bytes": sum(f["tensor_bytes"] for f in files),
        "identical_tensors": all(identical(f) for f in files),
        "restored_equal_pack": sum(f["restored_sha256"] is not None and f["restored_sha256"] == f["pack_sha256"] for f in files),
        "restored_equal_hub": sum(f["restored_sha256"] is not None and f["restored_sha256"] == f["hub_sha256"] for f in files),
        "compare_seconds": t1 - t0,
        "check_seconds": t2 - t1,
        "files": files,
    }
    report["all_equal"] = report["identical_tensors"] and report["restored_equal_pack"] == len(files) == report["restored_equal_hub"]
    out = a.out or results_dir(src["repo_id"].split("/")[-1])
    out.mkdir(parents=True, exist_ok=True)
    (out / "repack.json").write_text(json.dumps(report, indent=1) + "\n")
    (out / "repack.md").write_text(page(report))
    print(f"{'PASS' if report['all_equal'] else 'FAIL'}: {report['tensors']:,} tensors, identical {report['identical_tensors']}; "
          f"restored files equal to the Hub's {report['restored_equal_hub']} / {len(files)}; wrote {st.display_path(out / 'repack.md')}")
    sys.exit(0 if report["all_equal"] else 1)


if __name__ == "__main__":
    main()
