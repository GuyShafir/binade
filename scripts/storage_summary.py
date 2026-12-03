#!/usr/bin/env python3
"""The results page of a storage pack (one made by scripts/stream_pack.py), from its own records.

    python scripts/storage_summary.py results/Ergo-bf16 [--machine "c2d-standard-112, 44 processes"]

Reads stream_pack.json and binade_pack.json (copied from the pack), and gpu_check.json
(binade unpack --check --report) and gpu_restore.json (scripts/restore_check.py) when they are
there. Writes pack.md and shards.csv beside them.
"""

import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path


def j(p: Path):
    return json.loads(p.read_text()) if p.exists() else None


def gpu_names(r: dict) -> str:
    names = r.get("gpus") or []
    return f"{len(names)} x {names[0]}" if names and len(set(names)) == 1 else ", ".join(names) or "the GPU"


def processes(r: dict) -> str:
    n = r.get("jobs") or max(1, len(r.get("gpus") or []))
    return f"{n} processes" if n > 1 else "one process"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results", type=Path)
    ap.add_argument("--machine", help="where the pack ran, for the page's first paragraph")
    a = ap.parse_args()
    d = a.results
    stream, meta = j(d / "stream_pack.json"), j(d / "binade_pack.json")
    check, restore = j(d / "gpu_check.json"), j(d / "gpu_restore.json")
    src = stream["source"]
    files = stream["files"]
    gb_in, gb_out = stream["input_bytes"] / 1e9, stream["output_bytes"] / 1e9
    n = stream["shards"]
    how = {"numpy": "the numpy decoder"}.get(stream["args"]["check"], f"the GPU kernel ({stream['args']['check']})")

    kinds = defaultdict(list)  # the packed tensors grouped by name with the layer number left out
    for name, t in (meta or {}).get("tensors", {}).items():
        kinds[re.sub(r"\.\d+\.", ".*.", name)].append(t)

    with open(d / "shards.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["file", "source_bytes", "packed_bytes", "ratio", "sha256", "download_s", "pack_s", "check_s"])
        for f, r in files.items():
            s = r["seconds"]
            w.writerow([f, r["input_bytes"], r["output_bytes"], f"{r['output_bytes'] / r['input_bytes']:.4f}", r["hub_sha256"], f"{s['download']:.0f}", f"{s['pack']:.0f}", f"{s['check']:.0f}"])

    packed_sha = {f: v["sha256"] for f, v in (meta or {}).get("source_files", {}).items()}  # the source's hash, taken while packing
    ratios = sorted((r["output_bytes"] / r["input_bytes"], f) for f, r in files.items() if r["input_bytes"] > 0.5 * max(x["input_bytes"] for x in files.values()))
    out = [
        f"# {src['repo_id'].split('/')[-1]}: packed shard by shard, every file checked against the Hub's SHA-256",
        "",
        f"[{src['repo_id']}](https://huggingface.co/{src['repo_id']}/tree/{src['revision']}) at revision `{src['revision'][:12]}`, {n} weight files, packed by `scripts/stream_pack.py` "
        f"(Binade format {stream['binade']['version']}, commit `{stream['git']['commit'][:7]}`{', uncommitted changes' if stream['git']['dirty'] else ''})"
        + (f" on {a.machine}" if a.machine else "")
        + f". Each shard was downloaded, packed, decoded again with {how}, compared and deleted, {stream['args']['jobs']} at a time.",
        "",
        "| | |",
        "|---|---|",
        f"| source | {gb_in:,.1f} GB |",
        f"| pack | **{gb_out:,.1f} GB ({gb_out / gb_in:.1%})**, {gb_in - gb_out:,.1f} GB less |",
        f"| packed weights | {stream['packed_numel'] / 1e12:.4f} trillion at {stream['packed_bits'] / max(stream['packed_numel'], 1):.3f} bits per weight (16 in the source) |",
        f"| full-size shards | {ratios[0][0]:.1%} ({ratios[0][1][:11]}) to {ratios[-1][0]:.1%} ({ratios[-1][1][:11]}) of their source |",
        "",
        "## Checks",
        "",
        "| check | result |",
        "|---|---|",
        f"| each source shard, hashed as it was packed | {sum(packed_sha.get(f) == r['hub_sha256'] for f, r in files.items())} / {n} equal the SHA-256 the Hub lists |",
        f"| each packed shard decoded again with {how} and hashed | {sum(r['decoded_sha256'] == r['hub_sha256'] for r in files.values())} / {n} equal the same SHA-256 |",
    ]
    if check:
        ok = sum(r["exact"] for r in check["results"])
        out.append(f"| the finished pack decoded on {gpu_names(check)} ({processes(check)}), `binade unpack --check` | {ok} / {check['files']} files hash to the source's SHA-256; {check['bytes'] / 1e9:,.1f} GB in {check['seconds'] / 60:.1f} min ({check['bytes'] / 1e6 / check['seconds']:,.0f} MB/s) ([gpu_check](gpu_check.json)) |")
    if restore:
        out.append(f"| {restore['files']} shards restored to disk on {gpu_names(restore)} ({processes(restore)}), then `sha256sum` | {restore['sha256sum_equal_hub']} / {restore['files']} equal the Hub's; {restore['bytes'] / 1e9:,.1f} GB in {restore['seconds']:.0f} s ({restore['mb_per_s']:,.0f} MB/s) ([gpu_restore](gpu_restore.json)) |")
    out += ["", f"All equal: **{'yes' if stream['all_sha256_equal_hub'] else 'NO'}**. Per shard: [shards.csv](shards.csv), [stream_pack.json](stream_pack.json)."]

    if kinds:
        out += ["", "## What codes at what rate", "", "| tensors (layer number left out) | count | weights | bits per weight | range over the layers |", "|---|---|---|---|---|"]
        for k, ts in sorted(kinds.items(), key=lambda kv: -sum(t["numel"] for t in kv[1])):
            numel = sum(t["numel"] for t in ts)
            rates = [t["bits"] / t["numel"] for t in ts]
            out.append(f"| `{k}` | {len(ts)} | {numel / 1e9:,.2f} B | {sum(t['bits'] for t in ts) / numel:.3f} | {min(rates):.2f} to {max(rates):.2f} |" if len(ts) > 1 else f"| `{k}` | 1 | {numel / 1e9:,.2f} B | {rates[0]:.3f} | |")
        other = stream["input_bytes"] - 2 * stream["packed_numel"]
        out += ["", f"Stored as it was: {other / 1e9:,.2f} GB (tensors that are not BF16 matrices, and the files' headers)."]

    secs = [r["seconds"] for r in files.values()]
    out += [
        "",
        "## Time",
        "",
        f"Per shard, {stream['args']['jobs']} in flight: download {sorted(s['download'] for s in secs)[len(secs) // 2]:.0f} s, pack {sorted(s['pack'] for s in secs)[len(secs) // 2]:.0f} s, "
        f"decode and hash {sorted(s['check'] for s in secs)[len(secs) // 2]:.0f} s (medians). "
        f"The last run of the driver took {stream['seconds_this_run'] / 60:.0f} min (a rerun skips the shards already done).",
        "",
    ]
    (d / "pack.md").write_text("\n".join(out))
    print(f"wrote {d / 'pack.md'} and {d / 'shards.csv'}")


if __name__ == "__main__":
    main()
