#!/usr/bin/env python3
"""Seconds a prompt pass takes the first time a prompt length is seen, and when the length comes
again. On MLX's CUDA backend a kernel is compiled when it is first used, in every process, and a
server meets a new prompt length with almost every request: this is what a request then waits.

    python scripts/prompt_lengths.py <packed dir | cached-hf-repo-id> [--stages N] [--reference]
        [--lengths 48,48,49,50,64,100,200,400,49,100] [--out DIR] [--name prompt_lengths]

Each length is one prompt of WikiText-2 tokens on a fresh cache, through to the logits of its
last position, in the order given. --stages N runs the model as a pipeline of N stages
(binade.mlx.pipeline), which is warmed with one token first as `binade serve` does; without it
the model runs in this process. --reference runs the stock BF16 checkpoint instead of a pack.
MLX keeps compiled kernels on disk when MLX_PTX_CACHE_DIR names a directory; whether it was set,
and how many files the directory held before and after, is recorded. Writes <name>.json /
<name>.md.
"""

import argparse
import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
DATASET = ("Salesforce/wikitext", "wikitext-2-raw-v1/test-00000-of-00001.parquet")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model")
    ap.add_argument("--stages", type=int)
    ap.add_argument("--reference", action="store_true")
    ap.add_argument("--lengths", default="48,48,49,50,64,100,200,400,49,100")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--name", default="prompt_lengths")
    args = ap.parse_args()
    kept = os.environ.get("MLX_PTX_CACHE_DIR")
    held = lambda: sum(1 for f in Path(kept).rglob("*") if f.is_file()) if kept and Path(kept).is_dir() else 0
    kept_before = held()
    import mlx.core as mx
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    from mlx_lm.models.cache import make_prompt_cache
    from mlx_lm.utils import load_tokenizer

    from binade import st

    path = st.resolve(args.model)
    source = st.provenance(path)
    lengths = [int(x) for x in args.lengths.split(",")]
    tok = load_tokenizer(path)
    text = "".join(pq.read_table(hf_hub_download(DATASET[0], DATASET[1], repo_type="dataset")).column("text").to_pylist())
    ids = np.array(tok.encode(text[:200_000], add_special_tokens=False), np.int32)
    t0 = time.perf_counter()
    if args.stages:
        from binade.mlx.pipeline import Pipeline

        model = Pipeline(path, stages=args.stages, reference=args.reference, last_only=True)
        model.warm()
        how = f"{args.stages} stages"
    elif args.reference:
        from binade.mlx.loader import load_reference

        model, how = load_reference(path)[0], "one process"
    else:
        from binade.mlx.r4 import load

        model, how = load(path)[0], "one process"
    load_s = time.perf_counter() - t0
    runs, seen, at = [], set(), 0
    for n in lengths:
        tokens = mx.array(ids[None, at : at + n])
        at += n
        cache = make_prompt_cache(model)
        t = time.perf_counter()
        out = model(tokens, cache=cache)
        mx.eval(out)
        runs.append({"tokens": n, "seconds": time.perf_counter() - t, "first_time": n not in seen})
        seen.add(n)
        del cache, out
        print(json.dumps(runs[-1]), flush=True)
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain", "--untracked-files=no", "--", ".", ":!results"], cwd=REPO, capture_output=True, text=True).stdout.strip())
    what = ("BF16" if args.reference else "Binade") + ", " + how
    summary = {"source": source, "git": {"commit": commit, "dirty": dirty}, "mlx": mx.__version__, "device": mx.device_info().get("device_name"), "variant": what,
               "stages": args.stages, "load_s": load_s, "kernel_cache": {"on": bool(kept), "files_before": kept_before, "files_after": held()}, "runs": runs}
    out = args.out or REPO / "results" / source.get("repo_id", path.name).split("/")[-1]
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{args.name}.json").write_text(json.dumps(summary, indent=1) + "\n")
    first = [r["seconds"] for r in runs[1:] if r["first_time"]]
    again = [r["seconds"] for r in runs if not r["first_time"]]
    lines = [
        f"# Prompt lengths seen for the first time: {source.get('repo_id', path.name)}, {what}",
        "",
        f"`scripts/prompt_lengths.py` @ `{commit[:7]}{' (dirty)' if dirty else ''}`, MLX {mx.__version__}, {summary['device']}. One prompt of WikiText-2 tokens per row, in this order, each on a fresh cache, "
        "timed through to the logits of its last position."
        + (f" MLX's kernel cache on disk (`MLX_PTX_CACHE_DIR`) was on: {kept_before} files before the run, {held()} after." if kept else ""),
        "",
        "| prompt tokens | seconds | length seen before |",
        "|---|---|---|",
        *[f"| {r['tokens']} | {r['seconds']:.2f} | {'no' if r['first_time'] else 'yes'} |" for r in runs],
        "",
        f"The first prompt of the process took {runs[0]['seconds']:.2f} s. After it, a length seen for the first time took {min(first):.2f} to {max(first):.2f} s"
        + (f" and a length seen before {min(again):.2f} to {max(again):.2f} s." if again else "."),
        "",
    ]
    (out / f"{args.name}.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
