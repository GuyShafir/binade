#!/usr/bin/env python3
"""Whether a model's passes come out the same from run to run. The same windows of tokens run
several times in one process, each time on a fresh cache: the prompt in one pass, then single
tokens through the cache. Counted are the passes whose logits were not the same bits in every
run.

    python scripts/step_reproducibility.py <packed dir | cached-hf-repo-id> [--reference] [--mlx-attention]
        [--first-layers N] [--tokenizer DIR] [--runs 8] [--windows 2] [--window-tokens 256] [--steps 32]
        [--out DIR] [--name step_reproducibility]

MLX's CUDA backend runs attention through cuDNN unless MLX_CUDA_USE_CUDNN_SDPA=0, and cuDNN's
output for one query (a single-token step) is not the same in every run of the same inputs, so
a bit-for-bit comparison of steps between two models says nothing there until both run MLX's
own attention kernels. --mlx-attention sets that variable before MLX is loaded. --reference
runs the stock BF16 checkpoint instead of the pack. --first-layers N runs only the model's first
N layers, as one pipeline stage (binade.mlx.stage), and compares the hidden states that come
out: for a model too large to load whole, whose directory may hold only those layers' files
(--tokenizer names a directory that has the tokenizer when the model's does not). Writes
<name>.json / <name>.md.
"""

import argparse
import hashlib
import json
import os
import subprocess
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
DATASET = ("Salesforce/wikitext", "wikitext-2-raw-v1/test-00000-of-00001.parquet")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model")
    ap.add_argument("--reference", action="store_true")
    ap.add_argument("--mlx-attention", action="store_true", help="MLX_CUDA_USE_CUDNN_SDPA=0: MLX's own attention kernels on CUDA in place of cuDNN's")
    ap.add_argument("--first-layers", type=int, help="run only the first N layers, as one pipeline stage, and compare the hidden states")
    ap.add_argument("--tokenizer", help="directory or cached repo id with the tokenizer, when the model's directory has none")
    ap.add_argument("--runs", type=int, default=8)
    ap.add_argument("--windows", type=int, default=2)
    ap.add_argument("--window-tokens", type=int, default=256)
    ap.add_argument("--steps", type=int, default=32)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--name", default="step_reproducibility")
    args = ap.parse_args()
    if args.mlx_attention:
        os.environ["MLX_CUDA_USE_CUDNN_SDPA"] = "0"
    import mlx.core as mx
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    from mlx_lm.models.cache import make_prompt_cache
    from mlx_lm.utils import load_tokenizer

    from binade import st

    path = st.resolve(args.model)
    source = st.provenance(path)
    L, W, S, R = args.window_tokens, args.windows, args.steps, args.runs
    tok = load_tokenizer(st.resolve(args.tokenizer) if args.tokenizer else path)
    text = "".join(pq.read_table(hf_hub_download(DATASET[0], DATASET[1], repo_type="dataset")).column("text").to_pylist())
    ids = np.array(tok.encode(text[:400_000], add_special_tokens=False), np.int32)
    bos = [tok.bos_token_id] if tok.bos_token_id is not None else []
    body = L + S - len(bos)
    tokens = np.array([bos + list(ids[i * body : (i + 1) * body]) for i in range(W)], np.int32)
    stage = model = None
    if args.first_layers:
        from binade.mlx.stage import Stage, to_wire

        stage = Stage(path, 0, args.first_layers, reference=args.reference, partial=True)
    elif args.reference:
        from binade.mlx.loader import load_reference

        model = load_reference(path)[0]
    else:
        from binade.mlx.r4 import load

        model = load(path)[0]

    windows = []
    for w in range(W):
        seen = [{} for _ in range(S + 1)]  # per pass: digest of its output -> the runs that gave it
        for r in range(R):
            cache = make_prompt_cache(model) if model is not None else None
            for i in range(S + 1):
                x = tokens[w][None, :L] if i == 0 else tokens[w][None, L + i - 1 : L + i]
                if stage is not None:
                    data = stage.run((w, r), to_wire(mx.array(x)), None, False)[1][0]  # the bytes of the stage's output
                else:
                    out = model(mx.array(x), cache=cache).astype(mx.float32)  # BF16 to float32 is exact
                    mx.eval(out)
                    data = np.asarray(out).tobytes()
                seen[i].setdefault(hashlib.blake2b(data, digest_size=16).hexdigest(), []).append(r)
            if stage is not None:
                stage.sessions.pop((w, r), None)
            del cache
        differing = [{"pass": "prompt" if i == 0 else i - 1, "runs": list(d.values())} for i, d in enumerate(seen) if len(d) > 1]
        windows.append({"window": w, "differing": differing})
        print(json.dumps(windows[-1]), flush=True)

    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain", "--untracked-files=no", "--", ".", ":!results"], cwd=REPO, capture_output=True, text=True).stdout.strip())
    device = mx.device_info().get("device_name")
    cuda = "NVIDIA" in str(device)
    attention = "MLX's own attention kernels (MLX_CUDA_USE_CUDNN_SDPA=0)" if cuda and args.mlx_attention else "cuDNN's attention (MLX's default on CUDA)" if cuda else "MLX's attention"
    variant = ("BF16" if args.reference else "Binade") + (f", layers 0 to {args.first_layers - 1}" if args.first_layers else "")
    what = f"the hidden states after layer {args.first_layers - 1}" if args.first_layers else "its logits"
    prompts = sum(1 for x in windows for d in x["differing"] if d["pass"] == "prompt")
    steps = sum(1 for x in windows for d in x["differing"] if d["pass"] != "prompt")
    summary = {"source": source, "git": {"commit": commit, "dirty": dirty}, "mlx": mx.__version__, "device": device, "variant": variant, "attention": attention,
               "first_layers": args.first_layers, "runs": R, "windows": W, "window_tokens": L, "steps": S, "prompt_passes": W, "prompt_passes_differing": prompts, "step_passes": W * S, "step_passes_differing": steps,
               "by_window": windows}
    out = args.out or REPO / "results" / source.get("repo_id", path.name).split("/")[-1]
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{args.name}.json").write_text(json.dumps(summary, indent=1) + "\n")
    lines = [
        f"# Run-to-run reproducibility: {source.get('repo_id', path.name)}, {variant}, {attention}",
        "",
        f"`scripts/step_reproducibility.py` @ `{commit[:7]}{' (dirty)' if dirty else ''}`, MLX {mx.__version__}, {device}. {W} windows of WikiText-2, each run {R} times in one process on a fresh cache: "
        f"a prompt of {L} tokens in one pass, then {S} single tokens through the cache. A pass is reproducible when {what} are the same bits in all {R} runs.",
        "",
        "| | passes | passes with more than one result |",
        "|---|---|---|",
        f"| prompt passes | {W} | {prompts} |",
        f"| single-token steps | {W * S} | {steps} |",
        "",
    ]
    for x in windows:
        for d in x["differing"]:
            what = "the prompt pass" if d["pass"] == "prompt" else f"step {d['pass']}"
            lines.append(f"- window {x['window']}, {what}: runs " + " / ".join(", ".join(map(str, g)) for g in d["runs"]))
    if prompts + steps:
        lines.append("")
    (out / f"{args.name}.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
