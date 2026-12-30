#!/usr/bin/env python3
"""A pack in stages on several GPUs (binade.mlx.pipeline) against the same model in one process
and against BF16: bit-identical logits and generations, memory per stage, speed.

    python scripts/pipeline_check.py <original model-dir | cached-hf-repo-id> <packed-dir | cached-hf-repo-id> --stages 3
        [--gpus 0,1,2] [--bf16 one|stages|none] [--bf16-stages N] [--no-one] [--windows 8] [--window-tokens 512]
        [--prompts 8] [--prompt-tokens 48] [--gen-tokens 64] [--out DIR] [--name pipeline_check]

Variants, each in its own process: binade_stages (the pack in --stages stages), binade (the pack
in one process, unless --no-one: a model that needs several GPUs does not fit in one), and the
BF16 checkpoint in one process (--bf16 one, the default) or in --bf16-stages stages
(--bf16 stages: the stock checkpoint through the same stage code, for a model whose BF16 does not
fit one GPU). On the same WikiText-2 windows every variant computes the logits at every position
in one forward pass, and from the same prompts it greedy-decodes. Compared with the reference
(BF16 when it ran, else the pack in one process): positions whose logit vector is bit-identical
and generations whose tokens and per-step log-probabilities are all identical. Writes
<name>.json and <name>.md to results/<model>/ (or --out).
"""

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
DATASET = ("Salesforce/wikitext", "wikitext-2-raw-v1/test-00000-of-00001.parquet")

CHILD = r'''
import hashlib, json, subprocess, sys, time
import numpy as np
import mlx.core as mx
from mlx_lm.generate import generate_step
variant, path, data, out, stages, gpus = sys.argv[1:7]
t0 = time.perf_counter()
pipe = None
if variant.endswith("_stages"):
    if sys.platform != "darwin":
        mx.set_default_device(mx.cpu)  # the windows' logits are compared in host memory, not beside a stage's weights (mlx-lm's generation loop still samples on its own GPU stream)
    from binade.mlx.pipeline import Pipeline
    pipe = model = Pipeline(path, stages=int(stages), gpus=gpus.split(",") if gpus else None, reference=variant == "bf16_stages", log=lambda s: print(s, file=sys.stderr, flush=True))
elif variant == "bf16":
    from binade.mlx.loader import load_reference
    model = load_reference(path)[0]
    mx.eval(model.parameters())
else:
    import binade.mlx.r4 as r4
    model = r4.load(path)[0]
t_load = time.perf_counter() - t0
loaded = [m["active"] for m in pipe.loaded] if pipe else [mx.get_active_memory()]
d = np.load(data)
windows, prompts, gen = d["windows"], d["prompts"], int(d["gen"])
def h(row):  # 64-bit hash of one position's logits (bit patterns)
    return int.from_bytes(hashlib.blake2b(row.tobytes(), digest_size=8).digest(), "little")
W, L = windows.shape
wh = np.zeros((W, L - 1), np.uint64); wa = np.zeros((W, L - 1), np.int32)
t0 = time.perf_counter()
for i in range(W):
    logits = model(mx.array(windows[i][None]))[0, :-1]
    mx.eval(logits)
    bits = np.array(logits.view(mx.uint16)) if logits.dtype == mx.bfloat16 else np.array(logits)
    wh[i] = [h(r) for r in bits]
    wa[i] = np.argmax(np.array(logits.astype(mx.float32)), axis=-1)
    del logits, bits
t1 = time.perf_counter()
if pipe:
    pipe.last_only = True  # generation reads the last position
P = prompts.shape[0]
gi = np.zeros((P, gen), np.int32); gh = np.zeros((P, gen), np.uint64)
first, rest = [], []  # per prompt: seconds to the first token, seconds for the tokens after it
for i in range(P):
    ts = time.perf_counter()
    for j, (t, lp) in enumerate(generate_step(mx.array(prompts[i]), model, max_tokens=gen)):
        if j == 0:
            first.append(time.perf_counter() - ts)
        gi[i, j] = int(t); gh[i, j] = h(np.array(lp.astype(mx.float32)))
    rest.append(time.perf_counter() - ts - first[-1])
t2 = time.perf_counter()
mem = pipe.memory() if pipe else [{"active": mx.get_active_memory(), "peak": mx.get_peak_memory()}]
smi = []
try:
    r = subprocess.run(["nvidia-smi", "--query-gpu=index,name,memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=30)
    smi = [x.split(", ") for x in r.stdout.strip().splitlines()] if r.returncode == 0 else []
except (OSError, subprocess.SubprocessError):
    pass
np.savez(out, wh=wh, wa=wa, gi=gi, gh=gh)
print(json.dumps({"variant": variant, "load_s": t_load, "windows_s": t1 - t0, "gen_s": t2 - t1, "first_token_s": first, "rest_s": rest, "bounds": pipe.bounds if pipe else None,
                  "gpus": pipe.gpus if pipe else None, "loaded": loaded, "active": [m["active"] for m in mem], "peak": [m["peak"] for m in mem], "nvidia_smi": smi}))
'''


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("original")
    ap.add_argument("packed")
    ap.add_argument("--stages", type=int, required=True)
    ap.add_argument("--gpus", help="CUDA devices for the stages, in order (default: all)")
    ap.add_argument("--bf16", choices=("one", "stages", "none"), default="one")
    ap.add_argument("--bf16-stages", type=int, help="stages for --bf16 stages (default: --stages)")
    ap.add_argument("--no-one", action="store_true", help="do not run the pack in one process")
    ap.add_argument("--windows", type=int, default=8)
    ap.add_argument("--window-tokens", type=int, default=512)
    ap.add_argument("--prompts", type=int, default=8)
    ap.add_argument("--prompt-tokens", type=int, default=48)
    ap.add_argument("--gen-tokens", type=int, default=64)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--name", default="pipeline_check")
    args = ap.parse_args()
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    from mlx_lm.utils import load_tokenizer

    from binade import st

    src = st.resolve(args.original)
    packed = st.resolve(args.packed)
    source = st.provenance(src)
    out = args.out or REPO / "results" / source.get("repo_id", src.name).split("/")[-1]
    out.mkdir(parents=True, exist_ok=True)
    text = "".join(pq.read_table(hf_hub_download(DATASET[0], DATASET[1], repo_type="dataset")).column("text").to_pylist())
    tok = load_tokenizer(src)
    ids = np.array(tok.encode(text, add_special_tokens=False), np.int32)
    bos = [tok.bos_token_id] if tok.bos_token_id is not None else []
    L, W, P = args.window_tokens, args.windows, args.prompts
    body = L - len(bos)
    windows = np.array([bos + list(ids[i * body : (i + 1) * body]) for i in range(W)], np.int32)
    start = W * body
    prompts = np.array([bos + list(ids[start + i * body : start + i * body + args.prompt_tokens - len(bos)]) for i in range(P)], np.int32)

    bf16 = {"one": ("bf16", src, 1), "stages": ("bf16_stages", src, args.bf16_stages or args.stages)}.get(args.bf16)
    plan = ([bf16] if bf16 else []) + ([] if args.no_one else [("binade", packed, 1)]) + [("binade_stages", packed, args.stages)]
    runs, info = {}, {}
    with tempfile.TemporaryDirectory() as tmp:
        data = Path(tmp) / "data.npz"
        np.savez(data, windows=windows, prompts=prompts, gen=args.gen_tokens)
        for v, path, n in plan:
            r = subprocess.run([sys.executable, "-c", CHILD, v, str(path), str(data), str(Path(tmp) / f"{v}.npz"), str(n), args.gpus or ""], capture_output=True, text=True, cwd=REPO)
            if r.returncode:
                raise SystemExit(f"{v} failed:\n{r.stderr[-4000:]}")
            info[v] = json.loads(r.stdout.strip().splitlines()[-1])
            print(json.dumps(info[v]), flush=True)
            z = np.load(Path(tmp) / f"{v}.npz")
            runs[v] = {k: z[k] for k in z.files}
    reference = plan[0][0]
    ref = runs[reference]
    res = {}
    for v, _, n in plan:
        z, i = runs[v], info[v]
        same_gen = np.all(z["gi"] == ref["gi"], axis=1) & np.all(z["gh"] == ref["gh"], axis=1)
        res[v] = {
            "stages": n,
            "bounds": i["bounds"],
            "gpus": i["gpus"],
            "positions": int(z["wh"].size),
            "positions_bit_identical": int((z["wh"] == ref["wh"]).sum()),
            "argmax_agreement": float(np.mean(z["wa"] == ref["wa"])),
            "generations": int(same_gen.size),
            "generations_identical": int(same_gen.sum()),
            "load_s": i["load_s"],
            "windows_s": i["windows_s"],
            "gen_s": i["gen_s"],
            # medians over the prompts: a process compiles each kernel on first use (MLX's CUDA backend), so the first prompt is reported apart
            "first_token_s": float(np.median(i["first_token_s"])) if P else None,
            "decode_tok_s": (args.gen_tokens - 1) / max(float(np.median(i["rest_s"])), 1e-9) if P else None,
            "first_prompt": {"first_token_s": i["first_token_s"][0], "decode_tok_s": (args.gen_tokens - 1) / max(i["rest_s"][0], 1e-9)} if P else None,
            "first_token_s_per_prompt": i["first_token_s"],
            "decode_s_per_prompt": i["rest_s"],
            "loaded_gb": [b / 1e9 for b in i["loaded"]],
            "peak_gb": [b / 1e9 for b in i["peak"]],
            "nvidia_smi": i["nvidia_smi"],
        }
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain", "--untracked-files=no", "--", ".", ":!results"], cwd=REPO, capture_output=True, text=True).stdout.strip())
    import mlx.core as mx

    summary = {
        "source": source,
        "packed": st.provenance(packed),
        "git": {"commit": commit, "dirty": dirty},
        "mlx": mx.__version__,
        "device": mx.device_info().get("device_name"),
        "dataset": {"repo": DATASET[0], "file": DATASET[1]},
        "args": {k: str(v) for k, v in st.display_args(vars(args)).items()},
        "reference": reference,
        "variants": res,
    }
    (out / f"{args.name}.json").write_text(json.dumps(summary, indent=1) + "\n")
    names = {"bf16": "BF16, one process", "bf16_stages": "BF16 in {n} stages", "binade": "Binade, one process", "binade_stages": "Binade in {n} stages"}
    gb = lambda xs: " + ".join(f"{x:.2f}" for x in xs) + (f" = {sum(xs):.2f}" if len(xs) > 1 else "")
    lines = [
        f"# In stages: {source.get('repo_id', src.name)}",
        "",
        f"`scripts/pipeline_check.py` @ `{commit[:7]}{' (dirty)' if dirty else ''}`, MLX {mx.__version__}, {summary['device']}. "
        f"{W} windows of {L} tokens from the WikiText-2 test set (raw), logits at every position in one forward pass; "
        f"{P} prompts of {args.prompt_tokens} tokens from later text, {args.gen_tokens} greedy tokens each. Each variant in its own process; "
        f"compared with {names[reference].format(n=res[reference]['stages'])}. Speeds are medians over the prompts; the first prompt, during which each process compiles its kernels, is in the last column.",
        "",
        "| variant | layers per stage | positions with bit-identical logits | generations identical (tokens and log-probs) | GB after load, per stage | peak GB, per stage | decode tok/s | first token s | first prompt: first token s, decode tok/s |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for v, _, n in plan:
        r = res[v]
        cut = ", ".join(f"{a}-{b - 1}" for a, b in r["bounds"]) if r["bounds"] else "all"
        dec, ft = (f"{r['decode_tok_s']:.1f}", f"{r['first_token_s']:.3f}") if P else ("", "")
        fp = f"{r['first_prompt']['first_token_s']:.2f}, {r['first_prompt']['decode_tok_s']:.1f}" if P else ""
        lines.append(f"| {names[v].format(n=n)} | {cut} | {r['positions_bit_identical']:,} / {r['positions']:,} | {r['generations_identical']} / {r['generations']} | "
                     f"{gb(r['loaded_gb']) if sum(r['loaded_gb']) > 0.001 else 'read at first use'} | {gb(r['peak_gb'])} | {dec} | {ft} | {fp} |")
    for v, _, n in plan:
        smi = res[v]["nvidia_smi"]
        if smi:
            lines += ["", f"GPU memory in use at the end of the run of {names[v].format(n=n)}, as nvidia-smi reports it (MiB): " + ", ".join(f"GPU {i} ({name}) {used}" for i, name, used in smi) + "."]
    lines.append("")
    (out / f"{args.name}.md").write_text("\n".join(lines))
    print("\n".join(lines))
    ok = all(r["positions_bit_identical"] == r["positions"] and r["generations_identical"] == r["generations"] for r in res.values())
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
