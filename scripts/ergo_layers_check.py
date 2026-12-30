#!/usr/bin/env python3
"""The first layers of a model too large to load whole, on one GPU: its BF16 checkpoint and its
Binade pack run the same layers as pipeline stages (binade.mlx.stage), one stage in memory at a
time, and the hidden states that come out are compared bit for bit.

    python scripts/ergo_layers_check.py <original dir | cached-hf-repo-id> <packed dir | cached-hf-repo-id>
        --bf16-bounds 0-3,3-5,5-6 --binade-bounds 0-3,3-6
        [--windows 2] [--window-tokens 256] [--steps 24] [--last-stage] [--cudnn-attention] [--out DIR] [--name layers_check]
        [--work DIR] [--fetch [--revision COMMIT] [--packed-revision COMMIT]] [--keep-going]
    python scripts/ergo_layers_check.py render <name>.json        # the report again from a run's JSON

Both directories may hold only the shards of the layers named (and the file with the token
embedding). A bound a-b is a stage of layers a .. b-1: how many layers one GPU holds is what the
two sets of bounds say, each stage reports the memory it took, and a stage that does not fit
fails. The last bound of both must end at the same layer; when that is the model's last, the
stage that ends there also runs the final norm and the head, and what is compared is the logits
of the whole model.

The stages of the two sides run in turn, whichever side is behind going next, and wherever the
two cuts meet the hidden states are compared at once: a run stops at the first boundary where
they differ (--keep-going: it goes on). --work DIR keeps every stage's output there, and a stage
whose output is there is not run again, so a run that was stopped (a Spot VM taken back) goes on
where it was. --fetch takes two Hub repositories: each stage's weight files are downloaded before
it runs, the next stages' while it runs, and a file is deleted from the Hub cache once no later
stage needs it, so a model of 2 TB is checked on a disk that holds a few of its stages.

Each stage runs in its own process and is given, for every window of WikiText-2 tokens, what a
serving pipeline gives it: the prompt in one pass, then --steps single tokens through its
caches. Its outputs are the next stage's inputs. Reported: positions whose hidden state after the
last layer is bit-identical between the two (prompt positions and steps), per stage the GB held
after load and at peak, the seconds a prompt pass takes and the milliseconds a single-token step
takes. Writes <name>.json / <name>.md.

Both sides run MLX's own attention kernels (MLX_CUDA_USE_CUDNN_SDPA=0). MLX's CUDA backend
otherwise runs attention through cuDNN, and cuDNN's output for one query (a single-token step)
is not the same in every run of the same inputs: one BF16 value of a layer's attention output
comes out one unit in the last place apart at some steps, between two runs of the stock BF16
model as well (scripts/step_reproducibility.py), so steps cannot be compared bit for bit under
it. --cudnn-attention leaves MLX's default in place.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
DATASET = ("Salesforce/wikitext", "wikitext-2-raw-v1/test-00000-of-00001.parquet")
ROOM = 20 << 30  # bytes left free on the disk when a stage's files are downloaded ahead of it

CHILD = r'''
import json, subprocess, sys, time
import numpy as np
import mlx.core as mx
from mlx.utils import tree_flatten
from binade.mlx.stage import Stage, to_wire, from_wire
variant, path, first, last, inp, out, L, PIECE = sys.argv[1:9]
first, last, L, PIECE = int(first), int(last), int(L), int(PIECE)
def smi():
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=index,name,memory.used,memory.total", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=30)
        return [x.split(", ") for x in r.stdout.strip().splitlines()] if r.returncode == 0 else []
    except (OSError, subprocess.SubprocessError):
        return []
t0 = time.perf_counter()
stage = Stage(path, first, last, reference=variant == "bf16", partial=True, log=lambda s: print(s, file=sys.stderr, flush=True))
if variant == "bf16":
    # the pack's weights are in place once transcoded; the checkpoint's are read here, one array
    # at a time. A matrix stored transposed is read and transposed in host memory and reaches the
    # GPU once (the same bits as the model's own lazy transposition, which would hold the stored
    # and the transposed copy on the GPU together: 32 GiB for one of Ergo's expert stacks)
    from concurrent.futures import ThreadPoolExecutor
    from pathlib import Path
    from binade import st
    from binade.mlx import ergo
    stored = {}
    for f in st.shard_files(path):
        for t in (st.file_tensors(f) if Path(f).exists() else ()):
            k = t.name
            for pattern, to in ergo.RENAMES:
                k = pattern.sub(to, k)
            stored[k] = t
    for i in range(first, last):
        layer = stage.model.layers[i]
        for name, m in layer.named_modules():
            if getattr(m, "stored_transposed", False):
                t = stored[f"model.layers.{i}.{name.removeprefix('inner.')}.weight"]  # the model's last layer is wrapped in the last stage
                assert t.dtype == "BF16", t
                if len(t.shape) == 3 and t.shape[0] > PIECE:
                    # a stack of experts in pieces: MLX's sorted product faults on a stack of Ergo's size (ergo.StoredTransposedSwitchLinear)
                    E, I, O = t.shape
                    with ThreadPoolExecutor(8) as pool:  # read and transposed on eight threads, in the stack's order
                        pieces = [mx.array(a).view(mx.bfloat16) for a in pool.map(lambda e: np.ascontiguousarray(np.swapaxes(st.read(t, (e * I, min(E, e + PIECE) * I)).reshape(-1, I, O), -1, -2)), range(0, E, PIECE))]
                    mx.eval(pieces)
                    m.in_pieces(pieces)
                else:
                    m.weight = mx.array(np.ascontiguousarray(np.swapaxes(st.read(t), -1, -2))).view(mx.bfloat16)
                    mx.eval(m.weight)
        for _, p in tree_flatten(layer.parameters()):
            mx.eval(p)
    mx.clear_cache()
t_load = time.perf_counter() - t0
loaded = stage.memory()
smi_loaded = smi()
d = np.load(inp)
tokens = d["tokens"]
W, S = tokens.shape[0], tokens.shape[1] - L
res, prompt_s, step_ms = {}, [], []
for w in range(W):
    hp = to_wire(mx.array(d[f"p{w}"])) if f"p{w}" in d else None
    t = time.perf_counter()
    kind, o = stage.run(w + 1, to_wire(mx.array(tokens[w][None, :L])), hp, False)
    prompt_s.append(time.perf_counter() - t)
    assert kind == ("logits" if last == stage.n else "hidden"), kind
    res[f"p{w}"] = np.array(from_wire(o))
    steps = []
    for s in range(S):
        hs = to_wire(mx.array(d[f"s{w}"][s])) if f"s{w}" in d else None
        t = time.perf_counter()
        _, o = stage.run(w + 1, to_wire(mx.array(tokens[w][None, L + s : L + s + 1])), hs, False)
        step_ms.append(1e3 * (time.perf_counter() - t))
        steps.append(np.array(from_wire(o)))
    res[f"s{w}"] = np.stack(steps)
    stage.sessions.pop(w + 1, None)
peak = stage.memory()
np.savez(out, tokens=tokens, **res)
print(json.dumps({"variant": variant, "first": first, "last": last, "load_s": t_load, "loaded": loaded, "peak": peak, "smi_loaded": smi_loaded, "smi_end": smi(),
                  "prompt_s": prompt_s, "step_ms": step_ms, "finite": bool(all(np.isfinite(v).all() for k, v in res.items()))}))
'''


def bounds(text: str) -> list:
    out = [tuple(int(x) for x in piece.split("-")) for piece in text.split(",")]
    if out[0][0] != 0 or any(a[1] != b[0] for a, b in zip(out, out[1:])) or any(a >= b for a, b in out):
        raise SystemExit(f"bounds {text}: stages must start at layer 0 and follow one another")
    return out


def render(summary: dict) -> list:
    """The report of a run, from its JSON."""
    names = {"bf16": "BF16", "binade": "Binade"}
    info, a, git = summary["stages"], summary["args"], summary["git"]
    upto = [s for s in info["bf16"] if not s.get("tail")][-1]["last"]
    source = summary["source"]
    n = summary.get("layers")  # absent from the records of runs before the stages could reach the model's end
    name = source.get("repo_id", Path(source["path"]).name)
    whole = upto == n or ("logit_positions" in summary and upto + 1 == n)

    def split(prefix: str) -> str:
        if prefix + "prompt_positions" not in summary:
            return ""
        return (f" ({summary[prefix + 'prompt_positions_bit_identical']:,} / {summary[prefix + 'prompt_positions']:,} prompt positions, "
                f"{summary[prefix + 'step_positions_bit_identical']:,} / {summary[prefix + 'step_positions']:,} single-token steps)")

    lines = [
        (f"# All {n} layers of {name}" if whole else f"# Layers 0 to {upto - 1} of {name}") + ": the pack against BF16, stage by stage on one GPU",
        "",
        f"`scripts/ergo_layers_check.py` @ `{git['commit'][:7]}{' (dirty)' if git['dirty'] else ''}`, MLX {summary['mlx']}, {summary['device']}. {a['windows']} windows of {summary['tokens']}: a prompt of {a['window_tokens']} tokens in one pass, "
        f"then {a['steps']} single tokens through the caches. Each stage runs alone in its own process and hands its hidden states to the next.",
        "",
        (f"Logits of the whole model (each side's last stage runs layer {n - 1}, the final norm and the output head)" if upto == n else f"Hidden states after layer {upto - 1}")
        + f", the pack against BF16: **{summary['positions_bit_identical']:,} / {summary['positions']:,} positions bit-identical**" + split("") + ("" if summary["finite"] else " (some values are not finite)") + ".",
        "",
    ]
    met = summary.get("boundaries") or []
    if met:
        same = all(m["positions_bit_identical"] == m["positions"] for m in met)
        lines += [f"The two sides are cut into stages at different layers, and each side's stages are fed only what that side's earlier stages put out. Where the cuts meet on the way "
                  f"(after layer{'s' if len(met) > 1 else ''} {', '.join(str(m['after_layer']) for m in met)}) the hidden states were compared as well: "
                  + (f"bit-identical at all {met[0]['positions']:,} positions, at {'each of the ' + str(len(met)) + ' boundaries' if len(met) > 1 else 'that boundary'}." if same
                     else "; ".join(f"after layer {m['after_layer']} {m['positions_bit_identical']:,} / {m['positions']:,}" for m in met) + "."), ""]
    if a.get("fetch") == "True":
        lines += ["Each stage's weight files were downloaded from the Hub before it ran and deleted once no later stage needed them (`--fetch`), so the disk held a few stages of the model at a time.", ""]
    if "logit_positions" in summary:
        last = info["bf16"][-1]["first"]
        lines += [f"Then the model's last stage (layer {last}, the final norm and the output head) on each side, fed the hidden states that side's layers 0 to {upto - 1} put out: "
                  f"**logits bit-identical at {summary['logit_positions_bit_identical']:,} / {summary['logit_positions']:,} positions**" + split("logit_") + ".", ""]
    if "NVIDIA" not in str(summary.get("device")):
        pass  # the attention note is about MLX's CUDA backend
    elif summary.get("attention", "cudnn") == "mlx":
        lines += ["Both sides ran MLX's own attention kernels (`MLX_CUDA_USE_CUDNN_SDPA=0`). MLX's CUDA backend otherwise runs attention through cuDNN, whose output for a single-token step "
                  "is not the same in every run of the same inputs, for the BF16 model against itself as well (`scripts/step_reproducibility.py`).", ""]
    else:
        lines += ["Both sides ran MLX's default attention on CUDA, cuDNN's, whose output for a single-token step is not the same in every run of the same inputs: one BF16 value of a layer's "
                  "attention output comes out one unit in the last place apart at some steps, for the BF16 model against itself as well (`scripts/step_reproducibility.py`). "
                  "Steps that differ here are those; a prompt pass has shown no such difference. With `MLX_CUDA_USE_CUDNN_SDPA=0` (the script's default since) both sides run MLX's own attention kernels.", ""]
    lines += [
        "| | layers in the stage | GB of weights after load | peak GB | GPU memory in use at the end (MiB of total) | load s | prompt pass s | single-token step ms (median) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for variant, stages in info.items():
        for s in stages:
            gpu = ", ".join(f"{u} of {t}" for _, _, u, t in s["smi_end"]) or "-"
            where = f"{s['first']}, norm and head" if s.get("tail") else f"{s['first']} to {s['last'] - 1}" + (", norm and head" if s["last"] == n else "")
            lines.append(f"| {names[variant]} | {where} | {s['loaded']['active'] / 1e9:.2f} | {s['peak']['peak'] / 1e9:.2f} | {gpu} | {s['load_s']:.0f} | "
                         f"{min(s['prompt_s']):.2f} | {float(np.median(s['step_ms'])) if s['step_ms'] else 0:.1f} |")
    loads = {names[v]: (len(stages), sum(s["load_s"] for s in stages) / 3600) for v, stages in info.items()}
    lines += [
        "",
        "Loading, all stages together: " + ", ".join(f"{name} {h:.2f} h in {k} stage{'s' if k > 1 else ''}" for name, (k, h) in loads.items()) + ".",
        "",
        "GB are MLX's: the arrays the stage holds once its weights are loaded (the token embedding, which the first stage reads at its first use, comes on top) and the most it held during the run. "
        "The GPU column is nvidia-smi's at the end of the stage's run. MLX's CUDA backend allocates unified memory, which moves to the GPU when a kernel touches it: "
        "a short run reaches only the experts its tokens were routed to, so this column is below the stage's size. The prompt pass is the fastest of the windows; "
        "the first one includes the compilation of each kernel the stage uses.",
        "",
    ]
    return lines


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("original")
    ap.add_argument("packed")
    ap.add_argument("--bf16-bounds")
    ap.add_argument("--binade-bounds")
    ap.add_argument("--windows", type=int, default=2)
    ap.add_argument("--window-tokens", type=int, default=256)
    ap.add_argument("--steps", type=int, default=24)
    ap.add_argument("--piece-experts", type=int, default=16, help="the BF16 reference holds a stack of more experts than this in pieces of this many (MLX's sorted product faults on a stack of Ergo's size on CUDA)")
    ap.add_argument("--last-stage", action="store_true", help="then run the model's last layer, the final norm and the head as one more stage on each side, fed the hidden states that side's first layers put out, and compare the logits")
    ap.add_argument("--cudnn-attention", action="store_true", help="leave MLX's CUDA backend on cuDNN's attention, its default, whose single-token steps are not reproducible from run to run")
    ap.add_argument("--work", type=Path, help="keep every stage's output in this directory and do not run again a stage whose output is there")
    ap.add_argument("--fetch", action="store_true", help="the two models are Hub repositories: download each stage's weight files before it runs and delete them from the Hub cache once no later stage needs them")
    ap.add_argument("--revision", help="with --fetch, the commit of the original's repository")
    ap.add_argument("--packed-revision", help="with --fetch, the commit of the pack's repository")
    ap.add_argument("--keep-going", action="store_true", help="go on past a boundary where the two sides differ")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--name", default="layers_check")
    args = ap.parse_args()
    if args.original == "render":  # ergo_layers_check.py render FILE.json: the report again, from the JSON of a run
        f = Path(args.packed)
        f.with_suffix(".md").write_text("\n".join(render(json.loads(f.read_text()))))
        return
    if not (args.bf16_bounds and args.binade_bounds):
        ap.error("--bf16-bounds and --binade-bounds are required")
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    from mlx_lm.utils import load_tokenizer

    from binade import st

    if args.fetch:
        if any(Path(m).expanduser().exists() for m in (args.original, args.packed)):
            raise SystemExit("--fetch takes two Hub repositories: it deletes the weight files a stage has used, which it would not do to a directory of yours")
        src, packed = st.fetch_part(args.original, None, args.revision), st.fetch_part(args.packed, None, args.packed_revision)
    else:
        src, packed = st.resolve(args.original), st.resolve(args.packed)
    source = st.provenance(src)
    dirs = {"bf16": src, "binade": packed}
    plans = {"bf16": bounds(args.bf16_bounds), "binade": bounds(args.binade_bounds)}
    upto = plans["bf16"][-1][1]
    if plans["binade"][-1][1] != upto:
        raise SystemExit("both sets of bounds must end at the same layer")
    out = args.out or REPO / "results" / source.get("repo_id", src.name).split("/")[-1]
    out.mkdir(parents=True, exist_ok=True)
    L, W, S = args.window_tokens, args.windows, args.steps
    if (packed / "tokenizer.json").exists():
        text = "".join(pq.read_table(hf_hub_download(DATASET[0], DATASET[1], repo_type="dataset")).column("text").to_pylist())
        tok = load_tokenizer(packed)
        ids = np.array(tok.encode(text[:400_000], add_special_tokens=False), np.int32)
        bos = [tok.bos_token_id] if tok.bos_token_id is not None else []
        body = L + S - len(bos)
        tokens = np.array([bos + list(ids[i * body : (i + 1) * body]) for i in range(W)], np.int32)
        what = "WikiText-2 (raw)"
    else:  # a test model without a tokenizer
        vocab = json.loads((packed / "config.json").read_text())["vocab_size"]
        tokens = np.random.default_rng(0).integers(0, vocab, size=(W, L + S)).astype(np.int32)
        what = "random tokens"

    config = json.loads((packed / "config.json").read_text())
    n_layers = (config.get("text_config") or config)["num_hidden_layers"]
    if upto > n_layers:
        raise SystemExit(f"the bounds end at layer {upto} of a model with {n_layers}")
    if args.last_stage and upto >= n_layers:
        raise SystemExit("--last-stage: the bounds already reach the model's last layer")

    def count(x: dict, y: dict, prefix: str = "") -> dict:
        """Positions whose values are bit-identical and positions, in all and for the prompt
        passes and the single-token steps apart."""
        n = {"prompt": [0, 0], "step": [0, 0]}
        for k, a in x.items():
            b = y[k]
            assert a.shape == b.shape and a.dtype == b.dtype, (k, a.shape, b.shape)
            eq = np.all(a.reshape(-1, a.shape[-1]).view(np.uint32) == b.reshape(-1, b.shape[-1]).view(np.uint32), axis=-1)
            c = n["prompt" if k.startswith("p") else "step"]
            c[0] += int(eq.sum())
            c[1] += int(eq.size)
        out = {f"{prefix}positions": n["prompt"][1] + n["step"][1], f"{prefix}positions_bit_identical": n["prompt"][0] + n["step"][0]}
        for kind, (same, total) in n.items():
            out |= {f"{prefix}{kind}_positions": total, f"{prefix}{kind}_positions_bit_identical": same}
        return out

    env = dict(os.environ) if args.cudnn_attention else {**os.environ, "MLX_CUDA_USE_CUDNN_SDPA": "0"}

    # every stage of both sides in the order they run: the side that is behind goes next, the last stages (--last-stage) at the end
    order = sorted((b, i, variant, a) for i, (variant, stages) in enumerate(plans.items()) for a, b in stages)
    seq = [(variant, a, b, False) for b, _, variant, a in order]
    if args.last_stage:  # the model's last layer, the norm and the head, fed what this side's first layers put out
        seq += [(variant, n_layers - 1, n_layers, True) for variant in plans]

    keep = None if args.work else tempfile.TemporaryDirectory()
    work = args.work or Path(keep.name)
    work.mkdir(parents=True, exist_ok=True)
    start = work / "tokens.npz"
    if not start.exists():
        np.savez(start, tokens=tokens)
    elif not np.array_equal(np.load(start)["tokens"], tokens):
        raise SystemExit(f"{work} holds the stages of a run on other tokens")

    def result(k: int) -> Path:
        variant, a, b, _ = seq[k]
        return work / f"{variant}_{a}_{b}.npz"

    def done(k: int) -> bool:
        return result(k).with_suffix(".json").exists()  # written once the stage's output is whole

    def say(text: str) -> None:
        print(f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} {text}", flush=True)

    if args.fetch:
        from huggingface_hub import HfApi

        repo = {"bf16": (args.original, args.revision), "binade": (args.packed, args.packed_revision)}
        weight_map = {v: json.loads((d / "model.safetensors.index.json").read_text())["weight_map"] for v, d in dirs.items()}
        size = {v: {f.rfilename: f.size for f in HfApi().model_info(r, revision=rev, files_metadata=True).siblings} for v, (r, rev) in repo.items()}
        waiting, fetches = [None], {}
        pool = ThreadPoolExecutor(1)

        def files(k: int) -> list:
            variant, a, b, _ = seq[k]
            return st.layer_files(weight_map[variant], a, b, n_layers)

        def absent(k: int) -> list:
            return [f for f in files(k) if not (dirs[seq[k][0]] / f).exists()]

        def fetch(k: int) -> None:
            variant, a, b, _ = seq[k]
            need = sum(size[variant][f] for f in absent(k))
            if not need:
                return
            while (free := shutil.disk_usage(dirs[variant]).free) < need + ROOM:
                if waiting[0] == k:  # the run waits for these files, so nothing more will be deleted
                    raise SystemExit(f"{variant} layers {a} to {b - 1}: {need / 1e9:.0f} GB to download and {free / 1e9:.0f} GB free on the disk")
                time.sleep(20)
            t = time.perf_counter()
            for attempt in range(6):
                try:
                    st.fetch_part(repo[variant][0], (a, b), repo[variant][1])
                except Exception as e:  # a connection lost: what was downloaded stays, the next attempt goes on from it
                    say(f"download of {variant} layers {a} to {b - 1}: {type(e).__name__}: {str(e)[:200]}")
                if not absent(k):
                    break
                time.sleep(30 * (attempt + 1))
            else:
                raise SystemExit(f"{variant} layers {a} to {b - 1}: the download did not complete ({absent(k)})")
            say(f"fetched {variant} layers {a} to {b - 1}: {need / 1e9:.1f} GB in {time.perf_counter() - t:.0f} s")

        def want(k: int) -> None:
            if k < len(seq) and k not in fetches and not done(k):
                fetches[k] = pool.submit(fetch, k)

        def drop(k: int) -> None:
            """Delete the stage's weight files that no later stage of its side needs."""
            variant = seq[k][0]
            later = {f for j in range(k + 1, len(seq)) if seq[j][0] == variant for f in files(j)}
            for f in files(k):
                link = dirs[variant] / f
                if f not in later and (link.is_symlink() or link.exists()):
                    link.resolve().unlink(missing_ok=True)  # the blob the snapshot's link points to
                    if link.is_symlink():
                        link.unlink()

    info, final, logits, ends, boundaries = {v: [] for v in plans}, {}, {}, {v: {} for v in plans}, []
    last_out = {v: start for v in plans}

    def outputs(path: Path) -> dict:
        z = np.load(path)
        return {k: z[k] for k in z.files if k != "tokens"}

    try:
        for k, (variant, a, b, tail) in enumerate(seq):
            if not done(k):
                if args.fetch:
                    for j in (k, k + 1, k + 2):
                        want(j)
                    waiting[0] = k
                    fetches[k].result()
                r = subprocess.run([sys.executable, "-c", CHILD, variant, str(dirs[variant]), str(a), str(b), str(last_out[variant]), str(result(k)), str(L), str(args.piece_experts)],
                                   capture_output=True, text=True, cwd=REPO, env=env)
                if r.returncode:
                    raise SystemExit(f"{variant} layers {a} to {b - 1} failed:\n{r.stderr[-4000:]}")
                rec = json.loads(r.stdout.strip().splitlines()[-1])
                if tail:
                    rec["tail"] = True
                result(k).with_suffix(".json").write_text(json.dumps(rec))
                say(json.dumps({key: v for key, v in rec.items() if key not in ("step_ms", "smi_loaded", "smi_end")}))
            else:
                rec = json.loads(result(k).with_suffix(".json").read_text())
                say(f"{variant} layers {a} to {b - 1}: already run")
            if args.fetch:
                drop(k)
            info[variant].append(rec)
            last_out[variant] = result(k)
            if tail:
                logits[variant] = outputs(result(k))
                continue
            ends[variant][b] = result(k)
            if b == upto:
                final[variant] = outputs(result(k))
            if all(b in e for e in ends.values()) and b < upto:  # the two cuts meet here
                c = count(outputs(ends["bf16"][b]), outputs(ends["binade"][b]))
                boundaries.append({"after_layer": b - 1, **c})
                say(f"after layer {b - 1}: {c['positions_bit_identical']} / {c['positions']} positions bit-identical")
                if c["positions_bit_identical"] != c["positions"] and not args.keep_going:
                    raise SystemExit(f"the two sides differ after layer {b - 1}; the stages' outputs are in {work}" if args.work else f"the two sides differ after layer {b - 1}")
    finally:
        if args.fetch:
            pool.shutdown(wait=False, cancel_futures=True)
    hidden = count(final["bf16"], final["binade"])
    tail = count(logits["bf16"], logits["binade"], "logit_") if args.last_stage else {}
    if keep:
        keep.cleanup()
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain", "--untracked-files=no", "--", ".", ":!results"], cwd=REPO, capture_output=True, text=True).stdout.strip())
    import mlx.core as mx

    summary = {
        "source": source,
        "packed": st.provenance(packed),
        "git": {"commit": commit, "dirty": dirty},
        "mlx": mx.__version__,
        "device": mx.device_info().get("device_name"),
        "args": {k: str(v) for k, v in vars(args).items() if k not in ("original", "packed", "out")},
        "tokens": what,
        "attention": "cudnn" if args.cudnn_attention else "mlx",
        "layers": n_layers,
        "boundaries": boundaries,
        **hidden,
        **tail,
        "finite": all(s["finite"] for v in info.values() for s in v),
        "stages": info,
    }
    (out / f"{args.name}.json").write_text(json.dumps(summary, indent=1) + "\n")
    lines = render(summary)
    (out / f"{args.name}.md").write_text("\n".join(lines))
    print("\n".join(lines))
    same = hidden["positions_bit_identical"] == hidden["positions"] and (not tail or tail["logit_positions_bit_identical"] == tail["logit_positions"])
    sys.exit(0 if same and summary["finite"] else 1)


if __name__ == "__main__":
    main()
