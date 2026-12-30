#!/usr/bin/env python3
"""PyTorch at several batch sizes: the stock BF16 model, the same model with its weights held
packed and rebuilt for each product (binade.torch.packed), and DFloat11. Speed, GPU memory, and
whether the logits are the stock model's bits.

    python scripts/torch_packed_bench.py bf16 <BF16 checkpoint dir> --out DIR
    python scripts/torch_packed_bench.py packed <pack dir | Binade repo id> --out DIR
    python scripts/torch_packed_bench.py converted <BF16 checkpoint dir> --out DIR   (stock load, then packed.convert)
    python scripts/torch_packed_bench.py df11 <DFloat11 repo id> --tokenizer <BF16 dir> --out DIR
        [--batches 1,8,32,128] [--prompt-tokens 64] [--steps 48] [--name <mode>]
    python scripts/torch_packed_bench.py report DIR/bf16.json DIR/packed.json [...] --out DIR [--name torch_packed]

One run loads one model in a fresh process. For each batch size B it takes B windows of
WikiText-2 and runs them twice on fresh caches: a prompt of --prompt-tokens tokens in one pass,
then --steps single tokens for every row through the cache (the text's own next tokens, so no
run depends on another's choices). The first run warms up; the second is timed, each pass
between two torch.cuda.synchronize calls. Every pass's logits are hashed (outside the timed
part), so two runs of the same checkpoint can be compared bit for bit across processes, and the
two runs inside one process tell whether the model repeats itself. A packed model also times
its decode kernel alone: every packed weight rebuilt once, as a step does.

`report` writes the comparison (JSON and Markdown) from the runs' JSON files; the first is the
reference the others are compared with. The df11 mode imports nothing of Binade (DFloat11 needs
transformers 4, Binade's loader transformers 5: separate environments).
"""

import argparse
import hashlib
import json
import statistics
import subprocess
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DATASET = ("Salesforce/wikitext", "wikitext-2-raw-v1/test-00000-of-00001.parquet")
LABEL = {"bf16": "PyTorch BF16 (stock)", "packed": "Binade, packed weights rebuilt per product", "converted": "Binade, packed weights rebuilt per product (stock load, then convert)", "df11": "DFloat11"}


def digest(t) -> str:
    """Hash of a tensor's bytes, taken on the host (BF16 as its 16-bit patterns)."""
    import torch

    t = t.detach().cpu().contiguous()
    return hashlib.blake2b(t.view(torch.int16).numpy() if t.dtype == torch.bfloat16 else t.numpy(), digest_size=16).hexdigest()


def git():
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain", "--untracked-files=no", "--", ".", ":!results"], cwd=REPO, capture_output=True, text=True).stdout.strip())
    return {"commit": commit, "dirty": dirty}


def run(args):
    import numpy as np
    import pyarrow.parquet as pq
    import torch
    import transformers
    from huggingface_hub import hf_hub_download
    from transformers import AutoModelForCausalLM, AutoTokenizer

    mode, P, S = args.mode, args.prompt_tokens, args.steps
    batches = [int(b) for b in args.batches.split(",")]
    dev = torch.device(args.device)
    gpu = dev.type == "cuda"
    sync = torch.cuda.synchronize if gpu else (lambda: None)
    peak = torch.cuda.max_memory_allocated if gpu else (lambda: 0)
    reset = torch.cuda.reset_peak_memory_stats if gpu else (lambda: None)
    empty = torch.cuda.empty_cache if gpu else (lambda: None)
    dtype = {"dtype" if int(transformers.__version__.split(".")[0]) >= 5 else "torch_dtype": torch.bfloat16}
    reset()
    t0 = time.perf_counter()
    tok = None
    if mode in ("bf16", "converted"):
        model = AutoModelForCausalLM.from_pretrained(args.model, device_map=args.device, **dtype)
        if mode == "converted":
            from binade.torch import packed as pk

            pk.convert(model)
    elif mode == "packed":
        from binade.torch import load

        model, tok = load(args.model, device=args.device, packed=True)
    else:
        from dfloat11 import DFloat11Model

        model = DFloat11Model.from_pretrained(args.model, device_map="auto")
    model.eval()
    sync()
    load_s = time.perf_counter() - t0
    load_peak = peak()
    empty()
    held = torch.cuda.memory_allocated() if gpu else 0
    if args.tokenizer or tok is None:
        tok = AutoTokenizer.from_pretrained(args.tokenizer or args.model)

    text = "".join(pq.read_table(hf_hub_download(DATASET[0], DATASET[1], repo_type="dataset")).column("text").to_pylist())
    ids = np.array(tok.encode(text[:1_500_000], add_special_tokens=False), np.int64)
    bos = [tok.bos_token_id] if tok.bos_token_id is not None else []
    body = P + S - len(bos)
    if max(batches) * body > len(ids):
        raise SystemExit(f"{max(batches)} windows of {body} tokens need more text than the {len(ids)} tokens read")

    decode = None
    if mode in ("packed", "converted"):
        from binade.torch import packed as pk

        layers = [m for m in model.modules() if isinstance(m, pk.PackedLinear)]
        nbytes = 2 * sum(m.raw.numel() for m in layers)
        times = []
        for _ in range(6):
            sync()
            t = time.perf_counter()
            for m in layers:
                m.dense()
            sync()
            times.append(time.perf_counter() - t)
        best = min(times[1:])
        packed_held, packed_bf16 = pk.packed_bytes(model)
        decode = {"weights": len(layers), "bf16_bytes": nbytes, "seconds": best, "bf16_gb_per_s": nbytes / best / 1e9, "packed_bytes": packed_held, "packed_as_bf16_bytes": packed_bf16}
        print(json.dumps({"decode": decode}), flush=True)

    results = []
    for B in batches:
        tokens = torch.tensor(np.array([bos + list(ids[i * body : (i + 1) * body]) for i in range(B)]), device=dev)
        passes = []
        for rep in range(2):
            if rep == 1:
                reset()
            hashes, times = [], []
            with torch.inference_mode():
                sync()
                t = time.perf_counter()
                out = model(input_ids=tokens[:, :P], use_cache=True)
                sync()
                times.append(time.perf_counter() - t)
                hashes.append(digest(out.logits))
                cache = out.past_key_values
                del out
                for s in range(S):
                    step = tokens[:, P + s : P + s + 1]
                    sync()
                    t = time.perf_counter()
                    out = model(input_ids=step, past_key_values=cache, use_cache=True)
                    sync()
                    times.append(time.perf_counter() - t)
                    hashes.append(digest(out.logits))
                    cache = out.past_key_values
                    del out
            del cache
            passes.append((hashes, times))
        (h0, _), (h1, t1) = passes
        step_ms = statistics.median(t1[1:]) * 1e3
        r = {
            "batch": B,
            "prompt_s": t1[0],
            "prompt_tokens_per_s": B * P / t1[0],
            "step_ms": step_ms,
            "step_ms_min": min(t1[1:]) * 1e3,
            "tokens_per_s": B / step_ms * 1e3,
            "peak_bytes": peak(),
            "passes": 1 + S,
            "passes_differing_between_the_two_runs": sum(a != b for a, b in zip(h0, h1)),
            "digests": h1,
        }
        results.append(r)
        print(json.dumps({k: v for k, v in r.items() if k != "digests"}), flush=True)
        del tokens
        empty()

    from binade.st import display_path

    summary = {
        "mode": mode,
        "label": LABEL[mode],
        "model": display_path(args.model) if Path(str(args.model)).expanduser().exists() else str(args.model),  # a directory without its machine's prefix, a repo id as given
        "git": git(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "transformers": transformers.__version__,
        "device": torch.cuda.get_device_name(0) if gpu else str(dev),
        "prompt_tokens": P,
        "steps": S,
        "load_s": load_s,
        "load_peak_bytes": load_peak,
        "held_bytes": held,
        "decode": decode,
        "batches": results,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / f"{args.name or mode}.json").write_text(json.dumps(summary, indent=1) + "\n")


def report(args):
    runs = [json.loads(Path(p).read_text()) for p in args.files]
    ref = runs[0]
    by = {r["mode"]: {b["batch"]: b for b in r["batches"]} for r in runs}
    batches = [b["batch"] for b in ref["batches"]]
    P, S = ref["prompt_tokens"], ref["steps"]
    table = []
    for r in runs:
        for B in batches:
            b, a = by[r["mode"]].get(B), by[ref["mode"]][B]
            if b is None:
                continue
            same = sum(x == y for x, y in zip(a["digests"], b["digests"]))
            table.append({"mode": r["mode"], "batch": B, "tokens_per_s": b["tokens_per_s"], "against_reference": b["tokens_per_s"] / a["tokens_per_s"], "step_ms": b["step_ms"],
                          "prompt_s": b["prompt_s"], "prompt_against_reference": a["prompt_s"] / b["prompt_s"], "peak_gb": b["peak_bytes"] / 1e9,
                          "passes": b["passes"], "passes_with_the_reference_bits": same, "passes_differing_between_the_two_runs": b["passes_differing_between_the_two_runs"]})
    summary = {"reference": ref["mode"], "device": ref["device"], "prompt_tokens": P, "steps": S,
               "runs": [{k: v for k, v in r.items() if k != "batches"} for r in runs], "table": table}
    args.out.mkdir(parents=True, exist_ok=True)
    name = args.name or "torch_packed"
    (args.out / f"{name}.json").write_text(json.dumps(summary, indent=1) + "\n")
    g = ref["git"]
    lines = [
        f"# PyTorch, weights held packed and rebuilt for each product: {Path(ref['model']).name}",
        "",
        f"`scripts/torch_packed_bench.py` @ `{g['commit'][:7]}{' (dirty)' if g['dirty'] else ''}`, {ref['device']}, PyTorch {ref['torch']} (CUDA {ref['cuda']}). Each model in a process of its own. "
        f"For a batch of B rows: a prompt of {P} tokens a row in one pass, then {S} single-token steps through the cache, run twice; the second run is timed. "
        "Tokens per second is B over the median step. A pass has the reference's bits when its logits hash the same as the stock BF16 model's in its own process.",
        "",
        "| model | weights in GPU memory, GB | load, s | transformers |",
        "|---|---|---|---|",
    ]
    for r in runs:
        lines.append(f"| {r['label']} | {r['held_bytes'] / 1e9:.2f} | {r['load_s']:.1f} | {r['transformers']} |")
    lines += ["", "| batch | model | tokens/s | against stock BF16 | step, ms | prompt pass, s | peak GB | passes with the stock model's bits | passes differing between its two runs |", "|---|---|---|---|---|---|---|---|---|"]
    for B in batches:
        for x in table:
            if x["batch"] == B:
                label = next(r["label"] for r in runs if r["mode"] == x["mode"])
                lines.append(f"| {B} | {label} | {x['tokens_per_s']:.1f} | {x['against_reference']:.2f}x | {x['step_ms']:.2f} | {x['prompt_s']:.3f} | {x['peak_gb']:.2f} | {x['passes_with_the_reference_bits']} / {x['passes']} | {x['passes_differing_between_the_two_runs']} |")
    for r in runs:
        d = r.get("decode")
        if d:
            lines += ["", f"{r['label']}: the decode kernel alone rebuilds the model's {d['weights']} packed linear weights ({d['bf16_bytes'] / 1e9:.2f} GB of BF16) in {d['seconds'] * 1e3:.1f} ms, {d['bf16_gb_per_s']:.0f} GB/s of BF16 written; a pass pays this once whatever the batch. "
                      f"Everything packed (the embedding table too) takes {d['packed_bytes'] / 1e9:.2f} GB where BF16 takes {d['packed_as_bf16_bytes'] / 1e9:.2f}."]
    lines.append("")
    (args.out / f"{name}.md").write_text("\n".join(lines))
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["bf16", "packed", "converted", "df11", "report"])
    ap.add_argument("model", nargs="?")
    ap.add_argument("files", nargs="*")
    ap.add_argument("--tokenizer")
    ap.add_argument("--batches", default="1,8,32,128")
    ap.add_argument("--prompt-tokens", type=int, default=64)
    ap.add_argument("--steps", type=int, default=48)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--name")
    args = ap.parse_args()
    if args.mode == "report":
        args.files = [args.model] + args.files
        report(args)
    else:
        run(args)


if __name__ == "__main__":
    main()
