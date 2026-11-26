#!/usr/bin/env python3
"""Self-speculative decoding: the pack verifying a 4-bit draft of itself, against BF16 and the
pack alone, one configuration per fresh process.

    python scripts/self_draft_bench.py <original model-dir | cached-hf-repo-id> <packed-dir> [--draft-tokens 2,3,4] [--bits 4] [--runs 2] [--tokens 256] [--cooldown 30] [--models bf16,r4,draft,spec,bf16spec]

Each process loads its model(s), runs the chat-templated prompt, warms up 16 tokens and times
`--tokens` greedy tokens: BF16 and the pack through mlx_lm's generate_step; `draft` is the
4-bit self-draft alone (lossy, shows the draft's own pace); `spec` is mlx_lm's
speculative_generate_step (--loop mlx_lm, the default) or binade.mlx.draft.speculative_greedy
(--loop binade; same tokens) with the pack as the target and the draft proposing k tokens per
step, for each k in --draft-tokens; `bf16spec` is the same with the BF16 model as the target
(the draft built from the pack, then the pack released), the reference the pack must match.
Records tok/s, the share of tokens the draft supplied, accepted drafts per step, peak memory,
and exactness: the pack's tokens against BF16's, sequentially and for each k. Speculative
greedy output can differ from sequential greedy output at near-ties, for BF16 as for the
pack: the verify pass sums each product in MLX's multi-row order (gemv_wide), not its
single-row order, so the two are reported separately. Writes self_draft.json / .md to
results/<model>/.
"""

import argparse
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PROMPT = "Explain in three short paragraphs why lossless compression of neural network weights can speed up inference on memory-bandwidth-bound hardware."

CHILD = r'''
import json, sys, time
import mlx.core as mx
from mlx_lm.generate import generate_step, generation_stream, speculative_generate_step, wired_limit
which, path, n, prompt_text, bits, group, k, src = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4], int(sys.argv[5]), int(sys.argv[6]), int(sys.argv[7]), sys.argv[8]
loop = sys.argv[9]
t0 = time.perf_counter()
draft = None
if which == "bf16":
    from binade.mlx.loader import load_reference
    model, tok, _ = load_reference(src)
    mx.eval(model.parameters())
else:
    from binade.mlx.r4 import load
    model, tok, _ = load(path)
    if which in ("draft", "spec", "bf16spec"):
        from binade.mlx.draft import build_draft
        draft = build_draft(model, path, bits, group)
        mx.eval(draft.parameters())
    if which == "bf16spec":
        del model
        mx.clear_cache()
        from binade.mlx.loader import load_reference
        model, _, _ = load_reference(src)
        mx.eval(model.parameters())
from mlx.utils import tree_flatten
mx.eval([a.view(mx.uint8)[:1] + a.view(mx.uint8)[-1:] for _, a in tree_flatten((model.parameters(), draft.parameters() if draft is not None else {})) if a.size])  # touch every weight: anything macOS compressed while the next model loaded comes back before the timed run
load_s = time.perf_counter() - t0
prompt = mx.array(tok.apply_chat_template([{"role": "user", "content": prompt_text}], add_generation_prompt=True))
stamps, ids, flags = [], [], []
if which in ("spec", "bf16spec"):
    if loop == "binade":
        from binade.mlx.draft import speculative_greedy
        gen = speculative_greedy(prompt, model, draft, num_draft_tokens=k, max_tokens=n + 16)
    else:
        gen = ((t, d) for t, _, d in speculative_generate_step(prompt, model, draft, num_draft_tokens=k, max_tokens=n + 16))
else:
    gen = ((t, False) for t, _ in generate_step(prompt, draft if which == "draft" else model, max_tokens=n + 16))
with wired_limit(model, [generation_stream]):  # as mlx_lm's generate does: weights wired before the first step, so nothing pages mid-run
    for t, d in gen:
        ids.append(int(t)); flags.append(bool(d)); stamps.append(time.perf_counter())
timed = len(stamps) - 17
elapsed = stamps[-1] - stamps[16]
out = {"tok_s": timed / elapsed, "ids": ids, "peak_gb": mx.get_peak_memory() / 1e9, "load_s": load_s}
if which in ("spec", "bf16spec"):
    out["draft_share"] = sum(flags[17:]) / timed
    steps = sum(1 for f in flags[17:] if not f)  # every verify step yields exactly one non-draft token
    out["accepted_per_step"] = sum(flags[17:]) / steps
    out["steps"] = steps
print(json.dumps(out))
'''


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("original")
    ap.add_argument("packed", type=Path)
    ap.add_argument("--draft-tokens", default="2,3,4")
    ap.add_argument("--bits", type=int, default=4)
    ap.add_argument("--group-size", type=int, default=64)
    ap.add_argument("--runs", type=int, default=2)
    ap.add_argument("--tokens", type=int, default=256)
    ap.add_argument("--cooldown", type=float, default=30)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--models", default="bf16,r4,draft,spec,bf16spec", help="comma list of bf16, r4, draft, spec, bf16spec")
    ap.add_argument("--loop", choices=("mlx_lm", "binade"), default="mlx_lm", help="speculative loop")
    args = ap.parse_args()
    models = args.models.split(",")
    if set(models) - {"bf16", "r4", "draft", "spec", "bf16spec"}:
        raise SystemExit(f"--models: {args.models}")
    ks = [int(k) for k in args.draft_tokens.split(",")]
    from binade import st
    from binade.mlx.cuda_kernels import available as cuda_available


    src = st.resolve(args.original)
    source = st.provenance(src)
    out = args.out or REPO / "results" / source.get("repo_id", src.name).split("/")[-1]
    configs = []
    if "bf16" in models:
        configs.append(("bf16", "bf16", src, 0))
    if "r4" in models:
        configs.append(("binade_r4", "r4", args.packed, 0))
    if "draft" in models:
        configs.append((f"draft_q{args.bits}", "draft", args.packed, 0))
    if "spec" in models:
        configs += [(f"binade_r4+draft_q{args.bits}_k{k}", "spec", args.packed, k) for k in ks]
    if "bf16spec" in models:
        configs += [(f"bf16+draft_q{args.bits}_k{k}", "bf16spec", args.packed, k) for k in ks]
    runs = {c[0]: [] for c in configs}
    first = True
    for r in range(args.runs):
        for label, which, path, k in configs:
            if not first:
                time.sleep(args.cooldown)
            first = False
            cmd = [sys.executable, "-c", CHILD, which, str(path), str(args.tokens), PROMPT, str(args.bits), str(args.group_size), str(k), str(src), args.loop]
            for attempt in range(2):  # a GPU timeout while the system pages a 30 GB working set back in is retried once, after a longer rest
                res = subprocess.run(cmd, capture_output=True, text=True, cwd=REPO)
                line = [l for l in res.stdout.splitlines() if l.startswith("{")]
                if not res.returncode and line:
                    break
                print(f"{label} attempt {attempt + 1} failed: {res.stderr.strip().splitlines()[-1] if res.stderr.strip() else 'no output'}", flush=True)
                time.sleep(4 * args.cooldown)
            else:
                raise SystemExit(f"{label} run failed twice:\n{res.stderr[-3000:]}")
            x = json.loads(line[-1])
            runs[label].append(x)
            extra = f", draft share {x['draft_share']:.2f}, {x['accepted_per_step']:.2f} accepted/step" if "draft_share" in x else ""
            print(f"round {r + 1} {label}: {x['tok_s']:.2f} tok/s, peak {x['peak_gb']:.1f} GB{extra}", flush=True)
    ids = {label: [x["ids"] for x in v] for label, v in runs.items()}

    def all_equal(*labels):
        """Every run of these configurations produced the same token ids (None if any is missing)."""
        if not all(l in ids for l in labels):
            return None
        first = ids[labels[0]][0]
        return all(x == first for l in labels for x in ids[l])

    same_seq = all_equal("bf16", "binade_r4")  # sequential: pack against BF16
    same_spec = {k: all_equal(f"binade_r4+draft_q{args.bits}_k{k}", f"bf16+draft_q{args.bits}_k{k}") for k in ks}  # speculative: pack against BF16, same draft
    spec_vs_seq = {k: all_equal(f"binade_r4+draft_q{args.bits}_k{k}", "binade_r4") for k in ks}  # speculative against sequential greedy (ties may differ)
    draft_same = all_equal(f"draft_q{args.bits}", "binade_r4") if "draft" in models else None
    med = {k: statistics.median(x["tok_s"] for x in v) for k, v in runs.items()}
    best = max((k for k in med if k.startswith("binade_r4+")), key=lambda k: med[k], default=None)
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain", "--untracked-files=no", "--", ".", ":!results"], cwd=REPO, capture_output=True, text=True).stdout.strip())
    summary = {
        "source": source, "git": {"commit": commit, "dirty": dirty}, "args": {k: str(v) for k, v in st.display_args(vars(args)).items()},
        "median_tok_s": med, "best_spec": best,
        "speedup_best_vs_bf16": med[best] / med["bf16"] if best and "bf16" in med else None,
        "speedup_best_vs_r4": med[best] / med["binade_r4"] if best and "binade_r4" in med else None,
        "pack_ids_identical_to_bf16": same_seq, "pack_spec_ids_identical_to_bf16_spec": {str(k): v for k, v in same_spec.items()},
        "spec_ids_identical_to_sequential": {str(k): v for k, v in spec_vs_seq.items()}, "draft_ids_identical": draft_same,
        "runs": {k: [{kk: vv for kk, vv in x.items() if kk != "ids"} for x in v] for k, v in runs.items()},
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "self_draft.json").write_text(json.dumps(summary, indent=1) + "\n")
    import mlx.core as mx

    info = mx.device_info()
    device = info.get("device_name") or info.get("model_name") or info.get("architecture", "")
    summary["device"] = device
    (out / "self_draft.json").write_text(json.dumps(summary, indent=1) + "\n")
    lines = [
        f"# Self-speculative decoding, fresh process per configuration: {source.get('repo_id', src.name)}",
        "",
        f"{device}, MLX {mx.__version__}{' (CUDA backend)' if cuda_available() else ''}.",
        "",
        f"`scripts/self_draft_bench.py` @ `{commit[:7]}{' (dirty)' if dirty else ''}`: {args.runs} rounds, each configuration in its own process, {args.cooldown:g} s cool-down, "
        f"{args.tokens} greedy tokens timed after a 16-token warm-up. The draft is the pack's own weights quantized at load to {args.bits}-bit affine (group {args.group_size}); "
        f"`spec` runs {'binade.mlx.draft.speculative_greedy' if args.loop == 'binade' else 'mlx_lm speculative_generate_step'} with the pack verifying k draft tokens per step.",
        "",
        "| configuration | tok/s per run | median tok/s | draft share | accepted / step | peak GB |",
        "|---|---|---|---|---|---|",
    ]
    for k, v in runs.items():
        share = f"{statistics.median(x['draft_share'] for x in v):.2f}" if "draft_share" in v[0] else ""
        acc = f"{statistics.median(x['accepted_per_step'] for x in v):.2f}" if "accepted_per_step" in v[0] else ""
        lines.append(f"| {k} | {', '.join(f'{x['tok_s']:.2f}' for x in v)} | {med[k]:.2f} | {share} | {acc} | {max(x['peak_gb'] for x in v):.1f} |")
    lines.append("")
    if best:
        parts = []
        if "bf16" in med:
            parts.append(f"BF16: **{summary['speedup_best_vs_bf16']:.2f}x**")
        if "binade_r4" in med:
            parts.append(f"the pack alone: **{summary['speedup_best_vs_r4']:.2f}x**")
        lines.append(f"Best: `{best}` at {med[best]:.2f} tok/s, over {' and '.join(parts)}.")
    if same_seq is not None:
        lines.append(f"Sequential greedy: the pack's tokens identical to BF16's across runs: {same_seq}.")
    if any(v is not None for v in same_spec.values()):
        lines.append("Speculative: the pack's tokens identical to BF16's with the same draft, per k: " + ", ".join(f"k={k}: {v}" for k, v in same_spec.items() if v is not None) + ".")
    if any(v is not None for v in spec_vs_seq.values()):
        lines.append("Speculative output identical to sequential greedy, per k: " + ", ".join(f"k={k}: {v}" for k, v in spec_vs_seq.items() if v is not None)
                     + " (a difference here is a near-tie resolved differently by MLX's multi-row BF16 sum, the same for BF16 and the pack).")
    if draft_same is not None:
        lines.append(f"The {args.bits}-bit draft alone (lossy) produced the same tokens as the exact model: {draft_same}.")
    (out / "self_draft.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
