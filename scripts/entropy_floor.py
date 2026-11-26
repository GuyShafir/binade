#!/usr/bin/env python3
"""How far the format 2 file sits from the information-theoretic floor of lossless BF16.

    python scripts/entropy_floor.py <original model-dir | cached-hf-repo-id> [--sample 0] [--out DIR]

For every linear tensor (whole, or with --sample N the first rows holding up to N weights),
measured in bits per weight and averaged over sampled weights, every entropy Miller-Madow
corrected ((m - 1) / (2 n ln 2) for m observed symbols in n samples; the 256 x 65536 joint
behind H(word | left exp) needs it even on whole tensors):
  H(word)          zero-order entropy of the whole 16-bit BF16 pattern: the per-tensor floor for
                   any code that treats weights as independent draws
  H(exp)           exponent alone; H(sign | exp), H(mant | exp): what is left in the raw byte
                   given the exponent (8 if the sign and mantissa are incompressible)
  H(exp | left), H(exp | above): the exponent given its row or column neighbour, the gain a
                   first-order context model could reach at most
  H(word | left exp): the whole pattern given the left neighbour's exponent
The file column is the packed format 2 size of the linear class from results/<model>/roundtrip_v2.json
(10.7-ish bits per weight), so `gap` is what any lossless coder could still take off the file.
Writes entropy_floor.json / .md next to the other results.
"""

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np

from binade import st
from binade.classify import classify

REPO = Path(__file__).resolve().parents[1]


def H(counts: np.ndarray) -> float:
    """Entropy in bits of a histogram, Miller-Madow corrected."""
    c = counts[counts > 0].astype(np.float64)
    n = c.sum()
    p = c / n
    return float(-(p * np.log2(p)).sum() + (len(c) - 1) / (2 * n * np.log(2)))


def Hcond(joint: np.ndarray) -> float:
    """H(Y | X) = H(X, Y) - H(X) in bits from a joint histogram [X, Y]."""
    return H(joint.reshape(-1)) - H(joint.sum(axis=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model")
    ap.add_argument("--revision")
    ap.add_argument("--sample", type=int, default=0)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    src = st.resolve(args.model, args.revision)
    source = st.provenance(src)
    out = args.out or REPO / "results" / source.get("repo_id", src.name).split("/")[-1]
    out.mkdir(parents=True, exist_ok=True)
    keys = ["H(word)", "H(exp)", "H(sign|exp)", "H(mant|exp)", "H(exp|left)", "H(exp|above)", "H(word|left exp)"]
    acc = {k: 0.0 for k in keys}
    n_total, n_tensors, model_total = 0, 0, 0
    for info in st.list_tensors(src):
        if info.dtype != "BF16" or len(info.shape) != 2 or classify(info.name, info.shape, info.dtype).cls != "linear":
            continue
        K = info.shape[-1]
        rows = info.rows if not args.sample else max(2, min(info.rows, args.sample // K))
        w = st.read(info, (0, rows)).view(np.uint16).astype(np.int64)
        e = (w >> 7) & 0xFF
        s = w >> 15
        m = w & 0x7F
        n = w.size
        h = {}
        h["H(word)"] = H(np.bincount(w.reshape(-1), minlength=65536))
        h["H(exp)"] = H(np.bincount(e.reshape(-1), minlength=256))
        h["H(sign|exp)"] = Hcond(np.bincount((e * 2 + s).reshape(-1), minlength=512).reshape(256, 2))
        h["H(mant|exp)"] = Hcond(np.bincount((e * 128 + m).reshape(-1), minlength=256 * 128).reshape(256, 128))
        h["H(exp|left)"] = Hcond(np.bincount((e[:, :-1] * 256 + e[:, 1:]).reshape(-1), minlength=65536).reshape(256, 256))
        h["H(exp|above)"] = Hcond(np.bincount((e[:-1] * 256 + e[1:]).reshape(-1), minlength=65536).reshape(256, 256))
        h["H(word|left exp)"] = Hcond(np.bincount((e[:, :-1] * 65536 + w[:, 1:]).reshape(-1), minlength=256 * 65536).reshape(256, 65536))
        for k in keys:
            acc[k] += h[k] * n
        n_total += n
        n_tensors += 1
        model_total += info.numel
        print(f"{info.name} {info.shape}: " + ", ".join(f"{k} {h[k]:.3f}" for k in keys), flush=True)
    avg = {k: v / n_total for k, v in acc.items()}
    rt = out / "roundtrip_v2.json"
    file_bits = None
    if rt.exists():
        cls = json.loads(rt.read_text()).get("classes", {}).get("linear")
        file_bits = cls["bits_per_weight"] if cls else None
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain", "--untracked-files=no", "--", ".", ":!results"], cwd=REPO, capture_output=True, text=True).stdout.strip())
    summary = {"source": source, "git": {"commit": commit, "dirty": dirty}, "args": {k: str(v) for k, v in st.display_args(vars(args)).items()},
               "linear_tensors": n_tensors, "weights_sampled": n_total, "linear_weights": model_total, "bits_per_weight": avg,
               "file_bits_per_weight_linear": file_bits, "gap_to_zero_order_floor": (file_bits - avg["H(word)"]) if file_bits else None,
               "context_gain_exp_left": avg["H(exp)"] - avg["H(exp|left)"], "context_gain_exp_above": avg["H(exp)"] - avg["H(exp|above)"]}
    (out / "entropy_floor.json").write_text(json.dumps(summary, indent=1) + "\n")
    lines = [
        f"# Entropy floor of lossless BF16: {source.get('repo_id', src.name)}",
        "",
        f"`scripts/entropy_floor.py` @ `{commit[:7]}{' (dirty)' if dirty else ''}`: {n_tensors} linear tensors, {n_total / 1e6:,.0f}M of {model_total / 1e6:,.0f}M weights "
        f"({'whole tensors' if not args.sample else f'the first rows of each tensor, up to {args.sample / 1e6:g}M weights'}), bits per weight averaged over the weights measured, Miller-Madow corrected.",
        "",
        "| quantity | bits per weight |",
        "|---|---|",
        *(f"| {k} | {avg[k]:.3f} |" for k in keys),
    ]
    if file_bits:
        lines += [f"| format 2 file, linear class (roundtrip_v2) | {file_bits:.3f} |", f"| **gap: file minus H(word)** | **{file_bits - avg['H(word)']:.3f}** |"]
    lines += [
        "",
        f"The sign and mantissa carry {avg['H(sign|exp)'] + avg['H(mant|exp)']:.3f} of their 8 bits given the exponent: storing the raw byte verbatim wastes {8 - avg['H(sign|exp)'] - avg['H(mant|exp)']:.3f} bits per weight. "
        f"Knowing the left neighbour's exponent lowers the exponent's entropy by {avg['H(exp)'] - avg['H(exp|left)']:.3f} bits, the one above by {avg['H(exp)'] - avg['H(exp|above)']:.3f}: "
        f"a first-order context model would gain at most that, before its own cost.",
    ]
    (out / "entropy_floor.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
