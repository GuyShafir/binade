#!/usr/bin/env python3
"""How the installed MLX rounds a BF16 product with a bias, mx.addmm(bias, x, W.T), which is what
a linear layer with a bias computes: against the product rounded to BF16 with the bias added to
that, (x @ W.T) + bias, and against the R4 layer with the same bias, at each number of input rows
the runtime treats differently. On Metal a single row also runs the R4 matvec with the bias added
the other way round (in float32 before the one rounding where the installed MLX is taken to add
it after, and the reverse), which says which of the two this MLX does (kernel.BIAS_BEFORE_ROUNDING).

    python scripts/addmm_rounding.py [--out FILE.json]

The weights and biases are those of tests/test_r4_moe.py (_bias_stress): sums that depend on their
order, rows where the two roundings give different BF16 values, and special bias values.
Writes FILE.json and FILE.md (by default results/kernel/addmm_rounding_mlx-<version>, or
results/cuda/... on MLX's CUDA backend).
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tests"))
import mlx.core as mx
import numpy as np
from test_r4_moe import _bias_stress, _bits, _r4

from binade.mlx import kernel, r4
from binade.mlx.r4 import PREFETCH, TILE, R4Linear, use_matvec

SHAPES = [(37, 132), (96, 704), (512, 2048), (4096, 512), (4099, 1536), (48, 2816), (40, 64)]
ROWS = (1, 2, 3, 5, 8, 16, 40)


def other_rule(m: R4Linear, x: mx.array, bias: mx.array) -> mx.array:
    """The one-row R4 matvec with the bias added by the rule the installed MLX is taken not to use."""
    partial = m.K % TILE != 0
    src = kernel.source_r4_pf(PREFETCH, partial, bias=True)
    after, before = "static_cast<bfloat16_t>(result) + bias[row0]", "static_cast<bfloat16_t>(result + static_cast<float>(bias[row0]))"
    old, new = (before, after) if kernel.BIAS_BEFORE_ROUNDING else (after, before)
    assert old in src
    k = mx.fast.metal_kernel(name=f"binade_addmm_other{'_p' if partial else ''}", input_names=["x", "raw", "codes", "flags", "esc", "tbl", "row_esc", "bias"], output_names=["y"], source=src.replace(old, new))
    a, bm = m._a, 8 if m.N >= 4096 else 4
    (y,) = k(inputs=[x, a["raw"], a["codes"], a["flags"], a["esc"], a["table"], a["row_esc"], bias], template=[("N", m.N), ("K", m.K), ("T", m.T), ("BM", bm)],
             grid=(-(-m.N // bm) * bm * 32, 1, 1), threadgroup=(bm * 32, 1, 1), output_shapes=[(m.N,)], output_dtypes=[mx.bfloat16])
    return y


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    out = args.out or REPO / "results" / ("cuda" if r4.CUDA else "kernel") / f"addmm_rounding_mlx-{mx.__version__}.json"
    cases = []
    for N, K in SHAPES:
        w, bias = _bias_stress(N, K, seed=N + K)
        m, W = R4Linear(_r4(w)._a, bias=bias), mx.array(w).view(mx.bfloat16)
        for M in ROWS:
            x = mx.ones((K,) if M == 1 else (M, K), dtype=mx.bfloat16)
            ref, naive, got = mx.addmm(bias, x, W.T), (x @ W.T) + bias, m(x)
            mx.eval(ref, naive, got)
            same = lambda y: int((_bits(y).reshape(-1) == _bits(ref).reshape(-1)).sum())
            c = {"N": N, "K": K, "rows": M, "outputs": int(ref.size), "product_then_add": same(naive), "r4": same(got)}
            if M == 1 and not r4.CUDA and use_matvec(N, K):
                y = other_rule(m, x, bias)
                mx.eval(y)
                c["r4_other_rule"] = same(y)
            cases.append(c)
            print(c, flush=True)
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain", "--untracked-files=no", "--", ".", ":!results"], cwd=REPO, capture_output=True, text=True).stdout.strip())
    summary = {"device": mx.device_info().get("device_name"), "mlx": mx.__version__, "git": {"commit": commit, "dirty": dirty},
               "bias_before_rounding": None if r4.CUDA else kernel.BIAS_BEFORE_ROUNDING, "cases": cases}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=1) + "\n")

    def cell(c: dict, key: str) -> str:
        return "all" if c[key] == c["outputs"] else f"{c[key]:,} / {c['outputs']:,}"

    one = [c for c in cases if "r4_other_rule" in c]
    rule = "in float32, before the sum is rounded to BF16" if kernel.BIAS_BEFORE_ROUNDING else "in BF16, after the sum is rounded to BF16"
    lines = [
        f"# A BF16 product with a bias on MLX {mx.__version__}, {summary['device']}",
        "",
        f"`scripts/addmm_rounding.py` @ `{commit[:7]}{' (dirty)' if dirty else ''}`. `mx.addmm(bias, x, W.T)` on weights and biases that show the order of the sum and the place of the rounding (`_bias_stress` in `tests/test_r4_moe.py`), "
        "an input of ones, at 1 to 40 input rows. Each cell: the outputs equal to `addmm`'s, bit for bit.",
        "",
        "The R4 layer with the bias" + (" (on this backend the weight is rebuilt and `mx.addmm` runs, so it is equal by construction)" if r4.CUDA else "") + ":",
        "",
        "| weight | " + " | ".join(f"{M} row{'s' if M > 1 else ''}" for M in ROWS) + " |",
        "|---|" + "---|" * len(ROWS),
        *[f"| {N} x {K} | " + " | ".join(cell(c, "r4") for c in cases if (c["N"], c["K"]) == (N, K)) + " |" for N, K in SHAPES],
        "",
        "The product rounded to BF16 and the bias added to that, `(x @ W.T) + bias`:",
        "",
        "| weight | " + " | ".join(f"{M} row{'s' if M > 1 else ''}" for M in ROWS) + " |",
        "|---|" + "---|" * len(ROWS),
        *[f"| {N} x {K} | " + " | ".join(cell(c, "product_then_add") for c in cases if (c["N"], c["K"]) == (N, K)) + " |" for N, K in SHAPES],
        "",
    ]
    if one:
        lines += [f"One row on Metal: the R4 matvec adds the bias {rule} (`kernel.BIAS_BEFORE_ROUNDING = {kernel.BIAS_BEFORE_ROUNDING}`, set from the MLX version). "
                  "With the bias added the other way round it equals `addmm` at " + ", ".join(f"{cell(c, 'r4_other_rule')} ({c['N']} x {c['K']})" for c in one) + ".", ""]
    out.with_suffix(".md").write_text("\n".join(lines))
    print("\n".join(lines))
    sys.exit(0 if all(c["r4"] == c["outputs"] for c in cases) else 1)


if __name__ == "__main__":
    main()
