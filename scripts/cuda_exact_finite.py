#!/usr/bin/env python3
"""The R4 runtime against MLX's BF16 product on data where every output shows the order of the
sum: `cancel` (exact sums are 0, outputs are the float32 rounding residue), `adv` (2^25 and ones)
and finite random data, at every row count the runtime treats differently, for a model's shapes.

    python scripts/cuda_exact_finite.py [--out results/cuda/exact_finite.json]
"""
import argparse, json, sys, time
sys.path.insert(0, "tests"); sys.path.insert(0, "scripts")
import numpy as np, mlx.core as mx
from test_r4_moe import _r4
from torch_order_mlx import build, MS

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="results/cuda/exact_finite.json")
ap.add_argument("--shapes", default="4096x4096,1024x4096,14336x4096,4096x14336")
a = ap.parse_args()
rng = np.random.default_rng(1)
rows, bad = [], 0
for shape in a.shapes.split(","):
    N, K = map(int, shape.split("x"))
    for kind in ("cancel", "adv", "rnd"):
        w, xs = build(kind, N, K, MS[-1], rng)
        m, W = _r4(w), mx.array(w).view(mx.bfloat16)
        for M in MS:
            x = mx.array(xs[:M]).view(mx.bfloat16)
            ref, got = x @ W.T, m._rows(x)
            mx.eval(ref, got)
            r, g = np.array(ref.view(mx.uint16)), np.array(got.astype(mx.bfloat16).view(mx.uint16)).reshape(M, N)
            f = np.array(ref.astype(mx.float32))
            d = int((r != g).sum())
            bad += d > 0
            rows.append({"N": N, "K": K, "kind": kind, "M": M, "differ": d, "outputs": int(r.size), "finite": int(np.isfinite(f).sum()), "nonzero": int((f != 0).sum())})
            print(rows[-1], flush=True)
json.dump({"device": mx.device_info().get("device_name"), "mlx": mx.__version__, "rows": rows}, open(a.out, "w"), indent=1)
print(f"{len(rows) - bad} of {len(rows)} cases bit-identical", flush=True)
