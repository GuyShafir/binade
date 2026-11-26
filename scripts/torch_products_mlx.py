#!/usr/bin/env python3
"""MLX CUDA side of the PyTorch comparison: products x @ W.T in BF16 on order-sensitive and random
data, saved with their inputs to /tmp/mlx_products.npz for scripts/torch_products_cmp.py; and how
fast the R4 decode kernel rebuilds BF16 weights (what a decode-then-matmul PyTorch runtime would
pay per forward pass).

    python scripts/torch_products_mlx.py        (from the repository root, MLX environment)
"""
import sys, time, statistics
sys.path.insert(0, "tests")
import numpy as np, mlx.core as mx
from test_r4_moe import _adversarial, _weights, _r4
rng = np.random.default_rng(0)
out = {}
for N, K in ((4096, 4096), (14336, 4096), (1024, 4096), (4096, 14336)):
    for kind in ("adv", "rnd"):
        w = _adversarial(N, K) if kind == "adv" else _weights(rng, (N, K))
        W = mx.array(w).view(mx.bfloat16)
        out[f"W_{N}_{K}_{kind}"] = w
        for M in (1, 2, 4, 16, 40, 128, 512, 2048):
            x = mx.ones((M, K), dtype=mx.bfloat16) if kind == "adv" else mx.array(rng.standard_normal((M, K)).astype(np.float32)).astype(mx.bfloat16)
            y = x @ W.T; mx.eval(y)
            out[f"x_{N}_{K}_{kind}_{M}"] = np.array(x.view(mx.uint16)); out[f"y_{N}_{K}_{kind}_{M}"] = np.array(y.view(mx.uint16))
np.savez("/tmp/mlx_products.npz", **out)
print("saved", len(out), "arrays", flush=True)
# R4 decode throughput: rebuild BF16 from R4, 24 weights of each shape
for N, K in ((4096, 4096), (14336, 4096)):
    ms = [_r4(_weights(rng, (N, K))) for _ in range(12)]
    mx.eval([m._a["codes"] for m in ms])
    for _ in range(3): mx.eval([m.dense() for m in ms])
    ts = []
    for _ in range(7):
        t0 = time.perf_counter(); mx.eval([m.dense() for m in ms]); ts.append((time.perf_counter() - t0) / len(ms))
    t = statistics.median(ts)
    print(f"R4 -> BF16 rebuild {N}x{K}: {t * 1e6:.1f} us per weight, {2 * N * K / t / 1e9:.0f} GB/s of BF16 written", flush=True)
