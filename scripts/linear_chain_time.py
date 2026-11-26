#!/usr/bin/env python3
"""Latency of one BF16 linear product inside a dependent chain (each product's input depends on
the previous output, as in a model), per shape and row count, in PyTorch or in MLX's CUDA backend.

  --framework torch : torch.nn.functional.linear in BF16
  --framework mlx   : MLX's BF16 x @ W.T, Binade's R4 runtime path (m(x)), and the fused R4 GEMM
                      run with the plan in --plan (the candidate for PyTorch's order)

Eight different weights per shape, visited in turn; the chain step is x <- x + 0 * y[:, :1], and
the same chain without the product is timed and subtracted.

    python scripts/linear_chain_time.py --framework torch --out results/cuda/linear_chain_torch.json
"""
import argparse, json, statistics, sys, time

SHAPES = ((4096, 4096), (1024, 4096), (14336, 4096), (4096, 14336))
MS = (1, 2, 4, 8, 16, 64)
STEPS, REPS, NW = 160, 9, 8


def torch_main(a):
    import torch, torch.nn.functional as F
    res = {"framework": "torch " + torch.__version__, "gpu": torch.cuda.get_device_name(0), "rows": []}
    g = torch.Generator(device="cuda").manual_seed(0)
    for N, K in SHAPES:
        Ws = [(torch.randn((N, K), device="cuda", generator=g) * 0.02).to(torch.bfloat16) for _ in range(NW)]
        for M in MS:
            x0 = torch.randn((M, K), device="cuda", generator=g).to(torch.bfloat16)

            def chain(prod):
                x = x0
                for i in range(STEPS):
                    y = F.linear(x, Ws[i % NW]) if prod else x
                    x = x + 0 * y[:, :1]
                return x

            def timed(prod):
                ts = []
                for _ in range(REPS):
                    torch.cuda.synchronize(); t = time.perf_counter(); chain(prod); torch.cuda.synchronize(); ts.append((time.perf_counter() - t) / STEPS)
                return statistics.median(ts)

            chain(True); base, full = timed(False), timed(True)
            res["rows"].append({"N": N, "K": K, "M": M, "bf16_us": (full - base) * 1e6, "overhead_us": base * 1e6})
            print(res["rows"][-1], flush=True)
    json.dump(res, open(a.out, "w"), indent=1)


def mlx_main(a):
    sys.path.insert(0, "tests")
    import numpy as np, mlx.core as mx
    from test_r4_moe import _weights, _r4
    from binade.mlx import cuda_kernels as ck
    rng = np.random.default_rng(0)
    res = {"framework": "mlx " + mx.__version__, "gpu": mx.device_info().get("device_name"), "plan": a.plan, "weights": a.weights, "rows": []}
    ms_list = [int(v) for v in a.ms.split(",")]
    for N, K in SHAPES:
        if a.weights == "plain":  # one Gaussian scale per matrix, as a model's layer: few escapes
            ws = [np.array(mx.array((rng.standard_normal((N, K)) * 0.02).astype(np.float32)).astype(mx.bfloat16).view(mx.uint16)) for _ in range(NW)]
        else:  # the test suite's weights: a scale per row and planted rare exponents, many escapes
            ws = [_weights(rng, (N, K)) for _ in range(NW)]
        Ws = [mx.array(w).view(mx.bfloat16) for w in ws]
        ms = [_r4(w) for w in ws]
        mx.eval(Ws, [m._a["codes"] for m in ms])
        for M in ms_list:
            x0 = mx.array(rng.standard_normal((M, K)).astype(np.float32)).astype(mx.bfloat16)
            zero = mx.array(0, dtype=mx.bfloat16)
            if a.plan == "none":
                bounds, split = [0, K], "none"
            else:
                split, S = a.plan.split("_"); S = int(S[1:])
                size = -(-(-(-K // S)) // 64) * 64
                bounds = [min(i * size, K) for i in range(S + 1)]
            prods = {"none": None, "bf16": lambda x, i: x @ Ws[i].T, "r4": lambda x, i: ms[i](x), "r4_gemm": lambda x, i: ck.r4_gemm(ms[i]._a, x, N, K, bounds, split)}

            def chain(f):
                x = x0
                for i in range(STEPS):
                    y = f(x, i % NW) if f else x
                    x = x + zero * y[:, :1]
                mx.eval(x)

            row = {"N": N, "K": K, "M": M}
            for name, f in prods.items():
                chain(f)
                ts = []
                for _ in range(REPS):
                    t = time.perf_counter(); chain(f); ts.append((time.perf_counter() - t) / STEPS)
                row[name] = statistics.median(ts)
            base = row.pop("none")
            esc = float(np.mean([int(m._a["esc"].size) for m in ms]) / (N * K))
            row = {"N": N, "K": K, "M": M, "bf16_us": (row["bf16"] - base) * 1e6, "r4_us": (row["r4"] - base) * 1e6, "r4_gemm_us": (row["r4_gemm"] - base) * 1e6, "overhead_us": base * 1e6, "escape_entries_per_weight": esc}
            res["rows"].append(row)
            print(row, flush=True)
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--framework", required=True, choices=("torch", "mlx"))
    ap.add_argument("--plan", default="none", help="mlx: plan of the fused GEMM, none or <bf16|f32|inplace>_S<n>")
    ap.add_argument("--weights", default="plain", choices=("plain", "test"), help="mlx: synthetic weights (plain: a layer-like Gaussian; test: the test suite's escape-heavy ones)")
    ap.add_argument("--ms", default=",".join(map(str, MS)), help="mlx: row counts")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    (torch_main if a.framework == "torch" else mlx_main)(a)
