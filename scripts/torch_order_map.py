#!/usr/bin/env python3
"""Map the order in which PyTorch's BF16 linear layer (cuBLAS) sums K, by absorption probes.

Each output row is one probe: weight +2^25 at k = 16 s1, -2^25 at k = 16 (s1 + d), 0.5 at
k = 16 s, zeros elsewhere, against an all-ones input. The 0.5 survives (output 0.5) unless it is
added to an accumulator that holds +-2^25 at that moment (output 0). Scanning s for every s1 and a
set of distances d shows which 16-wide steps share an accumulator, where partitions end and how
accumulators are merged. Results: one float array [pairs, steps] per case in an .npz.

    python scripts/torch_order_map.py --out results/cuda/torch_order_map.npz
"""
import argparse, time
import numpy as np, torch
import torch.nn.functional as F

BIG = 2.0**25
D = (1, 2, 3, 4, 6, 8, 12, 16, 32, 64, 128)


def run(M, N, K, dev="cuda"):
    steps = K // 16
    pairs = [(s1, d) for d in D for s1 in range(steps - d)]
    P = torch.tensor(pairs, device=dev)
    out = torch.empty((len(pairs), steps), dtype=torch.float32, device=dev)
    x = torch.ones((M, K), dtype=torch.bfloat16, device=dev)
    per = max(1, N // steps)  # pairs per product
    srange = torch.arange(steps, device=dev)
    same = True
    for i in range(0, len(pairs), per):
        pp = P[i : i + per]
        n = pp.shape[0]
        W = torch.zeros((N, K), dtype=torch.bfloat16, device=dev)
        rows = torch.arange(n * steps, device=dev)
        W[rows, (srange * 16).repeat(n)] = 0.5
        W[rows, (pp[:, 0] * 16).repeat_interleave(steps)] = BIG
        W[rows, ((pp[:, 0] + pp[:, 1]) * 16).repeat_interleave(steps)] = -BIG
        y = F.linear(x, W).float()
        same = same and bool((y == y[:1]).all())
        out[i : i + n] = y[0, : n * steps].reshape(n, steps)
    return np.array(pairs, np.int32), out.cpu().numpy(), same


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/cuda/torch_order_map.npz")
    ap.add_argument("--cases", default="1x4096x4096,1x1024x4096,1x14336x4096,1x4096x14336,2x4096x4096,4x4096x4096,16x4096x4096,40x4096x4096,512x4096x4096")
    a = ap.parse_args()
    res = {}
    for case in a.cases.split(","):
        M, N, K = map(int, case.split("x"))
        t = time.time()
        pairs, out, same = run(M, N, K)
        res[f"pairs_{case}"], res[f"map_{case}"] = pairs, out
        vals, counts = np.unique(out, return_counts=True)
        print(case, f"{time.time() - t:.1f} s, rows of the output agree: {same}, values: {dict(zip(vals.tolist()[:8], counts.tolist()[:8]))}", flush=True)
    np.savez_compressed(a.out, **res)
    print("saved", a.out, torch.__version__, torch.cuda.get_device_name(0))


if __name__ == "__main__":
    main()
