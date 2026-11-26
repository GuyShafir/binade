#!/usr/bin/env python3
"""A denser absorption map of PyTorch's BF16 linear layer (see scripts/torch_order_map.py for the
probe): every pair of positions p < q among the first --span 16-wide steps, with the 0.5 scanned
over every step (`steps` arrays), and a set of pairs with the 0.5 scanned over every single k
(`fine` arrays, to see structure inside a step). All output rows are kept when they disagree.
Values are stored as uint8: 0 (absorbed), 1 (0.5 survived), 2 (anything else).

    python scripts/torch_order_map2.py --out results/cuda/torch_order_map2.npz
"""
import argparse, time
import numpy as np, torch
import torch.nn.functional as F

BIG = 2.0**25


def code(y):
    return torch.where(y == 0, 0, torch.where(y == 0.5, 1, 2)).to(torch.uint8)


def scan(M, N, K, pk, qk, tk, dev="cuda"):
    """pk, qk: k positions of +2^25 and -2^25 per pair [P]; tk: k positions scanned [T].
    Returns uint8 [rows kept, P, T]."""
    Pn, T = len(pk), len(tk)
    x = torch.ones((M, K), dtype=torch.bfloat16, device=dev)
    per = max(1, N // T)
    out = torch.empty((M, Pn, T), dtype=torch.uint8, device=dev)
    tk = torch.as_tensor(tk, device=dev); pk = torch.as_tensor(pk, device=dev); qk = torch.as_tensor(qk, device=dev)
    for t0 in range(0, T, N):  # T can exceed N: scan in pieces
        tt = tk[t0 : t0 + N]
        n_t = len(tt)
        per = max(1, N // n_t)
        for i in range(0, Pn, per):
            n = min(per, Pn - i)
            W = torch.zeros((N, K), dtype=torch.bfloat16, device=dev)
            rows = torch.arange(n * n_t, device=dev)
            W[rows, tt.repeat(n)] = 0.5
            W[rows, pk[i : i + n].repeat_interleave(n_t)] = BIG
            W[rows, qk[i : i + n].repeat_interleave(n_t)] = -BIG
            y = F.linear(x, W).float()
            out[:, i : i + n, t0 : t0 + n_t] = code(y[:, : n * n_t]).reshape(M, n, n_t)
    same = bool((out == out[:1]).all())
    return (out[:1] if same else out).cpu().numpy(), same


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/cuda/torch_order_map2.npz")
    ap.add_argument("--cases", default="1x4096x4096,1x1024x4096,1x14336x4096,1x4096x14336,2x4096x4096,4x4096x4096,8x4096x4096,16x4096x4096")
    ap.add_argument("--span", type=int, default=96)
    a = ap.parse_args()
    res = {}
    for case in a.cases.split(","):
        M, N, K = map(int, case.split("x"))
        t = time.time()
        steps = K // 16
        pairs = np.array([(p, q) for p in range(a.span) for q in range(p + 1, a.span)], np.int64)
        m, same = scan(M, N, K, pairs[:, 0] * 16, pairs[:, 1] * 16, np.arange(steps) * 16)
        res[f"steps_pairs_{case}"], res[f"steps_{case}"] = pairs.astype(np.int32), m
        # inside a step: +-2^25 at assorted offsets, the 0.5 at every k of the first 1024
        fine = np.array([(0, 16), (0, 64), (0, 384), (3, 16), (8, 16), (0, 24), (0, 40), (5, 77), (16, 400), (64, 448), (0, 1), (0, 8), (0, 15), (7, 8), (15, 16), (100, 1000)], np.int64)
        fm, fsame = scan(M, N, K, fine[:, 0], fine[:, 1], np.arange(min(K, 1024)))
        res[f"fine_pairs_{case}"], res[f"fine_{case}"] = fine.astype(np.int32), fm
        print(case, f"{time.time() - t:.1f} s, rows agree: {same} / {fsame}, kept {m.shape} {fm.shape}", flush=True)
    np.savez_compressed(a.out, **res)
    print("saved", a.out, torch.__version__, torch.cuda.get_device_name(0))


if __name__ == "__main__":
    main()
