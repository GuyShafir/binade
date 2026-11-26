#!/usr/bin/env python3
"""PyTorch side: torch.nn.functional.linear in BF16 on the data scripts/torch_products_mlx.py saved,
compared bit for bit with MLX's CUDA results, per shape and row count.

    python scripts/torch_products_cmp.py        (PyTorch environment, same GPU)
"""
import numpy as np, torch
d = np.load("/tmp/mlx_products.npz")
def bf(a): return torch.from_numpy(a.astype(np.int16)).cuda().view(torch.bfloat16)
rows = {}
for key in d.files:
    if not key.startswith("y_"): continue
    _, N, K, kind, M = key.split("_")
    W, x, y = bf(d[f"W_{N}_{K}_{kind}"]), bf(d[f"x_{N}_{K}_{kind}_{M}"]), d[key]
    got = torch.nn.functional.linear(x, W).view(torch.int16).cpu().numpy().astype(np.uint16)
    bad = int((got != y).sum())
    rows.setdefault((int(N), int(K)), {}).setdefault(int(M), []).append((kind, bad, y.size))
for (N, K), byM in sorted(rows.items()):
    print(f"{N}x{K}: " + " | ".join(f"M={M}: " + ", ".join(f"{kind} {'same' if bad == 0 else f'{bad}/{n} differ'}" for kind, bad, n in sorted(v)) for M, v in sorted(byM.items())), flush=True)
print("torch", torch.__version__, torch.cuda.get_device_name(0))
