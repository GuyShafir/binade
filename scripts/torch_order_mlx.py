#!/usr/bin/env python3
"""MLX side of the PyTorch order probe. First pass: order-sensitive data for
scripts/torch_order_probe.py, with the hash of MLX's own BF16 product (and of the matvec for one
row). Second pass (--verify, after the probe): the fused R4 GEMM under the split-K plan of each
cuBLASLt configuration that reproduced F.linear, compared with F.linear's hash. (Kernels compile
per shape and row count, so the plans are taken from the probe instead of tried exhaustively.)

Data kinds: `adv` (rows of 2^25, ones and -2^25 against an all-ones input), `cancel` (each row's
second half is the negation of its first half, permuted, and the input repeats likewise: the exact
sum is 0 and every output is the rounding residue of the float32 sum, so any change of order
shows in nearly every output), `rnd` (random).

    python scripts/torch_order_mlx.py [--out /tmp/torch_order] [--shapes 4096x4096,...]
    python scripts/torch_order_mlx.py --verify results/cuda/torch_order.json
"""
import argparse, hashlib, json, sys, time
sys.path.insert(0, "tests")
import numpy as np, mlx.core as mx
from test_r4_moe import _adversarial, _weights, _r4
from binade.mlx import cublas_plan, cuda_kernels as ck

MS = (1, 2, 3, 4, 5, 8, 16, 32, 40, 64, 128, 256, 512, 1024, 2048)


def bf16(a: np.ndarray) -> np.ndarray:
    return np.array(mx.array(a.astype(np.float32)).astype(mx.bfloat16).view(mx.uint16))


def cancel(rng, N: int, K: int, rows: int):
    """W [N, K] and x [rows, K] in BF16 bits whose exact products are all 0."""
    h = K // 2
    perm = rng.permutation(h)
    u = bf16(rng.standard_normal((N, h)) * 0.02 * np.exp(rng.standard_normal((N, 1))))
    v = bf16(rng.standard_normal((rows, h)))
    w = np.empty((N, K), np.uint16); x = np.empty((rows, K), np.uint16)
    w[:, :h] = u; w[:, h + perm] = u ^ 0x8000
    x[:, :h] = v; x[:, h + perm] = v
    return w, x


def digest(y: mx.array) -> str:
    return hashlib.sha1(np.array(y.astype(mx.bfloat16).view(mx.uint16)).tobytes()).hexdigest()[:16]


def bounds(K: int, S: int, align: int) -> list:
    size = -(-(-(-K // S)) // align) * align
    return [min(i * size, K) for i in range(S + 1)]


def build(kind, N, K, rows, rng):
    if kind == "adv":
        return _adversarial(N, K), np.full((rows, K), 0x3F80, np.uint16)
    if kind == "cancel":
        return cancel(rng, N, K, rows)
    return _weights(rng, (N, K)), bf16(rng.standard_normal((rows, K)))


SCHEMES = {0: "none", 1: "inplace", 2: "f32", 4: "bf16"}  # cuBLASLt reduction scheme -> r4_gemm split


def verify(a):
    """Second pass, after scripts/torch_order_probe.py: for every case, run the fused R4 GEMM under
    the split-K count and reduction scheme of each cuBLASLt configuration that reproduced
    F.linear there (and of cuBLASLt's first choice at 32 MiB), and compare with F.linear's hash."""
    probe = json.load(open(a.verify))["cases"]
    d = np.load(a.out + ".npz")
    out, cur = {}, {}
    for key, r in probe.items():
        Ns, Ks, kind, Ms = key.split("_")
        N, K, M = int(Ns), int(Ks), int(Ms)
        if cur.get("key") != (N, K, kind):
            cur = {"key": (N, K, kind), "m": _r4(d[f"W_{N}_{K}_{kind}"]), "xs": d[f"x_{N}_{K}_{kind}"]}
        m, x = cur["m"], mx.array(cur["xs"][:M]).view(mx.bfloat16)
        plans = {(q["split_k"], q["reduction"], q["algo"]) for q in r["lt_match"]}
        first = r["lt_first"].get("32")
        if first:
            plans.add((first["split_k"], first["reduction"], first["algo"]))
        res = []
        for S, scheme, algo in sorted(plans):
            S = max(1, S)
            split = SCHEMES.get(scheme) if S > 1 else "none"
            for slices in ((1,) if S > 1 else (1, 2)):
                e = {"algo": algo, "split_k": S, "reduction": scheme, "slices": slices}
                if split is None or not ck.gemm_supported(M, N, K, slices):
                    e["hash"] = "unsupported"
                else:
                    try:
                        y = ck.r4_gemm(m._a, x, N, K, bounds(K, S, 64), split, slices=slices); mx.eval(y); e["hash"] = digest(y)
                    except Exception as ex:
                        e["hash"] = "error: " + str(ex)[:80]
                e["match"] = e["hash"] == r["linear"]
                res.append(e)
        out[key] = {"linear": r["linear"], "plans": res, "matched": any(e["match"] for e in res), "matched_first_choice": bool(first) and any(e["match"] and (e["split_k"], e["reduction"], e["algo"]) == (max(1, first["split_k"]), first["reduction"], first["algo"]) for e in res)}
        print(key, "MATCH" if out[key]["matched"] else "no match", [(e["algo"], e["split_k"], e["reduction"], e["slices"], e["match"]) for e in res], flush=True)
    n = sum(v["matched"] for v in out.values())
    print(f"{n} of {len(out)} cases reproduced by the fused R4 GEMM; by cuBLASLt's first choice at 32 MiB: {sum(v['matched_first_choice'] for v in out.values())}", flush=True)
    json.dump({"device": mx.device_info().get("device_name"), "mlx": mx.__version__, "cases": out}, open(a.verify.replace(".json", "_binade.json"), "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/tmp/torch_order")
    ap.add_argument("--shapes", default="4096x4096,1024x4096,14336x4096,4096x14336")
    ap.add_argument("--kinds", default="adv,cancel,rnd")
    ap.add_argument("--max-rows", type=int, default=2048)
    ap.add_argument("--verify", default="", help="the probe's JSON: run the fused GEMM under the plans it found")
    a = ap.parse_args()
    if a.verify:
        return verify(a)
    rng = np.random.default_rng(0)
    data, cands = {}, {}
    ms = [m for m in MS if m <= a.max_rows]
    for shape in a.shapes.split(","):
        N, K = map(int, shape.split("x"))
        for kind in a.kinds.split(","):
            t0 = time.time()
            w, xs = build(kind, N, K, ms[-1], rng)
            data[f"W_{N}_{K}_{kind}"], data[f"x_{N}_{K}_{kind}"] = w, xs
            m, W = _r4(w), mx.array(w).view(mx.bfloat16)
            for M in ms:
                x = mx.array(xs[:M]).view(mx.bfloat16)
                c = {}
                y = x @ W.T; mx.eval(y); c["mlx"] = digest(y)
                if M == 1:
                    y = m._matvec(x); mx.eval(y); c["matvec"] = digest(y.reshape(1, N))
                cands[f"{N}_{K}_{kind}_{M}"] = {"mlx_plan": cublas_plan.config(M, N, K), "c": c}
            print(f"{N}x{K} {kind}: {time.time() - t0:.1f} s", flush=True)
    np.savez(a.out + ".npz", **data)
    json.dump({"ms": ms, "device": mx.device_info().get("device_name"), "mlx": mx.__version__, "cands": cands}, open(a.out + "_cands.json", "w"))
    print("saved", a.out + ".npz", a.out + "_cands.json", flush=True)


if __name__ == "__main__":
    main()
