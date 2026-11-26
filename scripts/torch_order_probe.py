#!/usr/bin/env python3
"""PyTorch side of the order probe: which summation plan does torch.nn.functional.linear run in
BF16 on CUDA, shape by shape and row count by row count, and do Binade's fused kernels reproduce
it bit for bit?

For the data scripts/torch_order_mlx.py saved, per shape, kind and row count:
  - the hash of F.linear's result (2-D and 3-D input, torch.mv for one row, with
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction off, with cuBLASLt as the
    preferred BLAS library, and with a zero bias);
  - the same product through cublasGemmEx called directly (PyTorch's own call: TRANSA = T on the
    weight, m = N, n = rows, k = K, compute type float32, CUBLAS_GEMM_DEFAULT_TENSOR_OP), on a
    fresh handle with and without the 32 MiB workspace PyTorch sets;
  - through cublasLtMatmul under every algorithm cuBLASLt's heuristic returns for several
    workspace limits (and, with --brute, every algorithm id, tile, stage, split-K count and
    reduction scheme the library accepts), with each algorithm's configuration;
  - which Binade candidate plans (torch_order_mlx.py) match F.linear.

    python scripts/torch_order_probe.py [--data /tmp/torch_order] [--out results/cuda/torch_order]
"""
import argparse, ctypes, hashlib, json, re
import numpy as np, torch
import torch.nn.functional as F

R_32F, R_16BF, COMPUTE_32F, OP_N, OP_T = 0, 14, 68, 0, 1
CONFIG = ("algo", "tile", "split_k", "reduction", "swizzle", "custom", "stages", "inner_shape", "cluster_shape")
MIB = 1 << 20


class Algo(ctypes.Structure):
    _fields_ = [("data", ctypes.c_uint64 * 8)]


class Heur(ctypes.Structure):
    _fields_ = [("algo", Algo), ("workspaceSize", ctypes.c_size_t), ("state", ctypes.c_int), ("wavesCount", ctypes.c_float), ("reserved", ctypes.c_int * 4)]


def loaded(name: str) -> str:
    """Path of the shared library PyTorch itself loaded (so the probe calls the same cuBLAS)."""
    for line in open("/proc/self/maps"):
        m = re.search(r"(/\S*/" + re.escape(name) + r"\.so[.\d]*)$", line.strip())
        if m:
            return m.group(1)
    raise RuntimeError(name + " not loaded")


def digest(y: torch.Tensor) -> str:
    return hashlib.sha1(y.contiguous().view(torch.int16).cpu().numpy().astype(np.uint16).tobytes()).hexdigest()[:16]


def bf(a: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(a.astype(np.int16)).cuda().view(torch.bfloat16)


P, V, I, U64, I64, SZ = ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_uint64, ctypes.c_int64, ctypes.c_size_t


class Lt:
    def __init__(self):
        self.lib = ctypes.CDLL(loaded("libcublasLt"))
        self.h = P()
        assert self.lib.cublasLtCreate(ctypes.byref(self.h)) == 0
        self.one, self.zero = ctypes.c_float(1.0), ctypes.c_float(0.0)

    def problem(self, M, N, K):
        lib, desc = self.lib, P()
        assert lib.cublasLtMatmulDescCreate(ctypes.byref(desc), I(COMPUTE_32F), I(R_32F)) == 0
        for attr, val in ((3, OP_T), (4, OP_N), (2, 0)):  # TRANSA, TRANSB, POINTER_MODE host
            v = ctypes.c_int(val)
            assert lib.cublasLtMatmulDescSetAttribute(desc, I(attr), ctypes.byref(v), SZ(4)) == 0
        lay = []
        for rows, cols, ld in ((K, N, K), (K, M, K), (N, M, N)):
            d = P()
            assert lib.cublasLtMatrixLayoutCreate(ctypes.byref(d), I(R_16BF), U64(rows), U64(cols), I64(ld)) == 0
            lay.append(d)
        return desc, lay

    def heuristics(self, desc, lay, ws, count=64):
        lib, pref = self.lib, P()
        assert lib.cublasLtMatmulPreferenceCreate(ctypes.byref(pref)) == 0
        v = ctypes.c_uint64(ws)
        assert lib.cublasLtMatmulPreferenceSetAttribute(pref, I(1), ctypes.byref(v), SZ(8)) == 0
        res, n = (Heur * count)(), ctypes.c_int(0)
        st = lib.cublasLtMatmulAlgoGetHeuristic(self.h, desc, lay[0], lay[1], lay[2], lay[2], pref, I(count), res, ctypes.byref(n))
        lib.cublasLtMatmulPreferenceDestroy(pref)
        return [] if st else [res[i] for i in range(n.value) if res[i].state == 0]

    def config(self, algo):
        out = {}
        for attr, name in enumerate(CONFIG):
            v, need = ctypes.c_uint64(0), ctypes.c_size_t(0)
            if self.lib.cublasLtMatmulAlgoConfigGetAttribute(ctypes.byref(algo), I(attr), None, SZ(0), ctypes.byref(need)) or need.value > 8:
                continue
            if self.lib.cublasLtMatmulAlgoConfigGetAttribute(ctypes.byref(algo), I(attr), ctypes.byref(v), SZ(need.value), ctypes.byref(need)) == 0:
                out[name] = int(v.value)
        return out

    def run(self, desc, lay, W, x, M, N, algo, ws):
        y = torch.empty((M, N), dtype=torch.bfloat16, device="cuda")
        buf = torch.empty(max(ws, 1), dtype=torch.uint8, device="cuda")
        st = self.lib.cublasLtMatmul(self.h, desc, ctypes.byref(self.one), V(W.data_ptr()), lay[0], V(x.data_ptr()), lay[1], ctypes.byref(self.zero), V(y.data_ptr()), lay[2], V(y.data_ptr()), lay[2], ctypes.byref(algo), V(buf.data_ptr()), SZ(ws), None)
        torch.cuda.synchronize()
        return digest(y) if st == 0 else f"status {st}"

    def ids(self):
        arr, n = (ctypes.c_int * 256)(), ctypes.c_int(0)
        st = self.lib.cublasLtMatmulAlgoGetIds(self.h, I(COMPUTE_32F), I(R_32F), I(R_16BF), I(R_16BF), I(R_16BF), I(R_16BF), I(256), arr, ctypes.byref(n))
        return [] if st else [arr[i] for i in range(n.value)]

    def cap(self, algo, attr, count=1, ctype=ctypes.c_uint32):
        need = ctypes.c_size_t(0)
        if self.lib.cublasLtMatmulAlgoCapGetAttribute(ctypes.byref(algo), I(attr), None, SZ(0), ctypes.byref(need)) or need.value == 0:
            return []
        n = need.value // ctypes.sizeof(ctype)
        buf = (ctype * n)()
        if self.lib.cublasLtMatmulAlgoCapGetAttribute(ctypes.byref(algo), I(attr), buf, SZ(need.value), ctypes.byref(need)):
            return []
        return list(buf)

    def brute(self, desc, lay, W, x, M, N, want: set, limit_ws=256 * MIB):
        """Every (algorithm id, tile, stages, split-K, reduction) cuBLASLt accepts for this
        problem whose result hash is in `want`; also how many configurations ran."""
        lib, hits, ran = self.lib, [], 0
        for aid in self.ids():
            base = Algo()
            if lib.cublasLtMatmulAlgoInit(self.h, I(COMPUTE_32F), I(R_32F), I(R_16BF), I(R_16BF), I(R_16BF), I(R_16BF), I(aid), ctypes.byref(base)):
                continue
            tiles = self.cap(base, 6) or [0]  # TILE_IDS
            stages = self.cap(base, 13) or [0]  # STAGES_IDS
            splitk = (self.cap(base, 0, ctype=ctypes.c_int32) or [0])[0]
            mask = (self.cap(base, 1) or [0])[0]
            plans = [(1, 0)] + ([(s, r) for s in (2, 3, 4, 5, 6, 7, 8, 12, 16, 24, 32) for r in (1, 2, 4, 8) if mask & r] if splitk else [])
            for tile in tiles:
                for stage in stages:
                    for s, r in plans:
                        algo = Algo.from_buffer_copy(base)
                        for attr, val in ((1, tile), (6, stage), (2, s), (3, r)):
                            v = ctypes.c_uint32(val)
                            lib.cublasLtMatmulAlgoConfigSetAttribute(ctypes.byref(algo), I(attr), ctypes.byref(v), SZ(4))
                        res = Heur()
                        if lib.cublasLtMatmulAlgoCheck(self.h, desc, lay[0], lay[1], lay[2], lay[2], ctypes.byref(algo), ctypes.byref(res)) or res.state or res.workspaceSize > limit_ws:
                            continue
                        ran += 1
                        hsh = self.run(desc, lay, W, x, M, N, res.algo, res.workspaceSize)
                        if hsh in want:
                            hits.append({"hash": hsh, **self.config(res.algo), "workspace": res.workspaceSize})
        return hits, ran


class Legacy:
    """cublasGemmEx on fresh handles, as PyTorch calls it for BF16."""

    def __init__(self):
        self.lib = ctypes.CDLL(loaded("libcublas"))
        self.handles, self.keep = {}, []
        for name, ws, mode in (("default", 0, None), ("ws32", 32 * MIB, None), ("ws32_noreduced", 32 * MIB, 16), ("ws4", 4 * MIB, None)):
            h = P()
            assert self.fn("cublasCreate")(ctypes.byref(h)) == 0
            if ws:
                buf = torch.empty(ws, dtype=torch.uint8, device="cuda")
                self.keep.append(buf)
                assert self.fn("cublasSetWorkspace")(h, V(buf.data_ptr()), SZ(ws)) == 0
            if mode is not None:
                assert self.lib.cublasSetMathMode(h, I(mode)) == 0
            self.handles[name] = h
        v = ctypes.c_int(0)
        self.fn("cublasGetVersion")(self.handles["default"], ctypes.byref(v))
        self.version = v.value
        self.one, self.zero = ctypes.c_float(1.0), ctypes.c_float(0.0)

    def fn(self, name):
        return getattr(self.lib, name + "_v2", None) or getattr(self.lib, name)

    def run(self, name, W, x, M, N, K):
        y = torch.empty((M, N), dtype=torch.bfloat16, device="cuda")
        st = self.lib.cublasGemmEx(self.handles[name], I(OP_T), I(OP_N), I(N), I(M), I(K), ctypes.byref(self.one), V(W.data_ptr()), I(R_16BF), I(K), V(x.data_ptr()), I(R_16BF), I(K), ctypes.byref(self.zero), V(y.data_ptr()), I(R_16BF), I(N), I(COMPUTE_32F), I(99))
        torch.cuda.synchronize()
        return digest(y) if st == 0 else f"status {st}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/tmp/torch_order")
    ap.add_argument("--out", default="results/cuda/torch_order")
    ap.add_argument("--brute", default="", help="comma list of N_K_kind_M cases to search exhaustively, or 'unmatched'")
    ap.add_argument("--brute-max", type=int, default=8, help="with --brute unmatched: at most this many cases (cancel data, up to 64 rows)")
    ap.add_argument("--only", default="", help="regex on N_K_kind_M")
    a = ap.parse_args()
    d = np.load(a.data + ".npz")
    cj = json.load(open(a.data + "_cands.json"))
    torch.zeros(2, 2, device="cuda", dtype=torch.bfloat16) @ torch.zeros(2, 2, device="cuda", dtype=torch.bfloat16)  # loads cuBLAS
    lt, leg = Lt(), Legacy()
    try:
        preferred = str(torch.backends.cuda.preferred_blas_library())
    except Exception as e:
        preferred = "unknown: " + str(e)[:60]
    info = {"preferred_blas_library": preferred, "torch": torch.__version__, "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0), "cublas_version": leg.version, "libcublas": loaded("libcublas").split("site-packages/")[-1], "mlx_side": {"mlx": cj["mlx"], "device": cj["device"]}}
    print(json.dumps(info), flush=True)
    out, cache, brutes = {}, {}, 0
    for key in sorted(cj["cands"], key=lambda k: (k.split("_")[2], int(k.split("_")[0]), int(k.split("_")[1]), int(k.split("_")[3]))):
        if a.only and not re.search(a.only, key):
            continue
        Ns, Ks, kind, Ms = key.split("_")
        N, K, M = int(Ns), int(Ks), int(Ms)
        if cache.get("key") != (N, K, kind):
            cache = {"key": (N, K, kind), "W": bf(d[f"W_{N}_{K}_{kind}"]), "x": bf(d[f"x_{N}_{K}_{kind}"])}
        W, x = cache["W"], cache["x"][:M].contiguous()
        r = {}
        ref = F.linear(x, W)
        r["linear"] = digest(ref)
        r["linear_3d"] = digest(F.linear(x[None], W)[0])
        r["matmul_t"] = digest(x @ W.t())
        if M == 1:
            r["mv"] = digest(torch.mv(W, x[0])[None])
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
        r["linear_noreduced"] = digest(F.linear(x, W))
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = True
        try:  # PyTorch's own cuBLASLt route (off by default for a product without bias)
            torch.backends.cuda.preferred_blas_library("cublaslt")
            r["linear_lt"] = digest(F.linear(x, W))
        except Exception as e:
            r["linear_lt"] = "error: " + str(e)[:80]
        finally:
            try:
                torch.backends.cuda.preferred_blas_library("cublas")
            except Exception:
                pass
        r["linear_bias0"] = digest(F.linear(x, W, torch.zeros(N, dtype=torch.bfloat16, device="cuda")))  # with a bias PyTorch calls cuBLASLt with a bias epilogue
        r["gemmex"] = {name: leg.run(name, W, x, M, N, K) for name in leg.handles}
        desc, lay = lt.problem(M, N, K)
        algos = {}
        for ws in (0, 4 * MIB, 32 * MIB, 1024 * MIB):
            for rank, h in enumerate(lt.heuristics(desc, lay, ws)):
                k = bytes(h.algo)
                e = algos.setdefault(k, {"cfg": lt.config(h.algo), "workspace": h.workspaceSize, "rank": {}, "algo": h.algo})
                e["rank"].setdefault(str(ws // MIB), rank)
        want = {r["linear"], r["linear_noreduced"]}
        r["lt"] = []
        for e in algos.values():
            hsh = lt.run(desc, lay, W, x, M, N, e["algo"], e["workspace"])
            r["lt"].append({"hash": hsh, **e["cfg"], "workspace": e["workspace"], "rank": e["rank"]})
        r["lt_first"] = {ws: next((dict(q, rank=None) for q in r["lt"] if q["rank"].get(ws) == 0), None) for ws in ("0", "4", "32", "1024")}
        c = cj["cands"][key]["c"]
        r["binade_match"] = [n for n, hsh in c.items() if hsh == r["linear"]]
        r["binade_match_noreduced"] = [n for n, hsh in c.items() if hsh == r["linear_noreduced"]]
        r["lt_match"] = [q for q in r["lt"] if q["hash"] == r["linear"]]
        r["mlx_plan"] = cj["cands"][key]["mlx_plan"]
        if kind == "adv":
            f = ref.float().cpu().numpy()
            r["adv_values"] = {"row0": float(f[0, 0]), "row1": float(f[0, 1]), "row3": float(f[0, 3]), "row4": float(f[0, 4])}
        if key in a.brute.split(",") or (a.brute == "unmatched" and not r["lt_match"] and kind == "cancel" and M <= 64 and brutes < a.brute_max):
            brutes += 1
            r["brute"], r["brute_ran"] = lt.brute(desc, lay, W, x, M, N, want)
        for dd in [desc]:
            lt.lib.cublasLtMatmulDescDestroy(dd)
        for l in lay:
            lt.lib.cublasLtMatrixLayoutDestroy(l)
        out[key] = r
        first = r["lt_first"]["32"] or {}
        print(f"{key}: linear {r['linear']} | 3d {'=' if r['linear_3d'] == r['linear'] else 'DIFF'} | noreduced {'=' if r['linear_noreduced'] == r['linear'] else 'DIFF'} | lt {'=' if r['linear_lt'] == r['linear'] else 'DIFF'} | bias0 {'=' if r['linear_bias0'] == r['linear'] else 'DIFF'} | gemmex " + ",".join(n for n, hsh in r["gemmex"].items() if hsh == r["linear"]) + f" | lt match {[(q['algo'], q.get('tile'), q['split_k'], q['reduction'], q['rank']) for q in r['lt_match']][:4]} of {len(r['lt'])} | lt first@32 {(first.get('algo'), first.get('split_k'), first.get('reduction'))} | binade {r['binade_match'][:6]} | mlx plan {(r['mlx_plan'] or {}).get('algo'), (r['mlx_plan'] or {}).get('split_k'), (r['mlx_plan'] or {}).get('reduction')}" + (f" | adv {r['adv_values']}" if kind == "adv" else "") + (f" | brute {r['brute'][:4]} of {r['brute_ran']}" if "brute" in r else ""), flush=True)
    json.dump({"info": info, "cases": out}, open(a.out + ".json", "w"), indent=1)
    print("saved", a.out + ".json")


if __name__ == "__main__":
    main()
