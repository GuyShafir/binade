"""R4 with partial last tiles (K % 128 != 0) and expert gathers, bit-identical to MLX."""

from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pytest

from binade import bf16, rice
from binade.format import rank_table
from binade.mlx.cuda_kernels import available as cuda_available
from binade.mlx.r4 import R4Linear, transcode

metal_only = pytest.mark.skipif(cuda_available(), reason="the R4 GEMM mirrors MLX's Metal GEMM; on CUDA, multi-row inputs rebuild BF16")


def _weights(rng, shape, scale=0.02):
    w = rng.standard_normal(shape) * scale * np.exp(rng.standard_normal(shape[:-1] + (1,)))
    w = np.array(mx.array(w.astype(np.float32)).astype(mx.bfloat16).view(mx.uint16))
    w.reshape(-1)[:: 997] = 0x8000  # some -0
    w.reshape(-1)[5 :: 1999] = 0x4780  # a few large values, 2^16 (a rare exponent; finite: an infinity here would turn every output of a wide layer into inf or NaN, which no summation order changes)
    return w


def _r4(w: np.ndarray) -> R4Linear:
    """R4 module from uint16 BF16 bits [..., K] via a format 2 (Rice) holder."""
    K = w.shape[-1]
    raw, exps = bf16.split(w.reshape(-1, K))
    table, rank = rank_table(np.bincount(exps.ravel(), minlength=256))
    enc = rice.encode(exps, table, rank)
    holder = SimpleNamespace(weight={"raw": mx.array(raw), "table": mx.array(table), "meta": mx.array(enc.meta), "bits": mx.array(enc.bits), "roff": mx.array(enc.roff)})
    return R4Linear(transcode(holder))


def _bits(a: mx.array) -> np.ndarray:
    return np.array(a.astype(mx.bfloat16).view(mx.uint16))


@pytest.mark.parametrize("N,K", [(64, 704), (160, 2112), (300, 260), (48, 100), (64, 128), (40, 4)])
def test_partial_tile_matvec_and_dense(N, K):
    rng = np.random.default_rng(K)
    w = _weights(rng, (N, K))
    m = _r4(w)
    assert np.array_equal(_bits(m.dense()), w)
    x = mx.array(rng.standard_normal((1, K)).astype(np.float32)).astype(mx.bfloat16)
    W = mx.array(w).view(mx.bfloat16)
    ref, got = x @ W.T, m(x)
    mx.eval(ref, got)
    assert np.array_equal(_bits(got), _bits(ref))


@pytest.mark.parametrize("E,N,K,topk", [(8, 176, 704, 4), (8, 704, 176, 4), (6, 96, 384, 2), (16, 64, 520, 8)])
def test_gather_matches_gather_mm(E, N, K, topk):
    """SwitchLinear: gather_mm(x, W.swapaxes(-1, -2), rhs_indices) for one token, both with a
    shared input (gate/up) and with one input row per selected expert (down)."""
    rng = np.random.default_rng(N * K)
    w = _weights(rng, (E, N, K))
    m = _r4(w)
    W = mx.array(w).view(mx.bfloat16)
    idx = mx.array(rng.choice(E, size=topk, replace=False).astype(np.uint32)).reshape(1, 1, topk)
    for shared in (True, False):
        shape = (1, 1, 1, 1, K) if shared else (1, 1, topk, 1, K)
        x = mx.array(rng.standard_normal(shape).astype(np.float32)).astype(mx.bfloat16)
        ref = mx.gather_mm(x, W.swapaxes(-1, -2), rhs_indices=idx)  # [1, 1, topk, 1, N]
        xi = mx.zeros((topk,), dtype=mx.uint32) if shared else mx.arange(topk, dtype=mx.uint32)
        got = m._gather(x, xi, idx.reshape(-1), N, N)
        mx.eval(ref, got)
        assert np.array_equal(_bits(got), _bits(ref.reshape(topk, N))), shared


def test_gather_row_offset_selects_half_of_fused_rows():
    """gate_up_proj [E, 2n, K] holds gate rows 0..n-1 and up rows n..2n-1 of each expert."""
    rng = np.random.default_rng(7)
    E, n, K, topk = 8, 96, 704, 4
    w = _weights(rng, (E, 2 * n, K))
    m = _r4(w)
    W = mx.array(w).view(mx.bfloat16)
    idx = mx.array(np.array([3, 0, 7, 5], np.uint32))
    x = mx.array(rng.standard_normal((1, 1, 1, 1, K)).astype(np.float32)).astype(mx.bfloat16)
    for r0, half in ((0, W[:, :n]), (n, W[:, n:])):
        ref = mx.gather_mm(x, mx.contiguous(half).swapaxes(-1, -2), rhs_indices=idx.reshape(1, 1, topk))
        got = m._gather(x, mx.zeros((topk,), dtype=mx.uint32), idx, n, 2 * n, r0)
        mx.eval(ref, got)
        assert np.array_equal(_bits(got), _bits(ref.reshape(topk, n)))


def _tiny_gemma4_moe(tmp_path):
    """A 2-layer Gemma 4 MoE (26B layout scaled down). Expert down_proj (K = 320) and the
    dense MLP's down_proj (K = 336) end in a partial tile, like the 26B's K = 704 and 2112."""
    import json

    from mlx.utils import tree_flatten
    from mlx_lm.models import gemma4_text

    config = {
        "model_type": "gemma4_text",
        "hidden_size": 256,
        "num_hidden_layers": 2,
        "intermediate_size": 336,
        "num_attention_heads": 2,
        "head_dim": 64,
        "global_head_dim": 128,
        "num_key_value_heads": 2,
        "num_global_key_value_heads": 1,
        "attention_k_eq_v": True,
        "hidden_size_per_layer_input": 0,
        "num_kv_shared_layers": 0,
        "vocab_size": 512,
        "vocab_size_per_layer_input": 512,
        "enable_moe_block": True,
        "num_experts": 8,
        "top_k_experts": 2,
        "moe_intermediate_size": 320,
        "use_double_wide_mlp": False,
        "sliding_window": 16,
        "layer_types": ["sliding_attention", "full_attention"],
        "tie_word_embeddings": True,
    }
    mx.random.seed(1)
    model = gemma4_text.Model(gemma4_text.ModelArgs.from_dict(config))
    flat = dict(tree_flatten(model.parameters()))
    weights = {}
    for k, v in flat.items():
        v = (v * 8).astype(mx.bfloat16) if v.ndim >= 2 else v.astype(mx.bfloat16)
        if ".switch_glu.gate_proj.weight" in k:
            up = (flat[k.replace("gate_proj", "up_proj")] * 8).astype(mx.bfloat16)
            weights[k.replace(".switch_glu.gate_proj.weight", ".gate_up_proj")] = mx.concatenate([v, up], axis=1)
        elif ".switch_glu.down_proj.weight" in k:
            weights[k.replace(".switch_glu.down_proj.weight", ".down_proj")] = v
        elif ".switch_glu.up_proj.weight" not in k:
            weights[k] = v
    src = tmp_path / "src"
    src.mkdir()
    mx.save_safetensors(str(src / "model.safetensors"), weights)
    (src / "config.json").write_text(json.dumps(config))
    return src


@pytest.mark.parametrize("K", [704, 2816, 520])
def test_gather_split_outputs(K):
    """split returns the two halves of the fused rows as separate arrays, equal to slicing
    the unsplit result (gate and up of the expert gather, without slice nodes)."""
    E, n, topk = 6, 40, 4
    rng = np.random.default_rng(K)
    m = _r4(_weights(rng, (E * 2 * n, K)))
    x = mx.array(rng.standard_normal((1, 1, K)).astype(np.float32)).astype(mx.bfloat16)
    ei = mx.array(np.array([[[4, 0, 5, 2]]], np.uint32))
    xi = mx.zeros((topk,), dtype=mx.uint32)
    whole = m._gather(x, xi, ei, 2 * n, 2 * n)
    lo, hi = m._gather(x, xi, ei, 2 * n, 2 * n, split=n)
    mx.eval(whole, lo, hi)
    assert lo.shape == (topk, n) and hi.shape == (topk, n)
    assert np.array_equal(_bits(lo), _bits(whole[:, :n])) and np.array_equal(_bits(hi), _bits(whole[:, n:]))


@pytest.mark.parametrize("version", ["1", "2"])
def test_moe_model_r4_matches_bf16(tmp_path, version):
    from mlx_lm.generate import generate_step
    from mlx_lm.models.cache import make_prompt_cache
    from mlx_lm.utils import load_model

    from binade.mlx.loader import load_packed_model
    from binade.mlx.r4 import convert
    from binade.pack import pack_model

    src = _tiny_gemma4_moe(tmp_path)
    out = tmp_path / "packed"
    report = pack_model(src, out, log=lambda *_: None, version=version)
    assert any(n.endswith("experts.gate_up_proj") for n in report["tensors"])
    ref, _ = load_model(src)
    model, _ = load_packed_model(out)
    kinds = [type(m).__name__ for _, m in model.named_modules()]
    assert kinds.count("BinadeSwitchGLU") == 2
    convert(model)
    kinds = [type(m).__name__ for _, m in model.named_modules()]
    assert kinds.count("R4SwitchGLU") == 2 and "BinadeSwitchGLU" not in kinds

    for n in (5, 40):  # 10 expert slots: gather kernel; 80: sorted gather_mm on rebuilt experts
        prompt = mx.array(np.random.default_rng(n).integers(0, 512, size=(1, n)))
        ca, cb = make_prompt_cache(ref), make_prompt_cache(model)
        a, b = ref(prompt, cache=ca), model(prompt, cache=cb)
        mx.eval(a, b)
        assert np.array_equal(_bits(a), _bits(b)), n
        step = mx.array([[7]])
        a, b = ref(step, cache=ca), model(step, cache=cb)
        mx.eval(a, b)
        assert np.array_equal(_bits(a), _bits(b)), n
    p = mx.array([3, 1, 4, 1, 5, 9, 2, 6])
    assert [int(t) for t, _ in generate_step(p, ref, max_tokens=16)] == [int(t) for t, _ in generate_step(p, model, max_tokens=16)]


def test_streamed_reference_matches_resident(tmp_path):
    from mlx.utils import tree_flatten
    from mlx_lm.models.cache import make_prompt_cache
    from mlx_lm.utils import load_model

    from binade.mlx.loader import load_streamed_model

    src = _tiny_gemma4_moe(tmp_path)
    ref, _ = load_model(src)
    streamed, _, _ = load_streamed_model(src)
    assert type(streamed.layers[0]).__name__.startswith("Streamed")
    ca, cb = make_prompt_cache(ref), make_prompt_cache(streamed)
    for x in (mx.array([[5, 17, 300, 2, 99, 41]]), mx.array([[8]]), mx.array([[13]])):
        before = {k: id(v) for k, v in tree_flatten(streamed.layers[1].parameters())}
        a, b = ref(x, cache=ca), streamed(x, cache=cb)
        mx.eval(a, b)
        assert np.array_equal(_bits(a), _bits(b))
        after = {k: id(v) for k, v in tree_flatten(streamed.layers[1].parameters())}
        assert before.keys() == after.keys() and all(before[k] != after[k] for k in before)  # reloaded


@metal_only
@pytest.mark.parametrize("E,N,K,S", [(8, 176, 704, 67), (8, 704, 256, 64), (16, 96, 384, 200), (6, 64, 520, 9)])
def test_gather_mm_sorted_matches_mlx(E, N, K, S):
    """The prompt path: slots sorted by expert, gather_mm with sorted_indices on BF16 weights."""
    rng = np.random.default_rng(E * N + S)
    w = _weights(rng, (E, N, K))
    m = _r4(w)
    assert m._a["esc"].size > 1  # rare exponents take the escape path
    W = mx.array(w).view(mx.bfloat16)
    idx = mx.array(np.sort(rng.integers(0, E, size=S)).astype(np.uint32))
    x = mx.array(rng.standard_normal((S, 1, K)).astype(np.float32)).astype(mx.bfloat16)
    ref = mx.gather_mm(x, W.swapaxes(-1, -2), rhs_indices=idx, sorted_indices=True).reshape(S, N)
    got = m._gather_mm(x, idx, N, N)
    mx.eval(ref, got)
    assert np.array_equal(_bits(got), _bits(ref))
    # half of fused rows, as for gate_up_proj
    half = N // 2
    ref = mx.gather_mm(x, mx.contiguous(W[:, half:]).swapaxes(-1, -2), rhs_indices=idx, sorted_indices=True).reshape(S, N - half)
    got = m._gather_mm(x, idx, N - half, N, half)
    mx.eval(ref, got)
    assert np.array_equal(_bits(got), _bits(ref))


def _adversarial(R: int, K: int, seed: int = 0) -> np.ndarray:
    """uint16 BF16 rows [R, K] whose products with an all-ones input depend on summation order:
    +2^25 first, then ones that vanish against it (float's ulp at 2^25 is 4), then -2^25. In
    order the result is 0; any other grouping keeps some of the ones. Rows cycle through a
    per-lane pattern (MLX's gemv: lane 0 owns k = 128 j), a per-MMA-step pattern (steps of 8
    along K) and random values. Also exercises escapes (the 2^25 exponent is rare)."""
    big = 2.0**25
    w = np.zeros((R, K), np.float32)
    last = 128 * ((K - 1) // 128)
    for r in range(0, R, 3):
        w[r, 0], w[r, last] = big, -big
        w[r, 128:last:128] = 1.0
    for r in range(1, R, 3):
        w[r, 0], w[r, K - 8] = big, -big
        w[r, 8 : K - 8 : 8] = 1.0
    w[2::3] = np.random.default_rng(seed).standard_normal(w[2::3].shape) * 0.02
    return np.array(mx.array(w).astype(mx.bfloat16).view(mx.uint16))


@pytest.mark.parametrize("N,K", [(96, 704), (4096, 512), (512, 2048), (48, 2816)])
def test_order_sensitive_rows(N, K):
    """R4 on any number of rows against x @ W.T: matvec (1 row), the wide kernel (2..5 rows),
    BF16 rebuild (6..15 rows and split-K shapes) and the R4 GEMM (MLX's plain GEMM shapes),
    on order-sensitive data."""
    w = _adversarial(N, K)
    m = _r4(w)
    W = mx.array(w).view(mx.bfloat16)
    from binade.mlx.r4 import use_mma

    for M in (1, 2, 3, 5, 8, 15, 16, 40):
        x = mx.ones((1, M, K), dtype=mx.bfloat16)
        ref, got = x @ W.T, m._rows(x)
        mx.eval(ref, got)
        assert np.array_equal(_bits(got), _bits(ref)), M
        if use_mma(M, N, K):  # the fused GEMM the runtime uses when a rebuild would not fit
            fused = m._gather_mm(x, mx.zeros((M,), dtype=mx.uint32), N, N)
            mx.eval(fused)
            assert np.array_equal(_bits(fused).reshape(-1), _bits(ref).reshape(-1)), M
    exact = np.array(W.astype(mx.float32)).astype(np.float64).sum(axis=1)
    mlx = np.array((mx.ones((1, K), dtype=mx.bfloat16) @ W.T).astype(mx.float32))[0]
    assert np.any(mlx[0::3] != exact[0::3]) and np.any(mlx[1::3] != exact[1::3])  # rounding depends on order


@metal_only
@pytest.mark.parametrize("K", [704, 2816])
def test_order_sensitive_sorted_gather(K):
    E, N, S = 8, 48, 67
    w = _adversarial(E * N, K).reshape(E, N, K)
    m = _r4(w)
    W = mx.array(w).view(mx.bfloat16)
    rng = np.random.default_rng(K)
    idx = mx.array(np.sort(rng.integers(0, E, size=S)).astype(np.uint32))
    x = mx.ones((S, 1, K), dtype=mx.bfloat16)
    ref = mx.gather_mm(x, W.swapaxes(-1, -2), rhs_indices=idx, sorted_indices=True).reshape(S, N)
    got = m._gather_mm(x, idx, N, N)
    mx.eval(ref, got)
    assert np.array_equal(_bits(got), _bits(ref))


@metal_only
@pytest.mark.parametrize("tile", [(16, 32, 1, 2), (16, 64, 1, 4), (32, 32, 1, 2), (32, 64, 2, 2), (64, 64, 2, 2), (128, 64, 4, 2), (64, 128, 2, 4)])
def test_order_sensitive_gemm_tiles(tile):
    """Every R4 GEMM tile (bm, bn, wm, wn) runs the same MMA steps along K: bit-identical to
    MLX's sorted gather_mm (K with and without a partial last R4 tile) and to its plain GEMM,
    on order-sensitive data."""
    from binade.mlx.r4 import use_mma

    E, N, S = 8, 48, 67
    rng = np.random.default_rng(sum(tile))
    idx = mx.array(np.sort(rng.integers(0, E, size=S)).astype(np.uint32))
    for K in (704, 2816):
        w = _adversarial(E * N, K).reshape(E, N, K)
        m = _r4(w)
        W = mx.array(w).view(mx.bfloat16)
        x = mx.ones((S, 1, K), dtype=mx.bfloat16)
        ref = mx.gather_mm(x, W.swapaxes(-1, -2), rhs_indices=idx, sorted_indices=True).reshape(S, N)
        got = m._gather_mm(x, idx, N, N, tile=tile)
        mx.eval(ref, got)
        assert np.array_equal(_bits(got), _bits(ref)), K
    N, K, M = 4096, 512, 40
    assert use_mma(M, N, K)
    w = _adversarial(N, K)
    m = _r4(w)
    x = mx.ones((M, K), dtype=mx.bfloat16)
    ref = x @ mx.array(w).view(mx.bfloat16).T
    got = m._gather_mm(x, mx.zeros((M,), dtype=mx.uint32), N, N, tile=tile)
    mx.eval(ref, got)
    assert np.array_equal(_bits(got), _bits(ref))


@pytest.mark.parametrize("K", [704, 2816, 520, 96])
def test_order_sensitive_gathers(K):
    """The decode-step expert gather (MLX's gemv_gather on Metal, gather_mv on CUDA)."""
    E, N, topk = 8, 48, 4
    w = _adversarial(E * N, K).reshape(E, N, K)
    m = _r4(w)
    W = mx.array(w).view(mx.bfloat16)
    sel = mx.array(np.array([5, 0, 7, 2], np.uint32))
    ref = mx.gather_mm(mx.ones((1, 1, 1, 1, K), dtype=mx.bfloat16), W.swapaxes(-1, -2), rhs_indices=sel.reshape(1, 1, topk))
    got = m._gather(mx.ones((1, K), dtype=mx.bfloat16), mx.zeros((topk,), dtype=mx.uint32), sel, N, N)
    mx.eval(ref, got)
    assert np.array_equal(_bits(got), _bits(ref.reshape(topk, N)))


@metal_only
def test_two_accumulators_change_the_order(monkeypatch):
    """The TWO_ACCUMULATORS ablation (even and odd K steps in separate sums) is a different
    summation order: the order-sensitive data sees it in the matvec and in the GEMM."""
    from binade.mlx import kernel
    from binade.mlx.r4 import use_mma

    monkeypatch.setattr(kernel, "TWO_ACCUMULATORS", True)
    N, K, M = 4096, 512, 40
    assert use_mma(M, N, K)
    w = _adversarial(N, K)
    m = _r4(w)
    W = mx.array(w).view(mx.bfloat16)
    x = mx.ones((M, K), dtype=mx.bfloat16)
    ref, got = x @ W.T, m._gather_mm(x, mx.zeros((M,), dtype=mx.uint32), N, N)
    ref1, got1 = x[:1] @ W.T, m._matvec(x[:1])
    mx.eval(ref, got, ref1, got1)
    assert not np.array_equal(_bits(got), _bits(ref))
    assert not np.array_equal(_bits(got1).reshape(-1), _bits(ref1).reshape(-1))


@metal_only
def test_order_sensitive_data_catches_a_different_order():
    """K = 520 is not a multiple of MLX's K block (16), so MLX's gather GEMM adds the last,
    partial block first; the R4 GEMM (used only for aligned K) sums in order and differs."""
    E, N, K, S = 4, 48, 520, 16
    w = _adversarial(E * N, K).reshape(E, N, K)
    m = _r4(w)
    W = mx.array(w).view(mx.bfloat16)
    idx = mx.array(np.sort(np.arange(S) % E).astype(np.uint32))
    x = mx.ones((S, 1, K), dtype=mx.bfloat16)
    ref = mx.gather_mm(x, W.swapaxes(-1, -2), rhs_indices=idx, sorted_indices=True).reshape(S, N)
    got = m._gather_mm(x, idx, N, N)
    mx.eval(ref, got)
    assert not np.array_equal(_bits(got), _bits(ref))


@metal_only
@pytest.mark.parametrize("N,K", [(96, 704), (512, 2048), (48, 2816), (300, 260), (1024, 4096), (37, 1032), (13, 2048), (4099, 1536)])
def test_wide_rows_match_gemv_wide(N, K, monkeypatch):
    """2 to 5 rows run the wide kernel (never a rebuild) and match MLX's gemv_wide bit for bit,
    whose grouped sum differs from the per-row gemv order on this data for K >= 2048. N not a
    multiple of the rows per threadgroup (37, 13, 4099) leaves clamped rows that must still
    reach every barrier; K = 1032 and 1536 end in a partial group of tiles."""
    from binade.mlx import r4
    from binade.mlx.r4 import use_wide

    w = _adversarial(N, K)
    m = _r4(w)
    W = mx.array(w).view(mx.bfloat16)
    monkeypatch.setattr(r4._R4, "dense", lambda *a, **k: pytest.fail("the wide path must not rebuild BF16"))
    for M in (2, 3, 4, 5):
        for shape in ((M, K), (1, M, K)):
            assert use_wide(shape, N, K)
            x = mx.ones(shape, dtype=mx.bfloat16)
            ref, got = x @ W.T, m._rows(x)
            mx.eval(ref, got)
            assert np.array_equal(_bits(got), _bits(ref)), (M, shape)
    assert not use_wide((2, 1, K), N, K) and not use_wide((1, K), N, K) and not use_wide((6, K), N, K)
    if K >= 2048:  # from two whole groups of eight tiles the grouped sum differs from the per-row gemv order on this data
        x = mx.ones((3, K), dtype=mx.bfloat16)
        rows = mx.concatenate([x[i : i + 1] @ W.T for i in range(3)])
        mx.eval(rows)
        assert not np.array_equal(_bits(rows), _bits(x @ W.T))


@metal_only
@pytest.mark.parametrize("tm", [2, 4])
@pytest.mark.parametrize("N,K", [(96, 704), (37, 1032), (512, 2048)])
def test_wide_rows_per_lane_variants(N, K, tm):
    """The wide kernel's rows-per-lane variants (one x read feeding tm weight rows) keep every
    row's sum, so they match MLX's gemv_wide too, clamped tail rows included."""
    from binade.mlx.kernel import _kernel_r4_wide
    from binade.mlx.r4 import PREFETCH

    w = _adversarial(N, K)
    m = _r4(w)
    W = mx.array(w).view(mx.bfloat16)
    a = m._a
    bm = 4
    for M in (2, 5):
        x = mx.ones((M, K), dtype=mx.bfloat16)
        (got,) = _kernel_r4_wide(PREFETCH, M, K % 128 != 0, tm)(
            inputs=[x, a["raw"], a["codes"], a["flags"], a["esc"], a["table"], a["row_esc"]],
            template=[("N", N), ("K", K), ("T", m.T), ("BM", bm)],
            grid=(-(-N // (bm * tm)) * bm * 32, 1, 1),
            threadgroup=(bm * 32, 1, 1),
            output_shapes=[(M, N)],
            output_dtypes=[mx.bfloat16],
        )
        ref = x @ W.T
        mx.eval(ref, got)
        assert np.array_equal(_bits(got), _bits(ref)), (M, tm)


def _bias_stress(N: int, K: int, seed: int = 0) -> tuple[np.ndarray, mx.array]:
    """Order- and rounding-sensitive weights [N, K] and BF16 bias [N] exposing both summation
    order and MLX addmm's epilogue rounding: M == 1 rounds acc to BF16 before adding bias
    (gemv_axbpy), while M >= 2 adds bias in float32 before rounding (gemv_wide, steel_matmul)."""
    rng = np.random.default_rng(seed)
    w = _adversarial(N, K, seed=seed)
    w_f = np.array(mx.array(w).view(mx.bfloat16).astype(mx.float32))
    b_f = (rng.standard_normal(N) * 0.5).astype(np.float32)
    # Row 2: cancellation (0.5 + 2^-10) + (-0.5) -> 0.0 at M=1 vs 2^-10 at M>=2
    w_f[2, :] = 0.0
    w_f[2, 0], w_f[2, 1] = 0.5, 2.0**-10
    b_f[2] = -0.5
    # Row 5: tie-to-even (1.0 + 2^-9) + 2^-8 -> 1.0 at M=1 vs 1.0078125 at M>=2
    w_f[5, :] = 0.0
    w_f[5, 0], w_f[5, 1] = 1.0, 2.0**-9
    b_f[5] = 2.0**-8
    w_u16 = np.array(mx.array(w_f).astype(mx.bfloat16).view(mx.uint16))
    b_u16 = np.array(mx.array(b_f).astype(mx.bfloat16).view(mx.uint16))
    # Special BF16 bias values: +0, -0, subnormals, max finite, +/-inf, NaN payloads
    special = np.array([0x0000, 0x8000, 0x0001, 0x8001, 0x7F7F, 0xFF7F, 0x7F80, 0xFF80, 0x7FC0, 0x7FFF], dtype=np.uint16)
    b_u16[8 : 8 + special.size] = special
    return w_u16, mx.array(b_u16).view(mx.bfloat16)


@pytest.mark.parametrize("N,K", [(37, 132), (96, 704), (512, 2048), (4096, 512), (4099, 1536), (48, 2816), (40, 64)])
def test_r4_linear_bias_matches_addmm(N, K, monkeypatch):
    """R4Linear with bias matches mx.addmm(bias, x, W.T) bit for bit across matvec (1 row),
    wide (2..5 rows), rebuild (6..15 rows and split-K) and fused GEMM (use_mma), without
    rebuilding BF16 on any fused Metal path."""
    from binade.mlx import r4
    from binade.mlx.r4 import use_matvec, use_mma, use_wide

    w, bias = _bias_stress(N, K, seed=N + K)
    m = R4Linear(_r4(w)._a, bias=bias)
    W = mx.array(w).view(mx.bfloat16)
    orig_dense = r4._R4.dense

    for M in (1, 2, 3, 5, 8, 16, 40):
        shapes = ((K,), (1, K), (1, 1, K)) if M == 1 else ((M, K), (1, M, K))
        for shape in shapes:
            fused = not r4.CUDA and (
                (M == 1 and use_matvec(N, K))
                or use_wide(shape, N, K)
                or (use_mma(M, N, K) and M <= r4.FUSED_MAX_ROWS)
            )
            if fused:
                monkeypatch.setattr(r4._R4, "dense", lambda *a, **k: pytest.fail(f"fused bias path rebuilt BF16 for {(N, K, shape)}"))
            else:
                monkeypatch.setattr(r4._R4, "dense", orig_dense)
            x = mx.ones(shape, dtype=mx.bfloat16)
            ref, got = mx.addmm(bias, x, W.T), m(x)
            mx.eval(ref, got)
            assert got.shape == ref.shape and got.dtype == ref.dtype
            assert np.array_equal(_bits(got), _bits(ref)), (N, K, shape)
            if M >= 2 and not r4.CUDA:
                # Confirm the stress rows actually catch naive (x @ W.T) + bias rounding. On Metal only:
                # MLX's CUDA addmm gives the bits of the product followed by the add for some shapes
                # (512 x 2048 at 2 rows, 4099 x 1536 at 40, 48 x 2816 at 16 on an RTX PRO 6000)
                naive = (x @ W.T) + bias
                mx.eval(naive)
                assert not np.array_equal(_bits(naive), _bits(ref)), (N, K, shape)

    # Non-BF16 bias falls back cleanly to mx.addmm on rebuilt weights
    monkeypatch.setattr(r4._R4, "dense", orig_dense)
    bias_f32 = bias.astype(mx.float32)
    m_f32 = R4Linear(m._a, bias=bias_f32)
    for M in (1, 3, 16):
        x = mx.ones((1, M, K), dtype=mx.bfloat16)
        ref, got = mx.addmm(bias_f32, x, W.T), m_f32(x)
        mx.eval(ref, got)
        assert got.dtype == ref.dtype and np.array_equal(np.array(got), np.array(ref), equal_nan=True)


@metal_only
@pytest.mark.parametrize("tile", [(16, 32, 1, 2), (32, 64, 2, 2), (64, 64, 2, 2), (64, 128, 2, 4)])
def test_bias_gemm_tiles_match_addmm(tile):
    """R4 GEMM tiles with fused bias match mx.addmm bit for bit."""
    from binade.mlx.r4 import use_mma

    N, K, M = 4096, 512, 40
    assert use_mma(M, N, K)
    w, bias = _bias_stress(N, K, seed=sum(tile))
    m, W = _r4(w), mx.array(w).view(mx.bfloat16)
    x = mx.ones((M, K), dtype=mx.bfloat16)
    ref = mx.addmm(bias, x, W.T)
    got = m._gather_mm(x, mx.zeros((M,), dtype=mx.uint32), N, N, tile=tile, bias=bias)
    mx.eval(ref, got)
    assert np.array_equal(_bits(got), _bits(ref))


@metal_only
@pytest.mark.parametrize("tm", [2, 4])
def test_bias_wide_rows_per_lane_match_addmm(tm):
    """Wide kernel rows-per-lane variants with fused bias match mx.addmm, clamped rows included."""
    from binade.mlx.kernel import _kernel_r4_wide
    from binade.mlx.r4 import PREFETCH

    N, K = 37, 1032
    w, bias = _bias_stress(N, K, seed=N + tm)
    m, W = _r4(w), mx.array(w).view(mx.bfloat16)
    a, bm = m._a, 4
    for M in (2, 5):
        x = mx.ones((M, K), dtype=mx.bfloat16)
        (got,) = _kernel_r4_wide(PREFETCH, M, True, tm, bias=True)(
            inputs=[x, a["raw"], a["codes"], a["flags"], a["esc"], a["table"], a["row_esc"], bias],
            template=[("N", N), ("K", K), ("T", m.T), ("BM", bm)],
            grid=(-(-N // (bm * tm)) * bm * 32, 1, 1),
            threadgroup=(bm * 32, 1, 1),
            output_shapes=[(M, N)],
            output_dtypes=[mx.bfloat16],
        )
        ref = mx.addmm(bias, x, W.T)
        mx.eval(ref, got)
        assert np.array_equal(_bits(got), _bits(ref)), (M, tm)


def test_bias_cuda_path_falls_back_to_addmm(monkeypatch):
    """On CUDA, biased R4Linear falls back to mx.addmm on rebuilt weights."""
    from binade.mlx import r4

    N, K = 64, 256
    w, bias = _bias_stress(N, K, seed=11)
    m, W = R4Linear(_r4(w)._a, bias=bias), mx.array(w).view(mx.bfloat16)
    monkeypatch.setattr(r4, "CUDA", True)
    monkeypatch.setattr(r4, "r4_decode", r4.r4_decode_metal if not r4.ck.available() else r4.ck.r4_decode)
    monkeypatch.setattr(r4.ck, "r4_matvec", lambda *a, **k: pytest.fail("bias-free CUDA matvec must not run"))
    monkeypatch.setattr(r4._R4, "_cuda_fused", lambda *a, **k: pytest.fail("bias-free CUDA GEMM must not run"))
    for M in (1, 3, 16):
        x = mx.ones((1, M, K), dtype=mx.bfloat16)
        ref, got = mx.addmm(bias, x, W.T), m(x)
        mx.eval(ref, got)
        assert np.array_equal(_bits(got), _bits(ref)), M
