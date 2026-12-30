"""Packed mixture-of-experts weights (Gemma 4 layout) for the R4 runtime.

Gemma 4 checkpoints store each layer's experts as experts.gate_up_proj [E, 2n, D] (gate
rows 0..n-1, up rows n..2n-1 of every expert) and experts.down_proj [E, D, n]; mlx-lm's
sanitize splits gate_up_proj into the gate_proj and up_proj of a SwitchGLU. A packed
model keeps both tensors whole: BinadeSwitchGLU holds their file arrays in place of the
SwitchGLU (keys experts.switch_glu.gate_up_proj.* and .down_proj.*), and
R4SwitchGLU runs them.

R4SwitchGLU mirrors SwitchGLU.__call__. Without sorting (fewer than 64 expert slots, so
every decode step) mlx-lm's gather_mm multiplies one input row by one expert per slot,
MLX's gemv_gather; the R4 gather kernel reproduces it bit for bit, gate and up rows in
one launch. With sorting (prompt processing) gather_mm is a GEMM over slots sorted by
expert (gather_mm_rhs); the R4 gather GEMM reproduces it bit for bit, reading R4 directly,
so no BF16 copy of the experts is ever built. K must be a multiple of 64 there (MLX's
tile loop runs a K remainder first otherwise); other K rebuild BF16 experts instead.
"""

from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn

from .slow_linear import _placeholders

ROLES = {"gate_up_proj": "gate_up_proj", "down_proj": "down_proj"}


class BinadeSwitchGLU(nn.Module):
    """File arrays of one layer's experts; runs only after conversion to R4SwitchGLU."""

    def __init__(self, gate_up_spec: dict, down_spec: dict, activation):
        super().__init__()
        self.gate_up_proj = _placeholders(gate_up_spec)
        self.down_proj = _placeholders(down_spec)
        self._activation = activation

    def __call__(self, x, indices):
        raise RuntimeError("packed experts run on the R4 runtime (binade.mlx.r4.load)")


_ROWS = {}


def _rows_of(G: int, k: int) -> mx.array:
    """uint32 [G]: input row g // k of each (token, expert) slot, cached (an evaluated constant
    adds no graph node)."""
    if (G, k) not in _ROWS:
        _ROWS[G, k] = mx.arange(G, dtype=mx.uint32) // k
        mx.eval(_ROWS[G, k])
    return _ROWS[G, k]


class R4SwitchGLU(nn.Module):
    def __init__(self, gate_up, down, activation):
        """gate_up, down: R4 modules (binade.mlx.r4._R4) over [E * 2n, D] and [E * D, n] rows."""
        super().__init__()
        self._gu = gate_up
        self._down = down
        self._activation = activation
        self.E = gate_up._a["shape"][0]
        self.n = gate_up._a["shape"][1] // 2
        self.D = down._a["shape"][1]

    def _dense(self):
        """BF16 gate, up [E, n, D] and down [E, D, n]: the arrays sanitize makes, each decoded
        straight into place (no fused [E, 2n, D] copy to split)."""
        n, E = self.n, self.E
        gate = self._gu.dense(n, 2 * n, 0).reshape(E, n, self.D)
        up = self._gu.dense(n, 2 * n, n).reshape(E, n, self.D)
        return gate, up, self._down.dense()

    def __call__(self, x: mx.array, indices: mx.array) -> mx.array:
        from mlx_lm.models.switch_layers import _gather_sort, _scatter_unsort

        do_sort = indices.size >= 64
        if not do_sort:
            # The decode step: graph nodes cost CPU time per token, which bounds MoE decoding on
            # a fast GPU, so the kernels read indices and inputs as they are, gate and up come
            # back as two arrays, and the row maps are cached constants.
            G, k = indices.size, indices.shape[-1]
            gate, up = self._gu._gather(x, _rows_of(G, k), indices, 2 * self.n, 2 * self.n, split=self.n)
            return self._down._gather(self._activation(up, gate), _rows_of(G, 1), indices, self.D, self.D, shape=(*indices.shape, self.D))
        x = mx.expand_dims(x, (-2, -3))
        x, idx, inv_order = _gather_sort(x, indices)
        from .cuda_kernels import available as cuda

        if not cuda() and self._gu.K % 64 == 0 and self._down.K % 64 == 0:  # the R4 GEMM mirrors MLX's Metal GEMM
            S = idx.size
            h = self._gu._gather_mm(x, idx, 2 * self.n, 2 * self.n)  # [S, 2n]: gate, then up
            h = self._activation(h[:, self.n :], h[:, : self.n])
            y = self._down._gather_mm(h, idx, self.D, self.D).reshape(S, 1, self.D)
            return _scatter_unsort(y, inv_order, indices.shape).squeeze(-2)
        if cuda() and self._gu.K % 64 == 0 and self._down.K % 64 == 0:  # the fused R4 gather GEMM mirrors MLX's CUTLASS grouped GEMM
            from .cuda_kernels import r4_gather_mm

            S = idx.size
            x_up = r4_gather_mm(self._gu._a, x, idx, self.n, 2 * self.n, self.n, self._gu.K)
            x_gate = r4_gather_mm(self._gu._a, x, idx, self.n, 2 * self.n, 0, self._gu.K)
            h = self._activation(x_up, x_gate)
            y = r4_gather_mm(self._down._a, h, idx, self.D, self.D, 0, self._down.K).reshape(S, 1, self.D)
            return _scatter_unsort(y, inv_order, indices.shape).squeeze(-2)
        gate, up, down = self._dense()
        x_up = mx.gather_mm(x, up.swapaxes(-1, -2), rhs_indices=idx, sorted_indices=True)
        x_gate = mx.gather_mm(x, gate.swapaxes(-1, -2), rhs_indices=idx, sorted_indices=True)
        x = mx.gather_mm(self._activation(x_up, x_gate), down.swapaxes(-1, -2), rhs_indices=idx, sorted_indices=True)
        x = _scatter_unsort(x, inv_order, indices.shape)
        y = x.squeeze(-2)
        mx.eval(y)
        return y


class BinadeSwitchLinear(nn.Module):
    """File arrays of one stack of expert matrices (an mlx-lm SwitchLinear, [experts, out, in]);
    runs only after conversion to R4SwitchLinear. transposed: the checkpoint stores the stack as
    [experts, in, out] (Amazon Ergo)."""

    def __init__(self, spec: dict, transposed: bool = False):
        super().__init__()
        self.weight = _placeholders(spec)
        self.transposed = transposed
        self._plan = None

    def __call__(self, x, indices, sorted_indices=False):
        raise RuntimeError("packed experts run on the R4 runtime (binade.mlx.r4.load)")


class R4SwitchLinear(nn.Module):
    """mlx-lm's SwitchLinear over R4 rows: called with the same arguments, it returns the bits
    mx.gather_mm(x, W.swapaxes(-1, -2), rhs_indices=indices) returns on the BF16 stack. Unsorted
    slots (a decode step) run the R4 gather kernel, MLX's gemv_gather; slots sorted by expert
    (prompt processing) run the R4 gather GEMM where it mirrors MLX's (K % 64 == 0), and
    otherwise the BF16 stack is rebuilt for MLX's own."""

    def __init__(self, r4):
        """r4: an R4 module (binade.mlx.r4._R4) over [experts * out, in] rows."""
        super().__init__()
        self._w = r4
        self.E, self.n, self.K = r4._a["shape"]

    def __call__(self, x: mx.array, indices: mx.array, sorted_indices: bool = False) -> mx.array:
        n, G = self.n, indices.size
        if not sorted_indices:
            per = G // (x.size // self.K)  # slots per input row: k for the first product, 1 after it
            return self._w._gather(x, _rows_of(G, per), indices, n, n, shape=(*indices.shape, 1, n))
        from .cuda_kernels import available as cuda

        if self.K % 64 == 0:
            if cuda():
                from .cuda_kernels import r4_gather_mm

                return r4_gather_mm(self._w._a, x, indices, n, n, 0, self.K).reshape(G, 1, n)
            return self._w._gather_mm(x, indices, n, n).reshape(G, 1, n)
        y = mx.gather_mm(x, self._w.dense().swapaxes(-1, -2), rhs_indices=indices, sorted_indices=True)
        mx.eval(y)
        return y


def holders(m: BinadeSwitchGLU):
    """(gate_up, down) objects shaped like packed linear modules, for r4.transcode."""
    return SimpleNamespace(weight=m.gate_up_proj, _plan=None), SimpleNamespace(weight=m.down_proj, _plan=None)
