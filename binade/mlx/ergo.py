"""Amazon Ergo for MLX: the model definition mlx-lm does not have (model_type "ergo").

A port of `ErgoForCausalLM` in transformers (models/ergo/modeling_ergo.py), computation by
computation, so that the stock BF16 checkpoint and its Binade pack both load and run in MLX:

- The residual stream is float32. Each branch (attention, MLP or experts) takes the normed
  stream rounded to the branch dtype (BF16 in the released checkpoints), and its output goes
  back to float32 for the norm that follows.
- Every norm computes in float32. A learned gate per hidden dimension mixes each branch into
  the stream (ResidualGate).
- Attention: one projection for queries, keys and values, RMS norms on queries and keys.
  Every `global_attention_every_n_layers`-th layer attends to the whole context and uses no
  positions; the others attend to the last `local_attention_window` tokens with rotary
  positions whose angles are computed in float64 (float32 angles lose their phase at the
  positions a 1M-token context reaches).
- Layers past the first `num_dense_blocks` are mixtures of experts: a sigmoid router picks
  `num_experts_per_tok` experts, each expert is up -> relu^2 -> down followed by its own RMS
  norm, and one shared expert runs on every token.
- The router's and the head's products round their operands to the branch dtype and
  accumulate in float32.

The checkpoint uses its training framework's names and stores some matrices as
[in_features, out_features]: `sanitize` maps the names (the table in transformers'
conversion_mapping.py) and lays every matrix out as [out, in], the layout MLX's kernels and the
R4 kernels read. A Binade pack keeps the stored layout on disk, since it must give the original
file back; its matrices are transposed when they are transcoded to R4 (the `stored_transposed`
modules below, binade.mlx.r4.transcode).
"""

import re
from dataclasses import dataclass

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_lm.models.base import BaseModelArgs, create_attention_mask, scaled_dot_product_attention
from mlx_lm.models.cache import KVCache, RotatingKVCache
from mlx_lm.models.switch_layers import SwitchLinear, _gather_sort, _scatter_unsort

PACKED_PARTS = ("raw", "table", "meta", "idx", "esc", "bits", "roff")

# checkpoint name -> module path, in order (transformers conversion_mapping.py, "ergo")
RENAMES = [
    (r"^tok_embeddings\.", "model.embed_tokens."),
    (r"^norm\.", "model.norm."),
    (r"^output\.", "lm_head."),
    (r"^layers\.", "model.layers."),
    (r"\.attention_norm\.", ".input_layernorm."),
    (r"\.post_attention_norm\.", ".post_attention_layernorm."),
    (r"\.ffn_norm\.", ".pre_feedforward_layernorm."),
    (r"\.post_ffn_norm\.", ".post_feedforward_layernorm."),
    (r"\.post_attention_residual\.scale", ".attention_residual_gate.weight"),
    (r"\.post_ffn_residual\.scale", ".feedforward_residual_gate.weight"),
    (r"\.attention\.wqkv\.", ".self_attn.qkv_proj."),
    (r"\.attention\.wo\.", ".self_attn.o_proj."),
    (r"\.attention\.q_norm\.", ".self_attn.q_norm."),
    (r"\.attention\.k_norm\.", ".self_attn.k_norm."),
    (r"\.feed_forward\.up\.", ".mlp.up_proj."),
    (r"\.feed_forward\.down\.", ".mlp.down_proj."),
    (r"\.feed_forward\.gate_kernel", ".mlp.gate.weight"),
    (r"\.feed_forward\.router_bias", ".mlp.gate.e_score_correction_bias"),
    (r"\.feed_forward\.shared_up_proj", ".mlp.shared_experts.up_proj.weight"),
    (r"\.feed_forward\.shared_down_proj", ".mlp.shared_experts.down_proj.weight"),
    (r"\.feed_forward\.shared_expert_output_norm\.scale", ".mlp.shared_experts.norm.weight"),
    (r"\.feed_forward\.up_proj", ".mlp.experts.up_proj.weight"),
    (r"\.feed_forward\.down_proj", ".mlp.experts.down_proj.weight"),
    (r"\.feed_forward\.expert_output_norm\.scale", ".mlp.experts.post_expert_norm.weight"),
]
RENAMES = [(re.compile(a), b) for a, b in RENAMES]
# stored as [.., in_features, out_features]
TRANSPOSED = re.compile(r"\.mlp\.(gate|shared_experts\.(up|down)_proj|experts\.(up|down)_proj)\.weight$")


@dataclass
class ModelArgs(BaseModelArgs):
    model_type: str = "ergo"
    vocab_size: int = 262144
    hidden_size: int = 8192
    num_hidden_layers: int = 64
    num_attention_heads: int = 64
    num_key_value_heads: int = 8
    first_dense_intermediate_size: int = 32768
    num_dense_blocks: int = 1
    moe_intermediate_size: int = 4096
    shared_intermediate_size: int = 8192
    num_experts: int = 256
    num_experts_per_tok: int = 8
    moe_routed_scaling_factor: float = 8**0.5
    moe_routing_method: str = "sigmoid_topk"
    moe_expert_output_rms_norm: bool = True
    moe_latent_size: int = 0
    rms_norm_eps: float = 1e-12
    rope_theta: float = 1_000_000.0
    local_attention_window: int = 512
    global_attention_every_n_layers: int = 4
    global_attention_scale: float | None = None
    layer_types: list | None = None
    mlp_layer_types: list | None = None

    def __post_init__(self):
        if self.moe_routing_method != "sigmoid_topk" or not self.moe_expert_output_rms_norm or self.moe_latent_size:
            raise NotImplementedError("this Ergo port covers sigmoid top-k routing, expert output norms and no latent experts")
        n, every = self.num_hidden_layers, self.global_attention_every_n_layers
        if self.layer_types is None:
            self.layer_types = ["sliding_attention" if (i + 1) % every else "full_attention" for i in range(n)]
        if self.mlp_layer_types is None:
            self.mlp_layer_types = ["dense" if i < self.num_dense_blocks else "sparse" for i in range(n)]


def relu2(x: mx.array) -> mx.array:
    return mx.square(mx.maximum(x, 0))


class RMSNorm(nn.Module):
    """x / sqrt(mean(x^2) + eps) * weight, in float32; the result takes the input's dtype."""

    def __init__(self, dims: int, eps: float):
        super().__init__()
        self.weight = mx.ones((dims,))
        self.eps = eps

    def __call__(self, x: mx.array) -> mx.array:
        return mx.fast.rms_norm(x.astype(mx.float32), self.weight, self.eps).astype(x.dtype)


class StoredTransposedLinear(nn.Linear):
    """nn.Linear whose checkpoint tensor is [in_features, out_features]."""

    stored_transposed = True


class StoredTransposedSwitchLinear(SwitchLinear):
    """One matrix per expert, [experts, out, in] here and [experts, in, out] in the checkpoint.

    in_pieces: the stack held as consecutive pieces of a few experts each in place of one array.
    On MLX's CUDA backend the product sorted by expert (gather_mm with sorted_indices, what a
    prompt runs) faults with an illegal memory access on a BF16 stack of Ergo's size: one stack
    is 16 GiB, and of its matrices a stack of 63 (4.2 GB) faults where 33 (2.2 GB) run; the
    product for unsorted slots runs on the whole stack. A BF16 reference of Ergo therefore
    holds its stacks in pieces and gives each piece the slots of its experts: the same kernels
    on the same matrices, each run of slots as it would be in the whole stack."""

    stored_transposed = True

    def in_pieces(self, pieces: list) -> None:
        """pieces: arrays [experts in the piece, out, in], the same number of experts in each
        but the last, in the stack's order."""
        if "bias" in self:
            raise NotImplementedError("a stack with a bias in pieces")
        self.pop("weight", None)
        self.pieces = list(pieces)

    def __call__(self, x: mx.array, indices: mx.array, sorted_indices: bool = False) -> mx.array:
        if "pieces" not in self:
            return super().__call__(x, indices, sorted_indices)
        per = self.pieces[0].shape[0]
        idx = np.array(indices).reshape(-1)  # the slots are dealt to the pieces on the host
        K = x.shape[-1]
        rows = mx.broadcast_to(x, (*indices.shape, 1, K)).reshape(-1, 1, K)  # one row per slot
        piece = idx // per
        outs, slots = [], []
        for g in np.unique(piece):
            sel = np.flatnonzero(piece == g)
            # sorted by expert, a piece's slots are consecutive
            xg = rows[int(sel[0]) : int(sel[-1]) + 1] if sorted_indices else rows[mx.array(sel)]
            local = mx.array((idx[sel] - g * per).astype(np.uint32))
            outs.append(mx.gather_mm(xg, self.pieces[int(g)].swapaxes(-1, -2), rhs_indices=local, sorted_indices=sorted_indices))
            slots.append(sel)
        y = mx.concatenate(outs) if len(outs) > 1 else outs[0]
        if not sorted_indices:
            y = y[mx.array(np.argsort(np.concatenate(slots), kind="stable"))]
        return y.reshape(*indices.shape, 1, y.shape[-1])


class FP32OutLinear(nn.Module):
    """x @ W.T with both operands rounded to the checkpoint's dtype and the sum kept in float32
    (the vocabulary logits). The weight is held as float32 so that no step converts it."""

    packed_as = "dense"  # a packed weight is decoded once at load (binade.mlx.r4.convert)

    def __init__(self, input_dims: int, output_dims: int, operand_dtype=mx.bfloat16):
        super().__init__()
        self.weight = mx.zeros((output_dims, input_dims))
        self._operand = operand_dtype

    def __call__(self, x: mx.array) -> mx.array:
        return x.astype(self._operand).astype(mx.float32) @ self.weight.T

    def with_weight(self, w: mx.array):
        """This module holding the decoded checkpoint weight (BF16, [out, in])."""
        self.weight = w.astype(mx.float32)
        mx.eval(self.weight)
        return self


def _inv_freq(dims: int, theta: float) -> np.ndarray:
    """The rotary frequencies as the reference holds them: computed in float32."""
    return (np.float32(1.0) / (np.float32(theta) ** (np.arange(0, dims, 2, dtype=np.float32) / np.float32(dims)))).astype(np.float64)


def rope_tables(offset: int, n: int, dims: int, theta: float) -> tuple[mx.array, mx.array]:
    """cos and sin [n, dims] for positions offset .. offset + n - 1: angles in float64 on the
    host, each frequency twice in a row (pairs of neighbouring dimensions rotate together)."""
    angles = np.arange(offset, offset + n, dtype=np.float64)[:, None] * _inv_freq(dims, theta)[None, :]
    angles = np.repeat(angles, 2, axis=-1)
    return mx.array(np.cos(angles).astype(np.float32)), mx.array(np.sin(angles).astype(np.float32))


def apply_rope(x: mx.array, cos: mx.array, sin: mx.array) -> mx.array:
    """Rotate pairs (x[2i], x[2i+1]) of [batch, heads, n, dims] in float32; back to x's dtype."""
    f = x.astype(mx.float32)
    rot = mx.stack([-f[..., 1::2], f[..., ::2]], axis=-1).flatten(-2)
    return (f * cos + rot * sin).astype(x.dtype)


class Attention(nn.Module):
    def __init__(self, args: ModelArgs, layer_idx: int):
        super().__init__()
        dim = args.hidden_size
        self.n_heads = args.num_attention_heads
        self.n_kv_heads = args.num_key_value_heads
        self.head_dim = dim // self.n_heads
        self.scale = self.head_dim**-0.5
        self.is_sliding = args.layer_types[layer_idx] == "sliding_attention"
        self.rope_theta = args.rope_theta
        self.qk_scale = None if self.is_sliding or args.global_attention_scale is None else args.global_attention_scale**0.5
        self.qkv_proj = nn.Linear(dim, (self.n_heads + 2 * self.n_kv_heads) * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.n_heads * self.head_dim, dim, bias=False)
        self.q_norm = RMSNorm(self.head_dim, args.rms_norm_eps)
        self.k_norm = RMSNorm(self.head_dim, args.rms_norm_eps)

    def __call__(self, x: mx.array, mask=None, cache=None) -> mx.array:
        B, L, _ = x.shape
        H, KV = self.n_heads, self.n_kv_heads
        qkv = self.qkv_proj(x).reshape(B, L, H + 2 * KV, self.head_dim)
        queries = self.q_norm(qkv[:, :, :H]).transpose(0, 2, 1, 3)
        keys = self.k_norm(qkv[:, :, H : H + KV]).transpose(0, 2, 1, 3)
        values = qkv[:, :, H + KV :].transpose(0, 2, 1, 3)
        if self.is_sliding:
            cos, sin = rope_tables(cache.offset if cache is not None else 0, L, self.head_dim, self.rope_theta)
            queries, keys = apply_rope(queries, cos, sin), apply_rope(keys, cos, sin)
        if self.qk_scale is not None:
            s = mx.array(self.qk_scale, dtype=queries.dtype)  # rounded to the branch dtype first
            queries, keys = queries * s, keys * s
        if cache is not None:
            keys, values = cache.update_and_fetch(keys, values)
        out = scaled_dot_product_attention(queries, keys, values, cache=cache, scale=self.scale, mask=mask)
        return self.o_proj(out.transpose(0, 2, 1, 3).reshape(B, L, -1))


class MLP(nn.Module):
    """The MLP of the leading layers, which have no experts."""

    def __init__(self, args: ModelArgs):
        super().__init__()
        self.up_proj = nn.Linear(args.hidden_size, args.first_dense_intermediate_size, bias=False)
        self.down_proj = nn.Linear(args.first_dense_intermediate_size, args.hidden_size, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        return self.down_proj(relu2(self.up_proj(x)))


class SharedExpert(nn.Module):
    """The expert every token goes through: an MLP followed by an RMS norm."""

    def __init__(self, args: ModelArgs):
        super().__init__()
        self.up_proj = StoredTransposedLinear(args.hidden_size, args.shared_intermediate_size, bias=False)
        self.down_proj = StoredTransposedLinear(args.shared_intermediate_size, args.hidden_size, bias=False)
        self.norm = RMSNorm(args.hidden_size, args.rms_norm_eps)

    def __call__(self, x: mx.array) -> mx.array:
        return self.norm(self.down_proj(relu2(self.up_proj(x))))


class ExpertNorm(nn.Module):
    """RMS norm with one weight vector per expert."""

    def __init__(self, args: ModelArgs):
        super().__init__()
        self.weight = mx.ones((args.num_experts, args.hidden_size))
        self.eps = args.rms_norm_eps

    def __call__(self, x: mx.array, indices: mx.array) -> mx.array:
        f = x.astype(mx.float32)
        f = f * mx.rsqrt(mx.mean(mx.square(f), axis=-1, keepdims=True) + self.eps)
        return (f * self.weight[indices]).astype(x.dtype)


class Experts(nn.Module):
    """The routed experts. The products are mlx-lm's SwitchLinear, called as its SwitchGLU calls
    them (sorted by expert from 64 slots up), so they run the MLX kernels the R4 kernels mirror."""

    def __init__(self, args: ModelArgs):
        super().__init__()
        D, n, E = args.hidden_size, args.moe_intermediate_size, args.num_experts
        self.up_proj = StoredTransposedSwitchLinear(D, n, E, bias=False)
        self.down_proj = StoredTransposedSwitchLinear(n, D, E, bias=False)
        self.post_expert_norm = ExpertNorm(args)

    def __call__(self, x: mx.array, indices: mx.array, weights: mx.array) -> mx.array:
        """x [batch, tokens, hidden]; indices, weights [batch, tokens, experts per token]."""
        h = mx.expand_dims(x, (-2, -3))
        do_sort = indices.size >= 64
        idx, inv_order = indices, None
        if do_sort:
            h, idx, inv_order = _gather_sort(h, indices)
        h = relu2(self.up_proj(h, idx, sorted_indices=do_sort))
        y = self.down_proj(h, idx, sorted_indices=do_sort)
        if do_sort:
            y = _scatter_unsort(y, inv_order, indices.shape)
        y = self.post_expert_norm(y.squeeze(-2), indices)  # [batch, tokens, experts per token, hidden]
        return (y.astype(mx.float32) * weights[..., None]).sum(axis=-2).astype(x.dtype)


class Router(nn.Module):
    """Sigmoid scores from a float32 sum over operands of the branch dtype; the top k by score
    plus a per-expert bias, their scores normalized to sum to `moe_routed_scaling_factor`."""

    def __init__(self, args: ModelArgs):
        super().__init__()
        self.weight = mx.zeros((args.num_experts, args.hidden_size))
        self.e_score_correction_bias = mx.zeros((args.num_experts,))
        self.top_k = args.num_experts_per_tok
        self.factor = args.moe_routed_scaling_factor

    def __call__(self, x: mx.array) -> tuple[mx.array, mx.array]:
        scores = mx.sigmoid(x.astype(mx.float32) @ self.weight.T)
        k = self.top_k
        indices = mx.argpartition(-(scores + self.e_score_correction_bias), kth=k - 1, axis=-1)[..., :k]
        weights = mx.take_along_axis(scores, indices, axis=-1)
        weights = weights / (weights.sum(axis=-1, keepdims=True) + 1e-20) * self.factor
        return indices, weights.astype(x.dtype).astype(mx.float32)


class MoE(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.experts = Experts(args)
        self.gate = Router(args)
        self.shared_experts = SharedExpert(args)

    def __call__(self, x: mx.array) -> mx.array:
        indices, weights = self.gate(x)
        return self.experts(x, indices, weights) + self.shared_experts(x)


class ResidualGate(nn.Module):
    """Adds a branch's output to the residual stream, mixing them with a learned weight per
    hidden dimension."""

    def __init__(self, dims: int):
        super().__init__()
        self.weight = mx.zeros((dims,))

    def __call__(self, x: mx.array, residual: mx.array) -> mx.array:
        w = self.weight
        branch = mx.sigmoid(w)
        keep = mx.sqrt(1.0 + branch) * mx.exp(-0.5 * nn.softplus(w))
        return branch * x + keep * residual


class DecoderLayer(nn.Module):
    def __init__(self, args: ModelArgs, layer_idx: int):
        super().__init__()
        self.layer_type = args.layer_types[layer_idx]
        self.self_attn = Attention(args, layer_idx)
        self.mlp = MLP(args) if args.mlp_layer_types[layer_idx] == "dense" else MoE(args)
        dim, eps = args.hidden_size, args.rms_norm_eps
        self.input_layernorm = RMSNorm(dim, eps)
        self.post_attention_layernorm = RMSNorm(dim, eps)
        self.pre_feedforward_layernorm = RMSNorm(dim, eps)
        self.post_feedforward_layernorm = RMSNorm(dim, eps)
        self.attention_residual_gate = ResidualGate(dim)
        self.feedforward_residual_gate = ResidualGate(dim)
        self._branch = mx.bfloat16

    def __call__(self, h: mx.array, mask=None, cache=None) -> mx.array:
        branch = self._branch
        x = self.self_attn(self.input_layernorm(h).astype(branch), mask, cache)
        h = self.attention_residual_gate(self.post_attention_layernorm(x.astype(mx.float32)), h)
        x = self.mlp(self.pre_feedforward_layernorm(h).astype(branch))
        return self.feedforward_residual_gate(self.post_feedforward_layernorm(x.astype(mx.float32)), h)


class ErgoModel(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.window_size = args.local_attention_window
        self.embed_tokens = nn.Embedding(args.vocab_size, args.hidden_size)
        self.layers = [DecoderLayer(args, i) for i in range(args.num_hidden_layers)]
        self.norm = RMSNorm(args.hidden_size, args.rms_norm_eps)

    def _make_masks(self, h, cache):
        mask, masks = {}, []
        for layer, c in zip(self.layers, cache):
            if layer.layer_type not in mask:
                window = self.window_size if layer.layer_type == "sliding_attention" else None
                mask[layer.layer_type] = create_attention_mask(h, c, window_size=window)
            masks.append(mask[layer.layer_type])
        return masks

    def __call__(self, inputs: mx.array, cache=None, input_embeddings: mx.array | None = None) -> mx.array:
        h = input_embeddings if input_embeddings is not None else self.embed_tokens(inputs)
        h = h.astype(mx.float32)
        if cache is None:
            cache = [None] * len(self.layers)
        for layer, c, mask in zip(self.layers, cache, self._make_masks(h, cache)):
            h = layer(h, mask, c)
        return self.norm(h)


class Model(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.args = args
        self.model_type = args.model_type
        self.model = ErgoModel(args)
        self.lm_head = FP32OutLinear(args.hidden_size, args.vocab_size)

    def __call__(self, inputs: mx.array, cache=None, input_embeddings: mx.array | None = None) -> mx.array:
        return self.lm_head(self.model(inputs, cache, input_embeddings))

    def sanitize(self, weights: dict) -> dict:
        out = {}
        for k, v in weights.items():
            part = ""
            base, _, last = k.rpartition(".")
            if last in PACKED_PARTS:  # one array of a packed weight: it keeps the stored layout
                k, part = base, "." + last
            for pattern, to in RENAMES:
                k = pattern.sub(to, k)
            if not part:
                if TRANSPOSED.search(k):
                    v = mx.contiguous(v.swapaxes(-1, -2))
                if k == "lm_head.weight" or k.endswith(".mlp.gate.weight"):
                    self._set_branch(v.dtype)
                    v = v.astype(mx.float32)
            elif k == "lm_head.weight":
                self._set_branch(mx.bfloat16)
            out[k + part] = v
        return out

    def _set_branch(self, dtype) -> None:
        """The branch dtype is the checkpoint's: BF16, or float32 for a float32 checkpoint."""
        self.lm_head._operand = dtype
        for layer in self.model.layers:
            layer._branch = dtype

    @property
    def layers(self):
        return self.model.layers

    def make_cache(self):
        window = self.args.local_attention_window
        return [KVCache() if t == "full_attention" else RotatingKVCache(max_size=window, keep=0) for t in self.args.layer_types]
