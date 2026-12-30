#!/usr/bin/env python3
"""The MLX definition of Amazon Ergo (binade.mlx.ergo) against the reference, `ErgoForCausalLM`
in transformers, on random checkpoints in Amazon's layout.

    python scripts/ergo_port_check.py --torch-python <python with torch and a transformers that has Ergo>
        [--tokens 48] [--steps 12] [--out results/Ergo-bf16]

Two checkpoints of a six-layer Ergo (a dense layer, five with experts, one layer of full
attention, a 16-token window; tests/test_ergo.py) with the same values: one in float32, where
both frameworks compute every branch in float32 and differ only by the order of their sums, and
one in BF16, the released precision, where each branch output is rounded to 8 bits and the two
frameworks' rounding differences add up over the layers. transformers loads each through its own
conversion table, so the comparison also covers the checkpoint layout (which matrices are stored
transposed). For each: the hidden state after every layer and the logits of one forward pass
over --tokens tokens (three windows), then --steps decode steps through the cache, both fed the
same tokens. Reports the largest difference relative to the largest value, per layer and for the
logits, and how often the two pick the same token. Writes port_check.json / .md.

A port is not expected to give the reference's bits: the frameworks sum in different orders.
What Binade guarantees is separate: the pack computes exactly what the BF16 checkpoint computes
in the same framework (tests/test_ergo.py).
"""

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]

TORCH = r'''
import json, sys
import numpy as np, torch, transformers
from transformers import ErgoForCausalLM
path, tokens_file, out, steps, dtype = sys.argv[1:6]
tokens = torch.tensor(np.load(tokens_file))[None]
model = ErgoForCausalLM.from_pretrained(path, dtype=getattr(torch, dtype)).eval()
res = {}
chosen = []
hooks = [m.register_forward_hook(lambda m, i, out: chosen.append(out[2].numpy())) for m in model.modules() if type(m).__name__ == "ErgoTopkRouter"]
with torch.no_grad():
    o = model(input_ids=tokens, output_hidden_states=True, use_cache=False)
    res["experts"] = np.sort(np.stack(chosen), axis=-1)  # [layers with experts, tokens, experts per token]
    for h in hooks:
        h.remove()
    res["logits"] = o.logits.float().numpy()
    for i, h in enumerate(o.hidden_states):
        res[f"hidden_{i}"] = h.float().numpy()
    n = tokens.shape[1] - int(steps)
    o = model(input_ids=tokens[:, :n], use_cache=True)
    step = [o.logits[:, -1].float().numpy()]
    cache = o.cache
    for t in range(n, tokens.shape[1]):
        o = model(input_ids=tokens[:, t : t + 1], cache=cache, use_cache=True)
        cache = o.cache
        step.append(o.logits[:, -1].float().numpy())
    res["steps"] = np.stack(step)
np.savez(out, **res)
print(json.dumps({"torch": torch.__version__, "transformers": transformers.__version__, "hidden_states": len(o.hidden_states or ()) or sum(k.startswith("hidden_") for k in res),
                  "parameter_dtypes": sorted({str(p.dtype) for p in model.parameters()})}))
'''


def mlx_run(path: Path, tokens: np.ndarray, steps: int, ref) -> dict:
    """The MLX model's outputs, named as the reference's. hidden_i: the stream after layer
    i - 1 (0: the embeddings; the last one after the final norm, as transformers reports it).
    alone_i: layer i - 1 run on the reference's own input to that layer, so a difference there
    is that layer's alone. experts / experts_alone: the experts each router chose, sorted."""
    import mlx.core as mx
    from mlx_lm.models.cache import make_prompt_cache
    from mlx_lm.utils import load_model

    from binade.mlx import ergo
    from binade.mlx.loader import model_classes

    model = load_model(path, get_model_classes=model_classes(None, []))[0]
    x = mx.array(tokens[None])
    chosen = []
    route = ergo.Router.__call__

    def recording(self, h):
        indices, weights = route(self, h)
        chosen.append(np.sort(np.array(indices).reshape(-1, indices.shape[-1]), axis=-1))
        return indices, weights

    ergo.Router.__call__ = recording
    try:
        res = {"logits": np.array(model(x))}
        res["experts"] = np.stack(chosen)
        chosen.clear()
        n = len(model.layers)
        h = model.model.embed_tokens(x).astype(mx.float32)
        masks = model.model._make_masks(h, [None] * n)
        hidden, alone = [h], []
        for i, (layer, mask) in enumerate(zip(model.layers, masks)):
            hidden.append(layer(hidden[-1], mask, None))
            alone.append(layer(mx.array(ref[f"hidden_{i}"]), mask, None))
        mx.eval(hidden, alone)
        res["experts_alone"] = np.stack(chosen[1::2])  # each layer with experts ran twice: on its own stream, then on the reference's
    finally:
        ergo.Router.__call__ = route
    hidden[-1], alone[-1] = model.model.norm(hidden[-1]), model.model.norm(alone[-1])
    for i, h in enumerate(hidden):
        res[f"hidden_{i}"] = np.array(h)
    for i, h in enumerate(alone, 1):
        res[f"alone_{i}"] = np.array(h)
    n = tokens.size - steps
    cache = make_prompt_cache(model)
    step = [np.array(model(x[:, :n], cache=cache)[:, -1])]
    for t in range(n, tokens.size):
        step.append(np.array(model(x[:, t : t + 1], cache=cache)[:, -1]))
    res["steps"] = np.stack(step)
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--torch-python", required=True)
    ap.add_argument("--tokens", type=int, default=48)
    ap.add_argument("--steps", type=int, default=12)
    ap.add_argument("--out", type=Path, default=REPO / "results" / "Ergo-bf16")
    args = ap.parse_args()
    sys.path.insert(0, str(REPO / "tests"))
    import mlx.core as mx
    from test_ergo import CONFIG, ergo_checkpoint

    tokens = np.random.default_rng(11).integers(3, CONFIG["vocab_size"], size=args.tokens).astype(np.int64)
    report = {"config": CONFIG, "tokens": args.tokens, "steps": args.steps, "variants": {}}
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        np.save(tmp / "tokens.npy", tokens)
        bf16 = ergo_checkpoint(CONFIG)
        for dtype in ("float32", "bfloat16"):
            d = tmp / dtype
            d.mkdir()
            # the float32 checkpoint holds the BF16 one's values, so the two variants differ in arithmetic only
            w = bf16 if dtype == "bfloat16" else {k: v.astype(mx.float32) for k, v in bf16.items()}
            mx.save_safetensors(str(d / "model.safetensors"), w)
            (d / "config.json").write_text(json.dumps({**CONFIG, "torch_dtype": dtype}))
            r = subprocess.run([args.torch_python, "-c", TORCH, str(d), str(tmp / "tokens.npy"), str(tmp / f"{dtype}.npz"), str(args.steps), dtype], capture_output=True, text=True)
            if r.returncode:
                raise SystemExit(f"the transformers run failed:\n{r.stderr[-6000:]}")
            info = json.loads(r.stdout.strip().splitlines()[-1])
            ref = np.load(tmp / f"{dtype}.npz")
            got = mlx_run(d, tokens, args.steps, ref)

            def rel(key, other=None, rows=None):
                a, b = ref[key], got[other or key]
                assert a.shape == b.shape, (key, a.shape, b.shape)
                if rows is not None:
                    a, b = a[0][rows], b[0][rows]
                return float(np.abs(a - b).max() / np.abs(a).max()) if a.size else 0.0

            n, dense = CONFIG["num_hidden_layers"], CONFIG["num_dense_blocks"]
            layers = [rel(f"hidden_{i}") for i in range(n + 1)]
            # one layer at a time, both given the reference's input to that layer
            same = [np.ones(args.tokens, bool)] * dense + [np.all(a == b, axis=-1) for a, b in zip(ref["experts"], got["experts_alone"])]
            report["variants"][dtype] = {
                **info,
                "hidden_max_relative_difference": layers,
                "layer_alone_max_relative_difference": [rel(f"hidden_{i}", f"alone_{i}") for i in range(1, n + 1)],
                "layer_alone_same_experts": [float(s.mean()) for s in same],
                "layer_alone_max_relative_difference_same_experts": [rel(f"hidden_{i}", f"alone_{i}", same[i - 1]) for i in range(1, n + 1)],
                "same_experts_end_to_end": float(np.mean(np.all(ref["experts"] == got["experts"], axis=-1))),
                "logits_max_relative_difference": rel("logits"),
                "logits_same_argmax": float(np.mean(ref["logits"].argmax(-1) == got["logits"].argmax(-1))),
                "steps_max_relative_difference": rel("steps"),
                "steps_same_argmax": float(np.mean(ref["steps"].argmax(-1) == got["steps"].argmax(-1))),
                "logits_correlation": float(np.corrcoef(ref["logits"].ravel(), got["logits"].ravel())[0, 1]),
            }
            print(dtype, json.dumps(report["variants"][dtype]), flush=True)
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True).stdout.strip()
    report["git"] = commit
    report["mlx"] = mx.__version__
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "port_check.json").write_text(json.dumps(report, indent=1) + "\n")
    f32, b16 = report["variants"]["float32"], report["variants"]["bfloat16"]
    lines = [
        "# Ergo in MLX against transformers' ErgoForCausalLM",
        "",
        f"`scripts/ergo_port_check.py` @ `{commit[:7]}`: `binade.mlx.ergo` (MLX {mx.__version__}) against `ErgoForCausalLM` (transformers {f32['transformers']}, PyTorch {f32['torch']}, CPU) "
        f"on a random six-layer Ergo in Amazon's checkpoint layout, loaded by transformers through its own conversion table. One forward pass over {args.tokens} tokens "
        f"(the window is {CONFIG['local_attention_window']}), then {args.steps} decode steps through the cache on the same tokens. Differences are the largest absolute difference over the largest absolute value.",
        "",
        "| checkpoint | each layer alone, on the reference's input: tokens routed to the same experts | each layer alone: largest difference where the experts are the same | end to end: hidden state after any layer | end to end: tokens routed to the same experts | logits | logits, same top token | decode steps | decode steps, same top token | correlation of logits |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for name, v in (("float32", f32), ("BF16", b16)):
        lines.append(f"| {name} | {min(v['layer_alone_same_experts']):.1%} | {max(v['layer_alone_max_relative_difference_same_experts']):.1e} | {max(v['hidden_max_relative_difference']):.1e} | "
                     f"{v['same_experts_end_to_end']:.1%} | {v['logits_max_relative_difference']:.1e} | {v['logits_same_argmax']:.1%} | "
                     f"{v['steps_max_relative_difference']:.1e} | {v['steps_same_argmax']:.1%} | {v['logits_correlation']:.6f} |")
    lines += [
        "",
        "In float32 the two frameworks compute the same function up to the order of their sums. In BF16 every branch output is rounded to 8 bits of mantissa "
        "(a relative step of 0.4%), the frameworks round at slightly different values, and a router whose scores are nearly tied can then pick a different expert for a token: "
        "the differences between the frameworks are that rounding where the experts are the same, and whole experts where they are not. Random weights have no trained margins, "
        "so they show this at its largest.",
        "",
    ]
    (args.out / "port_check.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
