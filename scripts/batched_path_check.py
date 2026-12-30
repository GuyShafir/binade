#!/usr/bin/env python3
"""Whether mlx-lm's batched path gives the bits of its one-at-a-time path. mlx-lm's server sends
a request without a seed through its batch generator, whose caches (BatchKVCache) give attention
a mask array for every pass, a single token's too; a request with a seed, a speculative one and
every request of a server in stages (binade serve --stages) are served one at a time, on caches
that give a single token no mask. The same tokens run here under each cache.

    python scripts/batched_path_check.py <packed dir | cached-hf-repo-id> [--reference] [--mlx-attention]
        [--tokenizer DIR] [--window-tokens 256] [--steps 32] [--out DIR] [--name batched_path]

A window of WikiText-2: the prompt in two passes (all but its last token, then the last, as
mlx-lm's generators run it), then single tokens of the text through the cache. Three caches: the
one-at-a-time cache (twice, to tell a difference between paths from one between runs), the batch
generator's cache for one request, and that cache made to give the one-at-a-time masks. Counted
are the passes whose logits are not the one-at-a-time cache's bits, and those whose top token is
another. Then the one operation alone: mx.fast.scaled_dot_product_attention on one query, with
no mask and with a mask array that hides nothing, each against the product in float64.
--reference runs the stock BF16 checkpoint instead of the pack; --mlx-attention sets
MLX_CUDA_USE_CUDNN_SDPA=0 before MLX is loaded. Writes <name>.json / <name>.md.
"""

import argparse
import json
import os
import subprocess
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
DATASET = ("Salesforce/wikitext", "wikitext-2-raw-v1/test-00000-of-00001.parquet")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model")
    ap.add_argument("--reference", action="store_true")
    ap.add_argument("--mlx-attention", action="store_true", help="MLX_CUDA_USE_CUDNN_SDPA=0: MLX's own attention kernels on CUDA in place of cuDNN's")
    ap.add_argument("--tokenizer", help="directory or cached repo id with the tokenizer, when the model's directory has none")
    ap.add_argument("--window-tokens", type=int, default=256)
    ap.add_argument("--steps", type=int, default=32)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--name", default="batched_path")
    args = ap.parse_args()
    if args.mlx_attention:
        os.environ["MLX_CUDA_USE_CUDNN_SDPA"] = "0"
    import mlx.core as mx
    import mlx_lm
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    from mlx_lm.generate import _make_cache
    from mlx_lm.models.cache import BatchKVCache, make_prompt_cache
    from mlx_lm.utils import load_tokenizer

    from binade import st

    path = st.resolve(args.model)
    source = st.provenance(path)
    L, S = args.window_tokens, args.steps
    tok = load_tokenizer(st.resolve(args.tokenizer) if args.tokenizer else path)
    text = "".join(pq.read_table(hf_hub_download(DATASET[0], DATASET[1], repo_type="dataset")).column("text").to_pylist())
    bos = [tok.bos_token_id] if tok.bos_token_id is not None else []
    tokens = np.array(bos + tok.encode(text[:40_000], add_special_tokens=False)[: L + S - len(bos)], np.int32)
    if args.reference:
        from binade.mlx.loader import load_reference

        model = load_reference(path)[0]
    else:
        from binade.mlx.r4 import load

        model = load(path)[0]

    def one_at_a_time():
        return make_prompt_cache(model)

    def batched():  # what mlx-lm's batch generator holds for one request (no padding)
        return _make_cache(model, [0], None)

    def batched_scalar_masks():
        cache = batched()
        for c in cache:
            if isinstance(c, BatchKVCache):
                c.make_mask = lambda N, return_array=False, window_size=None: None if N == 1 else "causal"
        return cache

    def run(make) -> list:
        """The logits of the last position of each pass: the prompt's last token, then each step."""
        cache, outs = make(), []
        model(mx.array(tokens[None, : L - 1]), cache=cache)
        mx.eval([c.state for c in cache])
        for i in range(S + 1):
            out = model(mx.array(tokens[None, L - 1 + i : L + i]), cache=cache)[:, -1, :].astype(mx.float32)  # BF16 to float32 is exact
            mx.eval(out)
            outs.append(np.asarray(out)[0])
        return outs

    ref = run(one_at_a_time)
    rows = []
    for name, make in (("the one-at-a-time cache, a second run", one_at_a_time), ("the batch generator's cache", batched), ("the batch generator's cache with the one-at-a-time masks", batched_scalar_masks)):
        outs = run(make)
        differing = [i for i, (a, b) in enumerate(zip(ref, outs)) if a.tobytes() != b.tobytes()]
        tops = [i for i, (a, b) in enumerate(zip(ref, outs)) if int(a.argmax()) != int(b.argmax())]
        worst = max((float(np.abs(a.astype(np.float64) - b).max()) for a, b in zip(ref, outs)), default=0.0)
        rows.append({"cache": name, "passes": S + 1, "passes_differing": len(differing), "top_tokens_differing": len(tops), "first_differing": differing[0] if differing else None, "largest_logit_difference": worst})
        print(json.dumps(rows[-1]), flush=True)
    spread = float(np.mean([a.std() for a in ref]))

    # the operation alone
    mx.random.seed(1)
    single = []
    for dtype in (mx.bfloat16, mx.float32):
        for keys in (7, 300, 4000):
            q, k, v = (mx.random.normal((1, 4, n, 64)).astype(dtype) for n in (1, keys, keys))
            a = mx.fast.scaled_dot_product_attention(q, k, v, scale=0.125, mask=None)
            b = mx.fast.scaled_dot_product_attention(q, k, v, scale=0.125, mask=mx.ones((1, 1, 1, keys), dtype=mx.bool_))
            f = lambda t: np.asarray(t.astype(mx.float32)).astype(np.float64)
            s = (f(q) * 0.125) @ f(k).transpose(0, 1, 3, 2)
            w = np.exp(s - s.max(-1, keepdims=True))
            exact = (w / w.sum(-1, keepdims=True)) @ f(v)
            top = np.abs(exact).max()
            single.append({"dtype": str(dtype).rsplit(".", 1)[-1], "keys": keys, "values": int(f(a).size), "values_differing": int((f(a) != f(b)).sum()),
                           "error_no_mask": float(np.abs(f(a) - exact).max() / top), "error_mask": float(np.abs(f(b) - exact).max() / top)})
            print(json.dumps(single[-1]), flush=True)

    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain", "--untracked-files=no", "--", ".", ":!results"], cwd=REPO, capture_output=True, text=True).stdout.strip())
    device = mx.device_info().get("device_name")
    cuda = "NVIDIA" in str(device)
    attention = "MLX's own attention kernels (MLX_CUDA_USE_CUDNN_SDPA=0)" if cuda and args.mlx_attention else "cuDNN's attention (MLX's default on CUDA)" if cuda else "MLX's attention"
    variant = "BF16" if args.reference else "Binade"
    summary = {"source": source, "git": {"commit": commit, "dirty": dirty}, "mlx": mx.__version__, "mlx_lm": mlx_lm.__version__, "device": device, "variant": variant, "attention": attention,
               "window_tokens": L, "steps": S, "logit_spread": spread, "caches": rows, "one_query_attention": single}
    out = args.out or REPO / "results" / source.get("repo_id", path.name).split("/")[-1]
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{args.name}.json").write_text(json.dumps(summary, indent=1) + "\n")
    lines = [
        f"# mlx-lm's batched path against its one-at-a-time path: {source.get('repo_id', path.name)}, {variant}, {attention}",
        "",
        f"`scripts/batched_path_check.py` @ `{commit[:7]}{' (dirty)' if dirty else ''}`, MLX {mx.__version__}, mlx-lm {mlx_lm.__version__}, {device}. A window of WikiText-2: a prompt of {L} tokens (all but the last in one pass, then the last), "
        f"then {S} single tokens of the text through the cache, {S + 1} passes whose logits are compared with those of the same tokens on mlx-lm's one-at-a-time cache. "
        f"The batch generator's cache is what mlx-lm's server holds for a request without a seed; it gives attention a mask array on every pass. The logits of a pass have a standard deviation of {spread:.2f}.",
        "",
        "| cache | passes | passes whose logits differ | passes whose top token differs | largest difference of a logit |",
        "|---|---|---|---|---|",
    ]
    lines += [f"| {r['cache']} | {r['passes']} | {r['passes_differing']} | {r['top_tokens_differing']} | {r['largest_logit_difference']:.3g} |" for r in rows]
    lines += ["", "`mx.fast.scaled_dot_product_attention` alone, one query of 4 heads of 64 dimensions on random values: no mask against a mask array that hides nothing, and each one's largest error against the product in float64, over the largest value.",
              "", "| values | keys | outputs that differ | error with no mask | error with the mask |", "|---|---|---|---|---|"]
    lines += [f"| {s['dtype']} | {s['keys']} | {s['values_differing']} of {s['values']} | {s['error_no_mask']:.1e} | {s['error_mask']:.1e} |" for s in single]
    lines.append("")
    (out / f"{args.name}.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
