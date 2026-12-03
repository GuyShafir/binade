#!/usr/bin/env python3
"""binade.torch.load(device_map=...) against from_pretrained(device_map=...) on several GPUs:
the same module -> device map, every parameter on the same device with the same bits, the same
greedy generation.

    python scripts/torch_multi_gpu.py Binade/Llama-3.1-8B-Instruct --source unsloth/Llama-3.1-8B-Instruct [--out results/cuda-l4x2/<model>/torch_multi_gpu]

Each case is a (device_map, max_memory) pair given to both loaders. The reference is loaded,
recorded (map, each parameter's device and SHA-256, the generated tokens) and freed before
the pack is loaded, so both see the same free GPU memory.
"""

import argparse
import gc
import hashlib
import json
import sys
import time
from pathlib import Path

import torch
from transformers import AutoConfig, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from binade import st  # noqa: E402
from binade.torch import load, model_class  # noqa: E402

PROMPT = "Explain how a transformer language model produces its next token."


def record(model, tok, tokens: int) -> dict:
    params = {}
    for name, p in model.named_parameters():
        t = p.detach().cpu().contiguous()
        params[name] = (str(p.device), str(p.dtype), hashlib.sha256(t.view(torch.int16 if t.dtype == torch.bfloat16 else t.dtype).numpy().tobytes()).hexdigest())
    buffers = {name: (str(b.device), str(b.dtype)) for name, b in model.named_buffers()}
    ids = tok.apply_chat_template([{"role": "user", "content": PROMPT}], add_generation_prompt=True, return_tensors="pt", return_dict=True)
    first = next(model.parameters()).device if not hasattr(model, "hf_device_map") else model.get_input_embeddings().weight.device
    ids = ids.to(first)
    with torch.no_grad():
        out = model.generate(**ids, max_new_tokens=tokens, do_sample=False)
    return {
        "device_map": {k: str(v) for k, v in getattr(model, "hf_device_map", {}).items()},
        "params": params,
        "buffers": buffers,
        "generated": out[0, ids["input_ids"].shape[1] :].tolist(),
        "generation_config": model.generation_config.to_dict(),
        "use_kernels": bool(getattr(model, "use_kernels", False)),
        "allocated_gb": [round(torch.cuda.memory_allocated(i) / 1e9, 2) for i in range(torch.cuda.device_count())],
    }


def free():
    gc.collect()
    torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("packed")
    ap.add_argument("--source", required=True, help="the source checkpoint (directory or Hub id) for from_pretrained")
    ap.add_argument("--source-revision")
    ap.add_argument("--tokens", type=int, default=48)
    ap.add_argument("--out")
    a = ap.parse_args()
    n = torch.cuda.device_count()
    if n < 2:
        sys.exit(f"{n} CUDA device(s): this comparison is about several")
    packed = st.fetch(a.packed)
    source = st.fetch(a.source, a.source_revision)
    tok = AutoTokenizer.from_pretrained(source)
    cls = model_class(AutoConfig.from_pretrained(source))
    uneven = {i: ("6GiB" if i == 0 else "20GiB") for i in range(n)}
    # (balanced_low_0 is left out: transformers 5.25.0's own from_pretrained raises on it)
    cases = [("auto", None), ("balanced", None), ("sequential", uneven), ("auto", uneven)]
    results, ok = [], True
    for device_map, max_memory in cases:
        t0 = time.perf_counter()
        ref_model = cls.from_pretrained(source, dtype=torch.bfloat16, device_map=device_map, max_memory=max_memory).eval()
        t_ref = time.perf_counter() - t0
        ref = record(ref_model, tok, a.tokens)
        del ref_model
        free()
        t0 = time.perf_counter()
        model, _ = load(packed, tokenizer=False, device_map=device_map, max_memory=max_memory)
        t_pack = time.perf_counter() - t0
        got = record(model, tok, a.tokens)
        del model
        free()
        differing = sorted(k for k in ref["params"] if got["params"].get(k) != ref["params"][k])
        case = {
            "device_map": device_map,
            "max_memory": max_memory,
            "devices_used": sorted(set(ref["device_map"].values())),
            "same_device_map": got["device_map"] == ref["device_map"],
            "parameters": len(ref["params"]),
            "parameters_differing": len(differing) + len(set(got["params"]) - set(ref["params"])),
            "same_buffers": got["buffers"] == ref["buffers"],
            "same_generation": got["generated"] == ref["generated"],
            "same_generation_config": got["generation_config"] == ref["generation_config"],
            "hub_kernels": {"from_pretrained": ref["use_kernels"], "binade": got["use_kernels"]},
            "tokens": len(ref["generated"]),
            "allocated_gb": {"from_pretrained": ref["allocated_gb"], "binade": got["allocated_gb"]},
            "load_seconds": {"from_pretrained": round(t_ref, 1), "binade": round(t_pack, 1)},
            "map": ref["device_map"],
        }
        case["pass"] = (
            case["same_device_map"] and not case["parameters_differing"] and case["same_buffers"] and case["same_generation"] and case["same_generation_config"]
            and ref["use_kernels"] == got["use_kernels"] and len(case["devices_used"]) > 1
        )
        ok &= case["pass"]
        results.append(case)
        print(f"{device_map} max_memory={max_memory}: devices {case['devices_used']}, same map {case['same_device_map']}, {case['parameters_differing']} of {case['parameters']} parameters differ, same buffers {case['same_buffers']}, same {case['tokens']} tokens {case['same_generation']}, same generation config {case['same_generation_config']}, Hub kernels {ref['use_kernels']}/{got['use_kernels']}; load {t_ref:.1f} s from_pretrained, {t_pack:.1f} s pack -> {'PASS' if case['pass'] else 'FAIL'}", flush=True)
        if differing:
            print("  first differing:", differing[:4], [(ref["params"][k][:2], got["params"].get(k, ("-", "-"))[:2]) for k in differing[:4]])
    meta = json.loads((packed / "binade_pack.json").read_text()) if (packed / "binade_pack.json").exists() else {}
    out = {
        "packed": a.packed,
        "source": a.source,
        "source_revision": a.source_revision,
        "pack_source": {k: v for k, v in (meta.get("source") or {}).items() if k != "path"},
        "gpus": [torch.cuda.get_device_name(i) for i in range(n)],
        "torch": torch.__version__,
        "transformers": __import__("transformers").__version__,
        "accelerate": __import__("accelerate").__version__,
        "model_class": cls.__name__,
        "pass": ok,
        "cases": results,
    }
    if a.out:
        p = Path(a.out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.with_suffix(".json").write_text(json.dumps(out, indent=1) + "\n")
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
