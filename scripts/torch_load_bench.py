#!/usr/bin/env python3
"""binade.torch.load against transformers' own from_pretrained on the source checkpoint: every
tensor compared bit for bit, the same greedy generation, and the time and bytes each load takes.

    python scripts/torch_load_bench.py models/Llama-3.2-3B-Instruct-binade [--device cuda] [--out results/<model>/torch_load]

The source checkpoint is the one binade_pack.json names (--source overrides). Loads are timed
with the files in the page cache unless --drop-caches (Linux, needs sudo) empties it first.
"""
import argparse, json, os, platform, subprocess, sys, time
from pathlib import Path

import torch
from transformers import AutoConfig, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from binade import st
from binade.torch import load, model_class


def size(d: Path) -> int:
    return sum(f.stat().st_size for f in d.iterdir() if f.name.endswith(".safetensors"))


def sync(device):
    if str(device).startswith("cuda"):
        torch.cuda.synchronize()
    elif str(device) == "mps":
        torch.mps.synchronize()


def drop():
    subprocess.run(["sudo", "sh", "-c", "sync; echo 3 > /proc/sys/vm/drop_caches"], check=True)


def bits(t):
    return t.detach().cpu().contiguous().view(torch.int16 if t.dtype == torch.bfloat16 else t.dtype)


def generate(model, tok, device, n):
    ids = tok.apply_chat_template([{"role": "user", "content": "Explain how a transformer language model produces its next token."}], add_generation_prompt=True, return_tensors="pt", return_dict=True).to(device)
    with torch.no_grad():
        out = model.generate(**ids, max_new_tokens=n, do_sample=False)
    return out[0, ids["input_ids"].shape[1]:].tolist()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("packed")
    ap.add_argument("--source", default=None)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--tokens", type=int, default=32)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--drop-caches", action="store_true")
    ap.add_argument("--no-gpu-decode", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    packed = st.fetch(a.packed)
    meta = json.loads((packed / "binade_pack.json").read_text())
    source = Path(a.source or meta["source"]["path"]).expanduser()
    res = {"packed": str(a.packed), "source": meta["source"].get("repo_id"), "device": a.device, "torch": torch.__version__, "platform": platform.platform(), "gpu": torch.cuda.get_device_name(0) if a.device.startswith("cuda") else platform.processor(), "packed_bytes": size(packed), "source_bytes": size(source), "cold": a.drop_caches, "gpu_decode": not a.no_gpu_decode, "rounds": []}
    cls = model_class(AutoConfig.from_pretrained(packed))  # the class binade.torch.load builds
    res["model_class"] = cls.__name__
    ref = out = None
    for r in range(a.rounds):
        row = {}
        for name in ("source", "binade"):
            ref_or_out = None
            if a.drop_caches:
                drop()
            t = time.perf_counter()
            if name == "source":
                model = cls.from_pretrained(source, dtype=torch.bfloat16, device_map=a.device) if a.device != "cpu" else cls.from_pretrained(source, dtype=torch.bfloat16)
            else:
                model, _ = load(packed, device=a.device, tokenizer=False, gpu=not a.no_gpu_decode)
            sync(a.device)
            row[name + "_s"] = time.perf_counter() - t
            if r == a.rounds - 1:  # keep the last round's models for the comparison
                if name == "source":
                    ref = model
                else:
                    out = model
            else:
                del model
        res["rounds"].append(row)
        print(row, flush=True)
    sd_ref, sd_out = ref.state_dict(), out.state_dict()
    res["tensors"] = len(sd_ref)
    res["same_names"] = sorted(sd_ref) == sorted(sd_out)
    res["tensors_differing"] = sum(1 for k in sd_ref if k not in sd_out or sd_ref[k].dtype != sd_out[k].dtype or not torch.equal(bits(sd_ref[k]), bits(sd_out[k])))
    res["values_compared"] = sum(v.numel() for v in sd_ref.values())
    tok = AutoTokenizer.from_pretrained(packed)
    g_ref, g_out = generate(ref, tok, a.device, a.tokens), generate(out, tok, a.device, a.tokens)
    res["generation_tokens"], res["generation_identical"] = len(g_ref), g_ref == g_out
    med = lambda k: sorted(x[k] for x in res["rounds"])[len(res["rounds"]) // 2]
    res["source_s"], res["binade_s"] = med("source_s"), med("binade_s")
    print(json.dumps({k: v for k, v in res.items() if k != "rounds"}, indent=1), flush=True)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out + ".json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
