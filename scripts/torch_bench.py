#!/usr/bin/env python3
"""PyTorch on the same GPU and prompt as scripts/decode_speed.py: transformers BF16 and DFloat11,
greedy, 256 tokens timed after a 16-token warm-up, three runs in one process.

    python scripts/torch_bench.py bf16 <local BF16 model dir>
    python scripts/torch_bench.py df11 DFloat11/Llama-3.1-8B-Instruct-DF11 <local BF16 model dir, for the tokenizer>

Runs in its own environment (torch, transformers 4.x, dfloat11[cuda12]; none of them are Binade
dependencies) and prints one JSON line. results/cuda/pytorch.md is written from these lines and
the MLX results.
"""
import json, sys, time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, LogitsProcessor, LogitsProcessorList
PROMPT = "Explain in three short paragraphs why lossless compression of neural network weights can speed up inference on memory-bandwidth-bound hardware."
which, path = sys.argv[1], sys.argv[2]
tok = AutoTokenizer.from_pretrained(sys.argv[3] if len(sys.argv) > 3 else path)
t0 = time.perf_counter()
if which == "bf16":
    model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.bfloat16, device_map="cuda")
else:
    from dfloat11 import DFloat11Model
    model = DFloat11Model.from_pretrained(path, device_map="auto")
load_s = time.perf_counter() - t0
ids = tok.apply_chat_template([{"role": "user", "content": PROMPT}], add_generation_prompt=True, return_tensors="pt")
ids = (ids["input_ids"] if hasattr(ids, "keys") else ids).to("cuda")
class Clock(LogitsProcessor):
    def __init__(self): self.t = []
    def __call__(self, input_ids, scores):
        torch.cuda.synchronize(); self.t.append(time.perf_counter()); return scores
res = []
for rep in range(3):
    clock = Clock()
    torch.cuda.reset_peak_memory_stats()
    with torch.no_grad():
        out = model.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=272, min_new_tokens=272, do_sample=False, logits_processor=LogitsProcessorList([clock]), pad_token_id=tok.eos_token_id)
    t = clock.t
    res.append((len(t) - 17) / (t[-1] - t[16]))
print(json.dumps({"which": which, "tok_s_runs": res, "tok_s": max(res), "load_s": load_s, "peak_gb": torch.cuda.max_memory_allocated() / 1e9, "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0), "new_tokens": out.shape[1] - ids.shape[1]}))
