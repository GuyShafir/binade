#!/usr/bin/env python3
"""Publish a Binade-packed model to the Hugging Face Hub, with a model card built from results/.

    python scripts/hf_publish.py <packed-dir> --repo binade/gemma-4-12B-it [--name "Gemma 4 12B"] [--public] [--dry-run]

Refuses a pack other than the one the bit-exact round trip checked: binade_pack.json's commit
and output size must match results/<model>/roundtrip_v2.json, which must report no mismatched
values, or the pack must be that one packed again, as scripts/repack_check.py recorded it
(repack.json beside the round trip: the same tensors byte for byte, every restored file with the
SHA-256 the Hub lists for the source's). Stages the pack in models/hf-staging/<repo name> (hard links), with binade_pack.json's
local source path made home-relative and the base model's README replaced by a model card whose
numbers all come from the committed result files, plus the license files the base model's
license asks a redistribution to carry. When results/<model>/snapshot_sha256.json shows the packed
snapshot is a byte-identical copy of another repository (unsloth's ungated Llama), the card and
license follow that original. Uploads with upload_large_folder (resumable),
private unless --public, then compares the SHA-256 of every file on the Hub with the local file.
--dry-run stops after staging, to read the card first. Needs `hf auth login` with write access.

A pack made by scripts/stream_pack.py (it holds stream_pack.json) is a storage pack: a checkpoint
too large for the runtime, published to be restored with `binade unpack`. Its check is the one
stream_pack recorded (every shard decoded to the SHA-256 the Hub lists for the source file), its
card is about restoring, with the GPU results in results/<model>/ (gpu_check.json,
gpu_restore.json) when they exist, and --stage puts the hard-linked stage next to the pack.
"""

import argparse
import hashlib
import json
import os
import shutil
import urllib.request
from pathlib import Path

from binade import st

REPO = Path(__file__).resolve().parents[1]
RES = REPO / "results"
GITHUB = "https://github.com/GuyShafir/binade"
# Llama 3.1's and 3.2's licenses ask a redistribution for a copy of the license, the acceptable
# use policy it incorporates, and an attribution notice in a "Notice" text file. Meta's model
# repositories are gated, so the texts come from Meta's public llama-models repository.
LLAMA = {"llama3.1": "3.1", "llama3.2": "3.2"}
LLAMA_TEXTS = "https://raw.githubusercontent.com/meta-llama/llama-models/main/models/llama{}/"


def llama_notice(version: str) -> str:
    return f"Llama {version} is licensed under the Llama {version} Community License, Copyright \u00a9 Meta Platforms, Inc. All Rights Reserved.\n"


def j(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def roundtrip(model: str) -> Path:
    """results/<model>/roundtrip_v2.json, or a GPU machine's (results/cuda*/<model>) for a model
    packed there."""
    paths = [RES / model / "roundtrip_v2.json", *sorted(RES.glob(f"cuda*/{model}/roundtrip_v2.json"))]
    return next((p for p in paths if p.exists()), paths[0])


def result_dirs(model: str) -> list[Path]:
    """The model's results directories with a logits exactness run: the Mac's first, then each
    NVIDIA GPU's."""
    return [d for d in [RES / model, *sorted(RES.glob(f"cuda*/{model}"))] if (d / "exactness_scale.json").exists()]


def verified(packed: Path, model: str) -> dict:
    """The pack's metadata, after checking it is the pack the round trip verified."""
    meta = j(packed / "binade_pack.json")
    path = roundtrip(model)
    rt = j(path)
    name = path.relative_to(REPO)
    if meta is None or rt is None:
        raise SystemExit(f"{packed}: no binade_pack.json, or no {name}")
    if rt["mismatched_elements"] or rt["missing"] or rt["extra"]:
        raise SystemExit(f"{name} does not report an exact round trip")
    if meta["git"] != rt["pack_git"] or meta["output_bytes"] != rt["output_bytes"]:
        rp = repacked(model, meta)
        if rp is None or (rp["was"]["git"], rp["was"]["output_bytes"]) != (rt["pack_git"], rt["output_bytes"]):
            raise SystemExit(f"{packed} is not the pack {name} checked ({meta['git'][:7]}, {meta['output_bytes']} bytes vs {rt['pack_git'][:7]}, {rt['output_bytes']}), "
                             "and no repack.json beside it shows it is that pack made again (scripts/repack_check.py)")
    return meta


def repacked(model: str, meta: dict) -> dict | None:
    """The record that this pack is an earlier one packed again with its source headers
    (scripts/repack_check.py): the same tensors byte for byte, and every restored file with the
    SHA-256 the Hub lists for the source file. None when there is no such record for this pack."""
    rp = j(roundtrip(model).parent / "repack.json")
    if rp and rp["all_equal"] and (rp["now"]["git"], rp["now"]["output_bytes"]) == (meta["git"], meta["output_bytes"]):
        return rp
    return None


def origin(model: str, meta: dict) -> str:
    """The repository the packed weights come from: the source, or the original it is a
    byte-identical copy of (results/<model>/snapshot_sha256.json, for this revision)."""
    snap = j(RES / model / "snapshot_sha256.json") or {}
    same = snap.get("same_as") or {}
    if snap.get("revision") == meta["source"].get("revision") and snap.get("matches_hub") and same.get("identical"):
        return same["repo"]
    return meta["source"]["repo_id"]


def license_files(orig: str, license: str, stage: Path) -> list[str]:
    """Copies into the stage the files the base model's license asks a redistribution to carry."""
    from huggingface_hub import hf_hub_download, list_repo_files

    if license in LLAMA:
        for name in ("LICENSE", "USE_POLICY.md"):
            urllib.request.urlretrieve(LLAMA_TEXTS.format(LLAMA[license].replace(".", "_")) + name, stage / name)
        (stage / "NOTICE").write_text(llama_notice(LLAMA[license]))
        return ["LICENSE", "USE_POLICY.md", "NOTICE"]
    names = [n for n in list_repo_files(orig) if n in ("LICENSE", "LICENSE.txt", "LICENSE.md", "NOTICE")]
    for n in names:
        shutil.copyfile(hf_hub_download(orig, n), stage / n)
    return names


def text_only(packed: Path) -> str:
    """The limits line on modalities: the pack keeps every tensor, the runtime serves text."""
    names = json.loads((packed / "model.safetensors.index.json").read_text())["weight_map"]
    kinds = (("vision", ("vision", "visual")), ("audio", ("audio",)), ("multi-token prediction", ("mtp.",)))
    other = [m for m, keys in kinds if any(k in n for n in names for k in keys)]
    if not other:
        return "- Exactness was tested on text generation."
    return (f"- The checkpoint keeps every tensor of the original, the {' and '.join(other)} weights included (`binade unpack` restores them), "
            "but the runtime loads the text model through mlx-lm, so it serves text. Exactness was tested on text generation.")


def card(base: str, orig: str, repo: str, name: str, model: str, meta: dict, packed: Path, licensed: list[str]) -> str:
    from huggingface_hub import model_info

    cd = model_info(orig).card_data or {}
    llama = LLAMA.get(cd.get("license"))
    license_link = "LICENSE" if "LICENSE" in licensed else cd.get("license_link")
    rt_path = roundtrip(model)
    rt = j(rt_path)
    bits = sum(c["bits"] for c in rt["classes"].values()) / sum(c["numel"] for c in rt["classes"].values())
    gb_in, gb_out = rt["input_bytes"] / 1e9, meta["output_bytes"] / 1e9
    dirs = result_dirs(model)
    rp = repacked(model, meta)
    sources = meta.get("source_files") or {}
    whole = bool(sources) and all(f.get("sha256") for f in sources.values())  # every weight file comes back byte for byte
    link = lambda p: f"[{p.relative_to(RES).as_posix()}]({GITHUB}/blob/main/results/{p.relative_to(RES).as_posix()})"

    front = ["---", f"license: {cd.get('license', 'other')}"]
    if license_link:
        front.append(f"license_link: {license_link}")
    # No base_model: the Hub's only relations are adapter, merge, quantized and finetune, and a
    # lossless re-encoding is none of them (the card links the base model instead)
    front += ["library_name: binade", "pipeline_tag: text-generation"]  # the runtime serves text (mlx-lm's text model)
    # no "mlx" tag: the Hub reads it as "loads with mlx-lm" and shows an MLX panel, while these files need binade
    front += ["tags:", "- binade", "- lossless-compression", "- bf16", "- apple-silicon", "- cuda", "---", ""]

    copy = f" The files packed were the copy at [{base}](https://huggingface.co/{base}), byte for byte the same weights." if orig != base else ""
    out = front + [
        f"# {name}, losslessly compressed with Binade",
        "",
        *(["**Built with Llama.**", ""] if llama else []),
        f"[{orig}](https://huggingface.co/{orig}) packed with [Binade]({GITHUB}): **{gb_out:.2f} GB instead of {gb_in:.2f} GB** "
        f"({bits:.3f} bits per weight instead of 16 in the packed tensors), every weight restored bit for bit, and **outputs bit-identical to the BF16 model**, not just close.{copy}",
        "",
        "Binade codes each weight's exponent by its frequency rank and keeps the sign and mantissa as they are. Its kernels decode the weights "
        "inside the matrix products and add the products in exactly the order the framework's own BF16 kernels do, so the logits and generated "
        f"tokens match the original. The [paper]({GITHUB}/blob/main/paper/binade.pdf) explains how.",
        "",
        "## Exactness",
        "",
        "| check | result |",
        "|---|---|",
        f"| every tensor unpacked and compared with the original checkpoint | {rt['tensors_checked']} tensors, {rt['mismatched_elements']} values differ ({link(rt_path.with_suffix('.md'))}) |",
    ]
    if rp:
        n = len(rp["files"])
        out.append(f"| the pack decoded and each restored file hashed (`binade unpack --check`) | {rp['restored_equal_hub']} / {n} file{'s' if n > 1 else ''} "
                   f"with the SHA-256 the Hub lists for the file at [{base}](https://huggingface.co/{base}/tree/{meta['source']['revision']}) ([repack.json](repack.json)) |")
    for i, d in enumerate(dirs):
        c = j(d / "exactness_scale.json")
        b = c["variants"]["binade"]
        fit = j(d / "fit_probe.json")
        oom = fit and not {r["variant"]: r for r in fit["variants"]}["bf16"]["ok"]
        note = " (BF16 does not fit this GPU)" if oom else ""
        if i == 0:
            streamed = c["args"].get("reference") == "streamed"
            ref = "BF16 read layer by layer from disk, since it does not fit in memory" if streamed else "BF16 in memory"
            out.append(f"| logits at {b['positions']:,} WikiText-2 positions, {c['device']}, against {ref} | {b['positions_bit_identical']:,} / {b['positions']:,} bit-identical ({link(d / 'exactness_scale.md')}) |")
            if b["generations"]:
                out.append(f"| {b['generations']} greedy generations of {c['args']['gen_tokens']} tokens, {c['device']} | {b['generations_identical']} / {b['generations']} identical, tokens and log-probabilities |")
        else:
            gens = f", {b['generations_identical']} / {b['generations']} generations" if b["generations"] else ""
            out.append(f"| the same logits test on {c['device']}{note} | {b['positions_bit_identical']:,} / {b['positions']:,} bit-identical{gens} ({link(d / 'exactness_scale.md')}) |")
    v = j(dirs[0] / "exactness_scale.json")["variants"] if dirs else {}
    if "q8" in v:
        out.append(f"| MLX 8-bit quantization, for comparison | {v['q8']['positions_bit_identical']:,} / {v['q8']['positions']:,} positions identical, argmax agreement {v['q8']['argmax_agreement']:.1%} |")
    sd = next((d for d in dirs if (d / "decode_speed.json").exists()), None)
    if sd:
        dec = j(sd / "decode_speed.json")
        med = dec["median_tok_s"]
        device = j(sd / "exactness_scale.json")["device"]
        bf16 = f"{med['bf16']:.1f} tok/s" if "bf16" in med else "does not load"
        q8 = f"{med['q8']:.1f} tok/s" if "q8" in med else "n/a"
        out += [
            "",
            "## Size and speed",
            "",
            "| | BF16 | Binade | MLX 8-bit (lossy) |",
            "|---|---|---|---|",
            f"| checkpoint | {gb_in:.2f} GB | {gb_out:.2f} GB | |",
            f"| greedy decoding, {device} | {bf16} | {med['binade_r4']:.1f} tok/s | {q8} |",
            "",
            f"Decoding speed: {link(sd / 'decode_speed.md')}. NVIDIA results: {GITHUB}/tree/main/results.",
        ]
    out += [
        "",
        "## Use",
        "",
        "```",
        "pip install binade               # Apple Silicon",
        'pip install "binade[cuda]"       # Linux + CUDA 12',
        "```",
        "",
        "```python",
        "from mlx_lm import generate",
        "from binade.mlx.r4 import load",
        "",
        f'model, tokenizer, _ = load("{repo}")',
        'messages = [{"role": "user", "content": "Why is the sky blue?"}]',
        "prompt = tokenizer.apply_chat_template(messages, add_generation_prompt=True)",
        "print(generate(model, tokenizer, prompt, max_tokens=200))",
        "```",
        "",
        *([
            f"To get the original checkpoint back: `binade unpack {repo} --out {repo.split('/')[-1]}-bf16` (binade 0.1.4 or later). "
            "The weight files come back byte for byte, each with the SHA-256 of the original file, and a file whose hash differs is refused; "
            f"`binade unpack {repo} --check` verifies the pack that way without writing it.",
        ] if whole else [
            f"To get the original BF16 checkpoint back, bit for bit: `binade unpack {repo} --out {repo.split('/')[-1]}-bf16`.",
        ]),
        "",
        "## Requirements and limits",
        "",
        "- MLX 0.32.2 and mlx-lm 0.31.3, which `pip install binade` installs. Exactness is tied to MLX's own kernels; the tests in the repository check it.",
        "- Apple Silicon runs the fused prompt kernels on M3 and M4 GPUs. On NVIDIA they are verified on the RTX PRO 6000, L4 and A100; on other GPUs prompts rebuild BF16 weights, which is exact but slower.",
        text_only(packed),
        *([f"- Exactness and speed were measured on NVIDIA only; the runtime's peak GPU memory there was "
           f"{j(dirs[0] / 'exactness_scale.json')['variants']['binade']['peak_gb']:.1f} GB."] if dirs and dirs[0] != RES / model else []),
        "- The Hub tags this repository 8-bit, and counts its parameters by bytes, because the packed bytes are stored as uint8 tensors. The weights are the full BF16 weights: `binade unpack` restores every one bit for bit.",
        "",
        "## License",
        "",
        *([
            "Built with Llama. " + llama_notice(llama).strip(),
            "",
            "This repository carries the [license](LICENSE), Meta's [acceptable use policy](USE_POLICY.md) and the [notice](NOTICE). "
            "Use of these weights follows both, as use of the original weights does. Binade itself is Apache-2.0.",
        ] if llama else [
            f"The weights keep the base model's license: {cd.get('license', 'see the base model')}"
            + (f" ([terms]({license_link}))" if license_link else "")
            + ". Binade itself is Apache-2.0.",
        ]),
        "",
        "## Citation",
        "",
        "```bibtex",
        "@misc{shafir2026binade,",
        "  title  = {Binade: Bit-Exact Compressed LLM Inference on Apple Silicon},",
        "  author = {Guy Shafir and Tulber},",
        "  year   = {2026},",
        f"  url    = {{{GITHUB}}}",
        "}",
        "```",
        "",
        f"Packed by Binade format {meta['binade']['version']} at commit `{meta['git'][:7]}` of the development repository."
        + (f" The results above were measured on the pack built at commit `{rp['was']['git'][:7]}`. This build holds the same tensors, byte for byte, "
           "and adds each source file's header and SHA-256, which is what lets the files come back byte for byte ([repack.json](repack.json))." if rp else ""),
        "",
    ]
    return "\n".join(out)


def storage_card(orig: str, repo: str, name: str, model: str, meta: dict, stream: dict, licensed: list[str]) -> str:
    """The card of a storage pack: what it is, how to restore the source files, how it was checked."""
    from huggingface_hub import model_info

    cd = model_info(orig).card_data or {}
    license_name = cd.get("license_name") or cd.get("license", "other")
    license_link = next((n for n in licensed if n.startswith("LICENSE")), None) or cd.get("license_link")
    gb_in, gb_out = meta["input_bytes"] / 1e9, meta["output_bytes"] / 1e9
    bits = meta["packed_bits"] / meta["packed_numel"]
    n = stream["shards"]
    rev = meta["source"]["revision"]
    publisher = orig.split("/")[0]
    out_dir = repo.split("/")[-1]
    res = f"{GITHUB}/blob/main/results/{model}"
    check, restore = j(RES / model / "gpu_check.json"), j(RES / model / "gpu_restore.json")
    how = {"numpy": "the numpy decoder"}.get(stream["args"]["check"], f"the GPU kernel ({stream['args']['check']})")

    def gpus(r):
        names = r.get("gpus") or []
        return f"{len(names)} x {names[0]}" if names and len(set(names)) == 1 else ", ".join(names) or "the GPU"

    def procs(r):
        k = r.get("jobs") or max(1, len(r.get("gpus") or []))
        return f"{k} processes" if k > 1 else "one process"

    front = ["---", f"license: {cd.get('license', 'other')}"]
    if cd.get("license_name"):
        front.append(f"license_name: {cd['license_name']}")
    if license_link:
        front.append(f"license_link: {license_link}")
    # no base_model (a lossless re-encoding is none of the Hub's relations) and no pipeline_tag: these
    # files are restored, not served
    front += ["library_name: binade", "tags:", "- binade", "- lossless-compression", "- bf16", "- cuda", "---", ""]
    rows = [
        f"| each source shard, hashed as it was packed | {n} / {n} equal the SHA-256 the Hub lists for [{orig}](https://huggingface.co/{orig}/tree/{rev}) |",
        f"| each packed shard decoded again with {how} and hashed | {n} / {n} equal the same SHA-256 |",
    ]
    if check and check["all_match_source_sha256"]:
        rows.append(f"| the finished pack decoded on {gpus(check)} ({procs(check)}) | {check['files']} / {check['files']} files hash to the source's SHA-256 ({check['bytes'] / 1e9:,.0f} GB in {check['seconds'] / 60:.0f} min, [gpu_check]({res}/gpu_check.json)) |")
    if restore and restore["all_match_source_sha256"] and restore["sha256sum_equal_hub"] == restore["files"]:
        rows.append(f"| {restore['files']} shards restored to disk on {gpus(restore)} ({procs(restore)}) and hashed with `sha256sum` | {restore['sha256sum_equal_hub']} / {restore['files']} equal the Hub's ({restore['bytes'] / 1e9:,.0f} GB in {restore['seconds'] / 60:.1f} min, [gpu_restore]({res}/gpu_restore.json)) |")
    out = front + [
        f"# {name}, losslessly compressed with Binade",
        "",
        f"[{orig}](https://huggingface.co/{orig}) packed with [Binade]({GITHUB}): **{gb_out:,.0f} GB instead of {gb_in:,.0f} GB** "
        f"({bits:.2f} bits per weight instead of 16 in the packed tensors). `binade unpack` writes the {n} weight files back **byte for byte**: "
        "each restored file has the SHA-256 the Hub lists for the original.",
        "",
        f"This is not a release by {publisher}. It is the same weights in a smaller container, made by the Binade project and distributed under the model's own license.",
        "",
        f"It is a format for downloading and storing the checkpoint. To run the model, restore it and follow [the original card](https://huggingface.co/{orig}): "
        "the restored directory is the original one. (Binade's runtime, which computes from the compressed weights, runs on one GPU and does not serve a model this size.)",
        "",
        "## Restore the original checkpoint",
        "",
        "```",
        'pip install "binade[cuda]>=0.1.4"    # Linux with NVIDIA GPUs (CUDA 12): decodes on every GPU',
        'pip install "binade>=0.1.4"          # anywhere else: add --cpu below',
        "",
        f"binade unpack {repo} --out {out_dir} --stream",
        "```",
        "",
        f"- `--stream` fetches one shard at a time and deletes it once restored, so the disk holds the restored checkpoint ({gb_in:,.0f} GB) and the shards in flight, not both copies.",
        "- With several NVIDIA GPUs, one process per GPU decodes at a time; `--jobs N` changes the number, `--cpu` uses the numpy decoder with one process per core.",
        "- A restore that was interrupted goes on where it stopped: run the same command again, and the files already restored are left alone.",
        "- Each restored file is hashed as it is written and refused unless its SHA-256 is the original file's. "
        f"`binade unpack {repo} --check --stream` checks the whole pack that way without writing it.",
        f"- To check it yourself: `sha256sum {out_dir}/*.safetensors`, against the hashes on the original repository's file pages.",
        "",
        "## How this pack was checked",
        "",
        "| check | result |",
        "|---|---|",
        *rows,
        "",
        f"The per-file hashes and times: [stream_pack.json]({res}/stream_pack.json), also in this repository.",
        "",
        "## What is inside",
        "",
        f"- {len(meta['tensors']):,} BF16 matrices ({meta['packed_numel'] / 1e12:.3f} trillion weights) are coded: each weight's exponent by its frequency rank, the sign and mantissa as they are "
        f"([paper]({GITHUB}/blob/main/paper/binade.pdf)). Everything else (float32 tensors, norms, the tokenizer and configuration files) is stored as it was.",
        "- Each shard carries its source file's header and SHA-256, which is how the files come back byte for byte.",
        "- The Hub tags this repository 8-bit, and counts its parameters by bytes, because the packed bytes are stored as uint8 tensors. The weights are the full BF16 weights.",
        "",
        "## License",
        "",
        f"The weights keep the model's license: {license_name}" + (f" ([terms]({license_link}), carried in this repository)" if license_link else "") + ". "
        "Use of these weights follows it, as use of the original weights does. Binade itself is Apache-2.0.",
        "",
        f"Packed by Binade format {meta['binade']['version']} at commit `{meta['git'][:7]}` of the development repository, from revision `{rev[:12]}` of the original.",
        "",
    ]
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("packed", type=Path)
    ap.add_argument("--stage", type=Path, help="where to stage the upload (default models/hf-staging/<repo name>; give a directory on the pack's filesystem so the shards are hard links)")
    ap.add_argument("--repo", required=True, help="Hub repo id, e.g. binade/gemma-4-12B-it")
    ap.add_argument("--name", help="display name for the card (default: the base repo's name)")
    ap.add_argument("--public", action="store_true", help="create the repo public (default private)")
    ap.add_argument("--dry-run", action="store_true", help="stage and write the card, upload nothing")
    args = ap.parse_args()
    meta = json.loads((args.packed / "binade_pack.json").read_text())
    base = meta["source"]["repo_id"]
    model = base.split("/")[-1]
    stream = j(args.packed / "stream_pack.json")
    if stream:  # a storage pack: stream_pack checked every shard against the Hub's hash of its source
        if not stream["all_sha256_equal_hub"] or stream["output_bytes"] != meta["output_bytes"] or stream["shards"] != len(meta["source_files"]):
            raise SystemExit(f"{args.packed}: stream_pack.json does not report this pack as checked")
        orig = base
    else:
        meta = verified(args.packed, model)
        orig = origin(model, meta)

    stage = args.stage or REPO / "models" / "hf-staging" / args.repo.split("/")[-1]
    if stage.exists():  # .cache is upload_large_folder's state: an interrupted upload goes on from it
        for f in stage.iterdir():
            if f.name != ".cache":
                shutil.rmtree(f) if f.is_dir() else f.unlink()
    stage.mkdir(parents=True, exist_ok=True)
    for f in sorted(args.packed.iterdir()):
        if f.name in ("README.md", "binade_pack.json") or not f.is_file():
            continue
        if f.name == "config.json":
            config = json.loads(f.read_text())
            if (config.get("quantization_config") or {}).get("quant_method") == "binade":  # packs before binade 0.1.1 carry the marker here too; the Hub reads it as a quantization
                config.pop("quantization_config")
                (stage / f.name).write_text(json.dumps(config, indent=2) + "\n")
                continue  # every other config.json is staged as it is: the source's file, byte for byte
        try:
            os.link(f, stage / f.name)
        except OSError:
            shutil.copy2(f, stage / f.name)
    meta = dict(meta)
    if "path" in meta["source"]:
        meta["source"] = dict(meta["source"], path=st.display_path(meta["source"]["path"]))
    (stage / "binade_pack.json").write_text(json.dumps(meta, indent=1) + "\n")
    if not stream and repacked(model, meta):  # the card links it
        shutil.copyfile(roundtrip(model).parent / "repack.json", stage / "repack.json")
    from huggingface_hub import model_info

    licensed = license_files(orig, (model_info(orig).card_data or {}).get("license"), stage)
    text = storage_card(orig, args.repo, args.name or model, model, meta, stream, licensed) if stream else card(base, orig, args.repo, args.name or model, model, meta, args.packed, licensed)
    (stage / "README.md").write_text(text)
    leaks = [f.name for f in stage.iterdir() if f.is_file() and f.suffix in (".json", ".md", ".jinja", ".txt", "") and str(Path.home()) in f.read_text(errors="ignore")]
    if leaks:
        raise SystemExit(f"local paths left in {leaks}")
    print(f"staged {stage} ({sum(f.stat().st_size for f in stage.iterdir()) / 1e9:.2f} GB, {len(list(stage.iterdir()))} files)")
    if args.dry_run:
        return

    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(args.repo, repo_type="model", private=not args.public, exist_ok=True)
    # a storage pack is of no use half uploaded: its card goes up last, once every file is there and its hash checked
    card_last = bool(stream)
    api.upload_large_folder(repo_id=args.repo, repo_type="model", folder_path=stage, ignore_patterns=["README.md"] if card_last else None)
    files = sorted(f for f in stage.iterdir() if f.is_file() and not (card_last and f.name == "README.md"))  # upload_large_folder keeps its state in stage/.cache
    remote = {p.path: p for p in api.get_paths_info(args.repo, [f.name for f in files], expand=True)}
    bad = []
    for f in files:
        r = remote.get(f.name)
        want = r.lfs.sha256 if r is not None and r.lfs is not None else None
        if r is None or (want is not None and want != sha256(f)) or (want is None and r.size != f.stat().st_size):
            bad.append(f.name)
    if bad:
        raise SystemExit(f"uploaded files differ from the local ones: {bad}")
    if card_last:
        api.upload_file(path_or_fileobj=stage / "README.md", path_in_repo="README.md", repo_id=args.repo, repo_type="model", commit_message="Model card")
    print(f"https://huggingface.co/{args.repo}: {len(remote) + card_last} files, hashes match the local pack ({'public' if args.public else 'private'})")


if __name__ == "__main__":
    main()
