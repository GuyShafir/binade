"""Load a Binade model with mlx_lm (DESIGN.md 10). Monkeypatch-free: wraps the model class.

    model, tokenizer = binade.mlx.loader.load("models/gemma-4-12B-it-binade")

Packed weights keep their HF names plus a suffix (name.raw, name.table, ...). The model's
own sanitize maps HF names to module paths, so it is run once on placeholders to find
which nn.Linear / nn.Embedding each packed weight belongs to; those modules are swapped
for BinadeLinear / BinadeEmbedding before mlx_lm loads the weights with strict checking.

mlx-lm 0.31.3 has no `gemma4_unified` (Gemma 4 12B). Its text stack uses only features
`gemma4_text` implements (checked field by field against the config), so it loads through
`gemma4`; vision and audio parts are dropped like any other tensor without a module.

Checkpoint tensors the model has no parameter for are dropped and recorded (mlx-lm 0.31.3
has no modules for the k/v projections of Gemma 4 E-models' KV-shared layers, which
Google's checkpoints still ship). A model parameter missing from the checkpoint is still
an error.
"""

import importlib
import json
import re
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten, tree_unflatten
from mlx_lm.models.switch_layers import SwitchLinear
from mlx_lm.utils import _get_classes, load_model, load_tokenizer

from .. import st
from ..classify import classify
from ..pack import PARTS, pack_meta
from .moe import BinadeSwitchGLU, BinadeSwitchLinear
from .slow_linear import BinadeDense, BinadeEmbedding, BinadeLinear

DTYPES = {"U8": "uint8", "U32": "uint32", "BF16": "bfloat16"}
MODEL_TYPE_ALIASES = {"gemma4_unified": "gemma4"}
OWN_MODELS = {"ergo": "binade.mlx.ergo"}  # model definitions mlx-lm does not have
# Gemma 4 experts: sanitize leaves packed parts of experts.gate_up_proj / .down_proj unsplit;
# they load into the BinadeSwitchGLU that replaces experts.switch_glu
_EXPERT = re.compile(r"\.experts\.(gate_up_proj|down_proj)\.(raw|table|meta|idx|esc|bits|roff)$")


def packed_specs(path: Path, raws: dict | None = None, present_only: bool = False) -> dict:
    """HF weight name -> {part: (shape, mlx dtype name)} for every packed weight (format 1
    or 2, told apart by their parts). raws, when given, receives where each weight's raw bytes
    are on file (name -> st.TensorInfo). present_only: the directory may lack some of the files
    its index names (a partial load); the weights of the files it has are listed."""
    files = [f for f in st.shard_files(path) if not present_only or f.exists()]
    return specs_from({t.name: t for f in files for t in st.file_tensors(f)}, raws)


def specs_from(infos: dict, raws: dict | None = None) -> dict:
    """packed_specs from the tensors themselves (name -> st.TensorInfo)."""
    out = {}
    for n in infos:
        if not n.endswith(".raw"):
            continue
        name = n[: -len(".raw")]
        parts = PARTS["1"] if f"{name}.idx" in infos else PARTS["2"] if f"{name}.bits" in infos else None
        if parts:
            out[name] = {p: (list(infos[f"{name}.{p}"].shape), DTYPES[infos[f"{name}.{p}"].dtype]) for p in parts}
            if raws is not None:
                raws[name] = infos[n]
    return out


def _module_paths(sanitize, names) -> dict:
    """HF weight name -> module path, via the model's sanitize on placeholder arrays."""
    marks = {f"{n}.raw": mx.zeros((1,), dtype=mx.uint8) for n in names}
    ids = {id(a): n[: -len(".raw")] for n, a in marks.items()}
    out = {}
    for key, a in sanitize(dict(marks)).items():
        name = ids.get(id(a))
        e = _EXPERT.search(key)
        if name is not None and e:
            out[name] = key[: e.start()] + ".experts.switch_glu#" + e.group(1)
            continue
        if name is None or not key.endswith(".weight.raw"):
            raise ValueError(f"sanitize changed packed weight {key}; not supported")
        out[name] = key[: -len(".weight.raw")]
    return out


def _get(root, path: str):
    obj = root
    for c in path.split("."):
        obj = obj[int(c)] if isinstance(obj, list) else getattr(obj, c)
    return obj


def _set(root, path: str, module) -> None:
    parent_path, _, leaf = path.rpartition(".")
    parent = _get(root, parent_path) if parent_path else root
    if isinstance(parent, list):
        parent[int(leaf)] = module
    else:
        setattr(parent, leaf, module)


def swap_modules(model: nn.Module, specs: dict, sanitize=lambda w: w, raws: dict | None = None) -> list[str]:
    """Replace the modules behind packed weights; returns packed names with no module. raws:
    where each weight's raw bytes are on file (packed_specs), kept on the modules whose
    transcode reads them from there."""
    unused = []
    experts = {}
    for name, path in _module_paths(sanitize, specs).items():
        if "#" in path:
            path, role = path.split("#")
            experts.setdefault(path, {})[role] = specs[name]
            continue
        try:
            old = _get(model, path)
        except (AttributeError, IndexError, KeyError):
            unused.append(name)
            continue
        transposed = getattr(old, "stored_transposed", False)  # the checkpoint holds [.., in, out]
        if isinstance(old, nn.Embedding):
            new = BinadeEmbedding(specs[name], gather_only=classify(name, tuple(specs[name]["raw"][0]), "BF16").cls == "ple")
        elif getattr(old, "packed_as", None) == "dense":
            new = BinadeDense(specs[name], old)
        elif isinstance(old, SwitchLinear):
            new = BinadeSwitchLinear(specs[name], transposed)
        elif isinstance(old, nn.Linear):
            new = BinadeLinear(specs[name], bias="bias" in old, transposed=transposed)
        else:
            raise TypeError(f"{path}: cannot pack a {type(old).__name__}")
        lost = sorted(set(old.parameters()) - set(new.parameters()))
        if lost:  # sanitize would drop the tensor as one without a parameter, and the model would compute without it
            raise TypeError(f"{path}: a packed {type(old).__name__} has no place for its {', '.join(lost)}")
        if transposed and raws and name in raws:
            new._raw_file = raws[name]
        _set(model, path, new)
    for path, parts in experts.items():
        old = _get(model, path)
        if set(parts) != {"gate_up_proj", "down_proj"} or type(old).__name__ != "SwitchGLU":
            raise TypeError(f"{path}: cannot pack experts {sorted(parts)} into a {type(old).__name__}")
        lost = sorted(k for k, _ in tree_flatten(old.parameters()) if k not in ("gate_proj.weight", "up_proj.weight", "down_proj.weight"))
        if lost:
            raise TypeError(f"{path}: packed experts have no place for the SwitchGLU's {', '.join(lost)}")
        _set(model, path, BinadeSwitchGLU(parts["gate_up_proj"], parts["down_proj"], old.activation))
    return unused


def model_classes(specs: dict | None = None, dropped: list | None = None, raws: dict | None = None):
    """get_model_classes for mlx_lm.load_model: swaps packed modules (if specs) and drops
    checkpoint tensors the model has no parameter for (appended to `dropped`). The model keeps
    the names of the parameters its files gave it (`_loaded`), which a partial load checks."""

    def classes(config):
        model_type = MODEL_TYPE_ALIASES.get(config["model_type"], config["model_type"])
        if model_type in OWN_MODELS:
            own = importlib.import_module(OWN_MODELS[model_type])
            model_class, args_class = own.Model, own.ModelArgs
        else:
            model_class, args_class = _get_classes({**config, "model_type": model_type})
        base_sanitize = getattr(model_class, "sanitize", None)

        class Wrapped(model_class):
            def __init__(self, args):
                super().__init__(args)
                if specs:
                    swap_modules(self, specs, (lambda w: base_sanitize(self, w)) if base_sanitize else (lambda w: w), raws)

            def sanitize(self, weights):
                w = base_sanitize(self, weights) if base_sanitize else weights
                w = {_EXPERT.sub(r".experts.switch_glu.\1.\2", k): v for k, v in w.items()}
                params = {k for k, _ in tree_flatten(self.parameters())}
                if dropped is not None:
                    dropped.extend(sorted(k for k in w if k not in params))
                self._loaded = {k for k in w if k in params}
                return {k: v for k, v in w.items() if k in params}

        return Wrapped, args_class

    return classes


MX_DTYPE = {"BOOL": "bool_", "U8": "uint8", "I8": "int8", "U16": "uint16", "I16": "int16", "F16": "float16", "BF16": "bfloat16", "U32": "uint32", "I32": "int32",
            "F32": "float32", "U64": "uint64", "I64": "int64"}


def skeleton(config: dict, tensors: list, reference: bool = False) -> nn.Module:
    """The model as load_packed_model builds it (or, with reference, as mlx-lm builds the stock
    BF16 one), from its tensors' names, dtypes and shapes alone (st.TensorInfo): the same
    classes, the same swapped modules, the same sanitize, and every array a placeholder that is
    never evaluated. For asking what a model holds once loaded while its weights are elsewhere
    (binade.mlx.plan)."""
    weights = {t.name: mx.zeros(t.shape, dtype=getattr(mx, MX_DTYPE[t.dtype])) for t in tensors}
    specs = None if reference else specs_from({t.name: t for t in tensors})
    model_class, args_class = model_classes(specs, [])(config)
    model = model_class(args_class.from_dict(config))
    model.load_weights(list(model.sanitize(weights).items()), strict=False)
    return model


def load_packed_model(path, lazy: bool = True, strict: bool = True):
    """(model, config) for a Binade-packed model directory. strict=False loads a directory that
    holds only some of the model's files (a pipeline stage given the shards of its layers): the
    parameters of the other files keep their lazy placeholders, and the caller checks
    model._loaded for the ones it runs."""
    path = Path(path)
    q = pack_meta(path) or {}
    if str(q.get("version")) not in PARTS:
        raise ValueError(f"{path}: not a Binade model ({q})")
    dropped, raws = [], {}
    model, config = load_model(path, lazy=lazy, strict=strict, get_model_classes=model_classes(packed_specs(path, raws, present_only=not strict), dropped, raws))
    config["binade_dropped"] = dropped
    return model, config


def load(path, lazy: bool = True, cache_limit_gb: float | None = 8, tokenizer_config: dict | None = None):
    """(model, tokenizer, dropped checkpoint tensors) for a Binade-packed model: a directory, a
    cached HF repo id, or an HF repo id to download (st.fetch).

    Sets MLX's buffer cache limit (global) unless cache_limit_gb is None: the slow runtime
    frees and reallocates large decode buffers every call, and with the default unbounded
    cache MLX keeps them until the system compresses memory (E4B decode step: 30 to 55 s
    unbounded, 3.0 s at 8 GB, 4.6 s at 1 GB, measured on the 48 GB M4 Max)."""
    if cache_limit_gb is not None:
        mx.set_cache_limit(int(cache_limit_gb * (1 << 30)))
    path = st.fetch(str(path))
    model, config = load_packed_model(path, lazy)
    tok = load_tokenizer(Path(path), tokenizer_config, eos_token_ids=config.get("eos_token_id", None))
    return model, tok, config["binade_dropped"]


def load_reference(path, lazy: bool = True):
    """Stock BF16 model through the same path minus packing: (model, tokenizer, dropped)."""
    dropped = []
    model, config = load_model(Path(path), lazy=lazy, strict=True, get_model_classes=model_classes(None, dropped))
    return model, load_tokenizer(Path(path), eos_token_ids=config.get("eos_token_id", None)), dropped


def _stream(layer, reload) -> None:
    """Make `layer` drop its weights after each call: outputs and cache are evaluated, then
    the parameters are replaced by fresh lazy arrays that hold no data until the next call."""
    base = type(layer)

    def call(self, *args, **kwargs):
        out = base.__call__(self, *args, **kwargs)
        cache = args[2] if len(args) > 2 else kwargs.get("cache")
        live = tree_flatten(out) + tree_flatten(cache.state if cache is not None else [])
        mx.eval([a for _, a in live if isinstance(a, mx.array)])
        self.update(reload())
        mx.clear_cache()
        return out

    layer.__class__ = type(f"Streamed{base.__name__}", (base,), {"__call__": call})


def load_streamed_model(path):
    """(model, config, dropped): stock BF16 model for checking models that do not fit in
    memory. Each decoder layer reads its weights from the checkpoint when called and
    releases them afterwards, so only one layer (plus embeddings and norms) is resident.
    Every forward pass reads the checkpoint once; meant for a prompt and a few tokens."""
    path = Path(path)
    dropped = []
    model, config = load_model(path, lazy=True, strict=True, get_model_classes=model_classes(None, dropped))
    n_dropped = len(dropped)
    files = st.shard_files(path)
    layers = model.layers
    layers_path = next(name for name, m in model.named_modules() if m is layers[0]).rsplit(".", 1)[0]

    def reload(i):
        pat = re.compile(rf"\.layers\.{i}\.")
        w = {}
        for f in files:
            w.update({k: v for k, v in mx.load(str(f)).items() if pat.search(k)})
        w = model.sanitize(w)
        del dropped[n_dropped:]
        pre = f"{layers_path}.{i}."
        return tree_unflatten([(k[len(pre) :], v) for k, v in w.items() if k.startswith(pre)])

    for i, layer in enumerate(layers):
        _stream(layer, lambda i=i: reload(i))
        layer.update(reload(i))  # drop the arrays load_model attached; nothing was read yet
    return model, config, dropped


def load_reference_streamed(path):
    """(model, tokenizer, dropped) for load_streamed_model."""
    model, config, dropped = load_streamed_model(path)
    return model, load_tokenizer(Path(path), eos_token_ids=config.get("eos_token_id", None)), dropped


def load_quantized_reference(path, bits: int = 8, group_size: int = 64):
    """Stock model quantized with mlx-lm's own quantize_model (affine, the model's
    quant_predicate), the usual lossy alternative: (model, tokenizer, dropped). Loads BF16
    lazily and evaluates one layer at a time, so peak memory stays near the quantized size."""
    from mlx_lm.utils import quantize_model

    path = Path(path)
    dropped = []
    model, config = load_model(path, lazy=True, strict=True, get_model_classes=model_classes(None, dropped))
    model, config = quantize_model(model, config, group_size, bits)
    for layer in model.layers:
        mx.eval(layer.parameters())
    mx.eval(model.parameters())
    return model, load_tokenizer(path, eos_token_ids=config.get("eos_token_id", None)), dropped
