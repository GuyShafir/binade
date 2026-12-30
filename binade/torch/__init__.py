"""PyTorch: a Binade pack loaded as the original BF16 weights.

    from binade.torch import load
    model, tokenizer = load("Binade/Llama-3.1-8B-Instruct", device="cuda")

The pack's exponent streams are decoded at load (binade.unpack: on the GPU by default) into
the tensors the source checkpoint held, bit for bit, and handed to the stock transformers
model in BF16. Everything PyTorch computes afterwards is PyTorch's own arithmetic on the
original weights, so outputs are those of the original model in PyTorch. What the pack saves
here is the download and the read from disk (about two thirds of BF16); the loaded model
takes BF16's memory. (Computing from the compressed layout, which is what saves memory, is
the MLX runtime: binade.mlx.)

    model, tokenizer = load("Binade/Llama-3.1-8B-Instruct", device="cuda", packed=True)

keeps the weights packed on the GPU instead (about 12 bits a weight) and rebuilds each one as
BF16 just before PyTorch's product reads it (binade.torch.packed). The outputs are still the
stock model's; memory drops by about a fifth and decoding runs at about half the stock speed,
because every pass writes the BF16 weights again before it reads them.

`tensors` and `state_dict` give the checkpoint's tensors as stored, without transformers.

A model that needs several GPUs loads with `device_map`, as from_pretrained takes it:

    model, tokenizer = load("Binade/Llama-3.1-8B-Instruct", device_map="auto")

The map is computed by transformers' own code from the model's sizes and each GPU's free
memory, every tensor is decoded straight onto the device its module was given, and the model
is dispatched the way from_pretrained dispatches it.
"""

from contextlib import contextmanager

import numpy as np
import torch

from .. import st
from ..unpack import PackedModel

_TORCH_DTYPE = {"BF16": torch.bfloat16}  # st.read returns BF16 as uint16 bit patterns


def _from_numpy(a: np.ndarray, dtype: str, device) -> torch.Tensor:
    if dtype == "BF16" or a.dtype == np.uint16:
        a = a.view(np.int16)  # same bits; torch has no arithmetic on uint16 but views are free
    if not a.flags.writeable:
        a = np.array(a)
    t = torch.from_numpy(a)
    if dtype in _TORCH_DTYPE:
        t = t.view(_TORCH_DTYPE[dtype])
    return t.to(device)


def tensors(path, device="cpu", gpu: bool = True, revision: str | None = None):
    """Yield (name, tensor) for every tensor of the source checkpoint, in file order: packed
    weights decoded to torch.bfloat16 with the original bits, the rest in their stored dtype.
    `path`: a packed model directory or a Binade repo id on the Hugging Face Hub. `device`: one
    device, or a function of the tensor's name (a model spread over several GPUs). `gpu`: decode
    the exponent streams with the MLX kernel (Metal or CUDA); False uses the numpy decoder
    (about 20 M weights per second)."""
    packed = st.fetch(str(path), revision)
    if gpu:
        try:
            import mlx.core  # noqa: F401
        except Exception:  # no usable MLX backend here: the numpy decoder still gives the same bits
            gpu = False
    pm = PackedModel(packed, gpu=gpu)
    place = device if callable(device) else lambda name: device
    for name in pm.names():
        info = pm.info(name)
        dev = place(name)
        if name in pm.packed:
            out = torch.empty(info.shape, dtype=torch.bfloat16, device=dev)
            flat = out.view(-1, info.shape[-1])
            for r0, r1, u in pm.rows(name):
                flat[r0:r1] = _from_numpy(u, "BF16", dev)
        else:
            out = _from_numpy(st.read(info), info.dtype, dev).reshape(info.shape)
        yield name, out
    if gpu:
        import mlx.core as mx

        mx.clear_cache()  # hand the decoder's GPU memory back before PyTorch needs it


def state_dict(path, device="cpu", gpu: bool = True, revision: str | None = None) -> dict:
    """The source checkpoint's state dict, decoded from the pack."""
    return dict(tensors(path, device, gpu, revision))


@contextmanager
def _empty_parameters():
    """Modules built inside register their parameters without memory (on the meta device), so a
    model is constructed in seconds and its weights are assigned afterwards. Buffers are built
    as usual (a model computes some of them in its constructor)."""
    register = torch.nn.Module.register_parameter

    def register_empty(module, name, param):
        register(module, name, param)
        if param is not None:
            module._parameters[name] = torch.nn.Parameter(param.detach().to("meta"), requires_grad=param.requires_grad)

    torch.nn.Module.register_parameter = register_empty
    try:
        yield
    finally:
        torch.nn.Module.register_parameter = register


def model_class(config):
    """The transformers class a checkpoint was saved from (config.architectures), whose parameter
    names are the checkpoint's own; AutoModelForCausalLM if the config names none this
    transformers has."""
    import transformers

    for name in getattr(config, "architectures", None) or []:
        cls = getattr(transformers, name, None)
        if cls is not None:
            return cls
    return transformers.AutoModelForCausalLM


def _device_map(model, device_map, max_memory) -> dict:
    """The module -> device map from_pretrained(device_map=..., max_memory=...) would use for
    this model: transformers' own resolution ("auto", "balanced", "sequential", a device, or a
    map given in full), from the sizes of the model's still empty parameters."""
    try:
        from transformers.integrations.accelerate import _get_device_map, check_and_set_device_map
    except ImportError as e:
        raise ImportError("device_map needs transformers 5 or later and accelerate (pip install accelerate)") from e
    device_map = _get_device_map(model, check_and_set_device_map(device_map), max_memory, None)
    if "disk" in device_map.values():
        raise ValueError("this model does not fit the devices given (the map sends some modules to disk): binade unpack writes the checkpoint for from_pretrained's disk offload")
    return device_map


def _placer(device_map: dict):
    """name -> device, by the longest module prefix the map holds (as transformers expands a map)."""
    keys = sorted((k for k in device_map if k), key=len, reverse=True)

    def place(name: str):
        for k in keys:
            if name == k or name.startswith(k + "."):
                return device_map[k]
        return device_map.get("", "cpu")

    return place


def _as_from_pretrained(model, packed, device_map, use_kernels) -> None:
    """What from_pretrained does to a model once its weights are in. Hub kernels: transformers 5.25
    on replaces some layers by kernels from the Hub unless told not to (use_kernels=False, or
    USE_HUB_KERNELS=NO in the environment; on CUDA an RMSNorm compiled by Triton), earlier
    versions only when asked. The generation config: the checkpoint's generation_config.json, not
    the one a bare model derives from its config."""
    if hasattr(model, "set_use_kernels"):
        import inspect

        try:
            from transformers.integrations import hub_kernels

            enabled = getattr(hub_kernels, "_kernels_enabled", None)
        except ImportError:
            enabled = None
        if callable(enabled):  # 5.25 on: on by default, unless the environment turns kernels off
            use = enabled() and (True if use_kernels is None else bool(use_kernels))
        else:  # earlier: off unless asked for
            use = bool(use_kernels)
        four = "device_map" in inspect.signature(model.set_use_kernels).parameters
        model.set_use_kernels(*((use, None, None, device_map) if four else (use, None)))
    if model.can_generate():
        from transformers import GenerationConfig

        try:
            model.generation_config = GenerationConfig.from_pretrained(packed)
        except OSError:  # no generation_config.json: the generation parameters of config.json, as from_pretrained falls back
            model.generation_config = GenerationConfig.from_pretrained(packed, config_file_name="config.json", _from_model_config=True)


def load(path, device="cpu", model_class=None, tokenizer: bool = True, gpu: bool = True, revision: str | None = None, device_map=None, max_memory=None, use_kernels=None, packed: bool = False):
    """(model, tokenizer): the transformers model the checkpoint was saved from (the class in the
    pack's config, or `model_class`) holding the original BF16 weights on `device`, in eval mode,
    as that class's from_pretrained(source, dtype=torch.bfloat16) gives it, and the pack's
    tokenizer (None with tokenizer=False). Tensors the model has no place for are skipped with
    a warning, as from_pretrained skips them. Raises if the pack does not fill every parameter
    (a class whose names differ from the checkpoint's, which transformers renames while
    loading): `binade unpack` then writes the original checkpoint for from_pretrained itself.

    `device_map` ("auto", "balanced", "sequential", or a module -> device map) and `max_memory`
    spread the model over several devices as from_pretrained does with the same arguments;
    `device` is then not used. The map is left on the model as hf_device_map. `use_kernels` is
    from_pretrained's argument of that name (_as_from_pretrained).

    `packed`: the linear layers and plain embedding tables keep their weights in the R4 layout
    (about 12.07 bits a weight in memory) and rebuild each as BF16 for the product that uses it
    (binade.torch.packed); outputs are the stock model's. The BF16 checkpoint is never whole in
    memory: each tensor is packed as it is decoded."""
    import warnings

    from transformers import AutoConfig, AutoTokenizer

    src = st.fetch(str(path), revision)
    config = AutoConfig.from_pretrained(src)
    default = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)  # as from_pretrained(dtype=torch.bfloat16) builds it: buffers a model derives at construction take this dtype
    try:
        with _empty_parameters():
            cls = model_class or globals()["model_class"](config)
            model = cls._from_config(config) if hasattr(cls, "_from_config") else cls.from_config(config)
    finally:
        torch.set_default_dtype(default)
    # from_pretrained(dtype=bfloat16) casts every floating tensor of the checkpoint to BF16 (the few
    # a checkpoint stores in float32, too), except in modules the model keeps in float32
    keep = set(getattr(model, "_keep_in_fp32_modules", None) or ()) | set(getattr(model, "_keep_in_fp32_modules_strict", None) or ())

    def cast(name, t):
        if not t.is_floating_point():
            return t
        return t.to(torch.float32 if keep & set(name.split(".")) else torch.bfloat16)

    if device_map is not None:
        device_map = _device_map(model, device_map, max_memory)
        device = _placer(device_map)
    if packed:
        from . import packed as pk

        modules, rest = dict(model.named_modules()), {}
        for n, t in tensors(src, device, gpu):
            t = cast(n, t)
            if not pk.install(model, modules, n, t):
                rest[n] = t
            del t
        result = model.load_state_dict(rest, strict=False, assign=True)
        pk.tie(model)  # a head tied to a packed table shares its arrays
    else:
        result = model.load_state_dict({n: cast(n, t) for n, t in tensors(src, device, gpu)}, strict=False, assign=True)
        model.tie_weights()  # tied heads follow the assigned embedding
    empty = [n for n, p in model.named_parameters() if p.device.type == "meta"]
    if empty:
        raise ValueError(f"{path}: {len(empty)} parameters of {type(model).__name__} the pack does not fill: {empty[:8]} (tensors it does not take: {result.unexpected_keys[:8]})")
    if result.unexpected_keys:
        warnings.warn(f"{path}: {len(result.unexpected_keys)} tensors {type(model).__name__} does not take were skipped: {result.unexpected_keys[:4]}")
    several = device_map is not None and len(set(device_map.values())) > 1
    if device_map is None:
        model.to(device)
    elif not several:
        model.to(next(iter(device_map.values())))
        model.hf_device_map = device_map
    model.eval()
    _as_from_pretrained(model, src, device_map, use_kernels)
    if several:  # buffers move and the hooks that carry activations between devices go on, as in from_pretrained
        from transformers.integrations.accelerate import accelerate_dispatch

        accelerate_dispatch(model, None, device_map, None, None, False)
    return model, (AutoTokenizer.from_pretrained(src) if tokenizer else None)
