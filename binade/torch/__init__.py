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

`tensors` and `state_dict` give the checkpoint's tensors as stored, without transformers.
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
    `path`: a packed model directory or a Binade repo id on the Hugging Face Hub. `gpu`: decode
    the exponent streams with the MLX kernel (Metal or CUDA); False uses the numpy decoder
    (about 20 M weights per second)."""
    packed = st.fetch(str(path), revision)
    if gpu:
        try:
            import mlx.core  # noqa: F401
        except Exception:  # no usable MLX backend here: the numpy decoder still gives the same bits
            gpu = False
    pm = PackedModel(packed, gpu=gpu)
    for name in pm.names():
        info = pm.info(name)
        if name in pm.packed:
            out = torch.empty(info.shape, dtype=torch.bfloat16, device=device)
            flat = out.view(-1, info.shape[-1])
            for r0, r1, u in pm.rows(name):
                flat[r0:r1] = _from_numpy(u, "BF16", device)
        else:
            out = _from_numpy(st.read(info), info.dtype, device).reshape(info.shape)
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


def load(path, device="cpu", model_class=None, tokenizer: bool = True, gpu: bool = True, revision: str | None = None):
    """(model, tokenizer): the transformers model the checkpoint was saved from (the class in the
    pack's config, or `model_class`) holding the original BF16 weights on `device`, in eval mode,
    as that class's from_pretrained(source, dtype=torch.bfloat16) gives it, and the pack's
    tokenizer (None with tokenizer=False). Tensors the model has no place for are skipped with
    a warning, as from_pretrained skips them. Raises if the pack does not fill every parameter
    (a class whose names differ from the checkpoint's, which transformers renames while
    loading): `binade unpack` then writes the original checkpoint for from_pretrained itself."""
    import warnings

    from transformers import AutoConfig, AutoTokenizer

    packed = st.fetch(str(path), revision)
    config = AutoConfig.from_pretrained(packed)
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

    result = model.load_state_dict({n: cast(n, t) for n, t in tensors(packed, device, gpu)}, strict=False, assign=True)
    model.tie_weights()  # tied heads follow the assigned embedding
    empty = [n for n, p in model.named_parameters() if p.device.type == "meta"]
    if empty:
        raise ValueError(f"{path}: {len(empty)} parameters of {type(model).__name__} the pack does not fill: {empty[:8]} (tensors it does not take: {result.unexpected_keys[:8]})")
    if result.unexpected_keys:
        warnings.warn(f"{path}: {len(result.unexpected_keys)} tensors {type(model).__name__} does not take were skipped: {result.unexpected_keys[:4]}")
    model.to(device).eval()
    return model, (AutoTokenizer.from_pretrained(packed) if tokenizer else None)
