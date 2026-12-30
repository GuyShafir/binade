"""PyTorch: the weights held on the GPU in the R4 layout, each one rebuilt as BF16 for the
product that uses it.

    from binade.torch import load
    model, tokenizer = load("Binade/Llama-3.1-8B-Instruct", device="cuda", packed=True)

The model is the stock transformers model with its linear layers and plain embedding tables
replaced. A PackedLinear holds its weight as the raw bytes (sign and mantissa) and 4-bit
exponent codes, about 12.07 bits a weight (binade.mlx.r4 describes the layout); its forward
decodes the weight into a scratch buffer of BF16 and calls torch.nn.functional.linear on it. The
product is PyTorch's own on the original bits, so an output is the stock model's output for the
same call whatever cuBLAS PyTorch ships. The price is the decode before every product: each
weight is read packed, written as BF16 and read again by the product.

`convert(model)` packs a model that is already loaded. One scratch buffer per GPU, the size of
the largest packed weight, serves every layer in turn, so a model must run its layers one
after the other on one stream (as transformers does) and without autograd.

The decode kernel is the one of binade.mlx.cuda_kernels, compiled by NVRTC and launched through
the CUDA driver on PyTorch's context and stream (ctypes; the libraries PyTorch's wheels bring).
Off CUDA, and for the rows an embedding lookup asks for, `decode_rows` does the same with
array operations.
"""

import ctypes
import glob
import os
import re

import torch
import torch.nn.functional as F
from torch import nn

from ..format import TILE

CHUNK = 1 << 24  # weights encoded, or decoded by array operations, at a time
ARRAYS = ("raw", "codes", "flags", "esc", "table", "row_esc")


def _bits(w: torch.Tensor) -> torch.Tensor:
    """BF16 values as int32 bit patterns, 0 to 65535."""
    return w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF


def packable(w: torch.Tensor) -> bool:
    return w.dtype == torch.bfloat16 and w.dim() == 2 and w.shape[1] % 4 == 0 and w.numel() > 0 and w.device.type != "meta"


def encode(w: torch.Tensor) -> dict:
    """R4 arrays of a BF16 weight [N, K], K % 4 == 0, on the weight's device.

    raw [N, K] uint8: sign bit and the 7 mantissa bits. codes [N * T, 32] int16 (T tiles of 128
    weights a row): four 4-bit codes a word, the rank of the weight's exponent among the tensor's
    exponents by frequency, 15 for every rank from 15 up. Those exponents follow in `esc`, in row
    order, row r's starting at row_esc[r] (uint32 bits in an int32); flags [N * T] marks the tiles
    that hold any. table [256] uint8: rank -> exponent. A last tile past K is padded with code 0."""
    if not packable(w):
        raise ValueError(f"R4 packs a BF16 matrix with K % 4 == 0, got {w.dtype} {tuple(w.shape)}")
    N, K = w.shape
    T = -(-K // TILE)
    step = max(1, CHUNK // K)
    dev = w.device
    counts = torch.zeros(256, dtype=torch.int64, device=dev)
    for r0 in range(0, N, step):
        counts += torch.bincount(((_bits(w[r0 : r0 + step]) >> 7) & 0xFF).reshape(-1).long(), minlength=256)
    table = torch.argsort(counts, descending=True, stable=True)
    rank_of = torch.empty(256, dtype=torch.int64, device=dev)
    rank_of[table] = torch.arange(256, device=dev)
    raw = torch.empty((N, K), dtype=torch.uint8, device=dev)
    codes = torch.empty((N * T, 32), dtype=torch.int16, device=dev)
    flags = torch.empty((N * T,), dtype=torch.uint8, device=dev)
    per_row = torch.empty((N,), dtype=torch.int64, device=dev)
    esc = []
    for r0 in range(0, N, step):
        u = _bits(w[r0 : r0 + step])
        n = u.shape[0]
        raw[r0 : r0 + n] = (((u >> 8) & 0x80) | (u & 0x7F)).to(torch.uint8)
        e = (u >> 7) & 0xFF
        rank = rank_of[e.long()]
        hit = rank >= 15
        esc.append(e[hit].to(torch.uint8))
        per_row[r0 : r0 + n] = hit.sum(1)
        q = rank.clamp_(max=15).to(torch.int32)
        if T * TILE != K:
            q = F.pad(q, (0, T * TILE - K))
        flags[r0 * T : (r0 + n) * T] = (q.view(n * T, TILE) == 15).any(1)
        q = q.view(n * T, 32, 4)
        codes[r0 * T : (r0 + n) * T] = (q[..., 0] | (q[..., 1] << 4) | (q[..., 2] << 8) | (q[..., 3] << 12)).to(torch.int16)
        del u, e, rank, hit, q
    starts = torch.cumsum(per_row, 0) - per_row
    if int(per_row.sum()) >= 1 << 32:
        raise ValueError("more than 2^32 escaped exponents in one tensor")
    return {
        "raw": raw,
        "codes": codes,
        "flags": flags,
        "esc": torch.cat(esc + [torch.zeros(1, dtype=torch.uint8, device=dev)]),
        "table": table.to(torch.uint8),
        "row_esc": starts.to(torch.int32),  # wraps past 2^31: the bits are the uint32 the kernel reads
    }


def decode_rows(a: dict, rows: torch.Tensor | None = None) -> torch.Tensor:
    """BF16 [n, K]: storage rows `rows` (1-D integers; every row when None) of R4 arrays, by array
    operations on the arrays' device. The reference for the kernel, the decoder off CUDA, and
    what an embedding lookup runs."""
    raw = a["raw"]
    N, K = raw.shape
    T = -(-K // TILE)
    dev = raw.device
    if rows is None:
        step = max(1, CHUNK // K)
        parts = [decode_rows(a, torch.arange(r0, min(N, r0 + step), device=dev)) for r0 in range(0, N, step)]
        return parts[0] if len(parts) == 1 else torch.cat(parts)
    rows = rows.reshape(-1).long()
    n = rows.shape[0]
    g = a["codes"].view(N, T * 32)[rows].to(torch.int32) & 0xFFFF
    shifts = torch.tensor([0, 4, 8, 12], dtype=torch.int32, device=dev)
    c = ((g.unsqueeze(-1) >> shifts) & 15).view(n, T * TILE)[:, :K]
    e = a["table"].to(torch.int32)[c.long()]
    hit = c == 15
    start = a["row_esc"][rows].long() & 0xFFFFFFFF
    pos = start[:, None] + torch.cumsum(hit, 1) - 1
    e = torch.where(hit, a["esc"].to(torch.int32)[pos.clamp_(min=0)], e)
    r = raw[rows].to(torch.int32)
    return (((r & 0x80) << 8) | (e << 7) | (r & 0x7F)).to(torch.int16).view(torch.bfloat16)


SOURCE_DECODE = r"""
// One warp per output row, lane l owning weights 4l..4l+3 of each tile of 128: one 32-bit load of
// raw bytes and one 8-byte store of four BF16 values per lane and tile. Output row r is storage
// row row0 + r.
extern "C" __global__ void binade_r4_decode(
    const unsigned char* raw, const unsigned short* codes, const unsigned char* flags,
    const unsigned char* esc, const unsigned char* tbl, const unsigned int* row_esc,
    unsigned short* out, long long N, int K, int T, long long row0)
{
    __shared__ unsigned char lut[16];
    if (threadIdx.x < 16) { lut[threadIdx.x] = tbl[threadIdx.x]; }
    __syncthreads();
    const unsigned int lane = threadIdx.x % 32;
    const long long orow = (long long)blockIdx.x * 8 + (long long)(threadIdx.x / 32);
    if (orow >= N) { return; }
    const long long row = row0 + orow;
    unsigned int epos = row_esc[row];
    const unsigned int* rw = (const unsigned int*)(raw + row * K);
    const unsigned short* cw = codes + row * T * 32;
    const unsigned char* fl = flags + row * T;
    unsigned long long* o = (unsigned long long*)(out + orow * K);
    for (int t = 0; t < T; t++) {
        const bool in = t * 128 + (int)lane * 4 < K;
        const unsigned int f = fl[t];
        const unsigned int g4 = cw[t * 32 + lane];
        const unsigned int r = in ? rw[t * 32 + lane] : 0u;
        unsigned int c[4], e[4];
        for (int j = 0; j < 4; j++) { c[j] = (g4 >> (4 * j)) & 15u; e[j] = lut[c[j]]; }
        if (f) {
            unsigned int cnt = 0;
            for (int j = 0; j < 4; j++) { cnt += c[j] == 15u ? 1u : 0u; }
            unsigned int incl = cnt;
            for (int s = 1; s < 32; s <<= 1) { unsigned int v = __shfl_up_sync(0xffffffffu, incl, s); if (lane >= (unsigned int)s) incl += v; }
            unsigned int q = epos + incl - cnt;
            for (int j = 0; j < 4; j++) { if (c[j] == 15u) { e[j] = esc[q]; q++; } }
            epos += __shfl_sync(0xffffffffu, incl, 31);
        }
        if (in) {
            unsigned long long u = 0;
            for (int j = 0; j < 4; j++) {
                const unsigned int rj = (r >> (8 * j)) & 0xFFu;
                u |= (unsigned long long)(((rj & 0x80u) << 8) | (e[j] << 7) | (rj & 0x7Fu)) << (16 * j);
            }
            o[t * 32 + lane] = u;
        }
    }
}
"""

_LIBS = []  # [NVRTC libraries as ((major, minor), library), the ones the driver takes first; the CUDA driver]
_FUNCTIONS = {}  # (kernel name, device index) -> CUfunction
_SCRATCH = {}  # device index -> flat BF16 tensor


def _libs():
    """The NVRTC libraries of the nvidia wheels in this environment (else the system's) and the
    CUDA driver, loaded once. A driver loads PTX up to its own CUDA version, and PyTorch's wheels
    can bring a newer NVRTC than the driver (CUDA 13.2 wheels on a 13.0 driver): the compilers
    are ordered with those not newer than the driver first, newest first."""
    if not _LIBS:
        import ctypes.util
        import importlib.util

        cuda = ctypes.CDLL("libcuda.so.1")
        v, u = ctypes.c_void_p, ctypes.c_uint
        cuda.cuLaunchKernel.argtypes = [v, u, u, u, u, u, u, u, v, v, v]
        cuda.cuLaunchKernel.restype = ctypes.c_int
        n = ctypes.c_int()
        cuda.cuDriverGetVersion(ctypes.byref(n))
        driver = (n.value // 1000, n.value % 1000 // 10)
        found = []
        spec = importlib.util.find_spec("nvidia")
        for root in spec.submodule_search_locations if spec else []:
            found += glob.glob(os.path.join(root, "**", "libnvrtc.so*"), recursive=True)
        system = ctypes.util.find_library("nvrtc")
        compilers = []
        for path in sorted(found) + ([system] if system else []):
            try:
                for b in glob.glob(os.path.join(os.path.dirname(path), "libnvrtc-builtins.so*")):
                    ctypes.CDLL(b, mode=ctypes.RTLD_GLOBAL)
                lib = ctypes.CDLL(path)
                major, minor = ctypes.c_int(), ctypes.c_int()
                lib.nvrtcVersion(ctypes.byref(major), ctypes.byref(minor))
            except (OSError, AttributeError):
                continue
            if (major.value, minor.value) not in [c[0] for c in compilers]:
                compilers.append(((major.value, minor.value), lib))
        if not compilers:
            raise RuntimeError("the packed runtime needs NVRTC (libnvrtc.so, in the nvidia-cuda-nvrtc wheel PyTorch depends on)")
        compilers.sort(key=lambda c: (c[0] > driver, -c[0][0], -c[0][1]))
        _LIBS.extend([compilers, cuda, driver])
    return _LIBS


def _ptx(nvrtc, source: str, name: str, index: int) -> bytes:
    """PTX of `source` for GPU `index`'s architecture (the compiler's default one if it does not know the GPU's)."""
    prog = ctypes.c_void_p()
    if nvrtc.nvrtcCreateProgram(ctypes.byref(prog), source.encode(), b"binade.cu", 0, None, None):
        raise RuntimeError("nvrtcCreateProgram failed")
    major, minor = torch.cuda.get_device_capability(index)
    for opts in ([f"--gpu-architecture=sm_{major}{minor}".encode(), b"-std=c++17"], [b"-std=c++17"]):
        rc = nvrtc.nvrtcCompileProgram(prog, len(opts), (ctypes.c_char_p * len(opts))(*opts))
        if rc == 0:
            break
    size = ctypes.c_size_t()
    if rc:
        nvrtc.nvrtcGetProgramLogSize(prog, ctypes.byref(size))
        log = ctypes.create_string_buffer(size.value)
        nvrtc.nvrtcGetProgramLog(prog, log)
        nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
        raise RuntimeError(f"NVRTC could not compile {name}: {log.value.decode(errors='replace')}")
    nvrtc.nvrtcGetPTXSize(prog, ctypes.byref(size))
    ptx = ctypes.create_string_buffer(size.value)
    nvrtc.nvrtcGetPTX(prog, ptx)
    nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))
    return ptx.value


def _function(name: str, source: str, index: int):
    """The kernel `name` of `source` for GPU `index`, compiled and loaded into PyTorch's context
    there, once. Each compiler is tried until the driver loads its PTX; failing all, the first
    one's PTX is offered again under the PTX version of the driver's own CUDA release (the
    kernels here use nothing newer)."""
    fn = _FUNCTIONS.get((name, index))
    if fn is not None:
        return fn
    compilers, cuda, driver = _libs()
    with torch.cuda.device(index):
        torch.zeros(1, device=f"cuda:{index}")  # PyTorch's context exists and is this thread's
        ctx = ctypes.c_void_p()
        cuda.cuCtxGetCurrent(ctypes.byref(ctx))
        if not ctx.value:
            raise RuntimeError(f"no CUDA context is current on cuda:{index}")
        texts = [_ptx(lib, source, name, index) for _, lib in compilers]
        relabelled = re.sub(rb"(?m)^\.version \d+\.\d+", f".version {driver[0] - 4}.{driver[1]}".encode(), texts[0], count=1)
        codes = []
        for ptx in texts + [relabelled]:
            module, fn = ctypes.c_void_p(), ctypes.c_void_p()
            rc = cuda.cuModuleLoadData(ctypes.byref(module), ptx)
            if rc == 0:
                rc = cuda.cuModuleGetFunction(ctypes.byref(fn), module, name.encode())
            if rc == 0:
                _FUNCTIONS[(name, index)] = fn
                return fn
            codes.append(rc)
    raise RuntimeError(f"the CUDA driver (CUDA {driver[0]}.{driver[1]}) loaded {name} from none of NVRTC {', '.join('%d.%d' % c[0] for c in compilers)}: CUDA errors {codes}")


def _stream(index: int) -> int:
    raw = getattr(torch._C, "_cuda_getCurrentRawStream", None)
    return raw(index) if raw is not None else torch.cuda.current_stream(index).cuda_stream


def scratch(device: torch.device, numel: int) -> torch.Tensor:
    """The GPU's scratch buffer, at least numel BF16 values. Growing it frees the old one first."""
    s = _SCRATCH.get(device.index)
    if s is None or s.numel() < numel:
        _SCRATCH.pop(device.index, None)
        del s
        s = _SCRATCH[device.index] = torch.empty(numel, dtype=torch.bfloat16, device=device)
    return s


def release_scratch() -> None:
    _SCRATCH.clear()


class _Packed(nn.Module):
    """R4 arrays as buffers (not saved in a state dict: the pack is the stored form)."""

    def __init__(self, a: dict):
        super().__init__()
        for k in ARRAYS:
            self.register_buffer(k, a[k], persistent=False)
        self._call = None

    def arrays(self) -> dict:
        return {k: getattr(self, k) for k in ARRAYS}

    def _apply(self, fn, *args, **kwargs):
        self._call = None  # the arrays may move: pointers are taken again
        return super()._apply(fn, *args, **kwargs)

    def nbytes(self) -> int:
        return sum(getattr(self, k).numel() * getattr(self, k).element_size() for k in ARRAYS)

    def dense(self, row0: int = 0, rows: int | None = None) -> torch.Tensor:
        """BF16 [rows, K] from storage row row0 on (the whole weight by default). On CUDA the
        result is the GPU's scratch buffer: it holds until the next packed weight is decoded
        there."""
        raw = self.raw
        N, K = raw.shape
        full = rows is None and row0 == 0
        n = N - row0 if rows is None else rows
        if raw.device.type != "cuda":
            return decode_rows(self.arrays(), None if full else torch.arange(row0, row0 + n, device=raw.device))
        index = raw.device.index
        s = scratch(raw.device, n * K)
        call = self._call if full else None
        if call is None or call[0] is not s:
            fn = _function("binade_r4_decode", SOURCE_DECODE, index)
            p = ctypes.c_void_p
            vals = [p(raw.data_ptr()), p(self.codes.data_ptr()), p(self.flags.data_ptr()), p(self.esc.data_ptr()), p(self.table.data_ptr()), p(self.row_esc.data_ptr()), p(s.data_ptr()), ctypes.c_longlong(n), ctypes.c_int(K), ctypes.c_int(-(-K // TILE)), ctypes.c_longlong(row0)]
            ptrs = (p * len(vals))(*[ctypes.addressof(v) for v in vals])
            call = (s, fn, vals, ptrs, s[: n * K].view(n, K), -(-n // 8))
            if full:
                self._call = call
        if torch.cuda.current_device() != index:
            with torch.cuda.device(index):
                rc = _LIBS[1].cuLaunchKernel(call[1], call[5], 1, 1, 256, 1, 1, 0, _stream(index), call[3], None)
        else:
            rc = _LIBS[1].cuLaunchKernel(call[1], call[5], 1, 1, 256, 1, 1, 0, _stream(index), call[3], None)
        if rc:
            raise RuntimeError(f"cuLaunchKernel failed: CUDA error {rc}")
        return call[4]


class PackedLinear(_Packed):
    """nn.Linear on a packed weight: the weight is decoded to BF16, then PyTorch's own product."""

    def __init__(self, a: dict, bias: nn.Parameter | None = None):
        super().__init__(a)
        self.out_features, self.in_features = a["raw"].shape
        self.register_parameter("bias", bias)

    @property
    def weight(self) -> torch.Tensor:
        """The BF16 weight, decoded into memory of its own (the forward does not use this)."""
        return self.dense().clone()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.dense(), self.bias)

    def extra_repr(self) -> str:
        return f"in_features={self.in_features}, out_features={self.out_features}, bias={self.bias is not None}, packed"


class PackedEmbedding(_Packed):
    """nn.Embedding on a packed table: the rows a lookup asks for are decoded."""

    def __init__(self, a: dict, padding_idx: int | None = None):
        super().__init__(a)
        self.num_embeddings, self.embedding_dim = a["raw"].shape
        self.padding_idx = padding_idx

    @property
    def weight(self) -> torch.Tensor:
        return decode_rows(self.arrays())

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        return decode_rows(self.arrays(), ids.reshape(-1)).view(*ids.shape, self.embedding_dim)

    def extra_repr(self) -> str:
        return f"{self.num_embeddings}, {self.embedding_dim}, packed"


def _set(model: nn.Module, name: str, new: nn.Module) -> None:
    parent_name, _, leaf = name.rpartition(".")
    parent = model.get_submodule(parent_name) if parent_name else model
    setattr(parent, leaf, new)


def _reserve(model: nn.Module) -> None:
    """Scratch buffers sized once, for the largest packed weight on each GPU."""
    need = {}
    for m in model.modules():
        if isinstance(m, PackedLinear) and m.raw.device.type == "cuda":
            need[m.raw.device] = max(need.get(m.raw.device, 0), m.raw.numel())
    for dev, numel in need.items():
        scratch(dev, numel)


def convert(model: nn.Module, embeddings: bool = True) -> int:
    """Pack a loaded BF16 model in place: every nn.Linear and (with `embeddings`) nn.Embedding
    whose weight R4 can hold becomes a PackedLinear / PackedEmbedding, and its BF16 weight is
    freed. Tied weights are packed once and shared. Returns how many modules were replaced.
    (Subclasses of the two, which compute something else, are left as they are.)"""
    done = {}  # id of a weight parameter that several modules share -> its arrays
    shared = {}
    for m in model.modules():
        if type(m) in (nn.Linear, nn.Embedding):
            shared[id(m.weight)] = shared.get(id(m.weight), 0) + 1
    names = [n for n, m in model.named_modules() if (type(m) is nn.Linear or (embeddings and type(m) is nn.Embedding)) and packable(m.weight)]
    count = 0
    for name in names:  # names only: a list of the modules would keep every BF16 weight alive to the end
        m = model.get_submodule(name)
        is_linear = type(m) is nn.Linear
        key = id(m.weight)
        a = done.get(key)
        if a is None:
            a = encode(m.weight.data)
            if shared[key] > 1:
                done[key] = a
        _set(model, name, PackedLinear(a, m.bias) if is_linear else PackedEmbedding(a, m.padding_idx))
        del m
        count += 1
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    _reserve(model)
    return count


def install(model: nn.Module, modules: dict, name: str, t: torch.Tensor) -> bool:
    """While a checkpoint is being loaded: put tensor `name` into the model packed, if it is the
    weight of an nn.Linear or nn.Embedding that R4 can hold. `modules`: dict(model.named_modules()),
    kept up to date here."""
    mod_name, _, leaf = name.rpartition(".")
    m = modules.get(mod_name)
    if leaf != "weight" or m is None or type(m) not in (nn.Linear, nn.Embedding) or not packable(t) or tuple(m.weight.shape) != tuple(t.shape):
        return False
    new = PackedLinear(encode(t), m.bias) if type(m) is nn.Linear else PackedEmbedding(encode(t), m.padding_idx)
    _set(model, mod_name, new)
    modules[mod_name] = new
    return True


def tie(model: nn.Module) -> None:
    """tie_weights for a model whose input table was packed: an output head still waiting for
    the table's weight gets the table's arrays (one copy in memory, as when tied)."""
    inp = model.get_input_embeddings() if hasattr(model, "get_input_embeddings") else None
    out = model.get_output_embeddings() if hasattr(model, "get_output_embeddings") else None
    if isinstance(inp, PackedEmbedding):
        if type(out) is nn.Linear and out.weight.device.type == "meta" and tuple(out.weight.shape) == tuple(inp.raw.shape):
            _set(model, next(n for n, m in model.named_modules() if m is out), PackedLinear(inp.arrays(), out.bias))
    else:
        model.tie_weights()
    _reserve(model)


def packed_bytes(model: nn.Module) -> tuple[int, int]:
    """(bytes the packed weights take, bytes they would take as BF16), shared arrays once."""
    seen, held, bf16 = set(), 0, 0
    for m in model.modules():
        if isinstance(m, _Packed) and id(m.raw) not in seen:
            seen.add(id(m.raw))
            held += m.nbytes()
            bf16 += 2 * m.raw.numel()
    return held, bf16
