"""KernelBox's own kernels for the benchmark's byte checks: the byte fingerprint of
``_run_bench._bytes_fingerprint`` and the probe-row gather of ``_run_bench._probe_rows``, launched
from the generated ``bytes_check.fatbin`` (its source is ``bytes_check.cu``, and
:mod:`kernelbox._fatbins` builds it).

The torch ops these kernels stand in for each load one of torch's modules at their first use in a
process, 0.1 to 2.3 s apiece on a B200 (:mod:`kernelbox._torch_warm`). So a fresh Modal container
spent 6.9 s in a bench's bench_seed_fp and 2.6 s in its bench_first_fp on work that takes 10 to
14 ms once loaded. The fatbin holds machine code for each architecture that
``_fatbins.ARCHS`` names and no PTX, so nothing is compiled when it loads. On each GPU a process
pays at most one load of this small module, at its first use there, and one check of each kernel
before that kernel's first use: the gather's, and the fingerprint's once per key, which is once
more after a memory-snapshot restore draws a new key (``_run_bench.draw_fingerprint_key``). A
check cut short by running out of GPU memory runs again at the next call.

Both kernels give exactly what the torch ops give. The fingerprint is the same sum mod 2^64 over the
same coefficients (:func:`reference`), and the gather copies the same bytes and refuses an index out
of range as index_select does. So a fingerprint taken here and one taken by the torch ops are equal
for equal bytes, and every check that compares two fingerprints keeps its meaning whichever way each
of them was taken.

The gather's check gathers spread rows of a buffer that starts off a 16-byte boundary and compares
them with its bytes, and sees one index past the end refused. The fingerprint's check compares the
kernel with :func:`reference` over three sparse buffers. The first starts off a 16-byte boundary,
spans a chunk boundary, and has nonzero bytes at its head, in every byte of a 16-byte word, around
the chunk boundary and at its tail. The second starts on a 16-byte boundary and is longer than two
passes of the kernel's grid, and the third is short, with no whole word.

A load or check that fails, or a launch that fails later, turns the kernels off on that GPU for the
life of the process, with one warning, :data:`OFF_WARNING`. ``fingerprint`` and ``gather_rows`` then
return None, and the caller takes the torch ops, so every value stays the same and only the
first-use loads come back. A load that fails for any reason, running out of GPU memory included,
turns them off too, and so does a load that an interrupt cuts short (the interrupt is then
raised on). So a load is never tried twice, and a load cut short leaves at most one module and
one retain of the context behind. A check or launch that runs out of GPU memory (torch's error,
or the driver's CUDA_ERROR_OUT_OF_MEMORY) returns None for that call alone and turns nothing off,
and a check cut short that way runs again at the next call. A fault that another kernel left on
the GPU can surface first at one of these kernels' driver calls, copies or read-backs, and then it
turns them off, with that fault as the reason; the Run fails on it either way, as it did when
torch's ops met it first. A call that makes no driver call, such as the fingerprint of no bytes
once its check has passed, meets no such fault. A tensor that is not on a CUDA device always takes
the torch ops."""
from __future__ import annotations

import logging
import threading

_log = logging.getLogger(__name__)

#: The one warning a process logs when the kernels turn off on a GPU (``gpu``, torch's index), with
#: the reason (``why``): one of the named reasons below, or the exception that a load, a check or a
#: launch raised.
OFF_WARNING = ("KernelBox's byte-check kernels are off on GPU {gpu} for this process, so the "
               "benchmark's fingerprints and probe rows take torch's ops there (the same values, "
               "after those ops' first-use loads): {why}")
GATHER_WRONG = "its gather of the check buffer's rows is not those rows' bytes"
GATHER_UNGUARDED = "its gather did not refuse an index past the check buffer's end"
GATHER_FLAGGED = "its gather refused an index inside the check buffer"
FINGERPRINT_WRONG = "its fingerprint of the check buffer is not the host's sum"

_M64 = (1 << 64) - 1
# threads per block; the fingerprint kernel's block sum needs a multiple of 32
_BLOCK = 256
# Blocks at most: several per SM on any GPU of _fatbins.ARCHS, and few enough that the host adds
# the fingerprint's parts in microseconds.
_MAX_BLOCKS = 2048

# reentrant: a check that fails turns the kernels off while the lock is held
_LOCK = threading.RLock()
# torch's device index -> {"ctx", "fp", "gather", "checked": the kernels whose check passed}, once
# loaded, or {"off": why}
_KERNELS: dict = {}


def coefficient(pos: int, add: int, mul1: int, mul2: int) -> int:
    """``_run_bench._fp_coefs``' coefficient of byte position ``pos``, as an int in [0, 2^64):
    splitmix64(pos + key) | 1, where ``add`` is the splitmix increment plus the key."""
    z = (pos + add) & _M64
    z = ((z ^ (z >> 30)) * mul1) & _M64
    z = ((z ^ (z >> 27)) * mul2) & _M64
    return (z ^ (z >> 31)) | 1


def reference(nonzero: dict, *, add: int, mul1: int, mul2: int, chunk_bytes: int) -> int:
    """The fingerprint of a buffer whose nonzero bytes are ``nonzero`` ({position: byte}), taken
    on the host: the sum mod 2^64 of each byte times its coefficient within its chunk of
    ``chunk_bytes`` bytes times its chunk's factor, the coefficient of position ``chunk_bytes`` plus
    the chunk's index. That is ``_bytes_fingerprint``'s sum of each chunk's sum times the chunk's
    factor, written per byte; a zero byte adds nothing either way."""
    add, mul1, mul2 = add & _M64, mul1 & _M64, mul2 & _M64
    return sum(v * coefficient(p % chunk_bytes, add, mul1, mul2)
               * coefficient(chunk_bytes + p // chunk_bytes, add, mul1, mul2)
               for p, v in nonzero.items()) & _M64


def fingerprint(torch, b, *, add: int, mul1: int, mul2: int, chunk_bytes: int) -> int | None:
    """The fingerprint of ``b``'s bytes (a flat contiguous uint8 tensor) as an int in [0, 2^64),
    the value :func:`reference` gives for them, or None where the kernel does not serve: ``b`` is
    not a CUDA tensor of that form, the kernels are off on its GPU, or the GPU had no memory to
    spare for the check or the launch. ``chunk_bytes`` is a power of two."""
    if getattr(getattr(b, "device", None), "type", None) != "cuda" or b.dtype != torch.uint8 \
            or b.dim() != 1 or not b.is_contiguous():
        return None
    shift = int(chunk_bytes).bit_length() - 1
    if 1 << shift != chunk_bytes:
        raise ValueError(f"chunk_bytes {chunk_bytes} is not a power of two")
    params = (add & _M64, mul1 & _M64, mul2 & _M64, shift)
    k = _kernels(torch, b.device, ("fp", *params), lambda k: (
        None if _fingerprint_passes(torch, k, b.device, params) else FINGERPRINT_WRONG))
    return None if k is None else _served(b.device, lambda: _fingerprint(torch, k, b, params))


def gather_rows(torch, rows, idx):
    """``rows.index_select(0, idx)`` as a new tensor: the bytes of ``rows`` (a contiguous uint8
    tensor of shape (elements, element size) on a CUDA device) at rows ``idx`` (a contiguous int64
    tensor on the same device), or None where the kernel does not serve, as :func:`fingerprint`
    says, and for rows of no bytes. An index that is negative or not below ``rows.shape[0]``
    raises IndexError, where index_select refuses it too (on a GPU, with a device-side assert)."""
    if (getattr(getattr(rows, "device", None), "type", None) != "cuda" or rows.dtype != torch.uint8
            or rows.dim() != 2 or not rows.is_contiguous() or not rows.shape[1]
            or idx.dtype != torch.int64 or idx.dim() != 1 or not idx.is_contiguous()
            or idx.device != rows.device):
        return None
    k = _kernels(torch, rows.device, ("gather",), lambda k: _gather_problem(torch, k, rows.device))
    got = None if k is None else _served(rows.device, lambda: _gather(torch, k, rows, idx))
    if got is None:
        return None
    out, bad = got
    if bad:
        n = int(rows.shape[0])
        raise IndexError(f"gather_rows: an index is negative or not below the row count, {n}")
    return out


def _kernels(torch, device, what, check):
    """The kernels loaded on ``device``, loading them at the first use there, once kernel ``what``
    has passed ``check(kernels)`` (None, or the reason it failed) there; else None. A load that
    fails, out of memory included, or a check that fails turns the kernels off on that GPU, and so
    does a load cut short by an interrupt, which is then raised on. A check that runs out of GPU
    memory says None, changes nothing and runs again at the next call."""
    index = device.index
    k = _KERNELS.get(index)
    if k is not None and ("off" in k or what in k["checked"]):
        return None if "off" in k else k
    with _LOCK:
        k = _KERNELS.get(index)
        if k is None:
            try:
                k = _KERNELS[index] = {**_load_module(device), "checked": set()}
            except BaseException as exc:  # noqa: BLE001 — the torch ops are the fallback
                _turn_off(index, _reason(exc))     # never retried: a load cut short may leak
                if not isinstance(exc, Exception):
                    raise                          # an interrupt still interrupts the call
                return None
        if "off" in k:
            return None
        if what not in k["checked"]:
            try:
                why = check(k)
            except Exception as exc:  # noqa: BLE001 — the torch ops are the fallback
                if _out_of_memory(exc):
                    return None
                why = _reason(exc)
            if why is not None:
                _turn_off(index, why)
                return None
            k["checked"].add(what)
    return k


def _served(device, launch):
    """``launch()``'s value, or None when it raised: a launch that runs out of GPU memory changes
    nothing, and any other failure turns the kernels off on that GPU."""
    try:
        return launch()
    except Exception as exc:  # noqa: BLE001 — the torch ops are the fallback
        if not _out_of_memory(exc):
            _turn_off(device.index, _reason(exc))
        return None


def _out_of_memory(exc) -> bool:
    """torch's out-of-memory error in its words (``_run_launch._out_of_memory``), or the driver's
    CUDA_ERROR_OUT_OF_MEMORY (2) as ``vmm._check`` words it, from a check or launch here."""
    from ._run_launch import _out_of_memory
    return _out_of_memory(exc) or (isinstance(exc, RuntimeError)
                                   and str(exc).endswith(": CUDA error 2"))


def _load_module(device) -> dict:
    """The fatbin loaded into ``device``'s primary context, which torch uses -> {"ctx", "fp",
    "gather"}. The fatbin is read first, so a missing one says so whatever else is missing. A load
    that fails part way keeps what it took (its retain of the context, and the module if it
    loaded) until the process ends; the caller turns the kernels off, so it never loads again."""
    from . import _fatbins
    with open(_fatbins.paths("bytes_check")[1], "rb") as fh:
        image = fh.read()
    from cuda.bindings import driver as cu
    from . import vmm
    err, dev = cu.cuDeviceGet(device.index)
    vmm._check(err, "cuDeviceGet")
    err, ctx = cu.cuDevicePrimaryCtxRetain(dev)        # torch's own; never released
    vmm._check(err, "cuDevicePrimaryCtxRetain")
    k = {"ctx": ctx}
    with _pushed(ctx):
        err, module = cu.cuModuleLoadData(image)
        vmm._check(err, "cuModuleLoadData(bytes_check.fatbin)")
        for key, name in (("fp", b"bytes_fingerprint"), ("gather", b"gather_rows")):
            err, k[key] = cu.cuModuleGetFunction(module, name)
            vmm._check(err, f"cuModuleGetFunction({name.decode()})")
    return k


class _pushed:
    """``ctx`` current on this thread inside the block; the pop's own error is raised after a block
    that raised nothing."""

    def __init__(self, ctx):
        self.ctx = ctx

    def __enter__(self):
        from cuda.bindings import driver as cu
        from . import vmm
        vmm._check(cu.cuCtxPushCurrent(self.ctx), "cuCtxPushCurrent")

    def __exit__(self, kind, value, tb):
        from cuda.bindings import driver as cu
        from . import vmm
        popped = cu.cuCtxPopCurrent()
        if kind is None:
            vmm._check(popped, "cuCtxPopCurrent")
        return False


def _reason(exc) -> str:
    return f"{type(exc).__name__}: {exc}"[:300]


def _turn_off(index, why) -> None:
    """The kernels off on GPU ``index``, logged once whichever thread comes first."""
    with _LOCK:
        if "off" in _KERNELS.get(index, {}):
            return
        _KERNELS[index] = {"off": why}
    _log.warning(OFF_WARNING.format(gpu=index, why=why))


def _launch(torch, k, key, device, blocks, params) -> None:
    """One launch of kernel ``key`` on torch's current stream of ``device``, every parameter a
    64-bit word."""
    import ctypes
    from cuda.bindings import driver as cu
    from . import vmm
    stream = torch.cuda.current_stream(device)
    with _pushed(k["ctx"]):
        vmm._check(cu.cuLaunchKernel(k[key], blocks, 1, 1, _BLOCK, 1, 1, 0, stream.cuda_stream,
                                     (params, (ctypes.c_uint64,) * len(params)), 0),
                   f"cuLaunchKernel({key})")


def _blocks(work: int) -> int:
    return max(1, min(_MAX_BLOCKS, -(-work // _BLOCK)))


def _fingerprint(torch, k, b, params) -> int:
    """One launch over ``b``, then the blocks' parts added on the host; reading them back waits for
    the launch on the same stream, so a fault in it raises here."""
    n = int(b.numel())
    if not n:
        return 0
    add, mul1, mul2, shift = params
    blocks = _blocks(n // 16)
    parts = torch.empty(blocks, dtype=torch.int64, device=b.device)
    _launch(torch, k, "fp", b.device, blocks,
            (b.data_ptr(), n, add, mul1, mul2, shift, parts.data_ptr()))
    return sum(parts.cpu().tolist()) & _M64


def _gather(torch, k, rows, idx) -> tuple:
    """``(the gathered rows, whether an index was out of range)``. Reading the flag back waits for
    the launch on the same stream, so a fault in it raises here."""
    count, es = int(idx.numel()), int(rows.shape[1])
    out = torch.empty((count, es), dtype=torch.uint8, device=rows.device)
    if not count:
        return out, False
    bad = _on_device(torch, bytearray(4), rows.device).view(torch.int32)
    _launch(torch, k, "gather", rows.device, _blocks(count * es),
            (rows.data_ptr(), es, int(rows.shape[0]), idx.data_ptr(), count, out.data_ptr(),
             bad.data_ptr()))
    return out, bool(bad.item())


def _on_device(torch, host: bytearray, device):
    """``host``'s bytes copied to ``device``: a copy, which launches no kernel."""
    return torch.frombuffer(host, dtype=torch.uint8).to(device)


def _fingerprint_passes(torch, k, device, params) -> bool:
    """The kernel's fingerprints of three sparse buffers equal :func:`reference`'s. One starts 3
    bytes past a 16-byte boundary, spans a chunk boundary and ends in a partial word, with nonzero
    bytes at its head, in its first words' every byte, around the boundary, at its tail and at
    spread positions. One starts on a 16-byte boundary and is longer than two passes of the
    kernel's grid, so its first threads go round three times. The last starts 5 bytes past a
    boundary and has no whole word."""
    add, mul1, mul2, shift = params
    chunk = 1 << shift
    twice = 2 * _MAX_BLOCKS * _BLOCK * 16 + 4096      # past two passes of the whole grid, 16 MiB
    for offset, n, picks in ((3, chunk + 4096 + 37, [*range(48), *range(chunk - 24, chunk + 24),
                                                     *range(chunk + 4096 - 3, chunk + 4096 + 37)]),
                             (0, twice, [*range(32), *range(twice // 2 - 16, twice // 2 + 16),
                                         *range(twice - 4096 - 16, twice)]),
                             (5, 21, range(21))):
        nonzero = {p: (p * 37 + 11) % 255 + 1 for p in [*picks, *((i * 68_719) % n for i in range(61))]}
        host = bytearray(offset + n)
        for p, v in nonzero.items():
            host[offset + p] = v
        got = _fingerprint(torch, k, _on_device(torch, host, device)[offset:], params)
        if got != reference(nonzero, add=add, mul1=mul1, mul2=mul2, chunk_bytes=chunk):
            return False
    return True


def _gather_problem(torch, k, device) -> str | None:
    """None when the kernel's gather of 100 spread rows of 4 bytes, from a buffer 3 bytes past a
    16-byte boundary, gives those rows' bytes without refusing one, and an index one past the last
    row is refused; else the reason for the first that failed: GATHER_FLAGGED, GATHER_WRONG or
    GATHER_UNGUARDED."""
    host = bytearray((i * 131 + 7) % 256 for i in range(3 + 4096))
    rows = _on_device(torch, host, device)[3:].view(1024, 4)
    at = [i * 1023 // 99 for i in range(100)]
    got, bad = _gather(torch, k, rows, torch.tensor(at, dtype=torch.int64).to(device))
    if bad:
        return GATHER_FLAGGED
    if got.cpu().numpy().tobytes() != b"".join(bytes(host[3 + 4 * r:7 + 4 * r]) for r in at):
        return GATHER_WRONG
    _, bad = _gather(torch, k, rows, torch.tensor([0, 1024], dtype=torch.int64).to(device))
    return None if bad else GATHER_UNGUARDED
