"""Record the launch of a captured kernel (``import-launch@1``, docs §8.2).

KernelScope replays an imported kernel with the parameter buffer the DSL really passed,
re-pointing only device-address words (§8.1). Recording, in the user's process:

* :class:`CuptiRecorder`: a CUPTI driver-API callback on the launch entry points copies, at
  ``API_ENTER``, the kernel name, geometry, attributes and parameter bytes (at the cubin's
  ``KPARAM_INFO`` offsets). It never calls CUDA (CUPTI forbids it) and never alters the launch.
* :func:`stream_capture` when CUPTI is taken (nsys, ncu, torch.profiler) or missing: the call
  runs once in relaxed capture on a private stream (recorded, not run), then for real; it
  needs a hook that can choose the stream.
* :meth:`LaunchCapture.finalize`, outside any callback: each 8-aligned word inside a known
  allocation (the call's tensors, torch's allocator, the driver) becomes a patch; an unsized
  device address is ``unresolved``; patched buffers are scanned for pointer tables.
* roles and content: named buffers are digested before and after the call; small integer and
  bool buffers whose extent the argument itself gives (a torch tensor's storage) ship their
  pre-call bytes, unless their allocation overlaps an argument of another type. int8 and uint8
  buffers never ship, and the record names them as not recorded.

Hooks open a :meth:`LaunchCapture.call` window naming the buffers; without one CUPTI still
records, with ``alloc_<n>`` names and ``unknown`` roles. ``KSCOPE_LAUNCH``: ``first``
(default), ``all`` (up to 16 configs per subject) or ``off``; ``KSCOPE_LAUNCH_SYMBOL`` filters
by regex. Only kernels of cubins this process captured are kept. Stdlib only (ctypes); torch
is used when already imported.
"""
from __future__ import annotations

import base64
import ctypes
import datetime
import glob
import hashlib
import os
import platform
import re
import struct
import sys
import threading
import time
from ctypes import (CFUNCTYPE, POINTER, Structure, byref, c_char_p, c_int, c_size_t,
                    c_uint, c_uint32, c_uint64, c_void_p)
from typing import Any, Callable, Iterable

from . import launch_schema as LS
from .launch_schema import LaunchError, validate_launch  # noqa: F401  (re-exported)

POLICIES = ("first", "all", "off")
MAX_PER_SUBJECT = 16
MAX_RAW = 256
#: roles: buffers up to CLONE_MAX are copied (CLONE_TOTAL_MAX in all), bigger ones digested in
#: CHUNK slices; past ROLE_MAX_TOTAL roles are ``unknown``
CLONE_MAX = 64 << 20
CLONE_TOTAL_MAX = 512 << 20
CHUNK = 64 << 20
ROLE_MAX_TOTAL = 64 << 30
#: words below this are never addresses (small integers, null)
_MIN_ADDR = 1 << 16

# The driver API through ctypes, never used inside the CUPTI callback.

class CudaError(RuntimeError):
    def __init__(self, what: str, rc: int, name: str | None = None):
        super().__init__(f"{what}: {name or rc}")
        self.rc = rc


class Driver:
    """The few libcuda entry points the capture needs, outside callbacks."""

    def __init__(self, lib=None):
        self.lib = lib if lib is not None else ctypes.CDLL(
            "nvcuda.dll" if os.name == "nt" else "libcuda.so.1")

    def _chk(self, rc: int, what: str) -> None:
        if rc:
            p = c_char_p()
            try:
                self.lib.cuGetErrorName(c_int(rc), byref(p))
                name = p.value.decode() if p.value else None
            except Exception:    # noqa: BLE001
                name = None
            raise CudaError(what, rc, name)

    def driver_version(self) -> int:
        v = c_int()
        self._chk(self.lib.cuDriverGetVersion(byref(v)), "cuDriverGetVersion")
        return v.value

    def device(self) -> tuple[str, int, int]:
        dev = c_int()
        self._chk(self.lib.cuCtxGetDevice(byref(dev)), "cuCtxGetDevice")
        name = ctypes.create_string_buffer(256)
        self._chk(self.lib.cuDeviceGetName(name, c_int(256), dev), "cuDeviceGetName")
        mj, mn = c_int(), c_int()
        self._chk(self.lib.cuDeviceGetAttribute(byref(mj), c_int(75), dev), "attr major")
        self._chk(self.lib.cuDeviceGetAttribute(byref(mn), c_int(76), dev), "attr minor")
        return name.value.decode(errors="replace"), mj.value, mn.value

    def current_ctx(self) -> int:
        c = c_void_p()
        self._chk(self.lib.cuCtxGetCurrent(byref(c)), "cuCtxGetCurrent")
        return c.value or 0

    def set_ctx(self, ctx: int) -> None:
        self._chk(self.lib.cuCtxSetCurrent(c_void_p(ctx)), "cuCtxSetCurrent")

    def synchronize(self) -> None:
        self._chk(self.lib.cuCtxSynchronize(), "cuCtxSynchronize")

    def mem_range(self, addr: int) -> tuple[int, int] | None:
        base, size = c_uint64(), c_size_t()
        rc = self.lib.cuMemGetAddressRange_v2(byref(base), byref(size), c_uint64(addr))
        return (base.value, size.value) if rc == 0 else None

    def memory_type(self, addr: int) -> int | None:
        """CU_POINTER_ATTRIBUTE_MEMORY_TYPE (1 host, 2 device, 3 array, 4 unified), or None."""
        v = c_uint()
        rc = self.lib.cuPointerGetAttribute(byref(v), c_int(2), c_uint64(addr))
        return v.value if rc == 0 else None

    def is_managed(self, addr: int) -> bool:
        v = c_uint()
        rc = self.lib.cuPointerGetAttribute(byref(v), c_int(8), c_uint64(addr))
        return rc == 0 and bool(v.value)

    def read(self, addr: int, n: int) -> bytes:
        buf = ctypes.create_string_buffer(n)
        self._chk(self.lib.cuMemcpyDtoH_v2(buf, c_uint64(addr), c_size_t(n)), "cuMemcpyDtoH")
        return buf.raw

    def func_name(self, f: int) -> str:
        p = c_char_p()
        if self.lib.cuFuncGetName(byref(p), c_void_p(f)) == 0 and p.value:
            return p.value.decode()
        self._chk(self.lib.cuKernelGetName(byref(p), c_void_p(f)), "cuKernelGetName")
        return p.value.decode()

    def param_info(self, f: int) -> list[tuple[int, int]]:
        for getter in (self.lib.cuFuncGetParamInfo, self.lib.cuKernelGetParamInfo):
            out, i = [], 0
            while i < 4096:
                off, size = c_size_t(), c_size_t()
                if getter(c_void_p(f), c_size_t(i), byref(off), byref(size)) != 0:
                    break
                out.append((off.value, size.value))
                i += 1
            if out:
                return out
        return []

    def stream_create(self) -> int:
        s = c_void_p()
        self._chk(self.lib.cuStreamCreate(byref(s), c_uint(1)), "cuStreamCreate")
        return s.value

    def stream_destroy(self, s: int) -> None:
        self.lib.cuStreamDestroy_v2(c_void_p(s))


_driver: Driver | None = None
_driver_lock = threading.Lock()


def driver() -> Driver:
    """The process's :class:`Driver` (tests swap it)."""
    global _driver
    with _driver_lock:
        if _driver is None:
            _driver = Driver()
        return _driver


def set_driver(d: Driver | None) -> Driver | None:
    global _driver
    with _driver_lock:
        prev, _driver = _driver, d
    return prev


def cuda_driver_present() -> bool:
    """libcuda loads here (a dlopen, no CUDA call). Without it CUPTI must not be touched:
    ``cuptiSubscribe`` SIGSEGVs on a GPU-less box with torch's CUDA wheels (a build-only capture)."""
    try:
        ctypes.CDLL("nvcuda.dll" if os.name == "nt" else "libcuda.so.1")
        return True
    except OSError:
        return False


def find_cupti() -> str | None:
    cands: list[str] = []
    for p in sys.path:
        if not p or not os.path.isdir(p):
            continue
        cands += glob.glob(os.path.join(p, "nvidia", "cu1[0-9]", "lib", "libcupti.so*"))
        cands += glob.glob(os.path.join(p, "nvidia", "cuda_cupti", "lib", "libcupti.so*"))
    for home in (os.environ.get("CUDA_HOME"), os.environ.get("CUDA_PATH"), "/usr/local/cuda"):
        if home:
            cands += glob.glob(os.path.join(home, "extras", "CUPTI", "lib64", "libcupti.so*"))
    cands = sorted(set(cands), key=lambda c: (len(c), c))
    return cands[0] if cands else None


class _CBData(Structure):
    _fields_ = [("site", c_int), ("functionName", c_char_p), ("functionParams", c_void_p),
                ("ret", c_void_p), ("symbolName", c_char_p), ("context", c_void_p),
                ("contextUid", c_uint32), ("correlationData", c_void_p),
                ("correlationId", c_uint32)]


class _LK(Structure):          # cuLaunchKernel_params, cuLaunchCooperativeKernel_params
    _fields_ = [("f", c_void_p), ("gx", c_uint), ("gy", c_uint), ("gz", c_uint),
                ("bx", c_uint), ("by", c_uint), ("bz", c_uint), ("smem", c_uint),
                ("stream", c_void_p), ("kernelParams", POINTER(c_void_p)),
                ("extra", POINTER(c_void_p))]


class _LKCoop(Structure):      # no ``extra`` field
    _fields_ = _LK._fields_[:-1]


class _LAttr(Structure):       # CUlaunchAttribute: id, pad, 64-byte value
    _fields_ = [("id", c_int), ("pad", c_int), ("val", ctypes.c_uint8 * 64)]


class _LCfg(Structure):        # CUlaunchConfig
    _fields_ = [("gx", c_uint), ("gy", c_uint), ("gz", c_uint), ("bx", c_uint),
                ("by", c_uint), ("bz", c_uint), ("smem", c_uint), ("stream", c_void_p),
                ("attrs", POINTER(_LAttr)), ("n", c_uint)]


class _LKEx(Structure):        # cuLaunchKernelEx_params
    _fields_ = [("config", POINTER(_LCfg)), ("f", c_void_p),
                ("kernelParams", POINTER(c_void_p)), ("extra", POINTER(c_void_p))]


_CB = CFUNCTYPE(None, c_void_p, c_int, c_uint32, POINTER(_CBData))
CBIDS = {307: "cuLaunchKernel", 442: "cuLaunchKernel_ptsz", 652: "cuLaunchKernelEx",
         653: "cuLaunchKernelEx_ptsz", 477: "cuLaunchCooperativeKernel",
         478: "cuLaunchCooperativeKernel_ptsz"}
_DOMAIN_DRIVER_API = 1
_API_ENTER = 0

# CUlaunchAttributeID (cuda.h 13.5). 15 is not defined there, and 18 (shared memory mode) is not
# named yet, so either is recorded as attr_<n> and refused by the record's validator.
ATTR_IDS = {1: "access_policy_window", 2: "cooperative", 4: "cluster_dim",
            5: "cluster_scheduling_policy", 6: "programmatic_stream_serialization",
            7: "programmatic_event", 8: "priority", 9: "mem_sync_domain_map",
            10: "mem_sync_domain", 11: "preferred_cluster_dim",
            12: "launch_completion_event", 13: "device_updatable_kernel_node",
            14: "preferred_smem_carveout", 16: "nvlink_util_centric_scheduling",
            17: "portable_cluster_size_mode"}


def decode_attr(aid: int, raw: bytes) -> tuple[str, Any]:
    name = ATTR_IDS.get(aid, f"attr_{aid}")
    if name in ("cluster_dim", "preferred_cluster_dim"):
        return name, list(struct.unpack_from("<III", raw))
    if name in ("launch_completion_event", "programmatic_event",
                "device_updatable_kernel_node"):
        return name, 1
    if name == "mem_sync_domain_map":
        return name, [raw[0], raw[1]]
    if name == "access_policy_window":
        base, nbytes, ratio, hit, miss = struct.unpack_from("<QQfii", raw)
        return name, {"base": base, "num_bytes": nbytes, "hit_ratio": round(ratio, 6),
                      "hit_prop": hit, "miss_prop": miss}
    if name in ("priority", "preferred_smem_carveout"):
        return name, struct.unpack_from("<i", raw)[0]
    return name, struct.unpack_from("<I", raw)[0]


class Raw:
    __slots__ = ("api", "symbol", "func", "ctx", "tid", "grid", "block", "smem", "stream",
                 "attrs", "blob", "layout", "via", "seq", "ambiguous", "t")

    def __init__(self, **kw):
        for k in self.__slots__:
            setattr(self, k, kw.get(k))


class CuptiRecorder:
    """The CUPTI driver-API subscriber. ``table`` maps a kernel symbol to the captured cubins'
    parameter layouts; a launch is copied only when its layout is certain (one layout, or one
    learned for the handle). An uncertain one is noted as ``ambiguous`` so the handle can be
    learned outside the callback. The callback touches no CUDA (tests make ``cuda`` raise)."""

    def __init__(self, on_raw: Callable[[Raw], None], lib_path: str | None = None):
        path = lib_path or find_cupti()
        if path is None:
            raise OSError("libcupti not found (torch's nvidia wheels, $CUDA_HOME/extras/CUPTI)")
        self.lib = ctypes.CDLL(path)
        self.path = path
        self.on_raw = on_raw
        self.table: dict[bytes, tuple] = {}
        self.handle_layouts: dict[int, tuple] = {}
        #: handles whose driver layout differs from their symbol's captured one (another
        #: module's same-named kernel): never copied
        self.foreign: set[int] = set()
        self.cuda = None                   # never used here; see the docstring
        self.errors: list[str] = []
        self.seen = 0                      # launches the callback looked at
        self.no_symbol = 0                 # launches CUPTI gave no symbolName for
        self._seq = 0
        self._cb = _CB(self._on)           # CUPTI keeps the pointer: keep the object
        self.sub = c_void_p()
        self.subscribed = False

    def subscribe(self) -> int:
        if self.subscribed:
            return 0
        sub = c_void_p()
        rc = self.lib.cuptiSubscribe(byref(sub), self._cb, None)
        if rc:
            return rc
        self.sub = sub
        for cbid in CBIDS:
            rc2 = self.lib.cuptiEnableCallback(c_uint32(1), self.sub,
                                               c_int(_DOMAIN_DRIVER_API), c_uint32(cbid))
            if rc2:
                self.lib.cuptiUnsubscribe(self.sub)
                self.sub = c_void_p()
                return rc2
        self.subscribed = True
        return 0

    def unsubscribe(self) -> None:
        if self.subscribed:
            self.lib.cuptiUnsubscribe(self.sub)
            self.sub = c_void_p()
            self.subscribed = False

    def result_name(self, rc: int) -> str:
        p = c_char_p()
        try:
            if self.lib.cuptiGetResultString(c_int(rc), byref(p)) == 0 and p.value:
                return p.value.decode()
        except Exception:        # noqa: BLE001
            pass
        return f"CUPTI error {rc}"

    def _on(self, _ud, domain, cbid, data):
        try:
            d = data.contents
            if d.site != _API_ENTER:
                return
            self.seen += 1
            sym = d.symbolName
            if not sym:
                self.no_symbol += 1
                return
            cands = self.table.get(sym)
            if cands is None:
                return
            attrs: list[tuple[int, bytes]] = []
            if cbid in (652, 653):
                p = ctypes.cast(d.functionParams, POINTER(_LKEx)).contents
                if not p.config:
                    return
                c = p.config.contents
                f, kp, ex = p.f, p.kernelParams, p.extra
                grid, block = (c.gx, c.gy, c.gz), (c.bx, c.by, c.bz)
                smem, stream = c.smem, c.stream
                for i in range(min(c.n, 32)):
                    a = c.attrs[i]
                    attrs.append((a.id, bytes(a.val)))
            elif cbid in (477, 478):
                p = ctypes.cast(d.functionParams, POINTER(_LKCoop)).contents
                f, kp, ex = p.f, p.kernelParams, None
                grid, block = (p.gx, p.gy, p.gz), (p.bx, p.by, p.bz)
                smem, stream = p.smem, p.stream
                attrs.append((2, struct.pack("<I", 1) + bytes(60)))
            else:
                p = ctypes.cast(d.functionParams, POINTER(_LK)).contents
                f, kp, ex = p.f, p.kernelParams, p.extra
                grid, block = (p.gx, p.gy, p.gz), (p.bx, p.by, p.bz)
                smem, stream = p.smem, p.stream
            if f in self.foreign:
                return
            layout = cands[0] if len(cands) == 1 else self.handle_layouts.get(f)
            self._seq += 1
            raw = Raw(api=CBIDS.get(cbid, str(cbid)), symbol=sym.decode("utf-8", "replace"),
                      func=f or 0, ctx=d.context or 0, tid=threading.get_ident(),
                      grid=grid, block=block, smem=smem, stream=stream or 0, attrs=attrs,
                      seq=self._seq, via="cupti", t=time.time())
            if kp:
                if layout is None:
                    raw.ambiguous = True
                    self.on_raw(raw)
                    return
                end = layout[-1][0] + layout[-1][1] if layout else 0
                blob = bytearray(end)
                for i, (off, size) in enumerate(layout):
                    src = kp[i]
                    if not src:
                        raise ValueError(f"kernelParams[{i}] is NULL")
                    blob[off:off + size] = ctypes.string_at(src, size)
                raw.blob, raw.layout = bytes(blob), layout
            elif ex:
                ptr = n = None
                for k in range(0, 32, 2):
                    key = ex[k]
                    if not key:
                        break
                    if key == 1:
                        ptr = ex[k + 1]
                    elif key == 2 and ex[k + 1]:
                        n = ctypes.cast(ex[k + 1], POINTER(c_size_t))[0]
                if not ptr or n is None or n > LS.MAX_PARAM_BYTES + 64:
                    raise ValueError("an extra launch without a readable buffer")
                raw.blob, raw.layout = ctypes.string_at(ptr, n), layout
            else:
                raw.blob, raw.layout = b"", layout
            self.on_raw(raw)
        except Exception as e:   # noqa: BLE001 - never into the user's launch
            if len(self.errors) < 32:
                self.errors.append(f"{type(e).__name__}: {e}")


# Stream capture, the fallback.
class _KNP(Structure):          # CUDA_KERNEL_NODE_PARAMS_v2
    _fields_ = [("func", c_void_p), ("gx", c_uint), ("gy", c_uint), ("gz", c_uint),
                ("bx", c_uint), ("by", c_uint), ("bz", c_uint), ("smem", c_uint),
                ("kernelParams", POINTER(c_void_p)), ("extra", POINTER(c_void_p)),
                ("kern", c_void_p), ("ctx", c_void_p)]


#: what a kernel node reports for an unset attribute (driver 13.2, measured): a node cannot
#: tell "default" from "not set", so these read as not set
_NODE_DEFAULTS = {
    4: struct.pack("<III", 1, 1, 1) + bytes(52),    # cluster_dim (1,1,1)
    5: struct.pack("<I", 1) + bytes(60),            # cluster_scheduling_policy spread
    9: bytes([0, 1]) + bytes(62),                   # mem_sync_domain_map {0, 1}
}


def stream_capture(call: Callable[[int], Any], drv: Driver | None = None
                   ) -> tuple[Any, list[Raw]]:
    """Run ``call(stream)`` in relaxed capture on a private stream: launches become kernel
    nodes and do not run. Returns ``(result, [Raw])`` in node order."""
    d = drv or driver()
    lib = d.lib
    s = d.stream_create()
    try:
        d._chk(lib.cuStreamBeginCapture_v2(c_void_p(s), c_int(2)), "cuStreamBeginCapture")
        err = result = None
        try:
            result = call(s)
        except BaseException as e:      # noqa: BLE001 - end the capture first
            err = e
        g = c_void_p()
        rc = lib.cuStreamEndCapture(c_void_p(s), byref(g))
        if err is not None:
            if g.value:
                lib.cuGraphDestroy(g)
            raise err
        d._chk(rc, "cuStreamEndCapture")
        try:
            raws = _graph_launches(d, g)
        finally:
            lib.cuGraphDestroy(g)
        return result, raws
    finally:
        d.stream_destroy(s)


def _graph_launches(d: Driver, g: c_void_p) -> list[Raw]:
    lib = d.lib
    n = c_size_t(0)
    d._chk(lib.cuGraphGetNodes(g, None, byref(n)), "cuGraphGetNodes")
    nodes = (c_void_p * max(n.value, 1))()
    d._chk(lib.cuGraphGetNodes(g, nodes, byref(n)), "cuGraphGetNodes")
    out: list[Raw] = []
    for i in range(n.value):
        node = nodes[i]
        t = c_int()
        d._chk(lib.cuGraphNodeGetType(c_void_p(node), byref(t)), "cuGraphNodeGetType")
        if t.value != 0:                     # CU_GRAPH_NODE_TYPE_KERNEL
            continue
        p = _KNP()
        d._chk(lib.cuGraphKernelNodeGetParams_v2(c_void_p(node), byref(p)),
               "cuGraphKernelNodeGetParams")
        f = p.func or p.kern
        layout = tuple(d.param_info(f))
        if p.kernelParams:
            end = layout[-1][0] + layout[-1][1] if layout else 0
            blob = bytearray(end)
            for j, (off, size) in enumerate(layout):
                blob[off:off + size] = ctypes.string_at(p.kernelParams[j], size)
            blob = bytes(blob)
        elif p.extra:
            ptr = sz = None
            for k in range(0, 32, 2):
                key = p.extra[k]
                if not key:
                    break
                if key == 1:
                    ptr = p.extra[k + 1]
                elif key == 2:
                    sz = ctypes.cast(p.extra[k + 1], POINTER(c_size_t))[0]
            blob = ctypes.string_at(ptr, sz) if ptr and sz is not None else b""
        else:
            blob = b""
        attrs = []
        for aid in ATTR_IDS:
            v = (ctypes.c_uint8 * 64)()
            if lib.cuGraphKernelNodeGetAttribute(c_void_p(node), c_int(aid), byref(v)) == 0:
                raw = bytes(v)
                if any(raw) and raw != _NODE_DEFAULTS.get(aid):
                    attrs.append((aid, raw))
        out.append(Raw(api="graph_kernel_node", symbol=d.func_name(f), func=f,
                       ctx=d.current_ctx(), tid=threading.get_ident(),
                       grid=(p.gx, p.gy, p.gz), block=(p.bx, p.by, p.bz), smem=p.smem,
                       stream=0, attrs=attrs, blob=blob, layout=layout,
                       via="stream_capture", seq=0, t=time.time()))
    return out


# Device memory: allocations, digests, scans.
def _torch():
    return sys.modules.get("torch")


class _CAI:
    """A ``__cuda_array_interface__`` over a raw device range (torch views it without owning)."""

    def __init__(self, addr: int, n: int, typestr: str = "|u1"):
        self.__cuda_array_interface__ = {"shape": (n,), "typestr": typestr,
                                         "data": (addr, False), "version": 3,
                                         "strides": None, "stream": None}


def _torch_view(addr: int, nbytes: int, word: bool = False):
    torch = _torch()
    if word:
        return torch.as_tensor(_CAI(addr, nbytes // 8, "<i8"), device="cuda")
    return torch.as_tensor(_CAI(addr, nbytes), device="cuda")


def allocator_blocks() -> list[tuple[int, int]]:
    torch = _torch()
    if torch is None or not torch.cuda.is_initialized():
        return []
    try:
        snap = torch.cuda.memory._snapshot()
    except Exception:            # noqa: BLE001
        return []
    out = []
    for seg in snap.get("segments", []):
        for b in seg.get("blocks", []):
            if b.get("state") == "active_allocated":
                out.append((int(b["address"]), int(b["size"])))
    return sorted(out)


def allocator_segments() -> list[tuple[int, int]]:
    torch = _torch()
    if torch is None or not torch.cuda.is_initialized():
        return []
    try:
        snap = torch.cuda.memory._snapshot()
    except Exception:            # noqa: BLE001
        return []
    return sorted((int(s["address"]), int(s["total_size"])) for s in snap.get("segments", []))


def _dtype_name(dt) -> str | None:
    """``float16``, ``int32``... from a torch dtype, CuTe numeric class or string."""
    if dt is None:
        return None
    s = str(dt)
    if s.startswith("torch."):
        return s[len("torch."):]
    name = getattr(dt, "__name__", None) or s.rsplit(".", 1)[-1].strip("'<>")
    cute = {"Float32": "float32", "Float16": "float16", "BFloat16": "bfloat16",
            "Float64": "float64", "Int32": "int32", "Int64": "int64", "Int16": "int16",
            "Int8": "int8", "Uint8": "uint8", "Uint16": "uint16", "Uint32": "uint32",
            "Uint64": "uint64", "Boolean": "bool", "Float8E4M3FN": "float8_e4m3fn",
            "Float8E5M2": "float8_e5m2", "Float8E8M0FNU": "float8_e8m0fnu",
            "Float4E2M1FN": "float4_e2m1fn_x2", "TFloat32": "float32"}
    if name in cute:
        return cute[name]
    short = {"f16": "float16", "bf16": "bfloat16", "f32": "float32", "fp32": "float32",
             "fp16": "float16", "f64": "float64", "fp64": "float64", "i32": "int32",
             "i64": "int64", "i8": "int8", "u8": "uint8", "i16": "int16", "i1": "bool"}
    name = short.get(name, name)
    name = re.sub(r"[^A-Za-z0-9_]", "_", name)[:40]
    return name or None


#: the dtypes whose contents a launch copies: launch_schema's integer and boolean types without the byte types, which so
#: often hold packed low-precision numbers, quantized weights or another type's bytes
COPIED_DTYPES = frozenset(LS.CONTENT_DTYPES) - frozenset(LS.BYTE_DTYPES)


def _withheld_bases(named: list[Named]) -> set[int]:
    """Allocations the record names as not recorded: any view of them in the launch is int8 or uint8, or
    is a byte view of another dtype's data, whatever order the views come in."""
    return {n.base for n in named if n.base is not None and (n.dtype in LS.BYTE_DTYPES or n.opaque)}


class Named:
    """One argument a hook names: address and, when known, allocation, dtype and shape. ``opaque`` marks a view whose
    bytes are another dtype's data, such as a byte view of a floating-point tensor, whose contents are never copied."""
    __slots__ = ("name", "arg", "addr", "base", "nbytes", "dtype", "shape", "source", "opaque")

    def __init__(self, name, arg, addr, base=None, nbytes=None, dtype=None, shape=None,
                 source="arg", opaque=False):
        self.name, self.arg, self.addr = name, arg, addr
        self.base, self.nbytes, self.dtype, self.shape = base, nbytes, dtype, shape
        self.source, self.opaque = source, opaque


def named_from(name: str, obj: Any, arg: str | None = None) -> list[Named]:
    """What a DSL argument says about device memory: a torch tensor, a ``.base`` object
    (Triton TensorDescriptor), a CuTe tensor or pointer, or a tuple/list of those."""
    arg = arg or name
    out: list[Named] = []
    torch = _torch()
    if torch is not None and isinstance(obj, torch.Tensor):
        if obj.device.type != "cuda":
            return out
        st = obj.untyped_storage()
        # a view of a tensor of another dtype (x.view(torch.uint8) of floating-point data) holds that tensor's bytes
        viewed = getattr(obj, "_base", None)
        out.append(Named(name, arg, obj.data_ptr(), st.data_ptr(), st.nbytes(),
                         _dtype_name(obj.dtype), list(obj.shape), "arg",
                         opaque=viewed is not None and viewed.dtype != obj.dtype))
        return out
    if isinstance(obj, (list, tuple)) and len(obj) <= 256:
        for i, x in enumerate(obj):
            out += named_from(f"{name}_{i}", x, f"{arg}[{i}]")
        return out
    base = getattr(obj, "base", None)
    if torch is not None and isinstance(base, torch.Tensor) and type(obj).__name__ \
            .endswith("TensorDescriptor"):
        return named_from(name, base, f"{arg}.base")
    mod = type(obj).__module__ or ""
    if mod.startswith("cutlass"):
        addr = getattr(obj, "data_ptr", None)
        if addr is None:
            addr = getattr(obj, "_pointer", None)
        if isinstance(addr, int) and addr >= _MIN_ADDR:
            shape = None
            try:
                sh = getattr(obj, "shape", None)
                if isinstance(sh, tuple) and all(isinstance(d, int) for d in sh):
                    shape = list(sh)
            except Exception:    # noqa: BLE001
                pass
            dt = getattr(obj, "element_type", None) or getattr(obj, "dtype", None)
            out.append(Named(name, arg, addr, dtype=_dtype_name(dt), shape=shape,
                             source="allocator"))
    return out


def _sanitize(name: str) -> str:
    s = re.sub(r"[^A-Za-z0-9_]", "_", name)[:64] or "b"
    if not re.match(r"[A-Za-z_]", s):
        s = ("_" + s)[:64]
    return s


class Window:
    """One DSL call being recorded: its named buffers, their pre-call state and its launches."""

    def __init__(self, lc: "LaunchCapture", call: str, named: Callable[[], list[Named]],
                 subject: str | None, shas: Iterable[str] = ()):
        self.lc, self.call, self._named_fn = lc, call, named
        self.subject, self.shas = subject, set(shas)
        self.named: list[Named] | None = None
        self.before: dict[int, Any] | None = None     # base -> clone/digest
        self.content: dict[int, bytes] = {}
        self.left_out: dict[int, str] = {}           # base -> why an integer buffer's contents do not ship
        self.raws: list[Raw] = []
        self.snap_error: str | None = None
        self.tid = threading.get_ident()

    def resolve_named(self) -> list[Named]:
        if self.named is None:
            try:
                self.named = [n for n in self._named_fn() if n.addr]
            except Exception as e:   # noqa: BLE001
                self.named = []
                self.snap_error = f"naming the buffers failed: {type(e).__name__}: {e}"
            self.lc._size_named(self.named)
        return self.named

    def ensure_snapshot(self) -> None:
        if self.before is not None:
            return
        self.before = {}
        try:
            named = self.resolve_named()
            self.before, self.content, self.left_out = self.lc._snapshot(named)
        except Exception as e:       # noqa: BLE001
            self.before = {}
            self.snap_error = f"the pre-call snapshot failed: {type(e).__name__}: {e}"


class LaunchCapture:

    def __init__(self, rt, policy: str | None = None, symbol_re: str | None = None,
                 mode: str | None = None):
        self.rt = rt
        policy = (policy or os.environ.get("KSCOPE_LAUNCH") or "first").strip().lower()
        if policy not in POLICIES:
            rt.warn_once("launch", "policy", f"KSCOPE_LAUNCH={policy!r} is not one of "
                         f"{list(POLICIES)}; using first")
            policy = "first"
        self.policy = policy
        rx = symbol_re if symbol_re is not None else os.environ.get("KSCOPE_LAUNCH_SYMBOL")
        self.symbol_re = re.compile(rx) if rx else None
        self.mode = mode or os.environ.get("KSCOPE_LAUNCH_MODE") or None
        self.cubins: dict[str, dict] = {}         # sha -> {subject, cubin, kernels, meta}
        self.by_symbol: dict[str, list[str]] = {}  # symbol -> [sha]
        self.done: dict[str, int] = {}            # sha -> launches recorded
        self.configs: dict[str, set] = {}         # subject -> distinct configs (all)
        self.handle_sha: dict[int, str] = {}      # function handle -> sha (learned)
        self.recorded: list[dict] = []            # every record shipped (tests, CLI)
        self.skipped: list[str] = []              # why a launch was not shipped
        self.recorder: CuptiRecorder | None = None
        self._lock = threading.RLock()
        self._tl = threading.local()
        self._orphans: list[Raw] = []
        self._device: dict[int, tuple] = {}

    def on_cubin(self, sha: str, subject: str, cubin: bytes, kernels: list[dict]) -> None:
        if self.policy == "off":
            return
        from . import cubin as C
        with self._lock:
            if sha not in self.cubins:
                facts = C.kernels(cubin)
                self.cubins[sha] = {"subject": subject, "cubin": cubin, "facts": facts,
                                    "kernels": {k["symbol"]: k for k in kernels}}
                for sym in facts:
                    self.by_symbol.setdefault(sym, []).append(sha)
            self._refresh()
        w = getattr(self._tl, "window", None)
        if w is not None:
            # a compile inside the window: snapshot now, the launch follows
            w.shas.add(sha)
            w.ensure_snapshot()

    @staticmethod
    def _swapped(sha: str) -> bool:
        """An edited cubin was loaded in this cubin's place in this process (kscope_capture.load,
        whose record outlives the loader that made it)."""
        load = sys.modules.get(__package__ + ".load")
        return load is not None and load.was_swapped(sha)

    @staticmethod
    def _symbol_swapped(symbol: str) -> bool:
        """An edited cubin defining ``symbol`` was loaded in this process, maybe before this recorder knew its build."""
        load = sys.modules.get(__package__ + ".load")
        return load is not None and load.was_swapped_symbol(symbol)

    def _pending(self, sha: str) -> bool:
        if self.policy == "off":
            return False
        if self._swapped(sha):
            return False        # the edited cubin ran in its place: not this cubin's launch
        if self.policy == "first":
            return self.done.get(sha, 0) == 0
        subj = self.cubins[sha]["subject"]
        return len(self.configs.get(subj, ())) < MAX_PER_SUBJECT

    def rearm(self, sha: str | None = None) -> None:
        """Record the next launch of a cubin (all when ``sha`` is None) again; drivers running
        one build at several shapes call it between shapes."""
        with self._lock:
            for s in ([sha] if sha is not None else list(self.cubins)):
                self.done.pop(s, None)
                if s in self.cubins:
                    self.configs.pop(self.cubins[s]["subject"], None)
            self._refresh()

    def _wanted(self, sym: str) -> bool:
        return self.symbol_re is None or bool(self.symbol_re.search(sym))

    def pending_shas(self) -> set[str]:
        with self._lock:
            return {s for s in self.cubins if self._pending(s)}

    def _refresh(self) -> None:
        table: dict[bytes, tuple] = {}
        for sym, shas in self.by_symbol.items():
            live = [s for s in shas if self._pending(s)]
            if not live or not self._wanted(sym):
                continue
            lays = {tuple((off, size) for _, off, size in self.cubins[s]["facts"][sym]["params"])
                    for s in shas}
            table[sym.encode()] = tuple(sorted(lays))
        if self.mode == "stream_capture":
            return
        if table and self.recorder is None:
            self._start_cupti()
        if self.recorder is not None:
            self.recorder.table = table            # one atomic swap
            if (table or getattr(self, "_holding", 0)) and not self.recorder.subscribed:
                rc = self.recorder.subscribe()
                if rc:
                    self._to_stream_capture(self.recorder.result_name(rc))
            elif not table and self.recorder.subscribed and not getattr(self, "_holding", 0):
                self.recorder.unsubscribe()

    def _hold(self, d: int) -> None:
        """Keep CUPTI subscribed while a recorded call runs: a compile inside it adds a cubin,
        and another client must not take the slot meanwhile."""
        with self._lock:
            self._holding = getattr(self, "_holding", 0) + d
            self._refresh()

    def _probe_cupti(self) -> None:
        """Decide the mode before the first recorded call: a compile inside it would find CUPTI
        taken too late to start stream capture."""
        with self._lock:
            if self.mode == "stream_capture" or self.recorder is not None:
                return
            self._start_cupti()
            if self.recorder is None:
                return
            rc = self.recorder.subscribe()
            if rc:
                self._to_stream_capture(self.recorder.result_name(rc))
            else:
                self._refresh()        # keeps the subscription only if a cubin is pending

    def _start_cupti(self) -> None:
        if not cuda_driver_present():
            self._to_stream_capture("no CUDA driver in this process "
                                    "(libcuda.so.1), so no launch can run here")
            return
        try:
            self.recorder = CuptiRecorder(self._on_raw)
        except OSError as e:
            self._to_stream_capture(str(e))
            return
        self.mode = "cupti"

    def _to_stream_capture(self, why: str) -> None:
        self.mode = "stream_capture"
        self.fallback_why = why
        if self.recorder is not None:
            self.recorder.unsubscribe()
            self.recorder.table = {}

    def _say_fallback(self) -> None:
        """Said once, on the first fallback-recorded call."""
        why = getattr(self, "fallback_why", None) or "KSCOPE_LAUNCH_MODE=stream_capture"
        self.rt.warn_once("launch", "fallback",
                          f"CUPTI is unavailable ({why}): launches are recorded by stream "
                          "capture, which runs each recorded call twice (once captured, "
                          "once for real). Another CUPTI client (nsys, ncu, "
                          "torch.profiler) holds CUPTI's one subscriber slot.")

    # inside CUPTI's callback: host only
    def _on_raw(self, raw: Raw) -> None:
        w = getattr(self._tl, "window", None)
        if w is not None and w.tid == raw.tid:
            w.raws.append(raw)
        elif len(self._orphans) < MAX_RAW:
            self._orphans.append(raw)

    def call(self, call: str, run: Callable[[], Any], *,
             named: Callable[[], list[Named]] = lambda: [],
             subject: str | None = None, shas: Iterable[str] = (),
             run_on_stream: Callable[[int], Any] | None = None,
             after: Callable[[Any], Iterable[tuple[int, str]]] | None = None) -> Any:
        """Run one DSL call (``run()``) as a recorded call. ``named()`` lists its buffers;
        ``subject``/``shas`` say what it will launch, when known; ``run_on_stream(s)`` is the
        same call on stream ``s`` (None when the hook cannot choose); ``after(result)`` yields
        ``[(handle, sha)]`` the result reveals, so an ambiguous symbol resolves next time."""
        if self.policy == "off" or getattr(self._tl, "window", None) is not None:
            return run()
        pending = self.pending_shas()
        subj_known = subject is not None and any(
            c["subject"] == subject for c in self.cubins.values())
        want = bool(pending & set(shas)) if shas else (
            not subj_known or any(self.cubins[s]["subject"] == subject for s in pending)
            if subject is not None else bool(pending))
        if want and self.recorder is None and self.mode != "stream_capture":
            self._probe_cupti()
        w = Window(self, call, named, subject, shas)
        self._tl.window = w
        held = want and self.mode == "cupti"
        if held:
            self._hold(+1)
        result = None
        try:
            if want:
                w.ensure_snapshot()
            if self.mode == "stream_capture":
                if want:
                    self._say_fallback()
                if want and self._stream_ok(subject, run_on_stream):
                    try:
                        _, raws = stream_capture(run_on_stream)
                        w.raws += raws
                    except Exception as e:   # noqa: BLE001
                        self.rt.warn_once(subject or "launch", "stream_capture",
                                          f"stream capture failed: {type(e).__name__}: {e}")
                result = run()
            else:
                result = run()
        finally:
            self._tl.window = None
            if held:
                self._hold(-1)
        try:
            if after is not None and (want or w.raws):
                for handle, sha in after(result) or ():
                    if handle and sha:
                        self.handle_sha[handle] = sha
            if w.raws:
                self._finish(w)
            self._drain_orphans()
        except Exception as e:           # noqa: BLE001 - never into the user's code
            self.rt.warn_once(subject or "launch", "finalize",
                              f"launch not recorded: {type(e).__name__}: {e}")
        return result

    def _stream_ok(self, subject, run_on_stream) -> bool:
        if run_on_stream is None:
            self.rt.warn_once(subject or "launch", "no_stream",
                              "CUPTI is unavailable and this call's stream cannot be "
                              "chosen, so its launch is not recorded; the bundle ships "
                              "without one")
            return False
        return True

    def _finish(self, w: Window) -> None:
        drv = driver()
        for raw in w.raws:
            rec = None
            try:
                sha = self._sha_for(raw, w)
                if sha is None and not (raw.ambiguous and self._wanted(raw.symbol)):
                    continue                # a refused ambiguous launch still learns its layout, below
                with _in_ctx(drv, raw.ctx):
                    if raw.ambiguous or raw.blob is None:
                        self._learn(raw, drv)
                        continue
                    drv.synchronize()      # the launch is done: roles, scans
                    rec, files = self.finalize(raw, sha, w, drv)
            except LaunchError as e:
                self._skip(raw, f"[{e.code}] {e.message}")
                continue
            except Exception as e:       # noqa: BLE001
                self._skip(raw, f"{type(e).__name__}: {e}")
                continue
            self._ship(sha, rec, files)

    def _drain_orphans(self) -> None:
        """Record windowless launches with allocator names and unknown roles."""
        with self._lock:
            orphans, self._orphans = self._orphans, []
        if not orphans:
            return
        drv = driver()
        for raw in orphans:
            try:
                sha = self._sha_for(raw, None)
                if sha is None and not (raw.ambiguous and self._wanted(raw.symbol)):
                    continue
                with _in_ctx(drv, raw.ctx):
                    if raw.ambiguous or raw.blob is None:
                        self._learn(raw, drv)
                        continue
                    drv.synchronize()
                    rec, files = self.finalize(raw, sha, None, drv)
            except LaunchError as e:
                self._skip(raw, f"[{e.code}] {e.message}")
                continue
            except Exception as e:       # noqa: BLE001
                self._skip(raw, f"{type(e).__name__}: {e}")
                continue
            self._ship(sha, rec, files)

    def flush(self) -> None:
        """Finalize launches no window collected (at exit, in tests)."""
        try:
            self._drain_orphans()
        except Exception as e:           # noqa: BLE001
            self.rt.warn_once("launch", "finalize", f"launch not recorded: "
                              f"{type(e).__name__}: {e}")

    def close(self) -> None:
        if self.recorder is not None:
            self.recorder.unsubscribe()
            self.recorder.table = {}

    def _skip(self, raw: Raw, why: str) -> None:
        self.skipped.append(f"{raw.symbol[:60]}: {why}")
        self.rt.warn_once(f"launch.{raw.symbol[:60]}", "skip", f"launch not recorded: {why}")

    def _learn(self, raw: Raw, drv: Driver) -> None:
        lay = tuple(drv.param_info(raw.func))
        if self.recorder is not None and lay:
            self.recorder.handle_layouts[raw.func] = lay
        self.rt.warn_once(f"launch.{raw.symbol[:60]}", "ambiguous",
                          "two captured cubins define this kernel with different "
                          "parameter layouts; the next launch of it is recorded instead")

    def _sha_for(self, raw: Raw, w: Window | None) -> str | None:
        cands = [s for s in self.by_symbol.get(raw.symbol, ()) if self._pending(s)]
        if not cands or not self._wanted(raw.symbol):
            return None
        hint = self.handle_sha.get(raw.func)
        if hint in cands:
            return hint
        if hint in self.cubins:
            return None         # this build's launch is recorded already, and no other build ran
        builds = self.by_symbol.get(raw.symbol, ())
        if any(self._swapped(s) for s in builds) or self._symbol_swapped(raw.symbol):
            # an edited cubin runs under this symbol too: record only a launch whose call names
            # one pending build and no swapped one, nor one whose launch is recorded, since any
            # other may have run it
            ws = set(w.shas) if w is not None else set()
            inw = [s for s in cands if s in ws]
            recorded = [s for s in builds if s in ws and s not in cands]
            if len(inw) == 1 and not recorded and not any(self._swapped(s) for s in ws):
                return inw[0]
            named = [s for s in builds if s in ws]
            if not named or not all(self._swapped(s) for s in named):     # a call naming only the edit ran the edit
                self._skip(raw, "an edited cubin of this kernel was loaded in this process, and this call names no "
                           "single pending build of it, so which build ran is not certain")
            return None
        if w is not None and w.shas:
            inw = [s for s in cands if s in w.shas]
            if len(inw) == 1 and not any(s in w.shas for s in self.by_symbol.get(raw.symbol, ()) if s not in cands):
                return inw[0]       # the call names one build, and no build whose launch is recorded
        def fits(s):
            return raw.layout is None or tuple(
                (o, n) for _, o, n in self.cubins[s]["facts"][raw.symbol]["params"]) == tuple(raw.layout)
        recorded = [s for s in self.by_symbol.get(raw.symbol, ()) if s not in cands and fits(s)]
        cands = [s for s in cands if fits(s)]
        if len(cands) == 1 and not recorded:
            return cands[0]
        if len(cands) == 1:
            self._skip(raw, "a build of this kernel whose launch is recorded may have run it, through a "
                       "handle not seen before; which one ran is not certain")
            return None
        self._skip(raw, f"{len(cands)} captured cubins define this kernel; which one ran "
                   "is not certain")
        return None

    def _ship(self, sha: str, rec: dict, files: dict) -> None:
        with self._lock:
            cfg = (tuple(rec["grid"]), tuple(rec["block"]), rec["smem_dynamic"],
                   repr(sorted(rec.get("attrs", {}).items())), sha)
            subj = rec["subject"]
            seen = self.configs.setdefault(subj, set())
            if self.policy == "first" and self.done.get(sha):
                return
            if self.policy == "all" and (cfg in seen or len(seen) >= MAX_PER_SUBJECT):
                return
            seen.add(cfg)
            self.done[sha] = self.done.get(sha, 0) + 1
            self.recorded.append(rec)
            self._refresh()
        self.rt.deliver_launch(subj, rec, files)

    def _size_named(self, named: list[Named]) -> None:
        blocks = None
        drv = None
        for n in named:
            if n.base is not None:
                continue
            if blocks is None:
                blocks = allocator_blocks()
            hit = _find(blocks, n.addr)
            if hit is not None:
                n.base, n.nbytes = hit
                n.source = "allocator"
                continue
            drv = drv or driver()
            r = drv.mem_range(n.addr)
            if r is not None:
                n.base, n.nbytes = r
                n.source = "driver"

    def _snapshot(self, named: list[Named]) -> tuple[dict, dict, dict]:
        """``({base: clone|digest}, {base: content bytes}, {base: why its contents do not ship})`` of
        the named allocations before the launch; one sync."""
        seen: dict[int, Named] = {}
        # The range of each argument whose bytes are never copied: floating-point, bytes, another type's view or an
        # unknown type. An allocation that overlaps any of them is not copied either, whichever argument comes first
        # and wherever in the allocation that argument starts (a tensor over storage made inside another's).
        kept_out = [(n.base, n.nbytes) if n.base is not None and n.nbytes else (n.addr, 1)
                    for n in named if n.opaque or n.dtype not in COPIED_DTYPES]
        for n in named:
            if n.base is not None and n.nbytes:
                seen.setdefault(n.base, n)
        before: dict[int, Any] = {}
        content: dict[int, bytes] = {}
        left_out: dict[int, str] = {}
        if not seen:
            return before, content, left_out
        drv = driver()
        drv.synchronize()
        total = 0
        ctotal = 0
        budget = [CLONE_TOTAL_MAX]
        for base, n in seen.items():
            total += n.nbytes
            if total > ROLE_MAX_TOTAL:
                break
            before[base] = _digest(base, n.nbytes, drv, budget)
            if any(k < base + n.nbytes and base < k + m for k, m in kept_out):
                continue
            if n.source != "arg":
                # Sized by torch's allocator block or the driver's allocation (a CuTe DSL tensor), which is rounded up
                # past the argument and can hold an earlier allocation's bytes. The argument's own extent is not known
                # exactly (a shape without strides need not be contiguous), so none of it ships rather than a guess.
                left_out[base] = ("its size is known only from the allocator block or driver allocation around it, "
                                  "which can hold other data past its end")
                continue
            if n.nbytes <= LS.MAX_CONTENT_BYTES and ctotal + n.nbytes <= LS.MAX_CONTENT_TOTAL:
                content[base] = drv.read(base, n.nbytes)
                ctotal += n.nbytes
        # the copies run on torch's stream; the DSL may launch on another
        drv.synchronize()
        return before, content, left_out

    def finalize(self, raw: Raw, sha: str, w: Window | None, drv: Driver
                 ) -> tuple[dict, dict[str, bytes]]:
        info = self.cubins[sha]
        facts = info["facts"][raw.symbol]
        params = [{"offset": off, "bytes": size} for _, off, size in facts["params"]]
        end = params[-1]["offset"] + params[-1]["bytes"] if params else 0
        blob = raw.blob
        if len(blob) < end:
            raise LaunchError("bad_params", f"the launch passed {len(blob)} parameter bytes; "
                              f"the cubin's KPARAM_INFO needs {end}")
        if len(blob) > end:
            if any(blob[end:]):
                raise LaunchError("bad_params", "the launch's parameter buffer is longer than "
                                  "KPARAM_INFO and the tail is not padding")
            blob = blob[:end]
        # Only the parameters' own bytes ship. The CUDA ``extra`` path hands over the whole packed buffer, whose
        # alignment gaps between parameters (bytes 28-31 between a 4-byte parameter at 24 and the next at 32) can hold
        # leftover host memory, so every byte no parameter covers is zeroed.
        packed = bytearray(end)
        for p in params:
            packed[p["offset"]:p["offset"] + p["bytes"]] = blob[p["offset"]:p["offset"] + p["bytes"]]
        blob = bytes(packed)
        want_layout = tuple((p["offset"], p["bytes"]) for p in params)
        if raw.via == "stream_capture" and raw.layout and tuple(raw.layout) != want_layout:
            raise LaunchError("param_layout_mismatch", "the driver's parameter layout is not "
                              "the captured cubin's KPARAM_INFO")
        if raw.via == "cupti" and raw.func:
            # ask the driver what this handle is, so a same-named foreign kernel is never ours
            got = tuple(drv.param_info(raw.func))
            if got and got != want_layout:
                if self.recorder is not None:
                    self.recorder.foreign.add(raw.func)
                raise LaunchError("param_layout_mismatch", "the launched function's parameter "
                                  "layout is not the captured cubin's: another module's "
                                  "kernel of the same name")
        named = w.resolve_named() if w is not None else []
        skipped: list[tuple[int, int]] = []
        buffers, patches, unresolved = self._pointer_map(blob, params, named, drv, skipped)
        if skipped:
            maps = sorted({o for o, _ in skipped})
            self.rt.warn_once(info["subject"], "map_upper_half",
                              f"{raw.symbol[:48]}: {len(skipped)} word(s) in "
                              f"the upper half of the tensor map parameter(s) at byte(s) "
                              f"{maps[:8]} are addresses CUDA knows; taken as the map's unused "
                              "bytes (host stack contents), not patched (docs §8.2)")
        before = (w.before or {}) if w is not None else {}
        files: dict[str, bytes] = {}
        withheld = _withheld_bases(named)
        for b in buffers:
            base, overlapped = b.pop("_base"), b.pop("_overlapped")
            if base in before:
                kind = "clone" if before[base][0] == "clone" else "digest"
                after = _digest(base, b["bytes"], drv, None, kind)
                b["role"] = "read" if _same(after, before[base]) else "written"
            else:
                b["role"] = "unknown"
            if base in withheld or b.get("dtype") in LS.BYTE_DTYPES:
                b["not_recorded"] = ("a byte buffer may hold packed weights or another tensor's "
                                     "data, so its contents are not copied; a replay fills it")
            elif overlapped and w is not None and base in w.content:
                # only a buffer whose contents would ship otherwise: a float or byte buffer never ships
                self.rt.warn_once(info["subject"], f"content_left_out.{b['name']}",
                                  f"{raw.symbol[:48]}: the contents of {b['name']} are not shipped: another argument's "
                                  "allocation overlaps it")
            elif w is not None and base in w.content and b.get("dtype") in LS.CONTENT_DTYPES \
                    and len(w.content[base]) == b["bytes"]:
                path = f"launch/{len(files)}.bin"
                files[path] = w.content[base]
                b["content"] = {"path": path, "sha256": hashlib.sha256(files[path]).hexdigest()}
            elif w is not None and base in w.left_out:
                # keyed by the buffer too, so each buffer left out is named, not only the first
                self.rt.warn_once(info["subject"], f"content_left_out.{b['name']}",
                                  f"{raw.symbol[:48]}: the contents of {b['name']} are not shipped: "
                                  f"{w.left_out[base]}")
        pre = {b: v[1] for b, v in before.items() if v[0] == "clone"}
        tables = self._pointer_tables(buffers, patches, blob, named, drv, pre)
        name, mj, mn = self._device_of(raw, drv)
        attrs = {}
        for aid, val in raw.attrs or ():
            k, v = decode_attr(aid, val)
            attrs[k] = v
        if (raw.via == "stream_capture" and "cluster_dim" in attrs
                and attrs["cluster_dim"] == facts.get("cluster")):
            # a node reports the cubin's required cluster; CUPTI sees what the launcher passed
            del attrs["cluster_dim"]
        call = w.call if w is not None else "none (no hook window)"
        rec = {
            "schema": LS.SCHEMA, "subject": info["subject"], "cubin_sha256": sha,
            "symbol": raw.symbol,
            "captured": {"at": datetime.datetime.fromtimestamp(raw.t or time.time(),
                                                               datetime.timezone.utc)
                         .strftime("%Y-%m-%dT%H:%M:%SZ"),
                         "host": _host(), "gpu": name[:200],
                         "sm": f"sm_{mj}{mn}" + ("a" if mj >= 9 else ""),
                         "driver": drv.driver_version(), "via": raw.via, "api": raw.api,
                         "call": call[:200]},
            "grid": list(raw.grid), "block": list(raw.block), "smem_dynamic": raw.smem,
            "attrs": attrs, "params": params,
            "param_bytes": base64.b64encode(blob).decode(),
            "buffers": buffers, "patches": patches, "unresolved": unresolved,
            "pointer_tables": tables,
        }
        scalars = _scalars(info["kernels"].get(raw.symbol), blob,
                           {p["at"] for p in patches} | {u["at"] for u in unresolved})
        if scalars:
            rec["scalars"] = scalars
        validate_launch(rec, files, cubin=info["cubin"])
        return rec, files

    def _device_of(self, raw: Raw, drv: Driver) -> tuple[str, int, int]:
        key = raw.ctx or 0
        if key not in self._device:
            self._device[key] = drv.device()
        return self._device[key]

    def _pointer_map(self, blob: bytes, params: list[dict], named: list[Named],
                     drv: Driver, skipped: list | None = None
                     ) -> tuple[list[dict], list[dict], list[dict]]:
        """(buffers, patches, unresolved) of one parameter buffer (§8.2); ``skipped`` collects
        tensor-map upper-half words CUDA knows as addresses."""
        allocs: list[dict] = []          # {base, bytes, name?, ...}; never overlapping
        overlap = "its allocation overlaps another buffer's"

        def find(addr):
            for a in allocs:
                if a["base"] <= addr < a["base"] + a["bytes"]:
                    return a
            return None

        # The call's own tensors first. An argument wholly inside an allocation already taken is a view into that one
        # storage and shares its buffer. An argument whose range reaches past that allocation, or into another, is left
        # unresolved, so the plan refuses rather than guesses: no one buffer can carry both arguments' dtypes, contents
        # and pre-call copies (a float buffer over an int32 index array would replay with random floats). A CuTe DSL view
        # whose allocator block runs past a torch tensor passed before it is refused that way too, since its reach past
        # the tensor is not known, and so is an argument that overlaps one refused already, which would otherwise ship
        # that argument's bytes.
        overlapping: list[tuple[int, int]] = []    # the ranges of the arguments refused that way
        for n in named:
            if n.base is None or not n.nbytes:
                continue
            n_end = n.base + n.nbytes
            over = [b for b in allocs if n.base < b["base"] + b["bytes"] and b["base"] < n_end]
            inside = len(over) == 1 and over[0]["base"] <= n.base and n_end <= over[0]["base"] + over[0]["bytes"]
            if any(lo < n_end and n.base < hi for lo, hi in overlapping) or (over and not inside):
                overlapping.append((n.base, n_end))
                for b in over:
                    b["overlapped"] = True      # it holds bytes of the argument refused here too, so it ships none
            elif not over:
                allocs.append({"base": n.base, "bytes": n.nbytes, "name": n.name, "arg": n.arg,
                               "dtype": n.dtype, "shape": n.shape, "source": n.source})
        blocks = segments = None
        patches, unresolved = [], []
        for p in params:
            end = p["offset"] + p["bytes"]
            if _looks_like_tensor_map(p, blob, drv):
                # The upper half of an encoded tensor map is never an address (docs §8.2
                # "Tensor maps"): CuTe DSL 4.5.2 leaves stale host stack there. Known
                # addresses are collected so finalize warns about a real pointer.
                end = p["offset"] + 64
                for at in range(end, p["offset"] + 128, 8):
                    v = struct.unpack_from("<Q", blob, at)[0]
                    if v >= _MIN_ADDR and drv.memory_type(v) is not None:
                        if skipped is not None:
                            skipped.append((p["offset"], at))
            for at in range(p["offset"] + (-p["offset"] % 8), end - 7, 8):
                v = struct.unpack_from("<Q", blob, at)[0]
                if v < _MIN_ADDR:
                    continue
                if any(lo <= v < hi for lo, hi in overlapping):
                    # checked before find: a word inside a refused argument's range may be a slice of that argument,
                    # whose reach the buffer it also falls in does not cover
                    unresolved.append({"at": at, "value": f"{v:#x}", "why": overlap})
                    continue
                a = find(v)
                why = None
                if a is None:
                    mt = drv.memory_type(v)
                    if mt is None:
                        continue                    # not an address CUDA knows: a scalar
                    if blocks is None:
                        blocks, segments = allocator_blocks(), allocator_segments()
                    hit = _find(blocks, v)
                    if hit is not None:
                        a = {"base": hit[0], "bytes": hit[1], "source": "allocator"}
                    elif _find(segments, v) is not None:
                        why = ("inside a torch allocator segment but in no active block "
                               "(freed memory?)")
                    elif mt == 4 or drv.is_managed(v):
                        why = "managed (unified) memory cannot be replayed"
                    elif mt != 2:
                        why = ("host memory" if mt == 1 else f"memory type {mt}") + \
                            " cannot be replayed"
                    else:
                        r = drv.mem_range(v)
                        if r is None:
                            why = "a device address the driver cannot size"
                        else:
                            a = {"base": r[0], "bytes": r[1], "source": "driver"}
                    if a is not None:
                        a_end = a["base"] + a["bytes"]
                        # a refused argument's range counts too, or its bytes would come back through an unnamed
                        # pointer's block
                        if any(a["base"] < b["base"] + b["bytes"] and b["base"] < a_end for b in allocs) \
                                or any(lo < a_end and a["base"] < hi for lo, hi in overlapping):
                            a, why = None, overlap
                        else:
                            allocs.append(a)
                if a is None:
                    unresolved.append({"at": at, "value": f"{v:#x}", "why": why or "unknown"})
                    continue
                kind = ("tensor_map" if p["bytes"] == 128 and at == p["offset"]
                        and at % 64 == 0 else "ptr")
                patches.append({"at": at, "buffer": a, "offset": v - a["base"], "kind": kind,
                                "align": LS.pow2_align(v)})
        used, names = [], set()
        for pt in patches:
            a = pt["buffer"]
            if any(a is u for u in used):
                continue
            used.append(a)
        k = 0
        buffers = []
        for a in used:
            nm = a.get("name")
            if nm:
                nm = _sanitize(nm)
            else:
                nm = f"alloc_{k}"
                k += 1
            base_nm, j = nm, 2
            while nm in names:
                nm = f"{base_nm[:60]}_{j}"
                j += 1
            names.add(nm)
            a["_nm"] = nm
            b = {"name": nm, "bytes": a["bytes"], "align": LS.pow2_align(a["base"]),
                 "source": a["source"], "_base": a["base"], "_overlapped": a.get("overlapped", False)}
            if a.get("arg"):
                b["arg"] = a["arg"][:256]
            if a.get("dtype"):
                b["dtype"] = a["dtype"]
            if a.get("shape") is not None:
                b["shape"] = [int(x) for x in a["shape"]][:16]
            buffers.append(b)
        for pt in patches:
            pt["buffer"] = pt["buffer"]["_nm"]
        return buffers, patches, unresolved

    def _pointer_tables(self, buffers: list[dict], patches: list[dict], blob: bytes,
                        named: list[Named], drv: Driver, pre: dict | None = None
                        ) -> list[dict]:
        """Scan patched buffers for words pointing into a live allocation (§8.2: a pointer
        table replays stale), using the pre-call copy when the window took one. A buffer sized by
        the allocator block or driver allocation around it is scanned over that whole block, so a
        plan still refuses a table it cannot replay; only the offsets of the words that look like
        addresses are recorded, never their values or the buffer's contents."""
        if not buffers:
            return []
        live: list[tuple[int, int]] = list(allocator_blocks())
        bases = {}
        for pt in patches:
            v = struct.unpack_from("<Q", blob, pt["at"])[0]
            bases[pt["buffer"]] = v - pt["offset"]
        for b in buffers:
            live.append((bases[b["name"]], b["bytes"]))
        for n in named:
            if n.base is not None and n.nbytes:
                live.append((n.base, n.nbytes))
        live = _merge(live)
        out = []
        for b in buffers:
            hits, first = _scan(bases[b["name"]], b["bytes"], live, drv,
                                (pre or {}).get(bases[b["name"]]))
            if hits:
                out.append({"buffer": b["name"], "hits": hits, "first": first})
        return out


class _in_ctx:
    """Make ``ctx`` current for the block and restore the thread's previous context."""

    def __init__(self, drv: Driver, ctx: int | None):
        self.drv, self.ctx, self.prev = drv, ctx, None

    def __enter__(self):
        if self.ctx:
            cur = self.drv.current_ctx()
            if cur != self.ctx:
                self.prev = cur
                self.drv.set_ctx(self.ctx)
        return self

    def __exit__(self, *exc):
        if self.prev is not None:
            try:
                self.drv.set_ctx(self.prev)
            except Exception:    # noqa: BLE001
                pass
        return False


def _looks_like_tensor_map(p: dict, blob: bytes, drv) -> bool:
    """An encoded CUtensorMap: 128 bytes at a 64-aligned offset, first word a device address,
    no other lower-half address (a struct of pointers has several and is scanned whole)."""
    if p["bytes"] != 128 or p["offset"] % 64 or p["offset"] + 128 > len(blob):
        return False
    words = struct.unpack_from("<8Q", blob, p["offset"])
    if words[0] < _MIN_ADDR or drv.memory_type(words[0]) is None:
        return False
    return all(w < _MIN_ADDR or drv.memory_type(w) is None for w in words[1:])


def _find(spans: list[tuple[int, int]], addr: int) -> tuple[int, int] | None:
    import bisect
    i = bisect.bisect_right(spans, (addr, float("inf"))) - 1
    if i >= 0 and spans[i][0] <= addr < spans[i][0] + spans[i][1]:
        return spans[i]
    return None


def _merge(spans: list[tuple[int, int]]) -> list[tuple[int, int]]:
    out: list[list[int]] = []
    for b, n in sorted(spans):
        if out and b <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b + n)
        else:
            out.append([b, b + n])
    return [(b, e - b) for b, e in out]


def _digest(base: int, nbytes: int, drv: Driver, budget: list | None = None,
            kind: str | None = None):
    """A value that changes with the allocation's bytes: ``("clone", tensor)`` while
    ``budget[0]`` lasts, else ``("digest", ...)`` (torch on the GPU in CHUNK slices, else a
    host copy hashed). ``kind`` forces the form to match the before value."""
    torch = _torch()
    if torch is not None and torch.cuda.is_available():
        want_clone = kind == "clone" or (kind is None and nbytes <= CLONE_MAX and (
            budget is None or budget[0] >= nbytes))
        if want_clone:
            if budget is not None:
                budget[0] -= nbytes
            return ("clone", _torch_view(base, nbytes).clone())
        parts = []
        for off in range(0, nbytes, CHUNK):
            n = min(CHUNK, nbytes - off)
            n8 = n - n % 8
            if n8:
                w = _torch_view(base + off, n8, word=True)
                parts += [w.sum(), (w ^ (w >> 29)).sum(),
                          (w * torch.arange(1, w.numel() + 1, device=w.device,
                                            dtype=torch.int64)).sum()]
                del w
            if n % 8:
                parts.append(_torch_view(base + off + n8, n % 8).to(torch.int64).sum())
        return ("digest", torch.stack(parts).cpu().tolist() if parts else [])
    h = hashlib.blake2b(digest_size=16)
    for off in range(0, nbytes, CHUNK):
        h.update(drv.read(base + off, min(CHUNK, nbytes - off)))
    return ("digest", h.hexdigest())


def _same(a, b) -> bool:
    if a[0] != b[0]:
        return False
    if a[0] == "clone":
        torch = _torch()
        return bool(torch.equal(a[1], b[1]))
    return a[1] == b[1]


def _scan(base: int, nbytes: int, live: list[tuple[int, int]], drv: Driver,
          copy=None) -> tuple[int, list[int]]:
    """``(hits, first <=16 offsets)`` of 8-aligned words (of ``copy`` when given) inside a
    ``live`` span."""
    n = nbytes // 8
    if n == 0 or not live:
        return 0, []
    torch = _torch()
    if torch is not None and torch.cuda.is_available():
        lo = hi = None
        counts, firsts = [], []
        step = CHUNK // 8
        for i0 in range(0, n, step):
            m = min(step, n - i0)
            if copy is not None and copy.numel() >= n * 8:
                w = copy[i0 * 8:(i0 + m) * 8].view(torch.int64)
            else:
                w = _torch_view(base + i0 * 8, m * 8, word=True)
            if lo is None:
                lo = torch.tensor([s for s, _ in live], dtype=torch.int64, device=w.device)
                hi = torch.tensor([s + k for s, k in live], dtype=torch.int64, device=w.device)
            idx = torch.searchsorted(lo, w, right=True) - 1
            hit = (idx >= 0) & (w < hi[idx.clamp(min=0)])
            counts.append(hit.sum())
            firsts.append(hit.nonzero().flatten()[:LS.MAX_TABLE_FIRST] + i0)
            del w, idx, hit
        count = int(torch.stack(counts).sum().item())
        if not count:
            return 0, []
        first = (torch.cat(firsts)[:LS.MAX_TABLE_FIRST] * 8).cpu().tolist()
        return count, [int(x) for x in first]
    import array
    import bisect
    los = [s for s, _ in live]
    lo_min, hi_max = live[0][0], live[-1][0] + live[-1][1]
    count, first = 0, []
    step = 16 << 20
    for off in range(0, n * 8, step):
        arr = array.array("Q")
        arr.frombytes(drv.read(base + off, min(step, n * 8 - off)))
        for i, v in enumerate(arr):
            if lo_min <= v < hi_max:
                j = bisect.bisect_right(los, v) - 1
                if j >= 0 and v < live[j][0] + live[j][1]:
                    count += 1
                    if len(first) < LS.MAX_TABLE_FIRST:
                        first.append(off + 8 * i)
    return count, first


_SCALAR_FMT = {("i32", 4): "<i", ("int32", 4): "<i", ("u32", 4): "<I", ("uint32", 4): "<I",
               ("i64", 8): "<q", ("int64", 8): "<q", ("u64", 8): "<Q", ("uint64", 8): "<Q",
               ("fp32", 4): "<f", ("f32", 4): "<f", ("float32", 4): "<f",
               ("fp64", 8): "<d", ("f64", 8): "<d", ("float64", 8): "<d",
               ("i16", 2): "<h", ("i8", 1): "<b", ("i1", 1): "<B", ("u8", 1): "<B",
               ("fp16", 2): "<e", ("f16", 2): "<e"}


def _scalars(kernel: dict | None, blob: bytes, sites: set[int]) -> list[dict]:
    out = []
    for p in (kernel or {}).get("params", []) or []:
        if p.get("kind") != "scalar" or "offset" not in p or "bytes" not in p:
            continue
        fmt = _SCALAR_FMT.get((p.get("elem"), p["bytes"]))
        at, n = p["offset"], p["bytes"]
        if fmt is None or at + n > len(blob) or any(x < at + n and at < x + 8 for x in sites):
            continue
        v = struct.unpack_from(fmt, blob, at)[0]
        if isinstance(v, float) and (v != v or v in (float("inf"), float("-inf"))):
            continue
        out.append({"at": at, "bytes": n, "type": str(p.get("elem"))[:32], "value": v})
    return out


def _host() -> str:
    h = os.environ.get("KSCOPE_HOST") or platform.node() or "unknown"
    return re.sub(r"[^\x20-\x7e]", "?", h)[:200]
