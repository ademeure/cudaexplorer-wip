"""Record which cubin each kernel launch ran in this process (the loader examples' proof).

The loader examples prove what ran without asking kscope_capture: CUPTI, the driver's own
callback interface, sees every driver call whoever makes it (Triton's C launcher, CuTe DSL's JIT
host code, the CUDA runtime). The callbacks only copy what CUPTI hands them and never call the
driver, which NVIDIA documents as unsupported there. It records:

* each image the driver loaded into a context (CUPTI's MODULE_LOADED resource callback): the
  driver's own image, after it picked a cubin from a fatbin or compiled PTX, named by the sha256
  of each cubin in it. MODULE_UNLOAD_STARTING and CONTEXT_DESTROY_STARTING retire an image, so
  the CUDA runtime's unloads and a primary context's reset are seen too;
* each kernel launch, at its exit: its kernel's name and context, as CUPTI gives them, and its
  result. The launch ran the one cubin, among the images then loaded in its context, that
  defines that kernel. When one image (a fatbin) holds several, the GPU's SM, asked once after
  the run, picks among them, as the driver does. The launch names no cubin, and says why, when
  that leaves none or several, when two images that both define the kernel could each run on
  the GPU, or when an image that could hold the kernel holds entries the recorder cannot read
  (compressed, or PTX the driver may compile);
* each load call that succeeded (``cuModuleLoad*``, ``cuLibraryLoad*``) and the cubins its input
  image holds, for the report only;
* launches whose kernels cannot be attributed at all (``cuGraphLaunch`` and
  ``cuLaunchCooperativeKernelMultiDevice``): each is a row saying so.

Start the recorder before the program's first kernel loads::

    import driver_images
    rec = driver_images.DriverImages()
    why = rec.start()                 # None, or why nothing can be recorded
    ...
    rec.report()                      # {"loads", "loaded", "launches", "errors"}

It needs libcuda and libcupti (torch's nvidia wheels, or ``$CUDA_HOME/extras/CUPTI``), and CUPTI
takes one client per process, so it cannot run beside nsys, ncu, torch.profiler or
kscope_capture's launch capture. Standard library only.
"""
from __future__ import annotations

import ctypes
import glob
import hashlib
import os
import struct
import sys
import threading
from ctypes import (CFUNCTYPE, Structure, byref, c_char_p, c_int, c_size_t, c_uint32, c_void_p)

DRIVER_API, RESOURCE = 1, 3
#: CUPTI's resource callbacks (cupti_callbacks.h)
CONTEXT_DESTROY_STARTING, MODULE_LOADED, MODULE_UNLOAD_STARTING = 2, 6, 7
API_ENTER, API_EXIT = 0, 1
#: the driver calls that load a module or a library (cupti_driver_cbid.h): name, and whether the
#: second parameter is a file name (else an image in memory)
LOAD_CALLS = {18: ("cuModuleLoad", True), 19: ("cuModuleLoadData", False),
              20: ("cuModuleLoadDataEx", False), 21: ("cuModuleLoadFatBinary", False),
              678: ("cuLibraryLoadData", False), 679: ("cuLibraryLoadFromFile", True)}
#: the launch calls
LAUNCH_CALLS = {307: "cuLaunchKernel", 442: "cuLaunchKernel_ptsz",
                477: "cuLaunchCooperativeKernel", 478: "cuLaunchCooperativeKernel_ptsz",
                652: "cuLaunchKernelEx", 653: "cuLaunchKernelEx_ptsz",
                115: "cuLaunch", 116: "cuLaunchGrid", 117: "cuLaunchGridAsync"}
#: launches of kernels the record cannot attribute to an image
UNATTRIBUTABLE = {480: "cuLaunchCooperativeKernelMultiDevice", 514: "cuGraphLaunch",
                  515: "cuGraphLaunch_ptsz"}
ELF_MAGIC = b"\x7fELF"
FATBIN_MAGIC = 0xBA55ED50
MAX_IMAGE = 256 << 20


class _CBData(Structure):     # CUpti_CallbackData
    _fields_ = [("site", c_int), ("functionName", c_char_p), ("functionParams", c_void_p),
                ("ret", c_void_p), ("symbolName", c_char_p), ("context", c_void_p),
                ("contextUid", c_uint32), ("correlationData", c_void_p),
                ("correlationId", c_uint32)]


class _ResourceData(Structure):     # CUpti_ResourceData
    _fields_ = [("context", c_void_p), ("handle", c_void_p), ("descriptor", c_void_p)]


class _ModuleData(Structure):       # CUpti_ModuleResourceData
    _fields_ = [("moduleId", c_uint32), ("cubinSize", c_size_t), ("pCubin", c_void_p)]


class _LoadParams(Structure):       # the first two fields of each LOAD_CALLS *_params struct
    _fields_ = [("out", c_void_p), ("image", c_void_p)]


_CB = CFUNCTYPE(None, c_void_p, c_int, c_uint32, c_void_p)


def elf_size(head: bytes, read) -> int:
    """The size of the ELF file whose first 64 bytes are ``head``: the end of the furthest of its
    section data, section headers and program headers. ``read(offset, n)`` reads more of it."""
    phoff, shoff = struct.unpack_from("<QQ", head, 0x20)
    phentsize, phnum, shentsize, shnum = struct.unpack_from("<HHHH", head, 0x36)
    end = max(64, phoff + phentsize * phnum, shoff + shentsize * shnum)
    if shnum and shentsize >= 64:
        table = read(shoff, shentsize * shnum)
        for i in range(shnum):
            sh_type, = struct.unpack_from("<I", table, i * shentsize + 4)
            off, size = struct.unpack_from("<QQ", table, i * shentsize + 0x18)
            if sh_type != 8:                   # SHT_NOBITS has no bytes in the file
                end = max(end, off + size)
    return end


def image_cubins(data: bytes) -> tuple[list[bytes], bool]:
    """``(cubins, unreadable)``: the cubins ``data`` holds (itself when it is one, each ELF
    entry of a fatbin), and whether it holds anything else the driver could run instead: a
    compressed entry, PTX it may compile, or an image that is neither."""
    if data[:4] == ELF_MAGIC:
        return [data[:elf_size(data[:64], lambda o, n: data[o:o + n])]], False
    if len(data) < 16 or struct.unpack_from("<I", data)[0] != FATBIN_MAGIC:
        return [], True
    _, _, hsize, fsize = struct.unpack_from("<IHHQ", data)
    off, end, out, unreadable = hsize, min(len(data), hsize + fsize), [], False
    while off + 16 <= end:
        kind, _, ehsize, psize = struct.unpack_from("<HHIQ", data, off)
        if ehsize < 16 or off + ehsize + psize > end:
            return out, True
        payload = data[off + ehsize: off + ehsize + psize]
        if kind == 2 and payload[:4] == ELF_MAGIC:
            inner, bad = image_cubins(payload)
            out, unreadable = out + inner, unreadable or bad
        else:
            unreadable = True
        off += ehsize + psize
    return out, unreadable


def cubins_in(data: bytes) -> list[bytes]:
    """The cubins ``data`` holds that the recorder can read."""
    return image_cubins(data)[0]


def cubin_facts(cubin: bytes) -> dict:
    """``{"sha", "sm", "names"}``: a cubin's sha256, the SM its ELF header names and the
    functions it defines (its ``.text.<name>`` sections)."""
    flags, = struct.unpack_from("<I", cubin, 0x30)
    sm = (flags >> 8) & 0xFF if cubin[8] >= 8 else flags & 0xFF
    shoff, = struct.unpack_from("<Q", cubin, 0x28)
    shentsize, shnum, shstrndx = struct.unpack_from("<HHH", cubin, 0x3A)
    strtab, = struct.unpack_from("<Q", cubin, shoff + shstrndx * shentsize + 0x18)
    names = set()
    for i in range(shnum):
        n, = struct.unpack_from("<I", cubin, shoff + i * shentsize)
        name = cubin[strtab + n: cubin.index(b"\0", strtab + n)].decode("latin-1")
        if name.startswith(".text."):
            names.add(name[len(".text."):])
    return {"sha": hashlib.sha256(cubin).hexdigest(), "sm": sm, "names": names}


def read_image(ptr: int) -> bytes:
    """The cubin or fatbin at address ``ptr``, its size read from its own header."""
    head = ctypes.string_at(ptr, 64)
    if head[:4] == ELF_MAGIC:
        size = elf_size(head, lambda o, n: ctypes.string_at(ptr + o, n))
    elif struct.unpack_from("<I", head)[0] == FATBIN_MAGIC:
        _, _, hsize, fsize = struct.unpack_from("<IHHQ", head)
        size = hsize + fsize
    else:
        return b""                           # PTX text, or an image this does not read
    return ctypes.string_at(ptr, min(size, MAX_IMAGE))


def _read_file(path: bytes) -> bytes:
    with open(path, "rb") as fh:
        return fh.read(MAX_IMAGE)


def _loaded_cupti() -> str | None:
    """The libcupti this process already mapped (torch links one), so the same copy is used."""
    try:
        with open("/proc/self/maps") as fh:
            for line in fh:
                path = line.split()[-1] if line.strip() else ""
                if "libcupti.so" in os.path.basename(path):
                    return path
    except OSError:
        pass
    return None


def find_cupti() -> str | None:
    cands: list[str] = []
    for p in sys.path:
        if p and os.path.isdir(p):
            cands += glob.glob(os.path.join(p, "nvidia", "cu1[0-9]", "lib", "libcupti.so*"))
            cands += glob.glob(os.path.join(p, "nvidia", "cuda_cupti", "lib", "libcupti.so*"))
    for home in (os.environ.get("CUDA_HOME"), os.environ.get("CUDA_PATH"), "/usr/local/cuda"):
        if home:
            cands += glob.glob(os.path.join(home, "extras", "CUPTI", "lib64", "libcupti.so*"))
    cands = sorted(set(cands), key=lambda c: (len(c), c))
    return _loaded_cupti() or (cands[0] if cands else None)


class Cuda:
    """The one libcuda query the report makes, after the run (never inside a callback)."""

    def __init__(self, lib):
        self.lib = lib

    def device_sm(self) -> int | None:
        """The SM of the current context's device."""
        dev, major, minor = c_int(), c_int(), c_int()
        if self.lib.cuCtxGetDevice(byref(dev)) == 0 \
                and self.lib.cuDeviceGetAttribute(byref(major), 75, dev) == 0 \
                and self.lib.cuDeviceGetAttribute(byref(minor), 76, dev) == 0:
            return major.value * 10 + minor.value
        return None


class DriverImages:
    """A CUPTI subscriber that records the images the driver loaded and, for each launch, the
    cubins it could have run."""

    def __init__(self):
        self._lock = threading.Lock()
        self.loads: list[dict] = []
        self.loaded: list[dict] = []                  # each image the driver loaded
        self.live: dict[int, tuple] = {}              # module id -> (context, its image)
        self.launches: dict[tuple, int] = {}          # (call, name, result, candidates) -> count
        self.errors: list[str] = []
        self._entered: dict[int, tuple] = {}          # correlation id -> (name, context)
        self._cb = _CB(self._on)               # CUPTI keeps the pointer: keep the object
        self.lib = None
        self.cuda = None
        self.sub = c_void_p()

    def start(self) -> str | None:
        """Subscribe; None when recording, else why it cannot record."""
        try:
            libcuda = ctypes.CDLL("libcuda.so.1")  # without the driver, CUPTI must not be touched
        except OSError as e:
            return f"libcuda cannot be loaded ({e})"
        self.cuda = Cuda(libcuda)
        path = find_cupti()
        if path is None:
            return "libcupti not found (torch's nvidia wheels, $CUDA_HOME/extras/CUPTI)"
        try:
            self.lib = ctypes.CDLL(path)
        except OSError as e:
            return f"{path} cannot be loaded ({e})"
        rc = self.lib.cuptiSubscribe(byref(self.sub), self._cb, None)
        if rc:
            return f"cuptiSubscribe failed with CUPTI error {rc} (another CUPTI client?)"
        wanted = ([(DRIVER_API, c) for c in (*LOAD_CALLS, *LAUNCH_CALLS, *UNATTRIBUTABLE)]
                  + [(RESOURCE, c) for c in (CONTEXT_DESTROY_STARTING, MODULE_LOADED,
                                             MODULE_UNLOAD_STARTING)])
        for domain, cbid in wanted:
            rc = self.lib.cuptiEnableCallback(c_uint32(1), self.sub, c_int(domain),
                                              c_uint32(cbid))
            if rc:
                self.stop()
                return f"cuptiEnableCallback({domain}, {cbid}) failed with CUPTI error {rc}"
        return None

    def stop(self) -> None:
        if self.lib is not None and self.sub:
            self.lib.cuptiUnsubscribe(self.sub)
            self.sub = c_void_p()

    # ── inside CUPTI's callbacks: copy what CUPTI hands over, never call the driver ──────────

    def _on(self, _ud, domain, cbid, data):
        try:
            if domain == RESOURCE:
                self._on_resource(cbid, _ResourceData.from_address(data))
            elif domain == DRIVER_API:
                self._on_api(cbid, _CBData.from_address(data))
        except Exception as e:   # noqa: BLE001 - a callback must never raise into the driver
            with self._lock:
                self.errors.append(f"{type(e).__name__}: {e}")

    def _on_resource(self, cbid: int, res: _ResourceData) -> None:
        if cbid == CONTEXT_DESTROY_STARTING:
            with self._lock:
                for mid in [m for m, (ctx, _) in self.live.items() if ctx == res.context]:
                    del self.live[mid]
            return
        if cbid not in (MODULE_LOADED, MODULE_UNLOAD_STARTING) or not res.descriptor:
            return
        mod = _ModuleData.from_address(res.descriptor)
        if cbid == MODULE_UNLOAD_STARTING:
            with self._lock:
                self.live.pop(mod.moduleId, None)
            return
        blob = (ctypes.string_at(mod.pCubin, min(mod.cubinSize, MAX_IMAGE))
                if mod.pCubin and mod.cubinSize else b"")
        cubins, unreadable = image_cubins(blob)
        image = {"cubins": [cubin_facts(c) for c in cubins], "unreadable": unreadable}
        with self._lock:
            self.loaded.append(image)
            self.live[mod.moduleId] = (res.context, image)

    def _on_api(self, cbid: int, d: _CBData) -> None:
        if cbid in LAUNCH_CALLS or cbid in UNATTRIBUTABLE:
            name = d.symbolName.decode(errors="replace") if d.symbolName else None
            if d.site == API_ENTER:            # the name and context, kept in case the exit
                with self._lock:               # leaves them out
                    self._entered[d.correlationId] = (name, d.context)
                return
            with self._lock:
                entered = self._entered.pop(d.correlationId, (None, None))
            if d.site != API_EXIT:
                return
            rc = c_int.from_address(d.ret).value if d.ret else None
            if cbid in UNATTRIBUTABLE:
                self._count(UNATTRIBUTABLE[cbid], None, rc, None)
                return
            name, ctx = name or entered[0], d.context or entered[1]
            with self._lock:
                images = [img for c, img in self.live.values()
                          if ctx is None or c is None or c == ctx]
                # per image (one module), the cubins in it that define the kernel
                cands = tuple(sorted({tuple(sorted({(c["sha"], c["sm"]) for c in img["cubins"]
                                                    if name in c["names"]}))
                                      for img in images} - {()}))
                blind = any(img["unreadable"] and (not img["cubins"] or any(
                    name in c["names"] for c in img["cubins"])) for img in images)
            self._count(LAUNCH_CALLS[cbid], name, rc, (cands, blind))
        elif cbid in LOAD_CALLS and d.site == API_EXIT and d.functionParams:
            self._on_load(cbid, d)

    def _count(self, call, name, rc, cands) -> None:
        key = (call, name, rc, cands)
        with self._lock:
            self.launches[key] = self.launches.get(key, 0) + 1

    def _on_load(self, cbid: int, d: _CBData) -> None:
        name, from_file = LOAD_CALLS[cbid]
        rc = c_int.from_address(d.ret).value if d.ret else None
        params = _LoadParams.from_address(d.functionParams)
        cubins = []
        if rc == 0 and params.image:
            image = (_read_file(ctypes.string_at(params.image)) if from_file
                     else read_image(params.image))
            cubins = [cubin_facts(c)["sha"] for c in cubins_in(image)]
        with self._lock:
            self.loads.append({"call": name, "result": rc, "cubins": cubins})

    # ── after the run ─────────────────────────────────────────────────────────────────────

    def _row(self, call, name, rc, cands, count, sm) -> dict:
        row = {"call": call, "name": name, "count": count, "cubin": None, "why": None,
               "result": rc, "unattributable": cands is None}
        if cands is None:
            row["why"] = f"a {call} launch: the kernels it ran cannot be attributed to an image"
            return row
        groups, blind = cands
        if sm is not None:          # a module whose cubins cannot run on this GPU is no rival
            groups = tuple(g for g in groups if any(
                csm // 10 == sm // 10 and csm % 10 <= sm % 10 for _, csm in g)) or groups
        if len({frozenset(sha for sha, _ in g) for g in groups}) > 1:
            row["why"] = (f"{len(groups)} images the driver loaded define the kernel, and which "
                          "one ran is not known")
            return row
        found = groups[0] if groups else ()
        shas = sorted({sha for sha, _ in found})
        if name is None:
            row["why"] = "CUPTI gave no kernel name for the launch"
        elif blind:
            row["why"] = ("an image the driver loaded that could hold the kernel also holds "
                          "entries the recorder cannot read (compressed, or PTX)")
        elif not shas:
            row["why"] = "no image the driver loaded in its context defines the kernel"
        else:
            if len(shas) > 1:
                shas = sorted({sha for sha, csm in found if csm == sm})
            if len(shas) == 1:
                row["cubin"] = shas[0]
            else:
                row["why"] = (f"the image the driver loaded defines it in "
                              f"{len({s for s, _ in found})} cubins, and which one ran is not "
                              "known")
        return row

    def report(self) -> dict:
        """``{"loads": [{call, result, cubins}], "loaded": [[sha256]] (each image the driver
        loaded; an image the recorder cannot fully read ends with "unreadable"),
        "launches": [{call, name, count, cubin, why, result, unattributable}], "errors"}``."""
        with self._lock:
            launches = dict(self.launches)
            loaded = [[c["sha"] for c in img["cubins"]] + (["unreadable"] if img["unreadable"]
                                                           else [])
                      for img in self.loaded]
            out = {"loads": list(self.loads), "loaded": loaded, "errors": list(self.errors)}
        several = any(c is not None and (len(c[0]) > 1 or any(len(g) > 1 for g in c[0]))
                      for (*_, c) in launches)
        sm = self.cuda.device_sm() if several and self.cuda is not None else None
        out["launches"] = [self._row(call, name, rc, cands, n, sm)
                           for (call, name, rc, cands), n in launches.items()]
        return out
