"""The CUDA toolkit pin (rsi_core.toolkit.VERSION) and verification of the actual compiler and tool
bytes. System NVRTC preloads before cuda-python or torch: pathfinder adopts an already-loaded
SONAME, and the choice is irreversible. Banners cannot prove identity, so tools are hashed and codegen fingerprinted.
The toolkit pin (``TOOLKIT_VERSION``) and
the install roots live in ``rsi_core.toolkit``, re-exported here. Stdlib only."""
from __future__ import annotations

import os
import re
import threading

from rsi_core import toolkit as _toolkit
from kerneltools._cuda_roots import TOOLKIT_VERSION, numeric_version, system_cuda_roots

__all__ = [
    "TOOLKIT_VERSION", "CCCL_PIN", "CCCL_VERSION", "WHEEL_INDEX", "TOOLKIT_PKGS",
    "REPLACED_SONAMES", "NVRTC_PKG", "pin_requirements", "pip_install_argv", "package_version",
    "COMPONENT_VERSIONS",
    "verify", "format_report",
    "numeric_version", "nvrtc_soname", "system_cuda_roots",
    "find_system_nvrtc", "preload_system_nvrtc", "ensure_nvrtc", "strict_by_default",
    "loaded_nvrtc_paths",
    "nvrtc_library", "nvrtc_identity", "nvrtc_version", "compiled_nvrtc_identity",
    "nvrtc_files", "identity_of_files", "nvrtc_codegen_fingerprint", "NvrtcMismatch",
    "install_nvrtc", "install_nvrtc_env",
]


# CCCL versions independently; cuda_fp16/fp8 need its nv/target headers. The pin is the CCCL the CUDA
# 13.5.0 devel base ships, which the Modal devel images run whatever KBOX_CUDA_CCCL_VERSION says.
CCCL_PIN = "13.3.5.0.6"
CCCL_VERSION = os.environ.get("KBOX_CUDA_CCCL_VERSION", CCCL_PIN)

#: NVIDIA's own wheel index (the GA versions are on pypi.org as well).
WHEEL_INDEX = os.environ.get("KBOX_CUDA_WHEEL_INDEX", "https://pypi.nvidia.com")

# Overlay available wheels; no nvfatbin wheel replaces the base library.
TOOLKIT_PKGS = (
    "nvidia-cuda-nvcc", "nvidia-cuda-nvdisasm", "nvidia-cuda-nvrtc",
    "nvidia-cuda-crt", "nvidia-nvvm", "nvidia-cuda-runtime",
    "nvidia-cuda-cuobjdump", "nvidia-cuda-cuxxfilt", "nvidia-nvjitlink",
)

# Libraries the wheels ship: only their superseded base siblings may be deleted.
REPLACED_SONAMES = (
    "libnvrtc.so", "libnvrtc-builtins.so", "libcudart.so", "libnvJitLink.so",
)

# Pin after cuda-python installs; system preload takes priority over the wheel.
NVRTC_PKG = "nvidia-cuda-nvrtc"

# Known artifact hashes; an empty expectation requires deliberate remeasurement.
EXPECTED_TOOL_SHA256 = {
    # ptxas measured 2026-11-07 on three boxes (apt cuda-toolkit-13-5, the same bytes as the redist
    # archive). verify() checks nvdisasm against the oracle's build (rsi_core.toolkit.ORACLE_VERSION,
    # 13.5.37 unless an epoch or KG_ORACLE_BUILD moves it); its hash was measured
    # 2026-11-08 on a GPU box (/usr/local/cuda-13.5/bin/nvdisasm), and the 13.5.37 wheel holds the same bytes.
    "13.5.37": {
        "nvdisasm": "3bf19e7ab706ed8f68ecc2403d277b97dc110c52e0ac4c4f0c8eada5f7889c3c",
        "ptxas": "b3e295413e9628ee261a63ea3f70ec5af20988c9809214c064661662206574a3",
    },
    "13.4.92": {
        "nvdisasm": "fa719d636e2dcebdbce466e07ab69f144feabc2fdb3eda52380fbd4a5c189faf",
        "ptxas": "6f6a701573ac9f5c2409708b3b700cb9b2a0f11b13c20468153c13b597b2d6d3",
    },
    "13.4.46rc1": {
        "nvdisasm": "a1c3eae20d033a583d59bee61eacb7801cc74b09177910d4e28e266c79964c4e",
        "ptxas": "2bb40d788882a6826ab7ce32ad4875948cad0c1e0dd34f4d7ba6708f881f5553",
    },
}


class NvrtcMismatch(RuntimeError):
    """The NVRTC actually loaded is not the pinned toolchain."""


def nvrtc_soname() -> str:
    """``libnvrtc.so.<major>`` for the pinned toolchain."""
    return f"libnvrtc.so.{numeric_version(TOOLKIT_VERSION)[0]}"


def _nvrtc_lib_dirs() -> tuple[str, ...]:
    machine = getattr(os.uname(), "machine", "x86_64")
    return ("lib64", f"targets/{machine}-linux/lib", "lib")


_VERSIONED_SO = re.compile(r"^libnvrtc\.so\.([0-9][0-9.]*)$")


def _version_of_nvrtc_file(path: str) -> tuple[int, ...] | None:
    """The filename only selects a candidate: never dlopen to inspect, adoption is irreversible."""
    m = _VERSIONED_SO.match(os.path.basename(os.path.realpath(path)))
    if not m:
        return None
    try:
        return tuple(int(p) for p in m.group(1).split(".") if p != "")
    except ValueError:
        return None


def find_system_nvrtc() -> tuple[str | None, tuple[int, ...] | None, list[str]]:
    """A system ``libnvrtc`` matching the pin's major.minor -> ``(path, version, notes)``, notes
    saying why each candidate lost."""
    want = numeric_version(TOOLKIT_VERSION)
    soname = nvrtc_soname()
    notes: list[str] = []
    explicit = os.environ.get("KBOX_NVRTC_LIB")
    why = _toolkit.epoch_refusal(explicit, "KBOX_NVRTC_LIB") if explicit else None
    if why:             # under a toolkit epoch only the root's NVRTC compiles
        return None, None, [why]
    candidates = ([explicit] if explicit else
                  [f"{root}/{sub}/{soname}"
                   for root in system_cuda_roots() for sub in _nvrtc_lib_dirs()])
    refused: set[str] = set()       # real paths the pin check refused, never taken after all
    for cand in candidates:
        if not os.path.exists(cand):
            continue
        refused.add(os.path.realpath(cand))
        got = _version_of_nvrtc_file(cand)
        if got is None:
            notes.append(f"{cand}: cannot read a version off {os.path.realpath(cand)}")
            continue
        if got[:2] != want[:2]:
            if len(got) == 1:
                # Bare wheel-style SONAMEs expose no minor version; never load to guess it.
                notes.append(f"{cand}: names no minor version (a wheel-style "
                             f"libnvrtc.so.{got[0]}); the wheel path decides here")
            else:
                notes.append(f"{cand}: is {'.'.join(map(str, got))}, "
                             f"want {'.'.join(map(str, want[:2]))}.x")
            continue
        if len(want) > 2 and len(got) > 2 and got[:3] != want[:3]:
            # nvrtcVersion exposes no patch: refuse filename drift before irreversible load.
            notes.append(f"{cand}: patch drift — {'.'.join(map(str, got))} vs "
                         f"pinned {TOOLKIT_VERSION} (KBOX_NVRTC_SOURCE=wheel "
                         f"compiles with the pinned wheel instead; "
                         f"KBOX_NVRTC_ALLOW_PATCH_DRIFT=1 accepts this build, "
                         f"but its codegen fingerprint cannot match the pin)")
            if not _truthy_env("KBOX_NVRTC_ALLOW_PATCH_DRIFT"):
                continue
        return cand, got, notes
    if explicit:
        notes.append(f"KBOX_NVRTC_LIB={explicit} is not usable (see above)")
    elif _toolkit.cuda_best_effort() and _toolkit.EPOCH is None:
        best = _best_effort_nvrtc(refused, notes)
        if best is not None:
            return best[0], best[1], notes
    return None, None, notes


def strict_by_default() -> bool:
    """Whether a compile refuses an NVRTC that is not the pin (raises :class:`NvrtcMismatch`):
    always, unless KBOX_CUDA_STRICT=0 (``rsi_core.toolkit.cuda_best_effort``) or
    KBOX_NVRTC_ALLOW_MISMATCH=1 says otherwise (a toolkit epoch ignores the first). A cache that
    keys a cubin on less than the compiler's content keeps nothing while this is False."""
    return not (_toolkit.cuda_best_effort() or _truthy_env("KBOX_NVRTC_ALLOW_MISMATCH"))


def _pinned_wheel_installed() -> bool:
    """Whether the nvidia-cuda-nvrtc wheel at the pin is installed, which cuda-python then uses."""
    from importlib import metadata
    try:
        got = metadata.version(NVRTC_PKG)
    except metadata.PackageNotFoundError:
        return False
    return numeric_version(got)[:3] == numeric_version(TOOLKIT_VERSION)[:3]


def _best_effort_nvrtc(refused: set, notes: list) -> tuple | None:
    """For KBOX_CUDA_STRICT=0: the newest system ``libnvrtc.so.*`` of another major.minor than the
    pin -> ``(path, version)``, or None. A preload wins for good, so none is chosen while the pinned
    wheel is installed, and none the pin check refused (``refused``, real paths) or of the pin's
    major.minor (patch drift stays KBOX_NVRTC_ALLOW_PATCH_DRIFT's call), whatever its name."""
    if _pinned_wheel_installed():
        notes.append(f"best-effort search skipped: the pinned {NVRTC_PKG} {TOOLKIT_VERSION} wheel "
                     f"is installed and compiles")
        return None
    want = numeric_version(TOOLKIT_VERSION)
    best = None
    for root in system_cuda_roots():
        for sub in _nvrtc_lib_dirs():
            libdir = os.path.join(root, sub)
            try:
                names = sorted(os.listdir(libdir))
            except OSError:
                continue
            for name in names:
                cand = os.path.join(libdir, name)
                ver = _version_of_nvrtc_file(cand)
                if (ver is None or len(ver) < 2 or ver[:2] == want[:2]
                        or os.path.realpath(cand) in refused):
                    continue
                if best is None or ver > best[1]:
                    best = (cand, ver)
    if best is not None:
        notes.append(f"{best[0]}: best-effort NVRTC {'.'.join(map(str, best[1]))}, not the pinned "
                     f"{TOOLKIT_VERSION} (KBOX_CUDA_STRICT=0); its cubins match no pinned record")
    return best


def _truthy_env(name: str) -> bool:
    return (os.environ.get(name) or "").strip().lower() not in (
        "", "0", "false", "no", "off")


def loaded_nvrtc_paths() -> list[str]:
    """The libnvrtc files mapped into this process (Linux; [] elsewhere)."""
    try:
        with open("/proc/self/maps") as fh:
            return sorted({ln.split()[-1] for ln in fh
                           if "libnvrtc.so" in ln and ln.split()[-1].startswith("/")})
    except OSError:
        return []


def _mapped(word: str = "libnvrtc") -> dict:
    """{path: (st_dev, st_ino)} of each file with ``word`` in its name that this process maps,
    and None for one whose file was deleted or replaced since (Linux; {} elsewhere). A library
    a process maps cannot change under it, so this is what its code runs."""
    out: dict = {}
    try:
        with open("/proc/self/maps") as fh:
            for ln in fh:
                if word not in ln:
                    continue
                parts = ln.rstrip("\n").split(None, 5)
                if len(parts) < 6 or not parts[5].startswith("/"):
                    continue
                path, gone = parts[5], parts[5].endswith(" (deleted)")
                if gone:
                    path = path[:-len(" (deleted)")]
                major, minor = parts[3].split(":")
                out[path] = None if gone else (os.makedev(int(major, 16), int(minor, 16)),
                                               int(parts[4]))
    except (OSError, ValueError):
        return {}
    return out


def _builtins_name(version) -> str:
    """The SONAME NVRTC loads its builtin headers from: libnvrtc-builtins.so.<major>.<minor>."""
    return f"libnvrtc-builtins.so.{version[0]}.{version[1]}"


def _preload_builtins(lib: str, version, maps=None) -> None:
    """dlopen the builtins library beside ``lib`` before NVRTC looks for one. NVRTC loads it by
    SONAME, and the dynamic loader answers a SONAME with a library already loaded under it, so
    the builtins every compile uses are the ones beside the library, whatever the search path
    holds, and nvrtc_identity names the right file before the first compile."""
    import ctypes
    name = _builtins_name(version)
    if any(os.path.basename(p).startswith(name) for p in (maps or _mapped("libnvrtc-builtins"))):
        return
    path = os.path.join(os.path.dirname(lib), name)
    if os.path.isfile(path):
        try:
            ctypes.CDLL(path, mode=os.RTLD_NOW | os.RTLD_LOCAL)
        except OSError:
            pass                # NVRTC then reports the missing builtins itself


def _library_of(address: int) -> str | None:
    """The real path of the shared library holding ``address`` (dladdr), or None."""
    import ctypes

    class _Info(ctypes.Structure):
        _fields_ = [("fname", ctypes.c_char_p), ("fbase", ctypes.c_void_p),
                    ("sname", ctypes.c_char_p), ("saddr", ctypes.c_void_p)]
    try:
        dladdr = ctypes.CDLL(None).dladdr
    except (OSError, AttributeError):
        return None
    dladdr.argtypes = [ctypes.c_void_p, ctypes.POINTER(_Info)]
    info = _Info()
    if not address or not dladdr(ctypes.c_void_p(address), ctypes.byref(info)) or \
            not info.fname:
        return None
    return os.path.realpath(os.fsdecode(info.fname))


def _compiling_library():
    """(path, version) of the libnvrtc whose functions cuda-python calls, or None. Its record of
    the library it loaded can name another one, mapped first under the same SONAME (torch's
    wheel), so the answer comes from the function's own address."""
    try:
        from cuda.bindings import nvrtc
        from cuda.bindings._internal import nvrtc as inner
        err, major, minor = nvrtc.nvrtcVersion()
        lib = _library_of(inner._inspect_function_pointer("__nvrtcVersion"))
    except Exception:                               # noqa: BLE001 -- unknown, said by None
        return None
    return (lib, (major, minor)) if lib else None


def _version_of_loaded(path: str):
    """The version the already-loaded library at ``path`` reports, or None (never loads it)."""
    import ctypes
    try:
        handle = ctypes.CDLL(path, mode=os.RTLD_NOW | getattr(os, "RTLD_NOLOAD", 0))
        major, minor = ctypes.c_int(), ctypes.c_int()
        if handle.nvrtcVersion(ctypes.byref(major), ctypes.byref(minor)) != 0:
            return None
    except (OSError, AttributeError):
        return None
    return major.value, minor.value


# This process's NVRTC, once known: [path, version, identity]. The libraries a process maps
# cannot change under it, so it is worked out once, from the function cuda-python calls, after
# ensure_nvrtc has loaded cuda-python. A libnvrtc that is merely mapped does not answer it, even
# the only one: cuda-python may have adopted another library (a wheel) instead.
_NVRTC: list = []
_NVRTC_ID_LOCK = threading.Lock()


def _mapped_pair(lib: str, version):
    """(maps, [lib, builtins]) for NVRTC ``lib`` and the one builtins library of its version
    this process maps, or (maps, None) when either is not mapped or its file was replaced."""
    name = _builtins_name(version)
    maps = _mapped()
    builtins = [p for p in maps if os.path.basename(p).startswith(name)
                and os.path.basename(p)[len(name):len(name) + 1] in ("", ".")]
    if len(builtins) != 1 or maps.get(lib) is None or maps.get(builtins[0]) is None:
        return maps, None
    return maps, [lib, builtins[0]]


def _identity_of(lib: str, version) -> str | None:
    """The identity of NVRTC ``lib`` with the builtins library of its version, both by the
    content of the files this process maps; None when either is not mapped (the builtins are
    preloaded first) or its file is no longer the mapped one."""
    from rsi_core import identity
    _preload_builtins(lib, version, _mapped())
    maps, files = _mapped_pair(lib, version)
    if files is None:
        return None
    builtins = files[1:]

    def same():
        try:
            return all((st.st_dev, st.st_ino) == maps[f] for f in files
                       for st in (os.stat(f),))
        except OSError:
            return False
    if not same():
        return None
    try:
        ident = identity.tool(lib, builtins)
    except OSError:
        return None
    return ident if same() else None


def nvrtc_library() -> str:
    """The real path of the libnvrtc this process's compiles use (see _NVRTC). The first call
    loads cuda-python (ensure_nvrtc), because only its adoption decides, and that raises
    NvrtcMismatch as a compile would."""
    known = _known_nvrtc()
    if known is None:
        raise RuntimeError("the NVRTC this process compiles with is not known")
    return known[0]


def _known_nvrtc():
    if _NVRTC:
        return _NVRTC
    with _NVRTC_ID_LOCK:
        if _NVRTC:
            return _NVRTC
        ensure_nvrtc()
        got = _compiling_library()
        if got is None:
            return None
        _NVRTC[:] = [got[0], got[1], _identity_of(*got)]
        return _NVRTC


def nvrtc_identity() -> str | None:
    """The identity of the NVRTC that compiles here, by content: the library this process calls
    (:func:`nvrtc_library`) and the builtins library of its version, as the process maps them.
    None when that cannot be known (a file deleted or replaced under the process), and nothing
    may then reuse a compile. A cache of NVRTC output keys on this, never on the version it was
    pinned to. Free once known: it is worked out once per process."""
    known = _NVRTC or _known_nvrtc()
    return None if known is None else known[2]


def nvrtc_version() -> tuple | None:
    """(major, minor) of the NVRTC nvrtc_identity names, or None."""
    known = _NVRTC or _known_nvrtc()
    return None if known is None else tuple(known[1])


def compiled_nvrtc_identity() -> str | None:
    """nvrtc_identity() checked against the compiler a compile just ran: the library cuda-python
    called and the builtins it mapped. A process whose compile ran another library than the one
    named before (a second libnvrtc adopted under the SONAME) switches to the one that ran, so a
    value is always stored under the compiler that made it."""
    got = _compiling_library()
    if got is None:
        return None
    if _NVRTC and _NVRTC[0] == got[0]:
        return _NVRTC[2]
    with _NVRTC_ID_LOCK:
        _NVRTC[:] = [got[0], got[1], _identity_of(*got)]
    return _NVRTC[2]


def install_nvrtc(root: str) -> dict | None:
    """The NVRTC of the CUDA install at ``root`` (another release than the pin, which a person picked
    for the first compile, rsi_core.toolkit.frontend_root): ``{"lib", "builtins", "version"}``, the
    real paths of its ``libnvrtc.so.<major>`` and of the builtins library of its version, and the
    ``X.Y.Z`` its file name says; None when the install has no such pair."""
    for sub in _nvrtc_lib_dirs():
        lib = os.path.join(root, sub, nvrtc_soname())
        got = _version_of_nvrtc_file(lib) if os.path.isfile(lib) else None
        if got is None or len(got) < 3:
            continue
        builtins = os.path.join(root, sub, _builtins_name(got))
        if os.path.isfile(builtins):
            return {"lib": os.path.realpath(lib), "builtins": os.path.realpath(builtins),
                    "version": ".".join(map(str, got))}
    return None


def install_nvrtc_env(nvrtc: dict) -> dict:
    """The environment that makes a jailed NVRTC child (include_jail.compile_jailed) load the
    install's NVRTC that :func:`install_nvrtc` found, and no other: that library by path, the system
    source, and its own version as the pin, so ensure_nvrtc's checks hold it to exactly that file."""
    return {"KBOX_NVRTC_LIB": nvrtc["lib"], "KBOX_NVRTC_SOURCE": "system",
            "KBOX_CUDA_TOOLKIT_VERSION": nvrtc["version"]}


def nvrtc_files() -> list | None:
    """[[path, st_dev, st_ino]] of the NVRTC library and builtins this process compiled with, for
    a jailed child to report to its parent (include_jail), or None."""
    got = _compiling_library()
    if got is None:
        return None
    maps, files = _mapped_pair(*got)
    return None if files is None else [[f, *maps[f]] for f in files]


def identity_of_files(files) -> str | None:
    """The identity of the NVRTC a jailed child reported (nvrtc_files), by the content of those
    files while they are still the ones it mapped; None otherwise."""
    from rsi_core import identity
    try:
        (lib, *lib_id), (builtins, *b_id) = files[0], files[1]
        for path, want in ((lib, lib_id), (builtins, b_id)):
            st = os.stat(path)
            if [st.st_dev, st.st_ino] != list(want):
                return None
        ident = identity.tool(lib, [builtins])
        for path, want in ((lib, lib_id), (builtins, b_id)):
            st = os.stat(path)
            if [st.st_dev, st.st_ino] != list(want):
                return None
    except (OSError, TypeError, ValueError):
        return None
    return ident


def _preload(path: str) -> tuple[int, int] | None:
    """dlopen ``path`` globally and ask IT for its version (not the filename)."""
    import ctypes
    handle = ctypes.CDLL(path, mode=os.RTLD_NOW | os.RTLD_GLOBAL)
    major, minor = ctypes.c_int(), ctypes.c_int()
    rc = handle.nvrtcVersion(ctypes.byref(major), ctypes.byref(minor))
    if rc != 0:
        return None
    _preload_builtins(os.path.realpath(path), (major.value, minor.value))
    return major.value, minor.value


_NVRTC_REPORT: dict | None = None
_PRELOAD: dict | None = None
# Publish one process-global compiler decision under the lock.
_NVRTC_LOCK = threading.Lock()


def preload_system_nvrtc() -> dict:
    """Find and dlopen the pinned system NVRTC at ``import kernelbox`` (~6 ms); never raises.
    With ``TORCH_USE_RTLD_GLOBAL=1`` torch's 13.2 libnvrtc is global and the first loader wins.
    -> ``{"path", "version", "notes"}``; :func:`ensure_nvrtc` judges a None path."""
    global _PRELOAD
    if _PRELOAD is not None:
        return _PRELOAD
    out: dict = {"path": None, "version": None, "notes": []}
    try:
        if (os.environ.get("KBOX_NVRTC_SOURCE") or "").strip().lower() == "wheel":
            out["notes"].append("KBOX_NVRTC_SOURCE=wheel: system preload skipped")
            _PRELOAD = out
            return out
        path, _file_version, notes = find_system_nvrtc()
        out["notes"] = notes
        if path:
            try:
                got = _preload(path)
            except (OSError, AttributeError) as exc:
                out["notes"].append(f"{path}: unusable ({exc})")
            else:
                if got is None:
                    out["notes"].append(
                        f"{path}: does not answer nvrtcVersion() — not a usable NVRTC")
                else:
                    out["path"], out["version"] = path, got
    except Exception as exc:                       # never break `import kernelbox`
        out["notes"].append(f"system NVRTC preload failed: {exc}")
    _PRELOAD = out
    return out


def ensure_nvrtc(strict: bool | None = None) -> dict:
    """Put the pinned NVRTC on the compile path and prove it took; serialized."""
    with _NVRTC_LOCK:
        return _ensure_nvrtc_locked(strict)


def _ensure_nvrtc_locked(strict: bool | None = None) -> dict:
    """Before ``from cuda.bindings import nvrtc``: dlopen the system NVRTC, then compare what
    cuda-python adopted with the pin and raise :class:`NvrtcMismatch` rather than emit different
    cubins (``strict=False``, ``KBOX_CUDA_STRICT=0`` or ``KBOX_NVRTC_ALLOW_MISMATCH=1`` warns)."""
    global _NVRTC_REPORT
    if strict is None:
        strict = strict_by_default()
    if _NVRTC_REPORT is not None:
        if strict and not _NVRTC_REPORT["ok"]:
            raise NvrtcMismatch(_NVRTC_REPORT["message"])
        return dict(_NVRTC_REPORT)   # a copy: callers must not edit the cache

    want = numeric_version(TOOLKIT_VERSION)
    rep: dict = {"pinned_version": TOOLKIT_VERSION, "source": "unavailable",
                 "path": None, "version": None, "ok": False, "message": "",
                 "cuda_python": False, "notes": []}

    source_pref = (os.environ.get("KBOX_NVRTC_SOURCE") or "auto").strip().lower()
    if source_pref not in ("auto", "system", "wheel"):
        raise ValueError(
            f"KBOX_NVRTC_SOURCE={source_pref!r} is not one of auto|system|wheel. "
            f"Refusing to guess: a typo here would silently mean 'auto' and "
            f"choose a compiler you did not ask for.")
    got = None
    if source_pref != "wheel":
        pre = preload_system_nvrtc()
        rep["notes"] = list(pre["notes"])
        got = pre["version"]
        if got is not None:
            rep["source"], rep["path"] = "system", pre["path"]
            rep["version"] = f"{got[0]}.{got[1]}"
        if got is None and source_pref == "system":
            # KBOX_NVRTC_SOURCE=system means "the wheel is not an answer".
            rep["message"] = ("KBOX_NVRTC_SOURCE=system, but no system NVRTC "
                              "could be loaded.\n" + _no_system_message(rep["notes"]))
            _NVRTC_REPORT = rep
            if strict:
                raise NvrtcMismatch(rep["message"])
            return dict(rep)

    try:
        from cuda.bindings import nvrtc as _nv
        err, major, minor = _nv.nvrtcVersion()
        loaded = f"{major}.{minor}"
    except Exception as exc:                       # cuda-python absent (macOS)
        rep["message"] = (f"cuda-python is not importable ({exc}); kernelbox "
                          f"cannot compile here. Use the launcher in docs/local.md or the Modal installer in docs/modal.md.")
        _NVRTC_REPORT = rep
        return dict(rep)                           # the caller's import raises
    rep["cuda_python"] = True

    preloaded, rep["version"] = rep["version"], loaded
    if rep["source"] == "system":
        if preloaded != loaded:
            # Report the actual adopted library, not the requested preload.
            rep["notes"].append(
                f"{rep['path']} was loaded ({preloaded}) but cuda-python "
                f"resolved {loaded}: its own resolution won, preload did not take")
            rep["source"], rep["path"] = "wheel", None
    else:
        rep["source"] = "wheel"
        rep["path"] = next((p for p in loaded_nvrtc_paths()
                            if "libnvrtc.so" in p), None)
    rep["loaded_libs"] = loaded_nvrtc_paths()
    if tuple(int(x) for x in loaded.split(".")) == want[:2]:
        rep["ok"] = True
        rep["message"] = (f"NVRTC {loaded} from the {rep['source']} toolchain "
                          f"({rep['path']})")
    else:
        if preloaded is not None:
            # Distinguish failed adoption from a missing system toolkit.
            tail = (
                "The pinned library was loaded but not adopted. cuda-python "
                "resolves NVRTC through cuda.pathfinder, which honours an "
                "already-loaded SONAME — unless something loaded a different "
                "libnvrtc into the global scope first. Known cause: "
                "TORCH_USE_RTLD_GLOBAL=1 (torch then publishes its own 13.2 "
                "globally), or an `import cuda.bindings.nvrtc` that ran before "
                "kernelbox. Fix: unset TORCH_USE_RTLD_GLOBAL, import kernelbox "
                "before torch, or align the wheel with the pin "
                "(see docs/local.md).")
        else:
            tail = _no_system_message(rep["notes"])
        rep["message"] = (
            f"NVRTC is {loaded}, but this tree is pinned to {TOOLKIT_VERSION}. "
            f"kernelbox compiles with THIS library and different NVRTC versions "
            f"emit different cubin bytes for identical source, so the schemas, "
            f"stall tables and nvdisasm oracle would no longer describe what you "
            f"build.\nLoaded: {', '.join(rep['loaded_libs']) or '(unknown)'}\n"
            + tail)
    outside = _nvrtc_outside_root(rep)
    if rep["ok"] and _toolkit.EPOCH is not None and (rep["source"] != "system" or outside):
        rep["ok"] = False
        rep["message"] = (f"toolkit epoch {_toolkit.EPOCH} compiles with its root's NVRTC alone "
                          f"({_toolkit.ROOT}), but the {rep['source']} NVRTC "
                          f"{', '.join(outside) or rep['path']} was loaded. Fix: unset KBOX_NVRTC_SOURCE "
                          f"and KBOX_NVRTC_LIB, and import kernelbox before torch")
    _NVRTC_REPORT = rep
    if strict and not rep["ok"]:
        raise NvrtcMismatch(rep["message"])
    return dict(rep)


def _nvrtc_outside_root(rep: dict) -> list[str]:
    """Each NVRTC file this process maps that a toolkit epoch refuses, libnvrtc-builtins included
    (libnvrtc loads it by soname, so one already mapped from another install is the one it uses),
    or the reported library when none is mapped yet."""
    mapped = sorted(set(rep.get("loaded_libs") or ()) | set(_mapped()))
    return [p for p in mapped or [rep["path"] or "an unknown file"]
            if _toolkit.epoch_refusal(p, "libnvrtc")]


def _no_system_message(notes: list[str], *, setup_gate: bool = False) -> str:
    """Describe the installed compiler and point to the matching setup."""
    want = ".".join(str(x) for x in numeric_version(TOOLKIT_VERSION)[:2])
    seen = "\n".join(f"  - {n}" for n in notes) or "  - (no candidate files exist)"
    return (
        f"Could not load CUDA {want} NVRTC. Tried {nvrtc_soname()} under "
        f"{', '.join(system_cuda_roots())}.\n{seen}\n"
        f"Install the CUDA {want} Toolkit with NVRTC. Point CUDA_HOME and PATH "
        f"at the same toolkit and restart the process. See docs/local.md.")


# Fixed header-free source/flags; changing these invalidates recorded fingerprints.
NVRTC_FINGERPRINT_SOURCE = (
    'extern "C" __global__ void kbox_fingerprint(const float* __restrict__ a,\n'
    '                                            float* __restrict__ c, int n) {\n'
    '    int i = blockIdx.x * blockDim.x + threadIdx.x;\n'
    '    __shared__ float tile[128];\n'
    '    if (i < n) {\n'
    '        tile[threadIdx.x & 127] = a[i] * 2.0f;\n'
    '        __syncthreads();\n'
    '        float acc = 0.0f;\n'
    '        for (int j = 0; j < 4; ++j) acc = fmaf(acc, tile[j], a[i]);\n'
    '        c[i] = acc;\n'
    '    }\n'
    '}\n'
)

# Fingerprint codegen: different library files may emit identical cubins.
EXPECTED_NVRTC_CUBIN_SHA256 = {
    # measured 2026-11-07 through the system 13.5.37 libnvrtc on a GPU box (apt install); the same
    # run reproduced the 13.4.92 entry below
    "13.5.37": {
        "sm_120a":
            "c0e5d01193edd54522eae3201aeae16d4ccd21032ee7121eed7716663898c246",
    },
    # measured 2026-09-19 through the system 13.4.92 libnvrtc (apt GA install)
    "13.4.92": {
        "sm_120a":
            "43c81a18c3b5ae9558d0393c987acf85f1e1f727f4fe3520bc87fd6671d8eb93",
    },
    "13.4.46rc1": {
        "sm_120a":
            "4a73a513e8d17151fe9b786e77705493d1aabd51ef9493461e43f236fd0ec685",
    },
}


# An absolute fictional filename prevents cwd-dependent line-info bytes.
NVRTC_FINGERPRINT_NAME = b"/kbox/nvrtc_fingerprint.cu"


def nvrtc_codegen_fingerprint(arch: str = "sm_120a") -> str:
    """sha256 of the cubin this NVRTC emits for the fixed source."""
    ensure_nvrtc(strict=False)
    from cuda.bindings import nvrtc as _nv
    from .nvrtc_compile import compile_in_process as _compile_in_process
    # IEEE on purpose (no math switch, not the fast-math default): the pinned sha256s above
    # are of this exact option list
    opts = [f"--gpu-architecture={arch}".encode(), b"--generate-line-info"]
    rc, log, code, is_cubin, _ptx = _compile_in_process(
        _nv, NVRTC_FINGERPRINT_SOURCE.encode(), NVRTC_FINGERPRINT_NAME.decode(), opts)
    if rc != 0:
        raise RuntimeError(f"fingerprint compile failed for {arch}: {log[-800:]}")
    import hashlib
    return hashlib.sha256(code if is_cubin else b"").hexdigest()


def _reset_nvrtc_report_for_tests() -> None:
    """Clear cached decisions (not dlopen state): tests fake inputs, never reload libraries."""
    global _NVRTC_REPORT, _PRELOAD
    _NVRTC_REPORT = None
    _PRELOAD = None


def pin_requirements(nvrtc_only: bool = False) -> list[str]:
    """``pkg==version`` pins; ``nvrtc_only`` is the compile-path pin, re-applied
    after any cuda-python install."""
    if nvrtc_only:
        return [f"{NVRTC_PKG}=={TOOLKIT_VERSION}"]
    return ([f"{p}=={package_version(p)}" for p in TOOLKIT_PKGS]
            + [f"nvidia-cuda-cccl=={CCCL_VERSION}"])


# Wheels whose own version is not the toolkit's, by toolkit version (13.5.0's redist manifest
# versions CUPTI, the profiler API and the sanitizer API at 13.5.25, and pypi.org has no 13.5.37 of them).
COMPONENT_VERSIONS = {
    "13.5.37": {"nvidia-cuda-profiler-api": "13.5.25", "nvidia-cuda-sanitizer-api": "13.5.25",
                "nvidia-cuda-cupti": "13.5.25"},
}


def package_version(pkg: str) -> str:
    """The version a toolkit wheel is pinned at: the oracle's wheel (``nvidia-cuda-nvdisasm``) at its
    build (``rsi_core.toolkit.ORACLE_VERSION``), a wheel
    in ``COMPONENT_VERSIONS`` at its own version, and every other wheel at ``TOOLKIT_VERSION``."""
    if pkg.removeprefix("nvidia-cuda-") in _toolkit.ORACLE_TOOLS:
        return _toolkit.ORACLE_VERSION
    return COMPONENT_VERSIONS.get(TOOLKIT_VERSION, {}).get(pkg, TOOLKIT_VERSION)


def pip_install_argv(nvrtc_only: bool = False,
                     target: str | None = None) -> list[str]:
    """Full pip argv, including the NVIDIA index the preview lives on."""
    argv = ["pip", "install", "--no-cache-dir"]
    if target:
        argv += [f"--target={target}"]
    argv += ["--extra-index-url", WHEEL_INDEX]
    return argv + pin_requirements(nvrtc_only=nvrtc_only)


def _sha256(path):
    import hashlib
    try:
        with open(path, "rb") as fh:
            return hashlib.sha256(fh.read()).hexdigest()
    except OSError:
        return None


def verify() -> dict:
    """The toolchain this process really uses, from the loaded objects and bytes; never raises."""
    import glob
    import shutil
    import subprocess

    want = TOOLKIT_VERSION
    # rc/preview suffixes never appear in the tools' own banners.
    want_short = want.split("rc")[0]
    out: dict = {"pinned_version": want, "ok": True, "problems": []}

    def fail(msg):
        out["ok"] = False
        out["problems"].append(msg)

    nvrtc: dict = {}
    try:
        rep = ensure_nvrtc(strict=False)
        nvrtc["source"] = rep["source"]
        nvrtc["path"] = rep["path"]
        nvrtc["loaded"] = rep.get("loaded_libs") or loaded_nvrtc_paths()
        if rep["version"]:
            nvrtc["version"] = rep["version"]
        if not rep["cuda_python"]:
            # No cuda-python means no compilation claim on this host.
            nvrtc["error"] = rep["message"]
        elif not rep["ok"]:
            fail(rep["message"])
        else:
            # Same-version drift is detected from emitted code, not the library hash.
            want_fp = (EXPECTED_NVRTC_CUBIN_SHA256.get(TOOLKIT_VERSION) or {})
            for arch, expected_sha in sorted(want_fp.items()):
                got_sha = nvrtc_codegen_fingerprint(arch)
                nvrtc.setdefault("codegen", {})[arch] = got_sha
                if got_sha != expected_sha:
                    fail(f"NVRTC codegen for {arch} is {got_sha}, recorded "
                         f"{expected_sha} for {TOOLKIT_VERSION} — same version "
                         f"string, different compiler")
            if not want_fp:
                nvrtc["codegen"] = "no expectation recorded"
    except Exception as exc:                      # never let a diagnostic raise
        nvrtc["error"] = str(exc)
        fail(f"NVRTC could not be checked: {exc}")
    out["nvrtc"] = nvrtc

    # nvdisasm is the encoding oracle: the binary every call runs, found, run for its banner and
    # hashed by the one door (rsi_core.nvdisasm, root rule 4). ptxas and nvcc are found on PATH (under
    # a toolkit epoch in its root alone) and asked for their banners here.
    from rsi_core import nvdisasm as nvd
    tools: dict = dict.fromkeys(("nvdisasm", "ptxas", "nvcc"))
    probes = []                 # (name, path, its `--version` text or the error, sha256 or None)
    try:
        oracle = nvd.identity()
        probes.append(("nvdisasm", oracle.path, oracle.banner, oracle.sha256))
    except nvd.Unavailable as exc:
        tools["nvdisasm"] = {"path": None}
        fail("nvdisasm not found — it is the encoding oracle; the sass "
             f"tools fail closed without it ({exc})")
    from rsi_core import toolkit
    for name in ("ptxas", "nvcc"):
        try:
            exe = toolkit.resolve(name)     # under an epoch the root's alone
        except ValueError as exc:
            fail(str(exc))
            exe = None
        if not exe:
            tools[name] = {"path": None}
            continue
        try:
            text = subprocess.run([exe, "--version"], capture_output=True,
                                  text=True, timeout=30).stdout
        except (OSError, subprocess.SubprocessError) as exc:
            text = exc
        probes.append((name, exe, text, None))
    for name, path, text, sha in probes:
        info = {"path": path}
        # the listing tools are the oracle, pinned apart from the compilers (rsi_core.toolkit)
        tool_want = _toolkit.ORACLE_VERSION if name in _toolkit.ORACLE_TOOLS else want
        tool_short = tool_want.split("rc")[0]
        if isinstance(text, Exception):
            info["version"] = f"unrunnable: {text}"
            fail(f"{name} at {path} is not runnable")
        else:
            line = [ln for ln in text.splitlines() if "release" in ln]
            info["version"] = line[-1].strip() if line else text.strip()[:80]
            if tool_short not in text:
                fail(f"{name} at {path} does not report {tool_short}")
        want_hash = EXPECTED_TOOL_SHA256.get(tool_want, {}).get(name)
        if want_hash:
            got = sha or _sha256(path)
            info["sha256_matches_expected"] = (got == want_hash)
            if got != want_hash:
                fail(f"{name} bytes differ from the recorded {tool_want} build "
                     f"(got {got}) — same version string, different artifact")
        tools[name] = info
    out["tools"] = tools

    cuda_home = os.environ.get("CUDA_HOME", "/usr/local/cuda")
    stale = []
    for soname in REPLACED_SONAMES:
        for p in glob.glob(f"{cuda_home}/lib64/{soname}.*"):
            base = os.path.basename(p)
            if not os.path.islink(p) and not base.startswith(
                    f"{soname}.{want_short.split('.')[0]}"):
                stale.append(base)
    out["stale_replaced_libs"] = sorted(stale)
    return out


def unmeasured(rep: dict) -> list:
    """The components verify() could not check: its PASS says nothing about them."""
    nv = rep.get("nvrtc", {})
    out = [f"NVRTC ({nv['error']})"] if "error" in nv else []
    if nv.get("codegen") == "no expectation recorded":
        out.append(f"NVRTC codegen (no fingerprint recorded for {rep['pinned_version']})")
    return out + [f"{n} not found" for n, i in (rep.get("tools") or {}).items() if not i.get("path")]


def format_report(rep: dict) -> str:
    lines = [f"CUDA toolchain pin: {rep['pinned_version']}"]
    nv = rep.get("nvrtc", {})
    if "version" in nv:
        loaded = nv.get("loaded") or ["?"]
        lines.append(f"  NVRTC (cuda.bindings, = what kernelbox compiles with): "
                     f"{nv['version']}  [{nv.get('source', '?')} toolchain]")
        if nv.get("path"):
            lines.append(f"    adopted: {nv['path']}")
        for p in loaded:
            lines.append(f"    loaded: {p}")
        codegen = nv.get("codegen")
        if isinstance(codegen, dict):
            for arch, sha in sorted(codegen.items()):
                lines.append(f"    codegen {arch}: {sha[:16]}…")
        elif codegen:
            lines.append(f"    codegen: {codegen}")
    elif "error" in nv:
        lines.append(f"  NVRTC: unavailable ({nv['error']})")
    for name, info in (rep.get("tools") or {}).items():
        if not info.get("path"):
            lines.append(f"  {name}: NOT FOUND")
            continue
        mark = info.get("sha256_matches_expected")
        suffix = "" if mark is None else (
            "  [bytes match recorded build]" if mark else "  [BYTES DIFFER]")
        lines.append(f"  {name}: {info.get('version', '?')}{suffix}")
        lines.append(f"    {info['path']}")
    if rep.get("stale_replaced_libs"):
        lines.append(f"  stale libs: {', '.join(rep['stale_replaced_libs'])}")
    lines.append("")
    if rep["ok"]:
        lines.append("PASS — every checked component is the pinned toolchain.")
    else:
        lines.append("FAIL:")
        lines += [f"  - {p}" for p in rep["problems"]]
    return "\n".join(lines)


def _main(argv=None):
    import sys
    args = list(sys.argv[1:] if argv is None else argv)
    cmd = args[0] if args else "verify"
    if cmd == "version":
        print(TOOLKIT_VERSION)
    elif cmd == "pin-args":
        print(" ".join(["--extra-index-url", WHEEL_INDEX]
                       + pin_requirements(nvrtc_only="--nvrtc-only" in args)))
    elif cmd == "verify":
        rep = verify()
        print(format_report(rep))
        if not rep["ok"]:
            return 1
        missed = unmeasured(rep)
        if missed and "--allow-skip" not in args:
            # 97 = NOT MEASURED, QuickRunCUDA's reserved exit (kernelbox.quickrun_compat)
            print(f"NOT MEASURED: {'; '.join(missed)} (exit 97; --allow-skip exits 0)")
            return 97
        return 0
    elif cmd == "check-system":
        # Setup checks the actual library before downloading the venv dependencies.
        want = numeric_version(TOOLKIT_VERSION)[:2]
        path, ver, notes = find_system_nvrtc()
        if path:
            try:
                got = _preload(path)
            except (OSError, AttributeError) as exc:
                got = None
                notes.append(f"{path}: unusable ({exc})")
            if got is not None:
                if got[:2] == want:
                    print(f"system NVRTC {got[0]}.{got[1]} (file says "
                          f"{'.'.join(map(str, ver))}): {os.path.realpath(path)}")
                    for n in notes:
                        print(f"  note: {n}")
                    return 0
                notes.append(
                    f"{os.path.realpath(path)}: system NVRTC {got[0]}.{got[1]} does not "
                    f"match pinned {want[0]}.{want[1]}"
                )
            else:
                notes.append(f"{path}: loaded but does not answer nvrtcVersion()")
        print(_no_system_message(notes, setup_gate=True), file=sys.stderr)
        return 1
    elif cmd == "nvrtc":
        try:
            rep = ensure_nvrtc(strict=False)
        except Exception as exc:
            print(f"NVRTC probe failed: {exc}", file=sys.stderr)
            return 1
        print(rep["message"])
        return 0 if rep["ok"] else 1
    else:
        print("usage: python -m kerneltools.cuda_toolchain "
              "[version|pin-args [--nvrtc-only]|verify|check-system|nvrtc]",
              file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
