"""Whether the host's admin fixed the GPU clocks before KernelBox started: read, never set.

KernelBox never sets a clock and never asks for the privilege to. An admin fixes them in advance,
with the self-host install's root unit or by hand (``nvidia-smi --lock-gpu-clocks`` and
``--lock-memory-clocks``, docs/FIXED_CLOCKS.md), and declares them in a root-owned file
(:data:`DECLARATION`). NVML has no call that returns locked clocks, so the declaration says what
was fixed, and NVML's current clocks confirm that it holds (:func:`judge`). :func:`read_signals`
also keeps NVML's clock limits and application clocks as evidence on every verdict, for boards
where they may one day show a hand lock.

The verdict (``clocks_mhz.lock`` on each result's ``gpu`` block) is ``locked``, ``unlocked`` or
``unknown``. ``locked`` changes what NCU does and what results and the page say. A declaration
alone, even one NVML disagrees with, keeps NCU's hands off the clocks. Everything else behaves
as it did before.

Stdlib only at import, so a harness can run this file by itself on a GPU it has no KernelBox on.
"""
from __future__ import annotations

#: the verdict's states
LOCKED, UNLOCKED, UNKNOWN = "locked", "unlocked", "unknown"

#: NVML clocks-event reason bit set when the clocks are limited by the current application clock
#: setting (nvml.h names it ApplicationsClocksSetting, formerly UserDefinedClocks)
APP_CLOCKS_REASON = 0x2
GPU_IDLE_REASON = 0x1

# the tokens of nvmlDeviceGetCurrentClockFreqs this module reads
_FREQ_TOKENS = ("perf", "nvclock", "nvclockmin", "nvclockmax", "memclock", "memclockmin",
                "memclockmax", "memtransferrate", "memtransferratemin", "memtransferratemax")


def _short(exc: BaseException) -> str:
    return f"{type(exc).__name__}: {exc}"[:120]


#: what the root unit writes once its locks succeed (installer.py:clocks_unit), as
#: ``sm_mhz=LO[-HI] memory_mhz=LO[-HI]``; /run empties at boot and the unit's stop removes it
DECLARATION = "/run/kernelgod/clocks"
ROOT_UID = 0
_DECLARED_KEYS = ("sm_mhz", "memory_mhz")


def _root_only(st) -> bool:
    """Root's, and nobody else may write it."""
    return st.st_uid == ROOT_UID and not st.st_mode & 0o022


def declared(path: "str | None" = None) -> tuple:
    """The host admin's declaration of fixed clocks: ``(ranges, None)``, or ``(None, why)`` when
    it is absent (why None), not root's alone, or malformed. Read only, without following a
    symlink, and never trusted unless the file and its directory are root's and writable by
    nobody else (in a container where everything runs as root, nobody writes one)."""
    import os
    import stat
    path = path or DECLARATION
    try:
        # non-blocking, so a FIFO there is refused by fstat rather than hanging the read
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | getattr(os, "O_NOCTTY", 0))
    except FileNotFoundError:
        return None, None
    except OSError as exc:
        return None, f"the declaration {path} cannot be read ({_short(exc)})"
    try:
        st = os.fstat(fd)
        dst = os.lstat(os.path.dirname(path) or ".")
        if not stat.S_ISREG(st.st_mode) or not stat.S_ISDIR(dst.st_mode) \
                or not _root_only(st) or not _root_only(dst):
            return None, f"ignored {path}: it or its directory is not root's alone"
        raw = os.read(fd, 513)
    except OSError as exc:
        return None, f"the declaration {path} cannot be read ({_short(exc)})"
    finally:
        os.close(fd)
    if len(raw) > 512:
        return None, f"ignored {path}: it is longer than a declaration"
    try:
        text = raw.decode("ascii")
    except UnicodeDecodeError:
        return None, f"ignored {path}: it is not ASCII"
    out: dict = {}
    for tok in text.split():
        key, sep, value = tok.partition("=")
        lo, dash, hi = value.partition("-")
        if not sep or key not in _DECLARED_KEYS or key in out or not lo.isdigit() \
                or (dash and not hi.isdigit()):
            return None, f"ignored {path}: {tok[:40]!r} is not sm_mhz=MHz or memory_mhz=MHz"
        lo, hi = int(lo), int(hi) if dash else int(lo)
        if not 0 < lo <= hi < 100000:
            return None, f"ignored {path}: {tok[:40]!r} is not a clock range"
        out[key] = _range(lo, hi)
    if not out:
        return None, f"ignored {path}: it declares no clock"
    return out, None


def parse_freqs(text) -> dict:
    """``nvmlDeviceGetCurrentClockFreqs``'s ``token=value`` list as ints; unknown tokens are kept
    out, and a value that is not an integer is dropped."""
    if isinstance(text, bytes):
        text = text.decode("ascii", errors="replace")
    out: dict = {}
    for part in str(text or "").replace(";", ",").split(","):
        key, sep, value = part.partition("=")
        key, value = key.strip(), value.strip()
        if sep and key in _FREQ_TOKENS and value.isdigit():
            out[key] = int(value)
    return out


def read_signals(lib, handle) -> dict:
    """Every read-only NVML answer that can show fixed clocks, in MHz. A query the board or the
    binding refuses is named in ``refused`` with its error, never filled with a guess."""
    out: dict = {}
    refused: dict = {}

    def get(name, fn_name, *args, convert=int):
        fn = getattr(lib, fn_name, None)
        if fn is None:
            refused[name] = f"the NVML binding has no {fn_name}"
            return None
        try:
            value = convert(fn(handle, *args))
        except Exception as exc:                    # noqa: BLE001  (NOT_SUPPORTED and friends)
            refused[name] = _short(exc)
            return None
        out[name] = value
        return value

    graphics, sm, mem = lib.NVML_CLOCK_GRAPHICS, lib.NVML_CLOCK_SM, lib.NVML_CLOCK_MEM
    get("sm", "nvmlDeviceGetClockInfo", sm)
    get("memory", "nvmlDeviceGetClockInfo", mem)
    get("max_sm", "nvmlDeviceGetMaxClockInfo", sm)
    get("max_memory", "nvmlDeviceGetMaxClockInfo", mem)
    target = getattr(lib, "NVML_CLOCK_ID_APP_CLOCK_TARGET", 1)
    default = getattr(lib, "NVML_CLOCK_ID_APP_CLOCK_DEFAULT", 2)
    get("app_graphics", "nvmlDeviceGetClock", graphics, target)
    get("app_graphics_default", "nvmlDeviceGetClock", graphics, default)
    get("app_memory", "nvmlDeviceGetClock", mem, target)
    get("app_memory_default", "nvmlDeviceGetClock", mem, default)
    get("reasons", "nvmlDeviceGetCurrentClocksEventReasons")
    pstate = get("pstate", "nvmlDeviceGetPerformanceState")
    freqs = get("freqs", "nvmlDeviceGetCurrentClockFreqs", convert=parse_freqs)
    if freqs == {}:
        del out["freqs"]
        refused["freqs"] = "no clock tokens in the answer"
    if pstate is not None:
        for name, kind in (("pstate_graphics", graphics), ("pstate_memory", mem)):
            get(name, "nvmlDeviceGetMinMaxClockOfPState", kind, pstate,
                convert=lambda pair: [int(pair[0]), int(pair[1])])
    if refused:
        out["refused"] = refused
    return out


def _range(lo, hi):
    return {"min": lo, "max": hi}


def fixed_words(lock: dict) -> str:
    """``SM 2100 MHz, memory 14001 MHz`` (a range reads ``SM 1500-2100 MHz``) for a locked
    verdict or a declaration; only the domains it names."""
    bits = []
    for key, label in (("sm_mhz", "SM"), ("memory_mhz", "memory")):
        rng = lock.get(key) if isinstance(lock, dict) else None
        if isinstance(rng, dict) and isinstance(rng.get("min"), int) and isinstance(rng.get("max"), int):
            lo, hi = rng["min"], rng["max"]
            bits.append(f"{label} {lo} MHz" if lo == hi else f"{label} {lo}-{hi} MHz")
    return ", ".join(bits) or "values unknown"


def _evidence(sig: dict) -> dict:
    """The NVML answers that may one day show a lock set by hand, kept small on every verdict so
    a board can be checked against them; they decide nothing until a board shows what they mean
    (FIXED_CLOCKS.md "What KernelBox reads")."""
    out = {}
    freqs = sig.get("freqs") or {}
    lims = [freqs.get(k) for k in ("nvclockmin", "nvclockmax", "memclockmin", "memclockmax")]
    if any(isinstance(v, int) for v in lims):
        out["limits"] = lims
    for key in ("pstate", "pstate_graphics", "pstate_memory", "reasons"):
        if key in sig:
            out[key] = sig[key]
    return out


def judge(sig: "dict | None", declaration: "tuple | None" = None) -> dict:
    """The verdict from :func:`read_signals`'s answers and :func:`declared`'s ``(ranges, why)``.

    ``locked`` needs the host's declaration of fixed clocks (the root unit's file) and NVML's
    current clocks inside it. A declaration NVML disagrees with is ``unknown`` and keeps
    ``declared``, so NCU still leaves the admin's clocks alone and still names them. No
    declaration is ``unlocked``, whatever else NVML says, and NVML not answering is ``unknown``.
    ``by`` says what decided it, for machines; the page shows only the values."""
    decl, decl_why = declaration if declaration else (None, None)
    if not isinstance(sig, dict) or not sig:
        out = {"state": UNKNOWN, "by": ["no NVML answers"]}
        if decl:
            out["declared"] = decl
        return out
    seen = _evidence(sig)
    if decl:
        now = {"sm_mhz": sig.get("sm"), "memory_mhz": sig.get("memory")}
        off = [f"{k.split('_')[0].replace('sm', 'SM')} {now[k]} MHz"
               for k, rng in decl.items()
               if not (isinstance(now[k], int) and rng["min"] <= now[k] <= rng["max"])]
        if not off:
            return {"state": LOCKED, **decl, "seen": seen,
                    "by": [f"declared by the host ({DECLARATION}) and NVML agrees"]}
        return {"state": UNKNOWN, "declared": decl, "seen": seen,
                "by": [f"declared by the host as {fixed_words(decl)}, but NVML reads "
                       + ", ".join(off)]}
    # Application clocks are a target the board may boost past, not a lock, so they ride along
    # as evidence only; the admin who sets them declares the lock as well.
    for name, default in (("app_graphics", "app_graphics_default"),
                          ("app_memory", "app_memory_default")):
        if isinstance(sig.get(name), int) and sig.get(name) != sig.get(default):
            seen[name] = [sig.get(name), sig.get(default)]
    return {"state": UNLOCKED, "seen": seen,
            "by": ([decl_why] if decl_why else [])
            + ["the host declares no fixed clocks; a lock set by hand without the declaration "
               "is not seen"]}


def percentile(values, q: float):
    """The q-th percentile (0-100) by nearest rank, or None for no values."""
    vals = sorted(v for v in values if isinstance(v, (int, float)))
    if not vals:
        return None
    k = max(0, min(len(vals) - 1, int(round(q / 100.0 * (len(vals) - 1)))))
    return vals[k]


def recommend_lock(loads: dict, supported: dict) -> dict:
    """The clocks to fix a board at, from what it sustained (scripts/clock_floor.py).

    ``loads`` is ``{name: [SM MHz, ...]}``, each list the samples after the load settled;
    ``supported`` is ``{memory MHz: [graphics MHz, ...]}``. The SM lock is the highest supported
    clock at or below the 10th percentile of the heaviest load, so neither the power nor the
    thermal limit has to pull the clock below it and a fixed clock stays fixed; memory is the
    board's top memory clock, the one it runs under every load."""
    floors = {name: percentile(rows, 10) for name, rows in loads.items()}
    floors = {k: v for k, v in floors.items() if v is not None}
    if not floors or not supported:
        return {"ok": False, "why": "no settled samples" if not floors else "no supported clocks"}
    heaviest = min(floors, key=floors.get)
    memory = max(supported)
    under = [g for g in supported[memory] if g <= floors[heaviest]]
    if not under:
        return {"ok": False, "why": f"no supported SM clock at or below {floors[heaviest]} MHz"}
    return {"ok": True, "sm_mhz": max(under), "memory_mhz": memory, "heaviest": heaviest,
            "floors_mhz": floors}
