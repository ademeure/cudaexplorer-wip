"""Which GPU a launch can use: a built cubin's arch, read from its own bytes, whether a GPU's
arch loads it (the preflight refusal), a GPU type's SM count and catalog arch, and a symbolic
grid sized with that count.

The serve's run ops (``serve/run/gpu.py`` keeps the old ``_``-prefixed names), the CLI's
capture verbs (``cli_capture.py``) and ktime's deployment checks (``serve/ktime_refusals.py``)
share these, so a ktime capture loads none of the serve's run package for them."""
from __future__ import annotations

import re
from typing import Optional

from rsi_core.arches import arch_accepts  # noqa: F401 (re-exported)

from .. import gridsym
from ..kbox_shapes import (  # noqa: F401 (re-exported)
    catalog_row, ensure_kerneltools_path, in_tree_catalog, listed_label)


def cubin_arch(path: str) -> Optional[str]:
    """`sm_NN` or `sm_NNa` of a built cubin, read from its own bytes, or None.

    Byte 1 of e_flags is the SM number, but nvcc 13.4 writes the same flags for
    sm_100, sm_100a and sm_100f; `.nv.compat` tells them apart. It matters: an
    sm_100a cubin read as sm_100 passed preflight and failed to load on sm_103."""
    try:
        with open(path, "rb") as fh:
            head = fh.read(64)
            if len(head) < 52 or head[:4] != b"\x7fELF" or head[4] != 2:
                return None
            import mmap
            from rsi_core.edit_suspension import cuda_only_note
            with mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as whole:
                noted = cuda_only_note(whole)
            if noted:
                return f"sm_{noted}a"       # its toolchain's record outranks a changed header
            sm = (int.from_bytes(head[48:52], "little") >> 8) & 0xFF
            if not sm:
                return None
            specific = (_cubin_arch_specific(fh, head) if len(head) == 64 else False)
            if specific is None:
                # No .nv.compat accelerator bit (nvidia-cutlass-dsl 4.5.2's ptxas writes none
                # for -arch sm_100a): the recorded -arch decides, as at import.
                specific = _noted_arch_specific(fh, sm)
            return f"sm_{sm}" + ("a" if specific else "")
    except OSError:
        return None


_NOTED_ARCH_RE = re.compile(rb"-arch[= ]+(sm_[0-9]{2,3}[af]?)\b")


# the most of a cubin read for its -arch note (imported CUTLASS cubins are a few MiB)
_NOTED_ARCH_MAX_BYTES = 256 << 20


def _noted_arch_specific(fh, sm: int) -> bool:
    try:
        fh.seek(0)
        data = fh.read(_NOTED_ARCH_MAX_BYTES)
    except OSError:
        return False
    for m in _NOTED_ARCH_RE.finditer(data):
        a = m.group(1).decode()
        if re.match(r"sm_%d[af]?$" % sm, a):
            return a.endswith("a")
    return False


def _cubin_arch_specific(fh, head: bytes) -> Optional[bool]:
    """True/False for an arch-specific (`sm_NNa`) build; None when .nv.compat lacks the attribute.

    Attribute 0x09 in format 2 is 1 in an `a` build and 0 in a plain or `f` build (measured on nvcc
    13.4, sm_90a..sm_120a). No section, or one that does not parse, is not arch-specific."""
    try:
        shoff = int.from_bytes(head[40:48], "little")
        shentsize = int.from_bytes(head[58:60], "little")
        shnum = int.from_bytes(head[60:62], "little")
        shstrndx = int.from_bytes(head[62:64], "little")
        # An Elf64_Shdr is 64 bytes; a larger entry size let a malformed file ask for a
        # 256 MiB table and raise MemoryError out of a preflight.
        if not shoff or shentsize != 64 or not 0 < shnum <= 4096 or shstrndx >= shnum:
            return False
        fh.seek(shoff)
        table = fh.read(shentsize * shnum)
        if len(table) < shentsize * shnum:
            return False

        def section(i):
            s = table[i * shentsize:(i + 1) * shentsize]
            return (int.from_bytes(s[0:4], "little"), int.from_bytes(s[24:32], "little"),
                    int.from_bytes(s[32:40], "little"))
        _n, str_off, str_size = section(shstrndx)
        if str_size > 1 << 20:
            return False
        fh.seek(str_off)
        names = fh.read(str_size)
        for i in range(shnum):
            name_off, off, size = section(i)
            if names[name_off:name_off + 11] != b".nv.compat\0" or size > 4096:
                continue
            fh.seek(off)
            data = fh.read(size)
            j = 0
            while j + 4 <= len(data):
                fmt, attr = data[j], data[j + 1]
                value = int.from_bytes(data[j + 2:j + 4], "little")
                if fmt == 2 and attr == 0x09:
                    return value == 1
                if fmt == 4:
                    j += 4 + value
                elif fmt in (1, 2, 3):
                    j += 4
                else:
                    return False
            return None  # a .nv.compat without the attribute
    except (OSError, ValueError):
        return False
    return None  # no .nv.compat at all


def num_sms_for(gpu_type: Optional[str], *, exec_side: Optional[dict] = None,
                residency: bool = False):
    """The SM count for `gpu_type` -> (count, None) or (None, why), for sizing a symbolic grid.

    The boundary's cached catalog first, then the in-tree kerneltools catalog; it never probes.
    Under a plan's ``[exec]`` (``exec_side``) only one locality domain's count is used
    (:func:`domain_num_sms`; ``residency`` says the count proves a cooperative grid co-resides,
    which only changes what its refusal advises)."""
    if not gpu_type:
        return None, ("no GPU type is resolved for this run — pass "
                      "'gpu_type' (a GPU-catalog label)")
    if exec_side is not None:
        return domain_num_sms(gpu_type, exec_side, residency=residency)
    try:
        from .. import kbox_client
        p = kbox_client.cached_probe() or {}
        g = catalog_row((p.get("gpu_catalog") or {}).get("gpus") or [], gpu_type) or {}
        if isinstance(g.get("num_sms"), int) and not isinstance(g.get("num_sms"), bool) and g["num_sms"] > 0:
            return int(g["num_sms"]), None
    except Exception:
        pass
    try:
        gpu_catalog = in_tree_catalog()
    except ImportError as e:
        return None, (f"no cached GPU catalog carries num_sms for {gpu_type!r}, and the "
                      f"in-tree catalog does not import here ({e})")
    try:
        n = gpu_catalog.gpu_num_sms(gpu_type)
    except gpu_catalog.GpuCatalogError:       # an unknown label, or a catalog that cannot load
        n = None
    if n:
        return int(n), None
    return None, f"the GPU catalog does not carry num_sms for {gpu_type!r}"


#: the words every [exec] sizing refusal ends with, and the code a caller can match
EXEC_NUM_SMS = "exec_side_num_sms"


def domain_num_sms(gpu_type: str, exec_side: dict, *, residency: bool = False):
    """The SM count of the one locality domain a plan's ``[exec]`` runs on -> (count, None) or
    (None, why). It is the catalog's measured ``locality_domain_sms`` fact (70 on a B200), the
    cached catalog's first. The supplemental SMs differ per domain and per chip (76 and 72 on one
    B200), and a GPU without the fact has no measured count, so both refuse: KernelBox sizes
    ``num_sms`` from the domain the worker really runs on, and the host must not size buffers or
    record a grid from another number; ``side = "any"`` has no catalog count either, and a
    ``coschedule`` without ``sm_count`` lets the split derive a smaller count (cuda.h 13.5: 64 of
    70 for coschedule 16). An ``sm_count`` in ``[exec]`` is the count, because the split grants it
    exactly or refuses, and every run's echo is held to the count the host sized from. With
    ``residency`` the count proves a cooperative grid co-resides, so the refusal advises dropping
    cooperative rather than a numeric grid."""
    side = exec_side.get("side")
    if exec_side.get("sm_count"):
        # the split grants exactly what it was asked for or refuses, and the run's echo is checked
        # against it (mcp_result.check_exec_echo)
        return int(exec_side["sm_count"]), None
    fix = ("so a cooperative grid's residency cannot be proved on the domain: drop cooperative or "
           f"take [exec] out of the plan ({EXEC_NUM_SMS})" if residency else
           f"so a grid or size of num_sms cannot be sized here: write the grid as numbers ({EXEC_NUM_SMS})")
    if exec_side.get("coschedule"):
        co = exec_side["coschedule"]
        return None, (f"the plan's [exec] sets coschedule = {co} without sm_count, so the driver's "
                      f"split derives the SM count from it (a multiple of {co}, which can be fewer "
                      f"than the domain's SMs) and the host cannot know it before the run: set "
                      f"sm_count to a multiple of {co}, {fix}")
    if exec_side.get("supplemental"):
        return None, (f"the plan's [exec] runs on domain {side} with its supplemental SMs, whose "
                      f"count differs per domain and per chip (set sm_count to give it), {fix}")
    if side == "any":
        return None, ("the plan's [exec] runs on every domain's guaranteed SMs (side = \"any\"), whose "
                      f"count the GPU catalog does not give (set sm_count to give it), {fix}")
    n = None
    try:
        from .. import kbox_client
        p = kbox_client.cached_probe() or {}
        row = catalog_row((p.get("gpu_catalog") or {}).get("gpus") or [], gpu_type) or {}
        n = (row.get("facts") or {}).get("locality_domain_sms")
        # the served catalog carries a fact's value; the catalog file, {value, kind, source}
        n = n.get("value") if isinstance(n, dict) else n
    except Exception:
        n = None
    if not (isinstance(n, int) and not isinstance(n, bool) and n > 0):
        try:
            gpu_catalog = in_tree_catalog()
            n = gpu_catalog.gpu_domain_num_sms(gpu_type)
        except (ImportError, ValueError):     # no library here, or an unknown label
            n = None
    if isinstance(n, int) and not isinstance(n, bool) and n > 0:
        return int(n), None
    return None, (f"the plan's [exec] runs on one locality domain, and the GPU catalog has no "
                  f"measured per-domain SM count for {gpu_type!r}, {fix}")


def in_tree_sm_arch(gpu_type: Optional[str]) -> Optional[str]:
    """In-tree KernelBox catalog arch of `gpu_type`, or None; for serves with no cached catalog."""
    if not gpu_type:
        return None
    try:
        gpu_catalog = in_tree_catalog()
    except ImportError:
        return None
    try:
        cat = gpu_catalog.load_catalog()
        # a board's label too (a local RTX 5070 is "RTX-5070")
        labels = [g["gpu_type"] for g in cat["gpus"] + cat.get("boards", [])]
        gpu_type = listed_label(labels, gpu_type)
        if gpu_type is None:
            return None  # listed labels only, as a cached catalog reads
        sm = gpu_catalog.gpu_type_to_sm_arch(gpu_type)
    except gpu_catalog.GpuCatalogError:       # a catalog that cannot load
        return None
    return sm if isinstance(sm, str) and sm else None


def literal_grid_value(v, gpu_type: Optional[str], exec_side: Optional[dict] = None):
    """A grid with symbolic X resolved (non-dispatching verbs) -> (value, None) or (None, why).
    ``exec_side`` is the plan's ``[exec]``: the grid then sizes to that locality domain."""
    try:
        mult, rest = gridsym.split(v)
    except gridsym.GridSymbolError as e:
        return None, str(e)
    if mult is None:
        return v, None
    ns, why = num_sms_for(gpu_type, exec_side=exec_side)
    if ns is None and exec_side is not None:
        return None, f"grid uses {gridsym.wire(mult)!r}: {why}"
    if ns is None:
        return None, (f"grid uses {gridsym.wire(mult)!r}, but {why} — pass a literal grid, or add "
                      "num_sms for this GPU to kerneltools/data/gpu_catalog.json")
    return [gridsym.resolve(mult, ns), int(rest[0]), int(rest[1])], None


def cached_catalog() -> Optional[dict]:
    """The cached GPU catalog, or None without a good cached probe: the run path never probes."""
    try:
        from .. import kbox_client
        cached = kbox_client.cached_probe()
        if not cached or not cached.get("ok"):
            return None
        cat = cached.get("gpu_catalog")
        return cat if isinstance(cat, dict) else {}
    except Exception:
        return None


def cached_gpus() -> Optional[list]:
    """The cached catalog's GPUs, or None without a good cached probe: the run path never probes."""
    cat = cached_catalog()
    return None if cat is None else cat.get("gpus") or []


def where_block(gpu_type: Optional[str], cubin_path: Optional[str]) -> dict:
    """Where this dispatch lands and whether that silicon can load it, for the browser to render.

    `accepts` is None when either arch is unknown, never False. `catalog`
    ("cached"/"uncached") tells an empty `alternatives` apart from "nothing can
    load this": a cache orphaned by a key change once looked exactly like that.
    Cache only, never a live probe."""
    the_cubin_arch = cubin_arch(cubin_path) if cubin_path else None
    gpus = cached_gpus()
    have_catalog = gpus is not None
    gpus = gpus or []
    gpu_arch = (catalog_row(gpus, gpu_type) or {}).get("sm_arch")
    accepts = (arch_accepts(gpu_arch, the_cubin_arch) if (gpu_arch and the_cubin_arch) else None)
    alts: list = []
    if the_cubin_arch:
        for g in gpus:
            gt = g.get("gpu_type")
            if (gt and gt not in alts and g.get("selectable") is not False
                    and arch_accepts(g.get("sm_arch"), the_cubin_arch)):
                alts.append(gt)
    # which box runs it, in a few words: the boundary the op worker selected (the request's,
    # KSCOPE_BOUNDARY_BY_ARCH's for its arch, or the serve's default) and its GPU
    from rsi_core import mcp as _mcp
    boundary = _mcp.current_boundary_name()
    box = " ".join(w for w in (boundary or "the default KernelBox", f"({gpu_type})" if gpu_type else "") if w)
    return {"gpu_type": gpu_type, "gpu_arch": gpu_arch, "cubin_arch": the_cubin_arch,
            "accepts": accepts, "alternatives": alts,
            "catalog": "cached" if have_catalog else "uncached",
            "boundary": boundary, "box": box}


def preflight_refusal(gpu_type: Optional[str],
                      cubin_path: Optional[str],
                      what: str = "this cubin") -> Optional[dict]:
    """The refusal for a dispatch the cached catalog says is doomed, or None to dispatch.

    Only on accepts False: "cannot tell" still dispatches and the worker decides.
    `what` names the cubin (a compare's reference is another file). One short
    line, plus `rebuild` (the fix as data) when the refused cubin is the current build."""
    where = where_block(gpu_type, cubin_path)
    if where.get("accepts") is not False:
        return None
    alts = where.get("alternatives") or []
    the_cubin_arch, gpu_arch = where.get("cubin_arch"), where.get("gpu_arch")
    # The minor rule alone is wrong for sm_100a on sm_103a: the exact-arch rule refused it.
    if str(the_cubin_arch or "")[-1:].isalpha():
        why = ("an arch-specific cubin loads only on that exact arch, never "
               "on a later minor of its major")
    else:
        why = ("cubins do not JIT and only load on the same major generation "
               "at >= the cubin's minor")
    mine = what == "this cubin"
    error = (f"Built for {the_cubin_arch}; {where['gpu_type']} needs {gpu_arch}."
             if mine else
             f"{what[:1].upper() + what[1:]} is {the_cubin_arch}; "
             f"{where['gpu_type']} needs {gpu_arch}.")
    return {
        "ok": False, "stage": "preflight", "error": error,
        "hint": preflight_hint(gpu_arch, alts, mine),
        "why": why,
        "rebuild": ({"arch": gpu_arch, "gpu_type": where["gpu_type"]}
                    if mine else None),
        "where": where,
    }


def preflight_hint(gpu_arch, alts, mine: bool, pinned=False) -> str:
    """The fix in words for a text-only client; `pinned` is the layer that chose the GPU."""
    fixes = [f"rebuild for {gpu_arch}"] if mine else []
    if pinned == "launch_spec":
        fixes.append("change this kernel's saved GPU (Execution > Plan, the gpu row)")
    elif pinned:
        fixes.append("change the plan's gpu (Execution > Plan)")
    elif alts:
        fixes.append("run on " + ", ".join(alts))
    if not fixes:
        return (f"no selectable GPU loads it: rebuild it for {gpu_arch}")
    s = ", or ".join(fixes)
    return s[:1].upper() + s[1:] + "."


_PIN_WORDS = {"plan": "The plan", "launch_spec": "This kernel's saved launch"}


def name_the_pin(pre: Optional[dict], launch_from) -> Optional[dict]:
    """A preflight refusal under a pinned GPU says so: the header's GPU, not this dispatch's."""
    src = launch_from.get("gpu_type") if isinstance(launch_from, dict) else None
    who = _PIN_WORDS.get(src)
    w = (pre or {}).get("where")
    if who is None or not isinstance(w, dict) or not w.get("gpu_type"):
        return pre
    mine = bool(pre.get("rebuild"))
    cub = "this cubin" if mine else "the reference cubin"
    return {**pre, "pinned_by": src,
            "error": f"{who} pins {w['gpu_type']} ({w.get('gpu_arch')}); "
                     f"{cub} is {w.get('cubin_arch')}.",
            "hint": preflight_hint(w.get("gpu_arch"), [], mine, pinned=src)}
