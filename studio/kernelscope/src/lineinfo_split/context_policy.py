"""Decide whether GPU runs can share a CUDA context, independently of the web server.

Unknown cubins stay apart. Every required isolation or scrub is checked on the result.
"""
from __future__ import annotations

import os
import struct
import zlib

def _item_cubin_bytes(item: dict):
    """``item["cubins"]`` as bytes, or ``(index, entry)`` of the first entry
    that is neither base64 nor z64."""
    import base64
    import zlib
    out = []
    for i, c in enumerate(item.get("cubins") or []):
        if isinstance(c, str):
            out.append(base64.b64decode(c, validate=True))
        elif isinstance(c, dict) and isinstance(c.get("data_z64"), str):
            out.append(zlib.decompress(base64.b64decode(c["data_z64"], validate=True)))
        else:
            return None, (i, c)
    return out, None


def stateless(*cubins) -> bool:
    """Whether no cubin keeps state in its CUDA context: no writable module data (a
    ``__device__`` variable, in ``.nv.global`` or ``.nv.global.init``) and no call to a function
    the driver supplies (device ``malloc``, whose heap lives as long as the context, ``vprintf``
    and the like are undefined symbols). Then a further set may reuse the modules an earlier set
    loaded, because nothing it reads can carry over, and its session costs nothing.
    Shared memory is per launch, and a cubin that does not read is taken to keep state."""
    from .cubin_cluster import ClusterError, _sections
    for cubin in cubins:
        try:
            sections = _sections(cubin)
            if _calls_outside(cubin, sections):
                return False
        except (ClusterError, struct.error, ValueError, IndexError):
            return False
        for name, (_i, header) in sections.items():
            # SHF_WRITE; sm_120 cubins mirror each section under a ".nv.merc" prefix
            if header[2] & 1 and not name.removeprefix(".nv.merc").startswith(".nv.shared"):
                return False
    return True


def may_share_context(runs, *, box_scrubs: bool = False) -> bool:
    """Whether a compare's runs may share one CUDA context and the modules it loaded: no cubin
    keeps state there (:func:`stateless`), and no kernel uses shared or local memory, whose
    contents outlive a launch in one context, so an edit that dropped a barrier or a spill store
    could read what the reference just left there and pass. With
    ``box_scrubs`` (the KernelBox's ``run_cubin_session_scrub``: it poisons shared memory before
    each item, resets a reused module's globals and runs a malloc kernel alone) only local memory
    still carries over, so only a kernel that uses local memory stays out. The frame
    records cannot say so alone: a ``__noinline__`` callee's frame, a recursive callee's and an
    ``alloca`` all read 0 in the kernel's ``EIATTR_FRAME_SIZE`` and ``EIATTR_MIN_STACK_SIZE``, so
    the cubin's SASS must hold no local load or store either (:func:`_uses_local`). ``runs``:
    ``(cubin, symbol, launch, args)`` per run, as the dispatch sends them."""
    from rsi_core import nvdisasm
    from . import nvtools
    from .cubin_cluster import ClusterError, _sections
    from .ktime.model import KtimeError
    from .regsite.spill import frame_size, min_stack_size
    for cubin, symbol, launch, _args in runs:
        if not isinstance(launch, dict) or not box_scrubs and (
                not stateless(cubin) or launch.get("shmem")):
            return False
        try:
            if frame_size(cubin, symbol) != 0 or min_stack_size(cubin, symbol) != 0 \
                    or _uses_local(cubin):
                return False
            sections = _sections(cubin)
        except (KtimeError, ClusterError, nvtools.DisasmError, nvdisasm.Unavailable, OSError,
                struct.error, ValueError, IndexError):
            return False
        if box_scrubs:
            continue
        for name, (_i, header) in sections.items():
            plain = name.removeprefix(".nv.merc")
            # the driver's reserved block is not the kernel's to read
            if plain.startswith(".nv.shared.") and not plain.startswith(".nv.shared.reserved.") \
                    and header[5]:
                return False
    return True


def keep_apart(runs) -> dict:
    """What every run of a compare must carry when ``runs`` (each side's ``(cubin, symbol, launch,
    args)``, as :func:`may_share_context` takes them) go out in one batch: nothing but the word
    that they may share a context, for a box that knows the key (without it, it would run its own
    listing of the same bytes); ``require_session_scrub`` too when they may only because the
    KernelBox clears its sessions; else ``require_own_session``, and ``own_session`` for a box that
    knows the key, since a grouping box would otherwise run them in one CUDA
    context. A run whose cubin is unknown (``None``) keeps them apart."""
    from . import kbox_client
    if len(runs) < 2:
        return {}
    known = all(isinstance(r[0], (bytes, bytearray)) for r in runs)
    if known and may_share_context(runs):
        # a pair that may share never probes the box: the word goes only where this process
        # already knows the box takes it, and without it the box makes its own listing
        knows = kbox_client._caps_peek().get("run_cubin_own_session") is True
        return {"own_session": False} if knows else {}
    caps = kbox_client.capabilities()
    knows = caps.get("run_cubin_own_session") is True
    if known and caps.get("run_cubin_session_scrub") is True \
            and may_share_context(runs, box_scrubs=True):
        return {"require_session_scrub": True, **({"own_session": False} if knows else {})}
    return {"require_own_session": True, **({"own_session": True} if knows else {})}


def item_runs(items, staged_blobs=None) -> list:
    """Every launch of built run_cubin@1 ``items`` as :func:`may_share_context`'s ``(cubin,
    symbol, launch, args)``: each plan step's cubin (inline, or staged and held in
    ``staged_blobs``; None when neither), its function name and its dynamic shared memory."""
    runs = []
    for it in items:
        if not isinstance(it, dict):
            runs.append((None, None, {}, None))
            continue
        blobs = []
        for c in it.get("cubins") or []:
            if isinstance(c, dict) and isinstance(c.get("sha256"), str) and "data_z64" not in c:
                blobs.append((staged_blobs or {}).get(c["sha256"]))
                continue
            try:
                got, _odd = _item_cubin_bytes({"cubins": [c]})
            except (ValueError, TypeError, zlib.error):
                got = None
            blobs.append(got[0] if got else None)
        names = it.get("func_names") or []
        steps = [st for st in (it.get("plan") or {}).get("steps") or [] if isinstance(st, dict)]
        for st in steps or [{}]:
            k = st.get("kernel", 0)
            ok = isinstance(k, int) and not isinstance(k, bool) and 0 <= k < len(blobs)
            runs.append((blobs[k] if ok else None, names[k] if ok and k < len(names) else None,
                         {"shmem": st.get("smem") if isinstance(st.get("smem"), int) else 0},
                         None))
    return runs


def mark_apart(marks: dict, items, ctxs) -> None:
    """Put :func:`keep_apart`'s ``marks`` on a built batch: ``own_session`` on each item, the
    requirements on each result ctx (dicts), which ``mcp_result._echo_refusal`` checks."""
    for it in items:
        if "own_session" in marks and isinstance(it, dict):
            it["own_session"] = marks["own_session"]
    for ctx in ctxs:
        if isinstance(ctx, dict):
            ctx.update({k: True for k in ("require_session_scrub", "require_own_session")
                        if marks.get(k)})


def _uses_local(cubin: bytes) -> bool:
    """Whether any function in the cubin may reach local memory: an LDL, STL or CALL in its SASS,
    any other use of R1, the stack pointer, than loading it (an ``alloca`` or a local array
    reached through a generic pointer moves R1 and uses generic LD/ST, with no LDL or STL), or a
    read of the local window's base (``cvta.local`` of any address). Read
    from the serve's own -gi -hex listing of these bytes (nvtools.nvdisasm_raw, under KernelScope's
    bounds), which a built or edited cubin's SASS view has usually made already. Raises
    nvtools.DisasmError when it cannot list."""
    import tempfile
    from rsi_core import nvdisasm
    from . import nvtools
    with tempfile.TemporaryDirectory(prefix="kscope-share-") as tmp:
        path = os.path.join(tmp, "side.cubin")
        with open(path, "wb") as f:
            f.write(cubin)
        text = nvtools.nvdisasm_raw(path, nvtools.disasm_flags(encodings=True, inline_info=True))
    return nvdisasm.reaches_local(text)


def _calls_outside(cubin: bytes, sections) -> bool:
    """Whether any symbol table names a global function the cubin does not define."""
    headers = [h for _i, h in sorted(sections.values(), key=lambda v: v[0])]
    for header in headers:
        if header[1] != 2:                     # SHT_SYMTAB
            continue
        strtab = headers[header[6]]
        for at in range(header[4], header[4] + header[5], 24):
            st_name, st_info, _other, st_shndx = struct.unpack_from("<IBBH", cubin, at)
            # STB_GLOBAL or STB_WEAK, STT_FUNC, SHN_UNDEF
            if st_info >> 4 in (1, 2) and st_info & 15 == 2 and st_shndx == 0 and st_name:
                if strtab[4] + st_name >= len(cubin):
                    raise ValueError("a symbol name lies past the cubin")
                return True
    return False


