"""Cubin edits and reads: cuda-edit's param-append and regcount, ELF sections and .nv.info records."""
from __future__ import annotations

import json
import os
import re
import struct
from typing import List, Optional

from rsi_core.elf_sections import sections as elf_sections

from ... import operation_budget as budget_clock, stages
from ...regsite import spill as spill_mod
from ..model import KtimeError


_PARAM_LINE = re.compile(r'^param-append@1 (\{.*\})\s*$', re.M)
_REGCOUNT_LINE = re.compile(r'^regcount@1 (\{.*\})\s*$', re.M)


def _run(cmd: List[str], cwd: str, what: str, timeout: int = 300) -> str:
    r = budget_clock.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=timeout)
    if r.returncode != 0:
        from ..refusal_text import tool_failure
        raise KtimeError("ktime_sched_verify", tool_failure(what, r.stdout, r.stderr))
    return r.stdout


def _cuda_edit() -> str:
    from ..._extern import Unresolved, cuda_edit_path

    try:
        path = cuda_edit_path()
    except Unresolved:
        path = ""
    if os.path.isfile(path):
        return path
    # A CUDA_EDIT that names no file is refused, not walked past.
    given = (os.environ.get("CUDA_EDIT") or "").strip()
    raise KtimeError("ktime_param_append_unsupported",
                     "cuda-edit, the tool that adds ktime's buffer parameter to the kernel, was "
                     "not found"
                     + (f": CUDA_EDIT={given!r} is not a file. Fix: point CUDA_EDIT at a "
                        f"cuda-edit binary" if given
                        else ". Fix: set CUDA_EDIT to a cuda-edit binary")
                     + " (in a CUDA Explorer checkout, `make cuda-edit` at its root builds one)")


@stages.span("param_append")
def param_append(cubin: bytes, function: str, workdir: str) -> tuple:
    """-> (appended cubin bytes, c[0x0] offset of the new param)."""
    src = os.path.join(workdir, "base.cubin")
    dst = os.path.join(workdir, "appended.cubin")
    os.makedirs(workdir, exist_ok=True)
    with open(src, "wb") as f:
        f.write(cubin)
    try:
        out = _run([_cuda_edit(), "param-append", src, function, dst],
                   workdir, "cuda-edit param-append")
    except KtimeError as e:
        # The editor refused this kernel's parameter layout (a cuTile kernel has no
        # KPARAM_INFO): that is the append's refusal, not the scheduler's.
        if e.code != "ktime_sched_verify":
            raise
        raise KtimeError("ktime_param_append_unsupported", str(e), e.detail) from e
    m = _PARAM_LINE.search(out)
    if not m:
        raise KtimeError("ktime_param_append_unsupported",
                         f"param-append emitted no machine-readable line:\n{out[-800:]}")
    rec = json.loads(m.group(1))
    with open(dst, "rb") as f:
        return f.read(), int(rec["offset"], 16)


@stages.span("regcount")
def set_regcount(cubin: bytes, function: str, count: int, workdir: str) -> bytes:
    """Declare ``count`` registers before the dump, so the assembler, the oracle gate and the
    redump all judge the final metadata (D7 growth)."""
    src = os.path.join(workdir, "declared_in.cubin")
    dst = os.path.join(workdir, "declared.cubin")
    with open(src, "wb") as f:
        f.write(cubin)
    out = _run([_cuda_edit(), "regcount", src, function, str(count), dst],
               workdir, "cuda-edit regcount")
    m = _REGCOUNT_LINE.search(out)
    if not m or int(json.loads(m.group(1)).get("regcount", -1)) != count:
        raise KtimeError("ktime_sched_verify",
                         f"cuda-edit regcount did not confirm {count} registers for "
                         f"{function}:\n{out[-800:]}")
    with open(dst, "rb") as f:
        return f.read()


_FRAME_GROW_LINE = re.compile(r'^frame-grow@1 (\{.*\})\s*$', re.M)


@stages.span("frame_grow")
def grow_frame(cubin: bytes, function: str, by: int, workdir: str) -> bytes:
    """D19 THE FRAME: grow the stack frame (EIATTR_FRAME_SIZE) and the declared stack
    (EIATTR_MIN_STACK_SIZE) by ``by`` bytes, the spill slots' room, before the dump (as
    ``set_regcount``). Refuses unless cuda-edit confirms both and the bytes read them back."""
    was = spill_mod.frame_size(cubin, function)
    stack = spill_mod.min_stack_size(cubin, function)
    src = os.path.join(workdir, "frame_in.cubin")
    dst = os.path.join(workdir, "frame.cubin")
    os.makedirs(workdir, exist_ok=True)
    with open(src, "wb") as f:
        f.write(cubin)
    out = _run([_cuda_edit(), "frame-grow", src, function, str(int(by)), dst],
               workdir, "cuda-edit frame-grow")
    m = _FRAME_GROW_LINE.search(out)
    rec = json.loads(m.group(1)) if m else {}
    with open(dst, "rb") as f:
        data = f.read()
    if (rec.get("was") != was or rec.get("frame_size") != was + int(by)
            or spill_mod.frame_size(data, function) != was + int(by)
            or rec.get("min_stack_was") != stack
            or rec.get("min_stack_size") != stack + int(by)
            or spill_mod.min_stack_size(data, function) != stack + int(by)):
        raise KtimeError("ktime_sched_verify",
                         f"cuda-edit frame-grow did not confirm a frame of {was} + {by} and a "
                         f"declared stack of {stack} + {by} bytes for {function}:\n{out[-800:]}")
    return data


def check_spill_stack(out_path: str, cubin: bytes, function: str, nbytes: int,
                      where: str = "") -> None:
    """D19: the applied cubin declares the original's frame and stack each grown by
    ``nbytes``, read off both cubins' bytes; else ``ktime_identity_gate``."""
    with open(out_path, "rb") as fh:
        shipped = fh.read()
    for read, name in ((spill_mod.frame_size, "frame"),
                       (spill_mod.min_stack_size, "declared stack")):
        want = read(cubin, function) + int(nbytes)
        got = read(shipped, function)
        if got != want:
            raise KtimeError("ktime_identity_gate",
                             f"{where}the applied cubin's {name} is {got} bytes, the spill "
                             f"planned {want - int(nbytes)} + {nbytes}; the metadata did not "
                             f"survive the dump/edit/apply pipeline")


def elf_section(cubin: bytes, want: str) -> Optional[tuple]:
    """``(offset, size)`` of the first ELF64 section named ``want``, or None."""
    try:
        table = elf_sections(cubin)
    except ValueError:
        return None
    return next(((s.offset, s.size) for s in table if s.name == want), None)


def static_smem_bytes(cubin: bytes, function: str) -> int:
    """The static shared bytes, including sm_90+'s 1 KiB system area (D14.1, E0557)."""
    found = elf_section(cubin, f".nv.shared.{function}")
    return found[1] if found else 0


# EIATTR codes that mark a cluster kernel; read off an sm_100a probe with cuobjdump -elf.
EIATTR_CTA_PER_CLUSTER = 0x3d
EIATTR_EXPLICIT_CLUSTER = 0x3e


def _nvinfo_records(cubin: bytes, function: str) -> List[tuple]:
    """``[(attr, payload)]`` of ``.nv.info.<function>``."""
    found = elf_section(cubin, ".nv.info." + function)
    if not found:
        return []
    data = cubin[found[0]:found[0] + found[1]]
    out, i = [], 0
    while i + 4 <= len(data):
        fmt, attr = data[i], data[i + 1]
        size = struct.unpack_from("<H", data, i + 2)[0]
        if fmt == 4:  # EIFMT_SVAL: sized payload
            out.append((attr, data[i + 4:i + 4 + size]))
            i += 4 + size
        else:  # value inline
            out.append((attr, data[i + 2:i + 4]))
            i += 4
    return out


def cluster_dims(cubin: bytes, function: str) -> Optional[tuple]:
    """Cluster dims, ``(0, 0, 0)`` for an explicit cluster without dims, else None.

    D14.1: a cluster kernel forms shared addresses as ``offset | (SR_CgaCtaId << 24)``, so for
    every kernel this gives dims for, the ring puts the CTA's rank into its base
    (``SmemRingPlan.rank_base``); a plain ``STS [UR+imm]`` would address rank 0's window."""
    dims, explicit = None, False
    for attr, payload in _nvinfo_records(cubin, function):
        if attr == EIATTR_CTA_PER_CLUSTER and len(payload) >= 12:
            dims = struct.unpack_from("<III", payload)
        elif attr == EIATTR_EXPLICIT_CLUSTER:
            explicit = True
    if dims is not None:
        return tuple(int(d) for d in dims)
    return (0, 0, 0) if explicit else None


# The records ``cuda-edit param-append`` grows (cudaparsers/EDITING.md "param-append"); V2 (nvcc
# 13.4: a block past 0x1100 bytes): the same bytes with the size in the packed word's low 16 bits.
EIATTR_PARAM_CBANK = 0x0a
EIATTR_KPARAM_INFO = 0x17
EIATTR_KPARAM_INFO_V2 = 0x45


def param_layout(cubin: bytes, function: str) -> Optional[dict]:
    """``{"base", "size", "params": [(ordinal, offset, bytes)]}`` of the parameter block, or
    None without ``PARAM_CBANK``. Offsets are relative to the block; ``base`` is its c[0x0]."""
    base = size = None
    params = []
    for attr, val in _nvinfo_records(cubin, function):
        if attr == EIATTR_PARAM_CBANK and len(val) >= 8:
            _sym, base, size = struct.unpack_from("<IHH", val)
        elif attr in (EIATTR_KPARAM_INFO, EIATTR_KPARAM_INFO_V2) and len(val) >= 12:
            _i, ordinal, offset, flags = struct.unpack_from("<IHHI", val)
            n = flags & 0xFFFF if attr == EIATTR_KPARAM_INFO_V2 else (flags >> 18) & 0x3FFF
            params.append((int(ordinal), int(offset), int(n)))
    if base is None:
        return None
    return {"base": int(base), "size": int(size), "params": sorted(params)}


def param_bytes_slot_error(args_spec, cubin: bytes, function: str,
                           param_off: Optional[int] = None,
                           extra_ptrs: int = 0) -> Optional[str]:
    """Why the appended pointer does not land next to a ``[param_bytes]`` row, or None.

    The dispatch packs the row into exactly ``size`` bytes and the appended ``{ptr}`` at
    ``align8(size)``; ``cuda-edit param-append`` must have put the parameter there, or the
    kernel reads its buffer address from the wrong bytes (docs/IMPORT_BINARY.md 8.8).
    ``extra_ptrs``: pointers appended in front of the tool's (D21's two drain buffers), 8
    bytes each, so the tool's pointer sits that much later."""
    rows = [(i, a) for i, a in enumerate(args_spec or ())
            if isinstance(a, dict) and a.get("kind") == "param_bytes"]
    if not rows:
        return None
    if len(rows) > 1:
        return "more than one param_bytes row"
    k, row = rows[0]
    later = [i for i, a in enumerate(args_spec[k + 1:], k + 1)
             if not (isinstance(a, dict) and a.get("kind") == "buffer" and a.get("hidden"))]
    if later:
        return (f"the spec's arguments at index {later} follow the param_bytes row: the tool's "
                f"pointer would not come right after the captured buffer")
    size = int(row["size"])
    want = ((size + 7) & ~7) + 8 * int(extra_ptrs)
    lay = param_layout(cubin, function)
    if lay is None or not lay["params"]:
        return (f"the instrumented cubin has no parameter records for {function!r}")
    ordinal, got, nbytes = lay["params"][-1]
    if (got, nbytes) != (want, 8):
        return (f"param-append put the tool's pointer at parameter byte "
                f"{got} ({nbytes} bytes), but after the captured {size}-byte "
                f"parameter buffer the dispatch packs it at {want} (8 bytes)")
    if lay["size"] != want + 8:
        return (f"the instrumented parameter block is {lay['size']} bytes; the captured {size} "
                f"bytes plus the pointer at {want} make {want + 8}")
    captured = [(int(q["offset"]), int(q["bytes"])) for q in row.get("params") or []]
    have = [(o, n) for _ord, o, n in lay["params"][:-1 - int(extra_ptrs)]]
    if row.get("params") is not None and have != captured:
        return ("the instrumented cubin's parameters before the tool's "
                "pointer are not the captured launch's layout")
    if param_off is not None and int(param_off) != lay["base"] + want:
        return (f"the instrumentation reads its buffer address at c[0x0][{int(param_off):#x}], "
                f"but the dispatch packs it at c[0x0][{lay['base'] + want:#x}] (block base "
                f"{lay['base']:#x} + {want})")
    return None


def check_param_bytes_slot(args_spec, cubin: bytes, function: str,
                           param_off: Optional[int] = None, extra_ptrs: int = 0) -> None:
    why = param_bytes_slot_error(args_spec, cubin, function, param_off, extra_ptrs)
    if why is not None:
        raise KtimeError("ktime_param_append_unsupported",
                         f"the appended buffer parameter does not land where the dispatch packs "
                         f"it: {why}", {"param_bytes_slot": why})


# The pcs of a function's calls to system routines (vprintf, __assertfail, malloc, free).
EIATTR_SYSCALL_OFFSETS = 0x46


def syscall_offsets(cubin: bytes, function: str) -> List[int]:
    """The pcs EIATTR_SYSCALL_OFFSETS lists: ptxas's proof of a system call at a
    ``CALL.ABS.NOINC`` (SASS trace reads the same list)."""
    out: List[int] = []
    for attr, blob in _nvinfo_records(cubin, function):
        if attr == EIATTR_SYSCALL_OFFSETS:
            out += struct.unpack(f"<{len(blob) // 4}I", blob[:len(blob) // 4 * 4])
    return out


def write_file(workdir: str, name: str, data: bytes) -> str:
    path = os.path.join(workdir, name)
    with open(path, "wb") as f:
        f.write(data)
    return path
