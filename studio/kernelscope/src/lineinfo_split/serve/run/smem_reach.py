"""THE SHARED EXTENT CHECK: before a launch is sent, read the kernel's SASS for a shared
memory row whose address offset alone reaches past the shared memory the launch gives it.

One kernel, blackhole_bh09_ktime, keeps 224 KiB of tiles and puts its mbarriers at byte 229,376 of the
dynamic window. Its plan's smem was lowered to 199,328 B, and a plain Run faulted with
CUDA_ERROR_ILLEGAL_ADDRESS (700); nothing said why until compute-sanitizer named the write. Its
SASS already showed it: ``STS.128 [R47+0x38280], RZ`` reaches byte 230,032 of the shared window
on its offset alone, against 1,024 + 199,328 B.

A shared address is ``[registers + offset]``. Taking every register as >= 0, a row reaches at
least ``offset + width``. A row of that form whose reach passes the window may fault if it runs,
so this is a warning on the reply, never a refusal: a row on a path the launch never takes reads
the same, and so does a register holding a biased address that wraps the offset back into the
window, which no kernel seen so far does. Anything this cannot read
(another arch, no SASS, a negative offset) says nothing.

The window is ktime's measured base law (ktime/model.py): the dynamic bytes start at the
.nv.shared section's size (1 KiB without one) and the CTA allocates ``smem_alloc`` bytes.
"""
from __future__ import annotations

import hashlib
import re
from typing import Optional

#: the roots whose bracket operand is a shared-memory address (SYNCS: the mbarrier operations)
_SHARED_ROOTS = frozenset({"LDS", "STS", "LDSM", "STSM", "ATOMS", "SYNCS"})
_BRACKET = re.compile(r"\[([^\]]+)\]")
_REGISTER = re.compile(r"^U?R(?:\d+|Z)(?:\.[A-Z0-9]+)*$")
_OFFSET = re.compile(r"^0x[0-9a-fA-F]+$")
#: bytes one access touches, by modifier; a row with none touches 4 (SYNCS: an 8-byte mbarrier)
_WIDTHS = (("128", 16), ("64", 8), ("U16", 2), ("S16", 2), ("U8", 1), ("S8", 1))


def row_reach(text: str) -> Optional[int]:
    """The shared byte one SASS row reaches on its offset alone, or None for a row that is not a
    shared access of the form ``[registers + offset]``."""
    t = text.strip().rstrip(";").strip()
    if t.startswith("@"):
        t = t.split(None, 1)[1] if " " in t else ""
    if not t:
        return None
    mods = t.split(None, 1)[0].split(".")
    if mods[0] not in _SHARED_ROOTS:
        return None
    m = _BRACKET.search(t)
    if m is None:
        return None
    terms = [x.strip() for x in m.group(1).split("+")]
    offsets = [x for x in terms if _OFFSET.match(x)]
    if len(offsets) != 1 or not all(_OFFSET.match(x) or _REGISTER.match(x) for x in terms):
        return None
    width = 8 if mods[0] == "SYNCS" else next((w for s, w in _WIDTHS if s in mods[1:]), 4)
    return int(offsets[0], 16) + width


#: (cubin sha256, symbol) -> _read_farthest's answer, so a repeated launch reads its SASS once
_FARTHEST: dict = {}
_FARTHEST_MAX = 64


def _farthest_row(data: bytes, symbol: str) -> Optional[tuple]:
    key = (hashlib.sha256(data).hexdigest(), symbol)
    if key not in _FARTHEST:
        if len(_FARTHEST) >= _FARTHEST_MAX:
            _FARTHEST.clear()
        _FARTHEST[key] = _read_farthest(data, symbol)
    return _FARTHEST[key]


def _read_farthest(data: bytes, symbol: str) -> Optional[tuple]:
    """``(reach, pc, text)`` of ``symbol``'s shared row that reaches farthest, or None."""
    from ...inline_sass import matcher
    fns, _data = matcher.decode_functions(data, only=symbol)
    rows = fns.get(symbol)
    if rows is None:
        return None
    best = None
    for pc, text in zip(rows.addrs, rows.texts):
        reach = row_reach(text)
        if reach is not None and (best is None or reach > best[0]):
            best = (reach, int(pc), text.strip().rstrip(";").strip())
    return best


def dynamic_window(section_bytes: int, shmem: int, arch: Optional[str]) -> Optional[tuple]:
    """``(start, end)`` of a launch's dynamic shared memory in the window: where it starts, and
    the end of what the CTA allocates. The measured base law (ktime/model.py): the dynamic base
    is the .nv.shared section's size, 1 KiB without one, and the allocation is ``smem_alloc``.
    None for any other arch, whose law nobody measured: sm_89 among them (ktime/model.py), where
    a guessed base could warn a correct kernel."""
    from ...ktime.model import SMEM_BASE_MEASURED, SMEM_SYSTEM_BYTES, smem_alloc
    if arch not in SMEM_BASE_MEASURED:
        return None
    section_bytes = int(section_bytes or 0)
    return (section_bytes or SMEM_SYSTEM_BYTES), smem_alloc(section_bytes, shmem)


def shared_extent_warning(data: Optional[bytes], symbol: str, arch: Optional[str],
                          section_bytes: int, shmem: int) -> Optional[dict]:
    """The reply's ``smem_reach`` block when one of ``symbol``'s shared rows reaches past what
    the CTA allocates for ``shmem`` dynamic bytes beside its ``section_bytes`` .nv.shared
    section (:func:`dynamic_window`), else None. Advisory: an arch whose window nobody measured,
    or any failure to read the SASS, is None."""
    if data is None or not isinstance(shmem, int) or isinstance(shmem, bool) or shmem < 0:
        return None
    window = dynamic_window(section_bytes, shmem, arch)
    if window is None:
        return None
    start, end = window
    try:
        far = _farthest_row(bytes(data), symbol)
    except Exception:  # noqa: BLE001 - advisory: an unreadable SASS says nothing
        return None
    if far is None or far[0] <= end:
        return None
    reach, pc, text = far
    # the offset is the dynamic base's (bh09: mbarriers at 0x38000 of dynamic memory) or the
    # window's; asking for offset + width covers both, so the advice never falls short
    # (reach - start, the window reading, left bh09 1,024 B short and the check silent).
    # Where the offset is a window address it over-asks by the static bytes: the rules
    # tried before each left some row short, so this one stays.
    given, need = start + shmem, reach
    return {"reach": reach, "row": text, "pc": pc, "window": given, "smem": shmem, "need": need,
            "warning": (f"SHARED MEMORY: the kernel's SASS addresses shared memory up to byte "
                        f"{reach:,} ({text} at 0x{pc:04x}), past the {given:,} B this launch "
                        f"gives it (smem {shmem:,}). It may fault with CUDA 700 if that row runs. "
                        f"Set smem to at least {need:,} B.")}
