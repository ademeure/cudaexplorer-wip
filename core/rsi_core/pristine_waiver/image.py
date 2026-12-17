"""The copy image of ktime's dual layout (copy_image) and the faithful-clone check behind it.

Pure, standard library only.
"""
from __future__ import annotations

from dataclasses import fields as _fields
from typing import Dict, FrozenSet, List, Mapping, Optional, Tuple

from ..sass_text import PCREL_RE
from .model import Program, Unread, _target_row, reads_writes
from .tokens import _REUSE


def _clone_text(text: str) -> str:
    return _REUSE.sub("", (text or "").split(";", 1)[0]).strip()


def _reuse_at(text: str) -> FrozenSet[int]:
    stmt = (text or "").split(";", 1)[0]
    lead = len(stmt) - len(stmt.lstrip())
    return frozenset(m.start() - lead - k * len(".reuse")
                     for k, m in enumerate(_REUSE.finditer(stmt)))


def _clone_of(program: Program, pristine: Program, y: int, pc: int,
              unique: Mapping[int, int]) -> Tuple[Optional[str], str]:
    """(image text, '') for a faithful pristine clone, else (None, why). Compared against the
    pristine program, so a stamp or return-pc bake in the original body never unmaps a clone."""
    n = len(program.texts)
    if not 0 <= y < n:
        return None, "no such row"
    if program.pcs[y] is not None:
        return None, "a row of the original, not an inserted row"
    p = pristine.row_of(pc)
    if p is None:
        return None, "the original program has no row at 0x%x" % pc
    a, b = program.texts[y] or "", pristine.texts[p] or ""
    sa, sb = a.split(";", 1)[0].strip(), b.split(";", 1)[0].strip()
    ma, mb = PCREL_RE.match(sa), PCREL_RE.match(sb)
    if ma is not None or mb is not None:
        # Relative transfers retain their head and mapped target, not a row
        # offset: pads and the copy tail move rows.
        if ma is None or mb is None or ma.group("head") != mb.group("head"):
            return None, "its text differs from the original's"
        tc, tp = _target_row(program, y), _target_row(pristine, p)
        if tc is None or tp is None or pristine.pcs[tp] is None \
                or unique.get(tc) != pristine.pcs[tp]:
            return None, ("its target is not the copy of the original's "
                          "target")
        return a, ""            # (its own literal: this frame's target row)
    if _clone_text(a) != _clone_text(b):
        return None, "its text differs from the original's"
    if not _reuse_at(a) <= _reuse_at(b):
        return None, "it carries a .reuse flag its original does not"
    if a != b and program.rw is not None:
        # (a .reuse flag apart: the reading must agree that it names nothing)
        try:
            same = reads_writes(program, a) == reads_writes(program, b)
        except Unread:
            same = False
        if not same:
            return None, "its registers read differently from the original's"
    # Use original text so kept-row comparison tolerates dropped .reuse.
    return b, ""


#: how ``copy_image`` carries each field of ``Program`` into the image: a
#: field it does not name refuses (a new field must be decided here)
_IMAGE_FIELDS = frozenset((
    "texts", "pcs", "stall", "wbar", "rbar", "wait", "addrs", "resolved", "rw",
    # Original body becomes inserted in the image; its writes/stores
    # have no private/dead proof, so blanket claims never carry.
    "inserted_write_dead", "inserted_stores_private",
    # Carry only named rows that remain inserted.
    "private_store_rows",
    # The same rows end their paths and bake the same return addresses: the image keeps every
    # row's place. The scheduler's liveness is the original's.
    "noreturn_traps", "return_defs", "sched_live_in"))


def copy_image(program: Program, copy_of: Mapping[int, int],
               pristine: Program) -> Program:
    """The copy image of ktime's dual layout: each copy row that faithfully clones the row
    ``copy_of`` names gets that row's pc, every other row none (core/README.md)."""
    n = len(program.texts)
    claims: Dict[int, int] = {}
    unmapped: Dict[int, str] = {}
    for y, pc in dict(copy_of or {}).items():
        try:
            y, pc = int(y), int(pc)
        except (TypeError, ValueError):
            continue
        claims[y] = pc
    named: Dict[int, int] = {}
    for pc in claims.values():
        named[pc] = named.get(pc, 0) + 1
    unique = {y: pc for y, pc in claims.items() if named[pc] == 1}
    pcs: List[Optional[int]] = [None] * n
    texts = list(program.texts)
    for y, pc in sorted(claims.items()):
        if named[pc] > 1:
            unmapped[y] = "another row names the same original row 0x%x" % pc
            continue
        text, why = _clone_of(program, pristine, y, pc, unique)
        if text is None:
            unmapped[y] = why
            continue
        pcs[y], texts[y] = pc, text
    have = {f.name for f in _fields(Program) if f.init and not f.name.startswith("_")}
    unknown = sorted(have - _IMAGE_FIELDS)
    if unknown:
        raise ValueError("copy_image does not know how the image carries "
                         "Program.%s" % unknown[0])
    kw = dict(texts=texts, pcs=pcs, stall=list(program.stall),
              wbar=list(program.wbar), rbar=list(program.rbar),
              wait=list(program.wait), addrs=list(program.addrs),
              resolved=program.resolved, rw=program.rw,
              inserted_write_dead=False, inserted_stores_private=False,
              noreturn_traps=program.noreturn_traps, return_defs=program.return_defs,
              sched_live_in=program.sched_live_in)
    if "private_store_rows" in have:
        # Carry row-specific private claims only where the image stays inserted;
        # never extend them to original-body or unmapped-copy stores.
        kw["private_store_rows"] = frozenset(
            k for k in (getattr(program, "private_store_rows", None) or ())
            if pcs[k] is None)
    image = Program(**kw)
    object.__setattr__(image, "copy_unmapped", unmapped)
    return image
