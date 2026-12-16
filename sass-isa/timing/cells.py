"""Load and store timing as a few class cells: what hardware mode reads for memory operands.

The timing law (``law.json``) keeps its load and store measurements as pairs, one entry per
producer spelling and reader: "IADD3 into STG data needs 3 cycles", "FFMA into STG data needs
3 cycles", and so on, 199 of them on sm_120a. Read together, the pairs say something simpler.
A result needs the same spacing before a given operand of a given kind of memory instruction,
whichever instruction made it, as long as it was made the same way. So any 32-bit ALU or FMA
result needs 3 cycles before it can be a store's data, whether a LOP3, an IADD3 or an FFMA
wrote it, and a uniform result needs 8 before it can be an address.

This module states that. It groups the law's measured pairs into cells, one per (producer
class, reader route), and answers a read by its cell. A cell takes the largest value of the
pairs measured in it, so no measured pair ever gets less than it needed, and a producer the
probes never timed gets its class's value. On sm_120a the law's 189 measured pairs fall into
36 cells, and every cell's pairs agree on one value (its 10 inferred entries add nothing).

Producer classes (``producer_class``). The law itself says which class a producer is in: its
forwarding values (``resolve``'s ``raw_same`` and ``raw_cross``, the spacing into a reader of
the same and of the other pipe) must be the class's own, so a producer that forwards
differently (CS2R at 6, MOV64IUR at 6) is in no class.

- ``vector``: a 32-bit result of a fixed-latency ALU or FMA instruction that forwards like an
  ordinary one (the law's ``forward.same`` and ``forward.cross``, 4 and 5): IADD3, LOP3, FFMA,
  IMAD, PRMT, ...
- ``wide_alu``: the 64-bit IADD.64 family. Its high half is ready one cycle later than an
  ordinary result's. Other 64-bit forms (MOV.64, IMNMX.S64, ...) time their halves differently
  and the probes never read them as an address, so they are in no class.
- ``wide_fma``: the 64-bit IMAD.WIDE family of the FMA-heavy pipe.
- ``uniform``: a uniform-datapath result that forwards like UIADD3 (4 into a uniform reader).
- ``r2ur``: an R2UR, which moves a vector register into a uniform one.
- ``umov``: a UMOV, the uniform datapath's fast move. VOTEU forwards like it into a
  uniform reader, but no probe read its result as an address, so it is in no class.

Reader routes (``reader_route``) name the memory instruction's family (a global load or store,
LDS, STS, LDC, SHFL, a global or shared atomic) and the operand: the address, the high word of
a 64-bit address, the high word of a 64-bit uniform offset, the first data register, a later
data register of a wide store by its position (``data_u1of2`` is the second of two), or SHFL's
lane. Positions no probe read keep no cell: a 128-bit store's second and third registers. A reader the law deliberately leaves unmatched
(a 256-bit access, an F64 or CAS atomic, a CAST) and every other instruction get no route.

A cell exists only where a pair in it was measured on silicon (CONFIRMED or measured; an
inferred entry adds nothing). A read whose route or cell is missing gets no answer here, and
the scheduler's existing floor decides it.
"""
from __future__ import annotations

import os
import re
import threading
from typing import Dict, Optional, Tuple

_HERE = os.path.dirname(os.path.abspath(__file__))


def _resolve():
    """The law's resolver beside this file, under the name the stall code loads it by."""
    import importlib.util
    import sys
    key = "sass_isa_timing_resolve"
    mod = sys.modules.get(key)
    if mod is None:
        spec = importlib.util.spec_from_file_location(key, os.path.join(_HERE, "resolve.py"))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        sys.modules[key] = mod
    return mod


#: modifiers that make a producer's result 64 bits wide
_WIDE = frozenset({"64", "U64", "S64", "WIDE"})
#: the memory families of the readers the law's load/store table measured
FAMILIES = {"LDG": "load", "LD": "load", "STG": "store", "ST": "store", "LDS": "lds",
            "STS": "sts", "LDC": "ldc", "SHFL": "shfl", "ATOMG": "atom", "REDG": "atom",
            "ATOMS": "atoms"}
#: reader modifiers the law keeps so that those unmeasured readers match no entry
_UNMATCHED = frozenset({"256", "F64", "CAS", "CAST"})
#: the statuses a pair needs to count as evidence for its cell
_MEASURED = ("CONFIRMED", "measured")


def _val(f):
    return f.get("value") if isinstance(f, dict) else f


def _inputs(R, arch, path):
    """What resolve() reads for ``arch`` besides the row (resolve._form_inputs: the law, the pipe
    catalogs, identical.json), which anything built from its answers is keyed on; None for a law
    object, which is never memoized. A resolver without it is keyed on its law digest."""
    f = getattr(R, "_form_inputs", None)
    return f(arch, path) if f is not None else R.law_digest(path)


def producer_class(arch: str, mnemonic: str, path=None, resolver=None,
                   strict: bool = True) -> Optional[str]:
    """The producer class of ``mnemonic``'s result on ``arch``, or None when it is not a
    fixed-latency result of one of the classes in the module docstring. ``resolver``: the
    caller's ``resolve`` module (default: the one beside this file). ``strict``: the
    producer's own forwarding values must be measured, as a read of an unprobed producer
    needs; building a cell from a measured pair passes False, because the pair itself is
    the measurement (the law keys pairs by root, so ``ULOP3`` for a ULOP3.LUT, and only the
    full spelling resolves as measured)."""
    R = resolver or _resolve()
    root, *mods = (mnemonic or "").split(".")
    if not root:
        return None
    key = (arch, mnemonic, _inputs(R, arch, path), strict)
    with _LOCK:
        if key[2] is not None and key in _PCLASS:
            return _PCLASS[key]
    try:
        r = R.resolve(arch, mnemonic, None, path)
    except Exception:          # a form the law cannot place: no class
        r = {}
    fw = (((R.law(path).get("archs") or {}).get(arch) or {}).get("forward") or {})
    units = set(_val(r.get("units")) or ())
    same, cross = _val(r.get("raw_same")), _val(r.get("raw_cross"))
    # the forwarding values must be measured for this producer, not inferred: a producer the
    # law only places by a guess joins no class
    measured = all(isinstance(r.get(k), dict) and r[k].get("status") in _MEASURED
                   for k in ("raw_same", "raw_cross"))
    pc = None
    if not r.get("fixed") or (strict and not measured):
        pc = None
    elif _WIDE & set(mods):
        # 64-bit results time their halves by form; only these two families were probed as
        # memory operands (no uniform 64-bit form, no UMOV.64)
        pc = {"IADD": "wide_alu", "IMAD": "wide_fma"}.get(root)
    elif root == "R2UR":
        pc = "r2ur"
    elif root == "UMOV":
        # VOTEU forwards like UMOV into a uniform reader, but the law says nothing measured
        # its result read as an address, so it is in no memory class
        pc = "umov"
    elif units == {"uniform"}:
        pc = "uniform" if same == fw.get("same") else None
    elif units and units <= {"alu", "fma", "fmaheavy"} and (same, cross) == (fw.get("same"), fw.get("cross")):
        pc = "vector"
    with _LOCK:
        if key[2] is not None:
            _PCLASS[key] = pc
    return pc


def reader_route(mnemonic: str, slot: Optional[str]) -> Optional[str]:
    """The reader route of a memory operand: "<family>.<operand>", or None when the law's
    load/store table does not cover this reader or operand. ``slot`` is the table's operand
    name (``resolve.lsu_slot``)."""
    root, *mods = (mnemonic or "").split(".")
    fam = FAMILIES.get(root)
    if fam is None or not slot or _UNMATCHED & set(mods):
        return None
    part = slot.split("|")
    op = part[0]
    if op == "data" and len(part) > 1:
        # a later register of a wide store's data: its position within the data, which a
        # probe measured only at the last register of a 64- and a 128-bit store
        width = 4 if "128" in mods else 2 if "64" in mods else 1
        op = "data_%sof%d" % (part[1], width)
    return "%s.%s" % (fam, op)


class Cell(dict):
    """One cell: ``value`` (cycles from the producer's issue to the reader's), ``status`` (that
    of the largest measured pair), ``members`` (the law's pair keys behind it, as evidence)."""


_LOCK = threading.Lock()
_CACHE: Dict[tuple, Dict[Tuple[str, str], Cell]] = {}
_PCLASS: Dict[tuple, Optional[str]] = {}
#: the law's pairs left out of every cell on the last build, per (arch, law digest), with why
SKIPPED: Dict[tuple, list] = {}


def cells(arch: str, path=None, resolver=None) -> Dict[Tuple[str, str], Cell]:
    """Every load/store cell of ``arch``, keyed (producer class, reader route): built from the
    law's measured ``forward.lsu_pairs`` entries; empty when the arch has none."""
    R = resolver or _resolve()
    key = (arch, _inputs(R, arch, path))
    with _LOCK:
        hit = None if key[1] is None else _CACHE.get(key)
    if hit is not None:
        return hit
    table = (((R.law(path).get("archs") or {}).get(arch) or {}).get("forward") or {}).get("lsu_pairs")
    out: Dict[Tuple[str, str], Cell] = {}
    skipped = []
    rank = {"measured": 1, "CONFIRMED": 2}
    for k, e in (table or {}).items():
        if k.startswith("_") or not isinstance(e, dict):
            continue
        if e.get("status") not in _MEASURED:
            skipped.append((k, "status %s" % e.get("status")))
            continue
        v = e.get("value")
        if not isinstance(v, int) or isinstance(v, bool):
            skipped.append((k, "no integer value"))
            continue
        prod, cons, *slot = k.split("|")
        pc, rt = producer_class(arch, prod, path, R, strict=False), reader_route(cons, "|".join(slot))
        if pc is None or rt is None:
            skipped.append((k, "no producer class" if pc is None else "no reader route"))
            continue
        c = out.setdefault((pc, rt), Cell(value=v, status=e["status"], members=[]))
        c["members"].append(k)
        if v > c["value"] or (v == c["value"] and rank[e["status"]] > rank[c["status"]]):
            c["value"], c["status"] = v, e["status"]
    with _LOCK:
        if key[1] is not None:
            _CACHE[key] = out
        SKIPPED[key] = skipped
    return out


def read(arch: str, prod_text: str, cons_text: str, reg: str,
         prod_marks: Tuple[tuple, tuple] = ((), ()), cons_marks: Tuple[tuple, tuple] = ((), ()),
         path=None, resolver=None) -> Optional[dict]:
    """The cell answer for ``cons_text`` reading ``reg`` as a memory operand, written by
    ``prod_text``: ``{value, status, rule, members}``, or None when the read is not a memory
    operand the cells cover. A register read at several operands takes the largest cell, and
    every one of those operands needs a cell. The marks are the scheduler's register reads and
    writes, as ``resolve.raw_ready`` takes them. ``read_of`` answers it from the rows' read
    descriptions."""
    R = resolver or _resolve()
    if not reg or not cells(arch, path, R):
        return None
    return read_of(arch, R.producer_form(arch, prod_text, reg, prod_marks, path),
                   R.consumer_form(arch, cons_text, reg, cons_marks, path), R._kind(reg), path, R)


def read_of(arch: str, pf: tuple, cf: tuple, kind: str, path=None, resolver=None) -> Optional[dict]:
    """``read`` from the two rows' read descriptions (resolve.producer_form, consumer_form) and the
    register's kind: it never sees a row's text or a register's number."""
    R = resolver or _resolve()
    table = cells(arch, path, R)
    if not table:
        return None
    pm, cm = pf[1], cf[1]
    pc = producer_class(arch, pm, path, R) if pm else None
    if not cm or pc is None:
        return None
    roles = R.form_roles(cf)
    if not roles:
        return None
    best = None
    for ctx, slot, off_c, ur_with_r, _rslot, _aliases in roles:
        sl = R.lsu_slot(ctx, slot, off_c, kind, ur_with_r, cm.split(".")[0])
        rt = reader_route(cm, sl)
        c = table.get((pc, rt)) if rt else None
        if c is None and sl == "address_ur_hi":
            # a 64-bit uniform offset's high word, as the law reads it: the low word's cell
            rt = reader_route(cm, "address")
            c = table.get((pc, rt)) if rt else None
        if c is None:
            return None
        if best is None or c["value"] > best[0]["value"]:
            best = (c, rt)
    c, rt = best
    return {"value": c["value"], "status": c["status"], "rule": "cell:lsu:%s>%s" % (pc, rt),
            "members": list(c["members"])}


def render(arch: str, path=None) -> str:
    """The cells of ``arch`` as a plain table, one row per producer class."""
    table = cells(arch, path)
    routes = sorted({rt for _, rt in table})
    classes = [c for c in ("vector", "wide_alu", "wide_fma", "uniform", "r2ur", "umov")
               if any(pc == c for pc, _ in table)]
    rows = ["%-9s %s" % ("producer", " ".join("%-18s" % r for r in routes))]
    for pc in classes:
        rows.append("%-9s %s" % (pc, " ".join(
            "%-18s" % (table[(pc, r)]["value"] if (pc, r) in table else "-") for r in routes)))
    return "\n".join(rows)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Print the load/store cells the timing law implies.")
    ap.add_argument("--arch", default="sm_120a")
    a = ap.parse_args()
    print(render(a.arch))
    # cells() files them under its own cache key, the law's inputs for the arch
    skipped = SKIPPED.get((a.arch, _inputs(_resolve(), a.arch, None))) or []
    if skipped:
        print("\nthe law's pairs in no cell (%d):" % len(skipped))
        for k, why in skipped:
            print("  %-34s %s" % (k, why))
