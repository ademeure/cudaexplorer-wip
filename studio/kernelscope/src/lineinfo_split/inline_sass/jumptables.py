"""Jump tables (BRX) beside an inline ``__sass__`` block (docs/INLINE_SASS_JUMPTABLES.md).

A switch compiles to ``LDC Rt, c[0x2][Ri]`` + ``BRX Rt imm``, landing at ``pc + 16 + imm + entry``, with
the targets in EIATTR_INDIRECT_BRANCH_TARGETS. The inline lane keeps such a function only when the record
proves every site (read with ktime's one reader), every site is a BRX/BRXU word whose immediate layout is
verified on the arch, no site or case head lies inside a marker loop region, and every site and case head
survives as an origin row, so apply-project can remap, regenerate and check the table. Anything else refuses
by name. ``FunctionRows.jump_tables`` None means no record was read.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

from ..sasstext import INDIRECT_ROOTS, base_opcode
from .errors import InlineSassError

__all__ = ["JumpTables", "LIFTED_ROOTS", "attach", "read", "sites",
           "landing_rows", "regflow_records", "check_region", "keep_rows",
           "explain_refusal"]

# the roots whose table cuda-edit can rewrite and the post-apply gate decode; a JMX resolves for liveness
# only, and a JMXU has no validated record form
LIFTED_ROOTS = frozenset(("BRX", "BRXU"))


@dataclass(frozen=True)
class JumpTables:
    """What the cubin says about ONE function's jump tables."""
    # {BRX byte offset: ascending target offsets}, or None when nothing can be trusted (``why`` says why)
    records: Optional[Dict[int, Tuple[int, ...]]]
    why: Optional[str] = None
    # {site byte offset: why} for sites whose word cannot carry a table rewrite on this arch
    undecodable: Dict[int, str] = field(default_factory=dict)


def _sm_of(arch: str) -> Optional[int]:
    m = re.search(r"(\d+)", arch or "")
    return int(m.group(1)) if m else None


def _brx_imm_fn():
    """kernelbox's BRX immediate decoder, or None."""
    try:
        from . import patch as _patch
        se = _patch._kbox()
    except InlineSassError:
        return None
    return getattr(se, "brx_imm", None)


def _site_rows(rows: Any) -> List[int]:
    return [i for i, t in enumerate(rows.texts) if base_opcode(t) in INDIRECT_ROOTS]


def read(cubin: bytes, rows: Any, *, arch: str) -> JumpTables:
    """``rows``' jump tables from ``cubin``, each site's word checked against the arch's verified BRX
    layout. Never raises: an unreadable record leaves ``records`` None with the reason."""
    try:
        from ..ktime.plan import cubin_indirect_targets
        rec = cubin_indirect_targets(cubin, rows.name)
    except Exception as e:                  # noqa: BLE001
        return JumpTables(None, f"the record reader is unavailable "
                                f"({type(e).__name__}: {e})")
    undecodable: Dict[int, str] = {}
    sm = _sm_of(arch)
    brx_imm = _brx_imm_fn()
    for i in _site_rows(rows):
        pc, root = rows.addrs[i], base_opcode(rows.texts[i])
        if root not in LIFTED_ROOTS:
            undecodable[pc] = (
                f"{root}: no target record form is validated for it" if root == "JMXU"
                else f"{root}: cuda-edit rewrites and the post-apply gate checks the "
                     "jump table of a BRX/BRXU word only")
            continue
        if brx_imm is None:
            undecodable[pc] = ("this kernelbox does not export brx_imm "
                               "(kerneltools.sassedit), so the BRX layout cannot be checked")
            continue
        ic = rows.ics[i] if i < len(rows.ics) else None
        if ic is None or sm is None:
            undecodable[pc] = "its encoding (or the arch's SM number) was not decoded"
            continue
        if brx_imm(int(ic).to_bytes(16, "little"), sm) is None:
            undecodable[pc] = (f"its word is not a BRX/BRXU immediate in a layout verified "
                               f"on sm_{sm} (kernelbox jumptables.brx_imm)")
    return JumpTables(rec.raw, rec.why, undecodable)


def attach(fns: Dict[str, Any], cubin: bytes, *, arch: str,
           functions: Optional[List[str]] = None) -> None:
    """Set ``jump_tables`` on every function (of ``functions``) that has an indirect site."""
    for name in (functions if functions is not None else list(fns)):
        rows = fns.get(name)
        if rows is not None and _site_rows(rows):
            rows.jump_tables = read(cubin, rows, arch=arch)


_ALL_OR_NONE = ("its own record is complete, but another indirect branch of the "
                "function is unproven, and a function's jump tables resolve all or none")


def sites(rows: Any) -> Tuple[Dict[int, Tuple[int, ...]], Dict[int, str]]:
    """``(proven, unproven)``: ``{site row: target rows}`` when every site is proven (else empty), and
    ``{site row: why}`` for each site that is not."""
    srows = _site_rows(rows)
    if not srows:
        return {}, {}
    jt = getattr(rows, "jump_tables", None)
    key = (len(rows.texts), tuple(rows.texts[i] for i in srows))
    cached = getattr(rows, "_jt_sites", None)
    if cached is not None and cached[0] is jt and cached[1] == key:
        return cached[2]
    got = _sites_uncached(rows, srows, jt)
    try:
        rows._jt_sites = (jt, key, got)
    except AttributeError:                 # a frozen stand-in
        pass
    return got


def _sites_uncached(rows: Any, srows: List[int], jt: Any
                    ) -> Tuple[Dict[int, Tuple[int, ...]], Dict[int, str]]:
    if jt is None:
        why = ("no cubin was read (rows only), so ptxas's "
               "EIATTR_INDIRECT_BRANCH_TARGETS record is unknown")
        return {}, {i: why for i in srows}
    if jt.records is None:
        why = jt.why or "no EIATTR_INDIRECT_BRANCH_TARGETS record"
        return {}, {i: why for i in srows}
    a2i: Dict[int, int] = {}
    for i, a in enumerate(rows.addrs):
        if a in a2i:
            return {}, {i: "two rows share an address" for i in srows}
        a2i[a] = i
    site_pcs = {rows.addrs[i] for i in srows}
    stray = sorted(set(jt.records) - site_pcs)
    if stray:
        why = (f"the record lists {stray[0]:#x}, which is no indirect branch of "
               "this function (the record belongs elsewhere)")
        return {}, {i: why for i in srows}
    proven: Dict[int, Tuple[int, ...]] = {}
    unproven: Dict[int, str] = {}
    for i in srows:
        pc = rows.addrs[i]
        if pc in jt.undecodable:
            unproven[i] = jt.undecodable[pc]
            continue
        tgts = jt.records.get(pc)
        if not tgts:
            unproven[i] = ("the cubin's EIATTR_INDIRECT_BRANCH_TARGETS record does "
                           "not list it")
            continue
        off = [t for t in tgts if t not in a2i]
        if off:
            unproven[i] = (f"its record lists target {off[0]:#x}, which is no "
                           "instruction of the function")
            continue
        proven[i] = tuple(sorted({a2i[t] for t in tgts}))
    if unproven:
        for i in proven:
            unproven[i] = _ALL_OR_NONE
        return {}, dict(sorted(unproven.items()))
    return proven, {}


def landing_rows(rows: Any, i: int) -> List[int]:
    """The proven target rows of the indirect site at row ``i``; refuses for an unproven one, so no walk
    drops a jump-table edge silently."""
    proven, unproven = sites(rows)
    if i in proven:
        return list(proven[i])
    raise InlineSassError(
        "cfg_unresolved",
        f"function {rows.name}: the indirect branch at {rows.origin(i)} {rows.texts[i]!r} "
        f"has no proven targets ({unproven.get(i, 'not an indirect branch')})",
        detail={"function": rows.name, "row": i})


def regflow_records(rows: Any) -> Optional[Dict[int, Tuple[int, ...]]]:
    """The byte-offset record for regflow's ``Program(branch_targets=)`` when every site is proven."""
    proven, _u = sites(rows)
    if not proven:
        return None
    jt = rows.jump_tables
    return {rows.addrs[i]: tuple(jt.records[rows.addrs[i]]) for i in proven}


def check_region(rows: Any, lo: int, hi: int) -> None:
    """The marker loop ``[lo, hi]`` holds no indirect site and no case head: it becomes new rows no table
    can name."""
    for j in range(lo, hi + 1):
        if base_opcode(rows.texts[j]) in INDIRECT_ROOTS:
            raise InlineSassError(
                "foreign_row_in_region",
                f"function {rows.name}: the marker loop {rows.origin(lo)}..{rows.origin(hi)} holds "
                f"the indirect branch {rows.origin(j)} {rows.texts[j]!r}; a jump table inside the "
                "block region would be deleted with it. The fix: keep the switch out of the "
                "__sass__ block's reach (rebuild; if ptxas sank it there, report the kernel shape)",
                detail={"function": rows.name, "row": j, "region": [lo, hi]})
    proven, _u = sites(rows)
    for b, ts in sorted(proven.items()):
        inside = [t for t in ts if lo <= t <= hi]
        if inside:
            t = inside[0]
            raise InlineSassError(
                "multi_entry_region",
                f"function {rows.name}: the jump table of {rows.origin(b)} {rows.texts[b]!r} lands at "
                f"{rows.origin(t)}, inside the marker loop {rows.origin(lo)}..{rows.origin(hi)}; a region "
                "must have exactly one entry (its label, reached by fallthrough and its own back edge), "
                "and the patch replaces it with new rows no table can name. The fix: put a statement "
                "between the case label and the __sass__ block, or move the block out of the switch",
                detail={"function": rows.name, "row": b, "target": t,
                        "region": [lo, hi]})


def keep_rows(rows: Any) -> Set[int]:
    """Every indirect site and proven case head, which the patch must keep as origin rows."""
    proven, unproven = sites(rows)
    out: Set[int] = set(unproven)
    for b, ts in proven.items():
        out.add(b)
        out.update(ts)
    return out



# (pattern of KernelBox's or cuda-edit's words, cause, fix)
_APPLY_CAUSES = (
    (re.compile(r"the jump table was not regenerated"),
     "the cuda-edit that applied the patch predates jump-table regeneration, so "
     "every case would land on the wrong row",
     "rebuild cudaparsers (`make cuda-edit`) or point CUDA_EDIT at a current cuda-edit, then build again"),
    (re.compile(r"occurs \d+ times in|which copy it loads is ambiguous|"
                r"so which run it loads is ambiguous"),
     "the block moves a BRX relative to its case heads, so the table must be rewritten, and its "
     "entries occur more than once in .nv.constant2, so which copy the BRX loads is unknown",
     "place the __sass__ block before the switch or after its last case, so the BRX and its "
     "case heads move together and no rewrite is needed; or rewrite the switch away (nest "
     "the chain to at most 3 cases per level, or look the value up in a __constant__ table)"),
    (re.compile(r"jump-table target 0x[0-9a-f]+ is deleted or unmapped|"
                r"recipe cannot preserve indirect targets"),
     "the patch deleted or re-created a BRX or one of its case heads; the "
     "inline lane keeps them as origin rows, so this is a defect",
     "report the kernel shape (inline_sass/jumptables.py keep_rows)"),
    (re.compile(r"has no EIATTR_INDIRECT_BRANCH_TARGETS record|"
                r"BRX at 0x[0-9a-f]+ has no EIATTR"),
     "an indirect branch of the patched function has no target record, so where its table lands is unknown",
     "rebuild; if it persists, report the kernel shape"),
    (re.compile(r"whose immediate this (?:modifier|check) can decode|"
                r"not a BRX/BRXU word decodable"),
     "an indirect branch the patch moves is not a BRX/BRXU word with a verified "
     "layout on this arch, so its table cannot be rewritten",
     "place the __sass__ block outside the span from the branch to its last case head, or remove the switch"),
    (re.compile(r"negative entry|outside the 32-bit jump-table range"
                r"|(?=.*jump.?table).*relocat", re.I | re.S),
     "the regenerated jump table cannot be written safely",
     "place the __sass__ block before the switch or after its last case"),
    (re.compile(r"jump.table", re.I),
     "KernelBox refused the patched function's jump table",
     "place the __sass__ block before the switch or after its last case, or remove the switch "
     "(help {topic: \"inline_sass\"})"),
)


def explain_refusal(err: InlineSassError) -> InlineSassError:
    """``err`` with the inline lane's cause and fix appended when a jump table was refused."""
    text = getattr(err, "message", None) or str(err)
    for rx, cause, fix in _APPLY_CAUSES:
        if rx.search(text):
            detail = dict(getattr(err, "detail", None) or {})
            detail["jump_table"] = {"cause": cause, "fix": fix}
            return InlineSassError(
                err.code, f"{text}\nInline SASS: {cause}. The fix: {fix}",
                line=getattr(err, "line", None), col=getattr(err, "col", None),
                detail=detail)
    return err
