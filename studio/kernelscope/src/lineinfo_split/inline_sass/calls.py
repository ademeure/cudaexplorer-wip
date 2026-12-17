"""Calls in a function with an inline ``__sass__`` block (docs/INLINE_SASS_CALLS.md): which CALL forms the
matcher follows, what each callee touches, and the function shapes it refuses."""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Dict, FrozenSet, List, Optional, Sequence, Set, Tuple

from rsi_core.sass_text import may_fall_through, may_take

from . import jumptables as _jt
from .errors import InlineSassError
from .matcher import (_HEX_TGT_RE, _LABEL_REF_RE, _REFUSED_ROOTS, FunctionRows, _branch_target, _root,
                      _mods, _split_row, _ur_defs)


# Compiler-generated callees and the source-level way not to need them.
_CALLEE_HINTS = (
    (re.compile(r"(?:div|rem)_[us]64"),
     "a 64-bit integer divide or remainder: a loop whose trip count is (end - start) / stride in 64 "
     "bits (a size_t grid-stride loop) compiles to it; use 32-bit indices, or divide in 32 bits"),
    (re.compile(r"(?:div|rem)_[us](?:8|16|32)"),
     "an integer divide or remainder by a runtime value (nvcc narrows a value it can bound to 16 or 8 "
     "bits): divide by a constant, a power of two, or hide the range of the divisor from the compiler"),
    (re.compile(r"div_rn_noftz_f32|div_rn_f32|fdiv"),
     "an IEEE f32 divide: multiply by a reciprocal, or use __fdividef / __frcp_rn"),
    (re.compile(r"(?:div|rcp|sqrt|rsqrt)_(?:rn_)?(?:noftz_)?f64|dsqrt|ddiv|drcp"),
     "an FP64 divide, reciprocal or square root slow path: no fast spelling "
     "exists; compute it outside the function that carries the block"),
    (re.compile(r"sqrt_rn|rsqrt_rn"),
     "an IEEE sqrt slow path: use sqrtf with -use_fast_math semantics "
     "(__fsqrt_rn is the same helper) or rsqrtf"),
)
_CALLEE_RE = re.compile(r"`\(([^()]+)\)")


def _callee_of(text: str) -> Optional[str]:
    m = _CALLEE_RE.search(text)
    return m.group(1) if m else None


def _compiler_helper(callee: Optional[str]) -> bool:
    """Is ``callee`` one of ptxas's own helpers (``$__internal_0_$__cuda_sm20_div_s64``)? A user function named
    `fdiv` is no divide."""
    return bool(callee) and ("__internal" in callee or "__cuda_" in callee)


def _callee_hint(callee: Optional[str]) -> Optional[str]:
    if not _compiler_helper(callee):
        return None
    for rx, hint in _CALLEE_HINTS:
        if rx.search(callee):
            return hint
    return None


# The one call form the edit follows: a local subroutine whose return pc a MOV above the CALL bakes.
_CALL_FORM = "CALL.REL.NOINC"
# the spellings that bake a return pc (sass_sched.retaddr _DEF_REL_RE, kernelbox BAKED_RET_RE)
_BAKED_RET_RE = re.compile(r"^(?:MOV|IMAD\.MOV\.U32)\s+(R\d+),\s*(?:RZ,\s*RZ,\s*)?"
                           r"(0x[0-9a-fA-F]+|\d+)\s*;?\s*$")
#: a register operand: `CALL.REL.NOINC R8 0x50` adds the literal to a register (verify_barriers.call_target
#: reads it the same way), so its callee is unknown
_REG_OPERAND_RE = re.compile(r"\bU?R(?:Z|\d+)\b")
#: how far above a CALL its bake may sit (kernelbox BAKED_RET_SCAN_ROWS)
_BAKED_SCAN_ROWS = 64
#: the most rows one callee walk visits (a larger callee is not followed)
_CALLEE_WALK_CAP = 20000
#: transfers a callee walk cannot follow
_UNFOLLOWED_ROOTS = ("BRX", "BRXU", "JMX", "JMXU", "JMP", "RETU", "LONGJMP",
                     "JCAL")


@dataclass
class CallSite:
    """One CALL row read from the text. ``why`` is None for a CALL the edit can follow
    (docs/INLINE_SASS_CALLS.md §2); the return-address proof is asked separately."""
    row: int
    callee: Optional[str]
    entry: Optional[int] = None
    body: FrozenSet[int] = frozenset()
    rets: Tuple[int, ...] = ()
    bake: Optional[int] = None
    why: Optional[str] = None
    # a call to a system routine (vprintf, __assertfail): no callee rows, and ``bake`` is its LEPC
    syscall: bool = False
    # the row of the CALL its callee makes, where the walk stopped ("its callee calls again"), else None
    nested_call: Optional[int] = None
    # the row of the CALL whose callee holds it, when that alone keeps it from being followed, else None
    inside: Optional[int] = None


def _resolve_target(text: str, rows: FunctionRows) -> Optional[int]:
    """The row a label or hex literal of ``text`` names, or None (never raises)."""
    m = _LABEL_REF_RE.search(text)
    if m:
        idx = rows.labels.get(m.group(1))
        return idx if idx is not None and 0 <= idx < len(rows.texts) else None
    m = _HEX_TGT_RE.search(text.strip().rstrip(";").strip())
    if m:
        a = int(m.group(1), 16)
        for i, x in enumerate(rows.addrs):
            if x == a:
                return i
    return None


#: local_callee's answer for a CALL that may enter any row of the function
ANY_ROW = -1


def local_callee(rows: FunctionRows, i: int) -> Optional[int]:
    """The row the CALL at row ``i`` enters when its callee is in this function's rows: a CALL.REL to a label
    or an address of the function, guarded or not. ANY_ROW when the text does not say where it goes: a
    register-relative CALL.REL, or a register target that is not a system routine (EIATTR_SYSCALL_OFFSETS).
    None when the callee is outside the rows: an absolute label or address, a system routine, or a CALL.REL
    to a label or address the function does not hold."""
    _g, op, ops = _split_row(rows.texts[i])
    by_register = _REG_OPERAND_RE.search(" ".join(ops)) is not None
    if "REL" in _mods(op):
        return ANY_ROW if by_register else _resolve_target(rows.texts[i], rows)
    return ANY_ROW if by_register and rows.addrs[i] not in rows.syscall_pcs else None


def _walk_callee(rows: FunctionRows, entry: int, *, over_calls: bool = False
                 ) -> Tuple[FrozenSet[int], Tuple[int, ...], Optional[str], Optional[int]]:
    """``(body rows, RET rows, why, nested CALL row)`` of the callee at ``entry``; ``why`` names what the walk cannot
    follow, and the last is the row of the CALL the callee makes when that is where the walk stopped, else None.
    ``over_calls`` walks on from each CALL the callee makes to its return point instead, so the walk reaches every
    RET of the callee (_nesting_groups)."""
    n = len(rows.texts)
    body: Set[int] = set()
    rets: List[int] = []
    opens: List[int] = []       # the callee's WARPSYNC.COLLECTIVE rows
    ends: List[int] = []        # and its ENDCOLLECTIVE rows
    stack = [entry]
    while stack:
        k = stack.pop()
        if k in body:
            continue
        if not 0 <= k < n:
            return frozenset(body), tuple(rets), (
                "a path through its callee runs off the end of the function"), None
        body.add(k)
        if len(body) > _CALLEE_WALK_CAP:
            return frozenset(body), tuple(rets), "its callee is too large to walk", None
        t = rows.texts[k]
        _g, op, _o = _split_row(t)
        root = _root(op)
        if root.startswith("CALL") and not over_calls:
            return frozenset(body), tuple(rets), (
                f"its callee calls again (row {rows.origin(k)} {t!r}); a nested call is not followed"), k
        if root in _UNFOLLOWED_ROOTS or root.startswith("JCAL"):
            return frozenset(body), tuple(rets), (
                f"its callee holds a {root} at {rows.origin(k)}, a transfer the walk cannot follow"), None
        if root == "WARPSYNC" and ".COLLECTIVE" in op:
            # a collective region (ptxas's out-of-line form of a warp vote or shuffle it cannot prove converged):
            # the WARPSYNC goes on, or to its label when the warp has not converged (sass_sched.cfg's edges)
            tgt = _resolve_target(t, rows)
            if tgt is None:
                return frozenset(body), tuple(rets), (
                    f"its callee's WARPSYNC.COLLECTIVE at {rows.origin(k)} names no row"), None
            opens.append(k)
            stack += [tgt, k + 1]
        elif root == "ENDCOLLECTIVE":
            # it goes on, back to its region's WARPSYNC or on to that one's label: rows the WARPSYNC reaches
            ends.append(k)
            stack.append(k + 1)
        elif root == "RET":
            rets.append(k)
            if may_fall_through(t):
                stack.append(k + 1)
        elif root == "EXIT":
            if not may_fall_through(t):
                return frozenset(body), tuple(rets), (
                    f"a path through its callee ends at the EXIT at {rows.origin(k)} without returning"), None
            stack.append(k + 1)
        elif root in ("BRA", "BSSY"):
            tgt = _resolve_target(t, rows)
            if tgt is None:
                return frozenset(body), tuple(rets), (f"its callee's {root} at {rows.origin(k)} names no row"), None
            if root == "BSSY" or may_take(t):
                stack.append(tgt)
            if root == "BSSY" or may_fall_through(t):
                stack.append(k + 1)
        else:
            stack.append(k + 1)
    stray = next((k for k in sorted(ends) if not any(w < k for w in opens)), None)
    if stray is not None:
        return frozenset(body), tuple(rets), (
            f"its callee's ENDCOLLECTIVE at {rows.origin(stray)} closes no WARPSYNC.COLLECTIVE of the callee, so "
            "where it goes back to is unknown"), None
    if not rets:
        return frozenset(body), (), "its callee never returns", None
    return frozenset(body), tuple(sorted(rets)), None, None


# A call to a system routine (vprintf from a printf, __assertfail from an assert): ptxas lists its pc in
# EIATTR_SYSCALL_OFFSETS and, from sm_90a on, forms its return address with `LEPC R20, <the row after it>`,
# which kernelbox re-aims when rows move (sassedit.edits._retarget_lepc). regflow summarises the routine by
# its ABI (regflow.syscall), so the call is followed like a leaf subroutine with no rows of its own.
_SYSCALL_FORM = "CALL.ABS.NOINC"
_SYSCALL_RE = re.compile(r"^CALL\.ABS\.NOINC\s+R\d+\s*;?\s*$")
_LEPC_RE = re.compile(r"^LEPC\s+(R\d+)\s*(,\s*\S.*?)?\s*;?\s*$")
_RETURN_PAIR_RE = re.compile(r"\bR2[01]\b")
#: the register a system routine returns through (regflow.syscall.RETURN_PAIR)
_SYSCALL_RETURN = "R20"


def _syscall_why(rows: FunctionRows, i: int) -> Tuple[Optional[int], Optional[str]]:
    """``(LEPC row, None)`` for a system call the edit can follow, else ``(None, why)``: an unguarded
    ``CALL.ABS.NOINC Rn`` whose block forms its return address with ``LEPC R20`` naming the row after it,
    and nothing between them names R20 or R21."""
    t = rows.texts[i].strip()
    if _SYSCALL_RE.match(t) is None:
        return None, f"it is a guarded or unusual {_SYSCALL_FORM}: only an unguarded `{_SYSCALL_FORM} Rn` is one"
    if i + 1 >= len(rows.texts):
        return None, "it is the function's last row: it has no return point"
    landings = rows.label_rows()
    if i in landings:
        return None, "a branch lands on it, so its return address may come from another path"
    lo = max(0, i - _BAKED_SCAN_ROWS)
    j = next((k for k in range(i - 1, lo - 1, -1) if _LEPC_RE.match(rows.texts[k].strip())), None)
    if j is None:
        return None, f"no LEPC within {_BAKED_SCAN_ROWS} rows above it forms its return address"
    m = _LEPC_RE.match(rows.texts[j].strip())
    if m.group(1) != _SYSCALL_RETURN or not m.group(2):
        return None, (f"its return address comes from {rows.origin(j)} {rows.texts[j].strip()!r} and the rows "
                      "after it, ptxas's system-call form before sm_90a, which the edit cannot re-aim when rows "
                      f"move (it re-aims `LEPC {_SYSCALL_RETURN}, <return row>`, the form from sm_90a on)")
    if _split_row(rows.texts[j])[0] is not None or _resolve_target(rows.texts[j], rows) != i + 1:
        return None, (f"its LEPC {rows.origin(j)} {rows.texts[j].strip()!r} is guarded or does not name the "
                      "row after the CALL")
    for k in range(j + 1, i):
        _g, op, _o = _split_row(rows.texts[k])
        if k in landings or _root(op) in _REFUSED_ROOTS or _root(op) in ("BRA", "EXIT", "BSSY", "BSYNC") \
                or _RETURN_PAIR_RE.search(rows.texts[k]):
            return None, (f"row {rows.origin(k)} {rows.texts[k].strip()!r} sits between its LEPC "
                          f"{rows.origin(j)} and the CALL: a landing, a transfer, or a row naming R20 or R21")
    return j, None


def call_sites(rows: FunctionRows) -> List[CallSite]:
    """Every CALL row (one that can never call reads NOP) with what the text says about it."""
    n = len(rows.texts)
    out: List[CallSite] = []
    for i, t in enumerate(rows.texts):
        guard, op, _ops = _split_row(t)
        if not _root(op).startswith("CALL"):
            continue
        s = CallSite(row=i, callee=_callee_of(t))
        out.append(s)
        if op == _SYSCALL_FORM and rows.addrs[i] in rows.syscall_pcs:
            s.syscall = True
            s.bake, s.why = _syscall_why(rows, i)
            continue
        if op != _CALL_FORM:
            s.why = (f"it is a {op}: only a {_CALL_FORM} to a local subroutine "
                     "is followed (an absolute, uniform or register-target call's "
                     "callee and return are unknown)")
            continue
        if guard is not None:
            s.why = ("it is guarded (@%s): the return-address proof needs an "
                     "unguarded CALL" % guard)
            continue
        if _REG_OPERAND_RE.search(" ".join(_ops)):
            s.why = "its target is register-relative: the callee is unknown"
            continue
        s.entry = _resolve_target(t, rows)
        if s.entry is None:
            s.why = ("its target names no row of this function (a callee outside "
                     "the listing)")
            continue
        if i + 1 >= n:
            s.why = "it is the function's last row: it has no return point"
            continue
        s.body, s.rets, why, s.nested_call = _walk_callee(rows, s.entry)
        if why:
            s.why = why
            continue
        s.bake = _baked_row(rows, i)
        if s.bake is None:
            s.why = (f"no unguarded MOV within {_BAKED_SCAN_ROWS} rows above it bakes "
                     f"its return pc {rows.addrs[i + 1]:#x}, so a move of its return point cannot be re-baked")
    # a CALL inside a followed callee is followed by no one
    for s in out:
        if s.why is not None:
            continue
        outer = next((o for o in out if o is not s and s.row in o.body), None)
        if outer is not None:
            s.inside = outer.row
            s.why = (f"it sits inside the callee of the CALL at "
                     f"{rows.origin(outer.row)}")
    return out


def _baked_row(rows: FunctionRows, i: int) -> Optional[int]:
    """The unguarded MOV within _BAKED_SCAN_ROWS rows above the CALL at row ``i`` that bakes its return pc (the
    row after it), or None."""
    ret_pc = rows.addrs[i + 1]
    for j in range(i - 1, max(-1, i - 1 - _BAKED_SCAN_ROWS), -1):
        g, _op, _o = _split_row(rows.texts[j])
        m = _BAKED_RET_RE.match(rows.texts[j].strip())
        if g is None and m and int(m.group(2), 0) == ret_pc:
            return j
    return None


def _followed_bodies(sites: List[CallSite]) -> Set[int]:
    got: Set[int] = set()
    for s in sites:
        if s.why is None:
            got |= s.body
    return got


def _call_ur_kills(rows: FunctionRows) -> Dict[int, Optional[Set[int]]]:
    """``{CALL row: URs its callee may write}`` (None: every UR)."""
    out: Dict[int, Optional[Set[int]]] = {}
    for s in call_sites(rows):
        if s.why is not None or not s.body:
            out[s.row] = None
            continue
        urs: Set[int] = set()
        for k in s.body:
            _g, op, ops = _split_row(rows.texts[k])
            for n in _ur_defs(op, ops):
                # a wide result's low half may be all the text spells (UIMAD.WIDE UR4 writes UR4:UR5)
                urs.update(range(n, n + 4))
        out[s.row] = urs
    return out


def _blocker(rows: FunctionRows, i: int, root: str, reason: Optional[str] = None
             ) -> Dict[str, Any]:
    t = rows.texts[i]
    b: Dict[str, Any] = {"row": i, "pc": rows.addrs[i], "root": root, "text": t}
    if root.startswith("CALL"):
        callee = _callee_of(t)
        if callee:
            b["callee"] = callee
            why = _callee_hint(callee)
            if why:
                b["why"] = why
    if reason:
        b["reason"] = reason
    return b


def _called(rows: FunctionRows, c: CallSite) -> str:
    """What the CALL ``c`` calls, as far as its row says: the callee's label, a system routine, or, when the row
    names neither, the target the row gives (a register or an address). A local label (``.L_x_9``) is said to be a
    label, since it is no function's name."""
    if c.callee is not None:
        return f"the label {c.callee}" if c.callee.startswith(".") else c.callee
    if c.syscall:
        return "a system routine (a printf or an assert calls one)"
    return f"the target of {rows.texts[c.row].strip()!r}"


def _nesting_groups(rows: FunctionRows, sites: List[CallSite]
                    ) -> Tuple[Dict[int, Tuple[CallSite, ...]], Dict[int, int]]:
    """``(outer, follows)`` for the CALLs whose one reason is that their callee calls again. ``outer`` maps
    each such CALL's row to every CALL its callee makes, in row order. ``follows`` maps each row refused only
    because such a CALL is not followed to that CALL's row: each nested CALL for which where it sits is all that
    stops it being followed, with the RETs of its callee, and every RET of the outer callee, before or after any
    CALL it makes. A CALL with another reason as well is in neither, so its refusal keeps its own words: a row its
    callee walk cannot follow, no baked return pc, a place inside a callee, or a callee that calls its own label."""
    inside_a_callee: Set[int] = set().union(*(s.body for s in sites))
    outer: Dict[int, Tuple[CallSite, ...]] = {}
    follows: Dict[int, int] = {}
    for s in sites:
        if s.nested_call is None or s.row in inside_a_callee or _baked_row(rows, s.row) is None:
            continue
        body, rets, why, _none = _walk_callee(rows, s.entry, over_calls=True)
        nested = tuple(c for c in sites if c.row in body)
        if why is not None or (s.callee is not None and s.callee in {c.callee for c in nested}):
            continue
        outer[s.row] = nested
        for c in nested:
            for r in ((c.row, *c.rets) if c.inside is not None else ()):
                follows.setdefault(r, s.row)
        for r in rets:
            follows.setdefault(r, s.row)
    return outer, follows


def function_shape_blockers(rows: FunctionRows,
                            sites: Optional[List[CallSite]] = None
                            ) -> List[Dict[str, Any]]:
    """Every row the length-edit lanes refuse, in one pass, as ``{row, pc, root, text, callee?, why?,
    reason?, nested_pcs?, nested_callees?, follows?}``: ``why`` is the source-level way around a compiler helper,
    ``reason`` why a CALL or RET is not followed. A CALL that names no ptxas subroutine and whose callee calls a
    helper carries that helper's ``why``; a CALL to one of ptxas's subroutines carries only its own callee's, since
    what a person can change is the source that makes ptxas call that subroutine, not the helper inside it. When the
    callee calling again is a CALL's one reason (_nesting_groups) it also carries the pc of every CALL its callee
    makes and what those CALLs call (_called), and a row refused only because that CALL is not followed names the
    CALL's row in ``follows`` (shape_refusal_message groups them). Followed CALLs and their callees' RETs are no
    blockers."""
    sites = call_sites(rows) if sites is None else sites
    by_row = {s.row: s for s in sites}
    bodies = _followed_bodies(sites)
    outer, follows = _nesting_groups(rows, sites)
    out: List[Dict[str, Any]] = []
    jt_ok, jt_why = _jt.sites(rows)
    for i, t in enumerate(rows.texts):
        _g, op, _o = _split_row(t)
        root = _root(op)
        if root not in _REFUSED_ROOTS or i in jt_ok:
            continue
        reason = None
        if i in jt_why:
            reason = jt_why[i]
        if root.startswith("CALL"):
            s = by_row.get(i)
            if s is not None and s.why is None:
                continue                    # followed (docs/INLINE_SASS_CALLS.md)
            reason = s.why if s is not None else None
        elif root == "RET":
            if i in bodies:
                continue                    # the return of a followed callee
            if op.startswith("RET.ABS"):
                # an -rdc build makes every device function an ABI function of its own section, which its
                # callers enter through the calling convention (docs/INLINE_SASS_CALLS.md §7)
                reason = ("the function's own return to whoever called it: it is a device function compiled "
                          "as an ABI function of its own (an -rdc build), whose callers and calling convention "
                          "the matcher does not read. Build it whole-program (no -rdc), where ptxas compiles "
                          "a __noinline__ function as a local subroutine of each kernel that calls it, which "
                          "may hold a block")
            else:
                reason = ("a return no followed CALL reaches (the function returns "
                          "itself, or its callee's CALL is not followed)")
        blk = _blocker(rows, i, root, reason)
        if i in jt_why:
            blk["why"] = jt_why[i]
        s = by_row.get(i)
        if s is not None and s.nested_call is not None and not _compiler_helper(s.callee):
            hint = _callee_hint(_callee_of(rows.texts[s.nested_call]))
            if hint and "why" not in blk:
                blk["why"] = hint
        if i in outer:
            blk.update(nested_pcs=[rows.addrs[c.row] for c in outer[i]],
                       nested_callees=list(dict.fromkeys(_called(rows, c) for c in outer[i])))
        elif i in follows:
            blk["follows"] = follows[i]
        out.append(blk)
    out.extend(_callee_intrusions(rows, sites, bodies, jt_ok))
    return out


def _callee_touches_pred(rows: FunctionRows, unit: str) -> bool:
    """Does a followed callee name predicate ``unit``? Then the 'warn' policy for a loop-written predicate
    cannot stand: the callee may read the loop's exit value."""
    pat = re.compile(r"(?<![\w])!?%s(?![\w])" % re.escape(unit))
    for s in call_sites(rows):
        if s.why is None and any(pat.search(rows.texts[k]) for k in s.body):
            return True
    return False


def _callee_intrusions(rows: FunctionRows, sites: List[CallSite],
                       bodies: Set[int], jt_ok: Dict[int, Tuple[int, ...]]
                       ) -> List[Dict[str, Any]]:
    """Blockers for control entering a followed callee without its CALL (a branch or a jump-table case):
    its RET would return through a register no CALL baked, and liveness would not see that path."""
    out: List[Dict[str, Any]] = []
    own: Dict[int, FrozenSet[int]] = {}
    for s in sites:
        if s.why is None:
            for k in s.body:
                own.setdefault(k, s.body)
    for i, t in enumerate(rows.texts):
        _g, op, _o = _split_row(t)
        if _root(op) in ("CALL", "RET"):
            continue
        targets: List[int] = []
        if i in jt_ok:
            targets = list(jt_ok[i])
        elif _root(op) in ("BRA", "BSSY", "JMP"):
            tgt = _branch_target(t, rows)
            if tgt is not None:
                targets = [tgt]
        for tgt in targets:
            if tgt in own and i not in own[tgt]:
                out.append(_blocker(
                    rows, i, _root(op),
                    f"it lands on row {rows.origin(tgt)} inside a followed callee without going through "
                    "its CALL, so the callee's RET would return through a register the CALL never baked"))
                break
    return out


def blockers_with_sources(blockers: List[Dict[str, Any]], cubin: bytes,
                          function: str) -> List[Dict[str, Any]]:
    """``blockers`` with each row's source ``where`` from the cubin's line table, and the source lines of the
    nested CALLs (``nested_where_words``, one per mapped line); unmapped rows stay as is."""
    try:
        from ..ktime import where as _where
        got = _where.source_map(cubin, function, [b["pc"] for b in blockers]
                                + [pc for b in blockers for pc in b.get("nested_pcs", ())])
    except Exception:                                   # noqa: BLE001
        return blockers
    out = []
    for b in blockers:
        w = got.get(b["pc"])
        inner = list(dict.fromkeys(_where.words(got[pc]) for pc in b.get("nested_pcs", ()) if pc in got))
        extra = {} if w is None else {"where": w.record(), "where_words": _where.words(w)}
        if inner:
            extra["nested_where_words"] = inner
        out.append(dict(b, **extra) if extra else b)
    return out


#: the prefix ptxas gives a helper's label, `$__internal_0_$` in `$__internal_0_$__cuda_sm20_div_s64`
_INTERNAL_PREFIX_RE = re.compile(r"^\$__internal_\d+_\$")


def _count(n: int, noun: str) -> str:
    return f"{n} {noun}{'s' * (n != 1)}"


def _callee_kind(callee: Optional[str]) -> str:
    """What a CALL's label says its callee is: a ``"subroutine"`` of ptxas's own, a ``"function"`` (any other
    function's label), or ``"unnamed"`` when the CALL gives an address or a local label (``.L_x_9``)."""
    if _compiler_helper(callee):
        return "subroutine"
    return "unnamed" if callee is None or callee.startswith(".") else "function"


def _nesting_key(b: Dict[str, Any]) -> Tuple[Tuple[str, ...], str]:
    """The line of shape_refusal_message an outer CALL's blocker goes on: what its callee calls, whatever the order
    of those calls, and what its own callee is (_callee_kind)."""
    return tuple(sorted(b["nested_callees"])), _callee_kind(b.get("callee"))


def _listed(words: List[str]) -> str:
    """``a``, ``a and b``, ``a, b and c``."""
    return words[0] if len(words) == 1 else f"{', '.join(words[:-1])} and {words[-1]}"


def _function_name(function: str, label: str) -> str:
    """``label`` without the prefix ptxas gives it: ``$__internal_0_$`` before a helper's name, or ``$<function>$``
    before the name of a function that ``function`` calls."""
    return _INTERNAL_PREFIX_RE.sub("", label.removeprefix(f"${function}$"))


def _nested_call_words(function: str, nested: Tuple[str, ...], kind: str, calls: List[Dict[str, Any]],
                       follow: List[Dict[str, Any]]) -> str:
    """One refusal line for ``calls``, CALLs of ``function`` to callees of one ``kind`` (_callee_kind), whose one
    reason is that their callees call ``nested``: the rows ``follow`` that follow from them, the nested
    CALLs' source lines, and the ways around them. A function can be inlined, and a ptxas helper it calls has a hint
    for not calling it. One of ptxas's subroutines cannot be inlined, and the helpers it calls are its own, so the
    way around it is its own hint. An unnamed callee may be either, so its line gives its address or label and the
    hints of the helpers it calls, and does not say to inline it."""
    callees = list(dict.fromkeys(b.get("callee") or b["text"].strip().rstrip(";").split()[-1] for b in calls))
    sources = list(dict.fromkeys(w for b in calls for w in b.get("nested_where_words", ())))
    rets = sum(1 for b in follow if b["root"] == "RET")
    inner = len(follow) - rets
    names = [_function_name(function, n) for n in nested]
    one = len(callees) == 1
    if kind == "unnamed":   # an address and a local label can name one place, so these are listed, never counted
        places = [f"the {'label' if c.startswith('.') else 'address'} {c}" for c in callees]
        what = f"code ({_listed(places)})"
    else:
        what = _count(len(callees), kind)
    words = (f"{_count(len(calls), 'CALL')} to {what} that call{'s' * (one or kind == 'unnamed')} {_listed(names)}"
             + (f" at {', '.join(sources)}" if sources else "")
             + ": a callee that calls again is not followed yet (#4729)")
    after = " and ".join(_count(n, noun) for n, noun in ((inner, "inner CALL"), (rets, "RET")) if n)
    if after:
        words += f", and the {after} follow{'s' * (len(follow) == 1)} from {'them' if len(calls) > 1 else 'it'}"
    if kind != "function":
        hinted = [c for c in (callees if kind == "subroutine" else nested) if _callee_hint(c)]
        return words + "".join(f"; {_function_name(function, c)} is {_callee_hint(c)}" for c in hinted)
    helpers = [name for name, label in zip(names, nested) if _compiler_helper(label)]
    hints = list(dict.fromkeys(h for h in map(_callee_hint, nested) if h))
    several = not one or len(names) > 1 or any(len(b["nested_pcs"]) > 1 for b in calls)
    routes = [f"write {_listed([_function_name(function, c) for c in callees])} __forceinline__, so "
              f"{'its' if one else 'their'} call{'s' * several} to {_listed(names)} "
              f"move{'s' * (not several)} into the code that calls {'it' if one else 'them'}"]
    if helpers:
        routes.append(f"keep ptxas from calling the helper{'s' * (len(helpers) > 1)} {_listed(helpers)} inside "
                      f"{'it' if one else 'them'}" + (f" ({'; '.join(hints)})" if hints else ""))
    return words + "; " + ", or ".join(routes)


def shape_refusal_message(function: str, blockers: List[Dict[str, Any]],
                          *, limit: int = 6) -> str:
    """The one-pass refusal words for a function with blockers: one line per group of CALLs whose one reason is
    that their callees call the same callees, kept apart by what those CALLs' own callees are (_callee_kind)
    and counting the rows that follow from them, then up to ``limit`` other rows."""
    outer = {b["row"]: b for b in blockers if b.get("nested_callees")}
    groups: Dict[Tuple[Tuple[str, ...], str], Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]] = {}
    for b in outer.values():
        groups.setdefault(_nesting_key(b), ([], []))[0].append(b)
    rest = []
    for b in blockers:
        if b.get("follows") in outer:
            groups[_nesting_key(outer[b["follows"]])][1].append(b)
        elif b["row"] not in outer:
            rest.append(b)
    lines = [_nested_call_words(function, nested, kind, calls, follow)
             for (nested, kind), (calls, follow) in groups.items()]
    for b in rest[:limit]:
        what = (f"CALL to {b['callee']}" if b.get("callee") else f"{b['root']}")
        src = f" at {b['where_words']}" if b.get("where_words") else ""
        reason = f": {b['reason']}" if b.get("reason") else ""
        why = f" ({b['why']})" if b.get("why") else ""
        lines.append(f"row {b['pc']:#x} {b['text']!r}: {what}{src}{reason}{why}")
    more = len(rest) - limit
    return (f"function {function}: {len(blockers)} row(s) the length-edit lanes "
            "refuse (indirect jumps the tool cannot prove, and calls or returns "
            "the edit cannot follow or that touch the marker loop): "
            + "; ".join(lines)
            + (f"; and {more} more" if more > 0 else "")
            + ". A leaf, unguarded CALL.REL.NOINC to a local subroutine "
              "whose return pc is proven (a divide or square-root slow path) and a BRX jump table with a "
              "compiler target list (a switch) elsewhere in the function do not block a block; only the "
              "rows listed or counted here do. The fix: change the code each row comes from so ptxas emits "
              "none of them, or keep the block out of their reach as each row's reason says. A block may also sit in a "
              "__noinline__ function, which a whole-program build compiles as a local subroutine of the "
              "kernel, past its entry row and above its RET. A CALL or RET left in the function still limits sb_scope "
              "block: the scheduler cannot vouch the compiler's spacing across CALL/RET edges and may "
              "refuse (REFUSED_SCHED) on ptxas's own rows; sb_scope program+stalls re-stalls those rows")


def _refuse_function_shape(rows: FunctionRows,
                           blockers: Optional[List[Dict[str, Any]]] = None) -> None:
    blockers = function_shape_blockers(rows) if blockers is None else blockers
    if blockers:
        blockers = sorted(blockers, key=lambda b: b["row"])
        raise InlineSassError(
            "refused_function_shape",
            shape_refusal_message(rows.name, blockers),
            detail={"function": rows.name, "row": blockers[0]["row"],
                    "root": blockers[0]["root"], "blockers": blockers})


def _collective_region(rows: FunctionRows, body: FrozenSet[int], w: int) -> Set[int]:
    """The rows of ``body`` that the collective region the WARPSYNC.COLLECTIVE at ``w`` opens runs: what a
    path from the row after it reaches before an ENDCOLLECTIVE (its label is where the warp goes when it
    has not converged, wherever ptxas lays that out, not where the region ends)."""
    region: Set[int] = set()
    stack = [w + 1]
    while stack:
        k = stack.pop()
        if k in region or k not in body:
            continue
        region.add(k)
        t = rows.texts[k]
        _g, op, _o = _split_row(t)
        root = _root(op)
        if root == "ENDCOLLECTIVE" or (root in ("RET", "EXIT") and not may_fall_through(t)):
            continue
        if root in ("BRA", "BSSY") or (root == "WARPSYNC" and ".COLLECTIVE" in op):
            # a BSSY's target is where its BSYNC resumes the warp (the callee walk's edge too)
            tgt = _resolve_target(t, rows)
            if tgt is not None and (root != "BRA" or may_take(t)):
                stack.append(tgt)
            if root != "BRA" or may_fall_through(t):
                stack.append(k + 1)
            continue
        stack.append(k + 1)
    return region


def _collective_holding(rows: FunctionRows, body: FrozenSet[int], lo: int, hi: int) -> Optional[int]:
    """The WARPSYNC.COLLECTIVE row of ``body`` whose region holds a row of ``lo``..``hi``, else None."""
    for w in sorted(body):
        _g, op, _o = _split_row(rows.texts[w])
        if _root(op) == "WARPSYNC" and ".COLLECTIVE" in op:
            if any(lo <= k <= hi for k in _collective_region(rows, body, w)):
                return w
    return None


def call_region_blockers(rows: FunctionRows, sites: List[CallSite],
                         regions: Sequence[Tuple[int, int]]) -> List[Dict[str, Any]]:
    """Followed CALLs that touch a marker loop, one blocker per CALL (docs/INLINE_SASS_CALLS.md §2, §4, §7): the
    CALL inside a region, a region its callee only partly holds, or one holding the callee's entry or a RET, a
    return point the patch replaces, or a region between the CALL and the row that bakes its return pc. A region
    wholly inside a callee, past its entry and above its RETs, is a block of that callee (a __noinline__
    function's), patched once for all its CALLs (§7)."""
    out: List[Dict[str, Any]] = []
    for s in sites:
        if s.why is not None:
            continue
        reasons: List[str] = []
        for lo, hi in regions:
            span = f"{rows.origin(lo)}..{rows.origin(hi)}"
            loop = range(lo, hi + 1)
            if lo <= s.row <= hi:
                reasons.append(f"it is inside the marker loop {span}")
            elif any(k in s.body for k in loop):
                others = sorted({o.entry for o in sites if o.why is None and o.entry != s.entry
                                 and any(k in o.body for k in loop)})
                region = _collective_holding(rows, s.body, lo, hi)
                if not all(k in s.body for k in loop):
                    reasons.append(f"its callee's rows overlap the marker loop {span}, which runs past the callee")
                elif s.entry in loop:
                    reasons.append(f"the marker loop {span} holds its callee's entry {rows.origin(s.entry)}, the row "
                                   "the CALL lands on, which the patch replaces")
                elif any(r in loop for r in s.rets):
                    reasons.append(f"the marker loop {span} holds a RET of its callee, which the patch replaces")
                elif others:
                    # one callee's rows fall into another's entry: the walks would read one callee's CALLs only
                    reasons.append(f"the marker loop {span} lies in the rows of another callee too (entry "
                                   f"{rows.origin(others[0])}), so which CALLs enter it is not one callee's")
                elif region is not None:
                    reasons.append(f"the marker loop {span} lies in the collective region the WARPSYNC.COLLECTIVE at "
                                   f"{rows.origin(region)} opens, which the warp runs again for its other lanes")
            elif lo <= s.row + 1 <= hi:
                reasons.append(
                    f"it returns into the marker loop {span} (its return point "
                    f"{rows.origin(s.row + 1)} is a row the patch replaces)")
            elif s.bake is not None and s.bake <= hi < s.row:
                where = ("holds" if lo <= s.bake else "sits between")
                reasons.append(
                    f"the marker loop {span} {where} the row that bakes its "
                    f"return pc ({rows.origin(s.bake)} {rows.texts[s.bake]!r})"
                    + (" and the CALL, where the return address is live"
                       if where == "sits between" else
                       ", which the patch would delete"))
        if reasons:
            out.append(_blocker(rows, s.row, "CALL", "; ".join(reasons)))
    return out
