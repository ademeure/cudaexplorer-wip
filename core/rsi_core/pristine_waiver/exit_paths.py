"""Exit-only paths and ktime counted exit sites for lane-exchange safety.

Pure, standard library only.
"""
from __future__ import annotations

from typing import Dict, FrozenSet, Optional

from ..sass_text import may_fall_through, may_skip
from .cfg import _preds, _reaches_top, _succ_of
from .model import Program, _once, _roots, _rows_rw, _target_row
from .tokens import (
    _CONTROL_ROOTS,
    _FALL_ENDS,
    _GUARD_PREFIX,
    _MEETS_OTHERS,
    _SITE_BRANCH,
    _SITE_REMOVE,
    _SITE_VOTE,
    _ends,
    guard_text,
)


def _exit_only(prog: Program) -> FrozenSet[int]:
    """The rows from which every path ends at an unguarded EXIT, through inserted rows only, none
    of which meets other threads (``_MEETS_OTHERS``). A least fixed point over the edited
    successors, a BSYNC's edges to every BSSY target of its barrier included, so a loop never
    joins, and a row that may go anywhere (an unknown transfer) never does."""
    succ = _succ_of(prog)
    roots = _roots(prog)
    n = len(roots)
    end = [_ends(t) for t in prog.texts]
    left = [len(succ[k]) if (prog.pcs[k] is None and succ[k] and not end[k]
                             and roots[k] not in _MEETS_OTHERS) else -1
            for k in range(n)]
    out = {k for k in range(n) if end[k]}
    todo = list(out)
    pred = _preds(prog)
    while todo:
        for p in pred[todo.pop()]:
            if left[p] > 0:
                left[p] -= 1
                if left[p] == 0:
                    out.add(p)
                    todo.append(p)
    return frozenset(out)


def _falls_to_exit(prog: Program, pristine: Program, a: int) -> bool:
    """Row ``a`` is a kept row, or the last of a straight run of inserted rows (no control row
    before ``a``, no landing) below one, and that kept row falls through in the original onto an
    unguarded EXIT the edit keeps: every lane reaching ``a`` came that way."""
    pred = _preds(prog)
    roots = _roots(prog)
    r = a
    while prog.pcs[r] is None:
        if pred[r] != [r - 1] or (r != a and roots[r] in _CONTROL_ROOTS):
            return False
        r -= 1
    pp = pristine.row_of(prog.pcs[r])
    if pp is None or pp + 1 >= len(pristine.texts):
        return False
    pt = pristine.texts[pp]
    if _roots(pristine)[pp] in _FALL_ENDS and not may_fall_through(pt):
        return False
    return (_ends(pristine.texts[pp + 1])
            and prog.row_of(pristine.pcs[pp + 1]) is not None)


def _exit_entries_kept(prog: Program, pristine: Program, X: FrozenSet[int],
                       sites: Dict[int, int]) -> bool:
    """Every edge onto an exit path from outside it carries only lanes the original ends at
    once: a counted site's taken branch (``_counted_sites``), an edge of the original between
    two kept rows (onto a kept unguarded EXIT), or a fall-through from a straight run of
    inserted rows below a kept row whose fall-through in the original is an unguarded EXIT."""
    if 0 in X:
        return False            # (the launch itself lands on it)
    pred = _preds(prog)
    psucc = _succ_of(pristine)
    for x in sorted(X):
        for a in pred[x]:
            if a in X or sites.get(a) == x:
                continue
            if prog.pcs[a] is not None and prog.pcs[x] is not None:
                pa, px = pristine.row_of(prog.pcs[a]), pristine.row_of(prog.pcs[x])
                if pa is None or px is None or px not in (psucc[pa] or ()):
                    return False
                continue
            if x != a + 1 or not _falls_to_exit(prog, pristine, a):
                return False
    return True


def _site_rows(prog: Program, a: int, upk: str, g: str) -> Optional[tuple]:
    """(ballot row, removal row, URt, URr, UPk) of the counted site whose branch is row ``a``
    (``_counted_sites``), or None when the rows above it are not one."""
    texts, pcs, pred, rw = prog.texts, prog.pcs, _preds(prog), _rows_rw(prog)
    roots = _roots(prog)
    gpred = g.lstrip("!")
    u = v = None
    urt = urr = None
    r = a
    while True:
        if pcs[r] is not None or pred[r] != [r - 1]:
            return None
        if r != a and roots[r] in _CONTROL_ROOTS:
            return None
        w = rw[r][1] if r != a else frozenset()
        if gpred != "PT" and gpred in w and r != a:
            return None
        if u is None:
            m = _SITE_REMOVE.match(texts[r] or "")
            # (a ballot into the remaining lanes' register would overwrite them)
            if m is not None and m.group(1) == upk and m.group(2) == m.group(3) \
                    and m.group(4) != m.group(2):
                u, urr, urt = r, m.group(2), m.group(4)
            elif upk in w:
                return None
        else:
            m = _SITE_VOTE.match(texts[r] or "")
            if m is not None and m.group(1) == urt:
                if m.group(2) != g:
                    return None
                v = r
                break
            if w & {urt, urr, upk}:
                return None
        r -= 1
        if r < 0:
            return None
    return v, u, urt, urr, upk


def _counted_sites(prog: Program) -> Dict[int, int]:
    """{branch row: its target} of ktime's counted exit sites whose branch carries only lanes the
    next row, a kept EXIT, ends. A site is the ballot ``VOTEU.ANY URt, UPT, g`` of the lanes the
    EXIT's guard g ends, the removal ``ULOP3.LUT UPk, URr, URr, URt, URZ, 0x30, !UPT`` (URr &=
    ~URt, UPk = URr != 0), then ``BRA.U !UPk`` with the EXIT next: straight inserted rows, no
    landing among them, none but the site's own writing g, URt, URr or UPk out of turn.

    URr holds every live lane but those between a ballot that named them and their EXIT, however
    the warp's diverged groups interleave, when one ``VOTEU.ANY URr, UPT, PT`` sets it on the
    straight entry path (every launched lane is active and it runs once) and every other write
    of URr, URt or UPk is a site's, or lies on that entry path before it, or runs only after
    some site branched. A removal that reads another group's ballot removes lanes that group's
    EXIT ends; a ballot overwritten before its removal leaves more lanes in URr. So UPk false
    says URr was empty, every live lane was leaving, and the branching group's lanes all have g,
    because only its own ballot names them. Once URr is empty it stays so, and every live lane is
    leaving whatever a later row writes, so a row reached only through a taken branch may write
    them. Empty when any of this fails."""
    texts, pcs, n = prog.texts, prog.pcs, len(prog.texts)
    roots = _roots(prog)
    pred, succ, rw = _preds(prog), _succ_of(prog), _rows_rw(prog)
    found: Dict[int, tuple] = {}
    for a, t in enumerate(texts):
        m = _SITE_BRANCH.match(t or "")
        if m is None or pcs[a] is not None or a + 1 >= n or pcs[a + 1] is None:
            continue
        e = texts[a + 1] or ""
        x = _target_row(prog, a)
        g = guard_text(e)
        # The ballot covers the guard alone. An extra condition on EXIT could
        # keep a lane alive after the site removed it from the live set.
        if roots[a + 1] != "EXIT" or x is None or may_skip(_GUARD_PREFIX.sub("", e) if g else e):
            continue
        if g is not None and "UP" in g:
            # another group may rewrite a warp-wide guard between the ballot and the EXIT, and
            # the lanes it names would then stay: only a lane's own predicate holds
            continue
        site = _site_rows(prog, a, m.group(1), g[1:] if g else "PT")
        if site is not None:
            found[a] = (x,) + site
    if not found:
        return {}
    # the entry path: straight rows from row 0, no control row, no landing, up to the URr ballot
    regs = {s[4] for s in found.values()}
    if len(regs) != 1:
        return {}
    urr = next(iter(regs))
    v0 = None
    for k in range(n):
        if pred[k] != ([k - 1] if k else []) or roots[k] in _CONTROL_ROOTS:
            break
        m = _SITE_VOTE.match(texts[k] or "")
        if m is not None and m.group(1) == urr and m.group(2) == "PT":
            v0 = k
            break
    if v0 is None:
        return {}
    # the rows any run reaches before some site branched: from row 0 without a taken site edge
    before, todo = set(), [0]
    while todo:
        k = todo.pop()
        if k in before:
            continue
        before.add(k)
        if succ[k] is None:
            before = set(range(n))
            break
        todo.extend(y for y in succ[k] if found.get(k, (None,))[0] != y)
    own = {r for s in found.values() for r in s[1:3]}
    watched = {urr} | {s[3] for s in found.values()} | {s[5] for s in found.values()}
    for k, (_r, w) in enumerate(rw):
        if w & watched and k > v0 and k in before and k not in own:
            return {}
    return {a: s[0] for a, s in found.items()}


def _exit_paths(prog: Program, pristine: Program) -> FrozenSet[int]:
    """The inserted control rows that change no lane's path among the original's rows, so no lane
    a kept lane exchange reads: the rows of the exit paths (``_exit_only``) and the counted sites'
    branches (``_counted_sites``), when every edge onto an exit path carries only lanes the
    original ends at once (``_exit_entries_kept``). Empty otherwise.

    A lane on an exit path runs no row of the original but an unguarded EXIT, runs no row that
    meets other threads, and leaves after finitely many rows, where the original ended it at
    once. A kept vote, shuffle, match, reduction or ELECT reads the lanes that run it together,
    and those never include it; a kept WARPSYNC or BSYNC waits for it to leave, as for a lane
    that left; a CTA barrier never counts it, in the edit or the original. A kept shuffle that
    reads such a lane's register reads an inactive lane, which PTX leaves undefined, as it does
    a lane that left."""
    if _once(prog, "_reaches_top", lambda: _reaches_top(prog)):
        return frozenset()      # (a row that may go anywhere may land on an exit path)
    X = _once(prog, "_exit_only", lambda: _exit_only(prog))
    # a site whose branch leads anywhere but an exit path is a moved branch like any other
    sites = {a: x for a, x in _once(prog, "_counted_sites", lambda: _counted_sites(prog)).items()
             if x in X}
    if not _exit_entries_kept(prog, pristine, X, sites):
        return frozenset()
    return X | frozenset(sites)
