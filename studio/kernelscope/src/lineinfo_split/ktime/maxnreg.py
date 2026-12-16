"""ktime's setmaxnreg model: the R ceiling a warp has at each row.

``USETMAXREG`` is PTX ``setmaxnreg``: a warp-specialised kernel's producer warpgroup
gives registers back (``.dec``) and consumers take them (``.inc``). A row naming a register
above the warp's new count faults (gemm_wgmma_p on H100: 32 clock reads on R152..R165 after
``DEALLOC.CTAPOOL 0x28``), so the planner must know each row's count.

Only two forms exist across 55,000 corpus kernels, never guarded; anything else refuses:

* ``USETMAXREG.DEALLOC.CTAPOOL <imm>`` (``.dec``): the warp keeps ``imm`` registers.
* ``USETMAXREG.TRY_ALLOC.CTAPOOL UPn, <imm>`` (``.inc``): tries to raise to ``imm``, UPn =
  success; ptxas loops on it (``BRA.U !UPn`` on Blackwell, PLOP3 + ``@!Pm BRA`` on Hopper).

``imm`` counts registers per thread (24..256, multiple of 8); usable are R0..R(imm-3), the top
two reserved like a declared count's, the conservative side.

The ceiling is a forward dataflow over the CFG: none at entry (the declaration bounds it);
DEALLOC and TRY_ALLOC lower it to min(ceiling, imm) (an INC may fail); only the success edge
of the two exact retry idioms, in the TRY_ALLOC's own block, raises it to imm; joins take the
min; callee roots and unreached blocks start at the lowest count. A USETMAXREG row's own
ceiling is the one after it, so inserts on either side see the lower count. Liveness then
holds every row to the SASS editor's own answer too where it is lower (``editor``), which can
give a row before any USETMAXREG a ceiling.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from .model import KtimeError, row_ref, rows_ref
from .regcount import REG_MAX

__all__ = ["Ceilings", "MaxnregSite", "NO_CEILING", "RESERVED_TOP",
           "parse_site", "ceilings", "editor_refusal", "retry_loop_stamp_rule"]

NO_CEILING: Optional[int] = None

# Registers at the top of a count a warp may not use.
RESERVED_TOP = 2

# PTX setmaxnreg: 24..256, a multiple of 8.
_COUNT_MIN, _COUNT_MAX, _COUNT_STEP = 24, 256, 8

_GUARD = r"(?P<guard>@!?U?P(?:[0-6]|T)\s+)?"
_SITE_RE = re.compile(
    _GUARD + r"USETMAXREG\.(?P<op>DEALLOC|TRY_ALLOC)\.CTAPOOL\s+"
    r"(?:(?P<up>UP[0-6])\s*,\s*)?(?P<n>0x[0-9a-fA-F]+)\s*;?\s*$")
# The two retry idioms ptxas writes after a TRY_ALLOC.
_BRA_U_RE = re.compile(
    r"BRA\.U\s+(?P<neg>!?)(?P<p>UP[0-6])\s*,\s*\S+\s*;?\s*$")
_PLOP_COPY_RE = re.compile(
    r"PLOP3\.LUT\s+(?P<d>P[0-6])\s*,\s*PT\s*,\s*PT\s*,\s*PT\s*,\s*"
    r"(?P<s>UP[0-6])\s*,\s*0x80\s*,\s*0x0\s*;?\s*$")
_BRA_GUARD_RE = re.compile(
    r"@(?P<neg>!?)(?P<p>P[0-6])\s+BRA\s+\S+\s*;?\s*$")


@dataclass(frozen=True)
class MaxnregSite:
    """One USETMAXREG row: ``op`` DEALLOC or TRY_ALLOC, ``count`` per thread, ``up`` the
    TRY_ALLOC's success predicate."""
    row: int
    op: str
    count: int
    up: Optional[str]
    guarded: bool
    text: str

    def spelling(self) -> str:
        return f"USETMAXREG.{self.op} at {row_ref(self.row)}"


def parse_site(text: str, row: int, function: str = "kernel") -> MaxnregSite:
    """The USETMAXREG at ``row``, or the refusal that names its form."""
    t = text.split(";")[0].strip()
    m = _SITE_RE.fullmatch(t)
    why = None
    if m is None:
        why = "a form ktime does not model"
    else:
        n = int(m.group("n"), 16)
        if (m.group("op") == "TRY_ALLOC") != (m.group("up") is not None):
            why = ("a DEALLOC with a predicate or a TRY_ALLOC without one")
        elif not (_COUNT_MIN <= n <= _COUNT_MAX and n % _COUNT_STEP == 0):
            why = (f"a count of {n} registers, outside PTX setmaxnreg's "
                   f"{_COUNT_MIN}..{_COUNT_MAX} in steps of {_COUNT_STEP}")
    if why is not None:
        raise KtimeError(
            "ktime_liveness_poisoned",
            f"{function}: {row_ref(row)} ({t!r}) is a USETMAXREG "
            f"(setmaxnreg) row in {why}. ktime models only "
            "'USETMAXREG.DEALLOC.CTAPOOL <imm>' and "
            "'USETMAXREG.TRY_ALLOC.CTAPOOL UPn, <imm>', so it cannot tell "
            "which registers a warp may use after this row, and it refuses "
            "rather than guess. Fix: time a build whose setmaxnreg counts "
            "are immediates (or report the form to the ktime owner)",
            {"reason": "setmaxnreg", "rows": [int(row)], "text": t})
    return MaxnregSite(row=int(row), op=m.group("op"), count=n,
                       up=m.group("up"), guarded=bool(m.group("guard")),
                       text=t)


def _strip(t: str) -> str:
    return t.split(";")[0].strip()


def _success_branch(texts: Sequence[str], site: MaxnregSite,
                    end: int) -> Optional[Tuple[int, str]]:
    """``(branch row, raw edge kind of the success path)`` when the rows after an unguarded
    TRY_ALLOC are a retry idiom ending its block; None otherwise (the ceiling stays the min)."""
    if site.op != "TRY_ALLOC" or site.guarded:
        return None
    k = site.row
    if k + 1 < end:
        m = _BRA_U_RE.fullmatch(_strip(texts[k + 1]))
        if m and m.group("p") == site.up and k + 2 == end:
            # BRA.U !UPn: taken on failure, the fall-through succeeded.
            return k + 1, ("brft" if m.group("neg") else "br")
    if k + 2 < end:
        c = _PLOP_COPY_RE.fullmatch(_strip(texts[k + 1]))
        b = _BRA_GUARD_RE.fullmatch(_strip(texts[k + 2]))
        if (c and b and c.group("s") == site.up
                and b.group("p") == c.group("d") and k + 3 == end):
            return k + 2, ("brft" if b.group("neg") else "br")
    return None


@dataclass
class Ceilings:
    """The setmaxnreg ceiling at every row: ``row_cap[i]`` is None only where no USETMAXREG can
    have run on a path from the entry and, from ``ceilings(editor=True)``, the SASS editor's
    check holds the row to no count below the highest one the kernel can declare or set.
    ``exit_cap`` is the lowest ceiling at any EXIT: the store block reads every R home there,
    so an R home must sit under it."""
    row_cap: Tuple[Optional[int], ...]
    sites: Tuple[MaxnregSite, ...]
    exit_cap: Optional[int]
    exit_row: Optional[int]  # an EXIT row that has exit_cap
    raised: Tuple[int, ...]  # TRY_ALLOC rows whose success raises
    # why the SASS editor's own walk lowered some rows (ceilings(editor=True)), else None, and
    # those rows
    editor_note: Optional[str] = None
    editor_rows: frozenset = frozenset()

    @property
    def active(self) -> bool:
        return bool(self.sites)

    def declaration_cap(self, regcount: int) -> Optional[int]:
        """The largest declaration a shard cubin may take: at most the lowest TRY_ALLOC count
        (above it the INC would decrease), never below the kernel's own. None without one."""
        counts = [s.count for s in self.sites if s.op == "TRY_ALLOC"]
        return max(int(regcount), min(counts)) if counts else None

    @staticmethod
    def r_top(cap: Optional[int]) -> Optional[int]:
        """The highest usable R index under ``cap`` registers."""
        return None if cap is None else cap - 1 - RESERVED_TOP

    def bits_over(self, cap: Optional[int], r_base: int, r_size: int) -> int:
        """R-unit bits at and above the first index ``cap`` forbids."""
        top = self.r_top(cap)
        if top is None or top + 1 >= r_size:
            return 0
        lo = max(0, top + 1)
        return ((1 << (r_size - lo)) - 1) << (r_base + lo)

    def cause(self, cap: int) -> MaxnregSite:
        """A site that lowers the ceiling to ``cap`` (the first such)."""
        for s in self.sites:
            if s.count == cap:
                return s
        return min(self.sites, key=lambda s: s.count)

    def capped_spans(self, cap: int) -> List[Tuple[int, int]]:
        """Maximal runs of rows whose ceiling is ``cap`` or lower."""
        spans: List[Tuple[int, int]] = []
        for i, c in enumerate(self.row_cap):
            if c is not None and c <= cap:
                if spans and spans[-1][1] == i - 1:
                    spans[-1] = (spans[-1][0], i)
                else:
                    spans.append((i, i))
        return spans

    def note(self, rows: Iterable[int] = ()) -> Optional[str]:
        """Why the ceiling bounds a home over ``rows`` (or the exit); None when none applies."""
        rows = [r for r in rows if 0 <= r < len(self.row_cap) and self.row_cap[r] is not None]
        if self.exit_cap is not None:
            rows.append(self.exit_row)
        if not rows:
            return None
        cap = min(self.row_cap[r] for r in rows)
        site = self.cause(cap)
        spans = self.capped_spans(cap)
        where = ", ".join(rows_ref(a, b) for a, b in spans[:4]) + (
            " ..." if len(spans) > 4 else "")
        tail = (f"; the exit block reads every R home at EXIT "
                f"{row_ref(self.exit_row)}, under it"
                if self.exit_cap == cap and self.exit_row is not None else "")
        # the editor's reason only where its walk set this cap on a row asked about
        if any(r in self.editor_rows and self.row_cap[r] == cap for r in rows):
            tail += f"; {self.editor_note}"
        return (f"the setmaxnreg ceiling ({cap} registers per thread, "
                f"R0..R{self.r_top(cap)}) on {where} "
                f"({site.spelling()}: '{site.text}'{tail})")


def _empty(n: int) -> Ceilings:
    return Ceilings(row_cap=(None,) * n, sites=(), exit_cap=None,
                    exit_row=None, raised=())


def ceilings(texts: Sequence[str], cfg, *,
             exit_rows: Sequence[int] = (),
             function: str = "kernel",
             editor: bool = False,
             declared: Optional[int] = None) -> Ceilings:
    """The ceiling at every row of one function, over ``cfg`` (a ``sass_sched.cfg`` CFG). A
    forward fixpoint of falling values, so it settles; the retry idiom's success value is per
    edge, which ``run_dataflow``'s join cannot see. Without USETMAXREG: one substring scan.

    ``editor``: every row is also held to what the SASS editor's register-budget check holds it
    to, on either path (``kerneltools.sassedit.setmaxreg_row_ceilings``, read through
    ``inline_sass.patch``), wherever that is lower. Where that check refuses an edit that
    changes none of the kernel's rows, which ktime's edits all keep, ktime refuses at plan time
    in the check's words. On path 1, where it does not follow the control flow (for example at
    a BRX, a JMX or a WARPSYNC.COLLECTIVE), it holds every row to the smallest allocation any
    warp holds, so a register this walk allows there would be refused at apply. ``declared``:
    the kernel's declared count, at which that refusal is worded (``editor_refusal``)."""
    n = len(texts)
    hits = [i for i, t in enumerate(texts) if "USETMAXREG" in t]
    if not hits:
        return _empty(n)
    sites = {i: parse_site(texts[i], i, function) for i in hits}
    lowest = min(s.count for s in sites.values())
    blocks = cfg.blocks
    nb = len(blocks)
    entry = cfg.block_of[0]
    # A USETMAXREG the entry cannot reach sits in a CALL.REL callee: a caller's live value would
    # cross its ceiling on rows the lifetime query never visits. ptxas inlines setmaxnreg into
    # the kernel body; refuse the rest.
    seen = {entry}
    stack = [entry]
    while stack:
        for t, _k in cfg.succ.get(stack.pop(), ()):
            if t not in seen:
                seen.add(t)
                stack.append(t)
    outside = sorted(i for i in sites if cfg.block_of[i] not in seen)
    if outside:
        raise KtimeError(
            "ktime_call_rel",
            f"{function}: the USETMAXREG (setmaxnreg) at "
            f"{', '.join(row_ref(i) for i in outside[:4])} is not reached "
            "from the kernel's entry without a call: it sits in a called "
            "subroutine, where ktime cannot follow the register count a "
            "caller's values live under. Fix: time a build that inlines it",
            {"reason": "setmaxnreg", "rows": outside[:16]})
    # Block -> (success block, count) per retry idiom; one whose both edges reach one block
    # raises nothing. raised: TRY_ALLOC row -> the first row of its success block.
    success: Dict[int, Tuple[int, int]] = {}
    raised: Dict[int, int] = {}
    for i, s in sites.items():
        b = cfg.block_of[i]
        got = _success_branch(texts, s, blocks[b][1])
        if got is None:
            continue
        _row, kind = got
        outs = list(cfg.raw_succ.get(b, ()))
        good = [t for t, k in outs if k == kind]
        if len(good) == 1 and all(t != good[0] for t, k in outs if k != kind):
            success[b] = (good[0], s.count)
            raised[i] = blocks[good[0]][0]

    def walk(b: int, v: Optional[int]) -> Optional[int]:
        lo, end = blocks[b]
        for i in range(lo, end):
            s = sites.get(i)
            if s is not None:
                v = s.count if v is None else min(v, s.count)
        return v

    def lower(a: Optional[int], c: Optional[int]) -> Optional[int]:
        # None is "no ceiling": above every count.
        return c if a is None else a if c is None else min(a, c)

    roots = set(cfg.entries) - {entry}
    unseen = object()
    in_v: Dict[int, object] = {b: unseen for b in range(nb)}
    out_v: Dict[int, object] = {b: unseen for b in range(nb)}
    order = list(cfg.rpo) + [b for b in range(nb) if b not in set(cfg.rpo)]
    for _pass in range(2 * nb + 8):
        changed = False
        for b in order:
            vals: List[Optional[int]] = []
            if b == entry:
                vals.append(None)  # the launch: the declaration
            if b in roots:
                vals.append(lowest)  # a callee: any caller's count
            for p, _k in cfg.pred.get(b, ()):
                if out_v[p] is unseen:
                    continue
                hit = success.get(p)
                vals.append(hit[1] if hit is not None and hit[0] == b
                            else out_v[p])
            if not vals:
                continue
            v = vals[0]
            for c in vals[1:]:
                v = lower(v, c)
            o = walk(b, v)
            if in_v[b] is unseen or v != in_v[b] or o != out_v[b]:
                in_v[b], out_v[b] = v, o
                changed = True
        if not changed:
            break
    else:
        raise KtimeError(
            "ktime_cfg_unresolved",
            f"{function}: the setmaxnreg ceiling walk did not settle "
            "(a CFG the model cannot read); ktime refuses rather than guess "
            "the registers a warp holds",
            {"reason": "setmaxnreg"})
    row_cap: List[Optional[int]] = [None] * n
    for b in range(nb):
        got = in_v[b]
        v: Optional[int] = lowest if got is unseen else got
        lo, end = blocks[b]
        for i in range(lo, end):
            s = sites.get(i)
            if s is not None:
                v = s.count if v is None else min(v, s.count)
            row_cap[i] = v
    editor_note, lowered = None, frozenset()
    if editor:
        # read through inline SASS's one importer of the SASS editor
        from ..inline_sass import patch as _patch
        # The check holds a row to no more than the smallest count its warp may hold there: on path 1
        # min(declared count, the smallest USETMAXREG count on a path to it, its own included), at a
        # row its walk reaches. Path 2 holds a USETMAXREG row to the count before it, and past ptxas's
        # exact retry loop it can hold a row to the TRY_ALLOC's count.
        # Asked at no less than any count a kernel can declare or set (REG_MAX, or a
        # 256-register TRY_ALLOC), it answers with USETMAXREG counts alone: one walk serves
        # every declaration a budget view takes (the budget keeps each R under its own
        # declared count), and every lowered cap is some site's count. ktime's texts are
        # nvdisasm's, with absolute branch targets.
        top = max([REG_MAX] + [s.count for s in sites.values()])
        held, followed, why = _patch.setmaxreg_row_ceilings(
            list(texts), top, absolute=True, why=True, kernel=function)
        if why is not None:
            # The check refuses the kernel's own rows even at ``top``, so at every count a budget
            # may declare (a lower count only lowers what a warp holds): refuse now, in the
            # check's words at the kernel's own count on path 2, else in its words at ``top``.
            raise ((declared is not None and editor_refusal(texts, declared, function))
                   or _editor_error(function, why))
        lowered = frozenset(i for i, (c, h) in enumerate(zip(row_cap, held))
                            if h < (top if c is None else c))
        for i in lowered:
            row_cap[i] = held[i]
        if lowered:
            editor_note = ("the SASS editor's check does not follow this kernel's control flow "
                           "(for example at a BRX, a JMX or a WARPSYNC.COLLECTIVE), so it holds "
                           "every row to the smallest allocation any warp holds"
                           if not followed else
                           f"the SASS editor's check holds {len(lowered)} row(s) lower than "
                           "ktime's walk")
        # a raise the check does not credit is no raise
        raised = {i: r for i, r in raised.items() if r not in lowered}
    exit_cap = exit_row = None
    for x in exit_rows:
        c = row_cap[x]
        if c is not None and (exit_cap is None or c < exit_cap):
            exit_cap, exit_row = c, x
    return Ceilings(row_cap=tuple(row_cap),
                    sites=tuple(sites[i] for i in sorted(sites)),
                    exit_cap=exit_cap, exit_row=exit_row,
                    raised=tuple(sorted(raised)), editor_note=editor_note,
                    editor_rows=lowered)


def editor_refusal(texts: Sequence[str], declared: int,
                   function: str = "kernel") -> Optional[KtimeError]:
    """ktime's plan-time refusal where the SASS editor's register-budget check, on path 2,
    refuses an edit of this kernel, declared ``declared``, that changes none of its
    rows (ktime's edits keep them all), in the check's own words; None on path 1, whose
    refusals of such an edit do not depend on the count, so ``ceilings`` gave them already,
    and None where the check refuses nothing. A build asks at the count it declares
    (``r_declared``), because path 2's refusals can depend on the count: a DEALLOC to more
    registers than a warp holds, for one, is refused at a low count and passes at a higher
    one."""
    texts = list(texts)
    if not any("USETMAXREG" in t for t in texts):
        return None
    from ..inline_sass import patch as _patch
    if not _patch.setmaxreg_path_reasons(texts):
        return None
    why = _patch.setmaxreg_row_ceilings(texts, declared, absolute=True, why=True,
                                        kernel=function)[2]
    return None if why is None else _editor_error(function, why)


# What the rule puts in place of a retry loop's NOP to ask the check about that loop broken: the same
# NOP under a guard that always holds. It names and reads no register, so no return-address proof or
# register fit changes, and it keeps every pc, branch and call, but it is not the unguarded NOP the
# check credits (`MOV R0, R0` reads a call's return register).
LOOP_BREAKER = "@PT NOP ;"


def retry_loop_stamp_rule(facts):
    """``discover_points``' ``stamp_rule`` (the drain rule's form) for every
    plan: ``why(slots)``, which refuses a stamp inside ptxas's exact retry loop around a
    USETMAXREG.TRY_ALLOC whose raise the function's own rows need, in a function the SASS editor's
    register-budget check judges on path 2; else None.

    Path 2 credits a TRY_ALLOC's registers only past that loop as ptxas wrote it: a NOP, the TRY_ALLOC
    and ``BRA.U !UPn`` back to the NOP, one whole block (kerneltools' ``regbudget._retried_exactly``).
    A ktime row inside it, such as a stamp after the NOP (a branch target) or before the BRA.U, and
    with it the loop clock's counter, ends that credit, so the check refused the rows after the
    loop that name registers past the declared count, and with them the whole build (two census
    kernels). The slots inside are the TRY_ALLOC's row and the one after it. A stamp before
    the NOP stays outside the loop, because the BRA.U lands on the NOP's own new pc, and one after the
    BRA.U runs only on the fall-through.

    The check itself decides which loops are held, at the kernel's own declared count. It must pass
    the function's rows whole. Then, loop by loop in row order, a loop is released when the rows still
    pass with it and every loop released before it broken (each NOP replaced by ``LOOP_BREAKER``), and
    held otherwise. The broken rows are judged as an edit of the function's own rows, as the build's
    own check judges the stamped rows, so a loop is held where breaking it would make any USETMAXREG
    row run under other allocations than the input's. So stamps in every released loop at
    once cost the build nothing, two loops whose credits stand in for each other keep one of them, and
    the check's own walk and register widths decide. The rule is None on
    path 1, whose check credits a loop with an edit's rows inside. It is None where the check refuses
    the unedited rows, which ``editor_refusal`` refuses at plan time, or does not follow them, and
    where no loop is needed. It reads the kernel's own count, so a build whose budget declares more
    would have fitted some rows that this count does not."""
    texts = list(facts.texts)
    loops = {}
    for t in range(1, len(texts)):
        m = _SITE_RE.match(texts[t].strip())
        if m and m.group("op") == "TRY_ALLOC" and not m.group("guard") and _strip(texts[t - 1]) == "NOP":
            loops[t] = int(m.group("n"), 16)
    if not loops or type(facts.regcount) is not int:
        return None
    from ..inline_sass import patch as _patch
    if not _patch.setmaxreg_path_reasons(texts):
        return None
    declared = facts.regcount

    def judged(rows):
        """(whether the check followed the control flow, its refusal or None) at the declared count,
        for an edit of the function's own rows to ``rows``, so the check compares each USETMAXREG row
        with the input's as the build's own check does. On path 2 a refusal always comes with
        followed False (``regbudget.setmaxreg_row_ceilings``)."""
        _held, followed, said = _patch.setmaxreg_row_ceilings(rows, declared, absolute=True, why=True,
                                                              kernel=facts.function, base=texts)
        return followed, said

    followed, said = judged(texts)
    if said is not None or not followed:
        return None
    # The whole rows pass, so a refusal with a loop broken is that loop's lost credit.
    released, needed = [], []
    for t in sorted(loops):
        rows = list(texts)
        for r in released + [t]:
            rows[r - 1] = LOOP_BREAKER
        (needed if judged(rows)[1] is not None else released).append(t)
    if not needed:
        return None
    inside = {s: t for t in needed for s in (t, t + 1)}

    def why(slots):
        for s in slots:
            t = inside.get(s)
            if t is not None:
                return (f"a stamp here would sit inside ptxas's retry loop around the "
                        f"USETMAXREG.TRY_ALLOC at {row_ref(t)}. The SASS editor's register-budget check "
                        f"gives the rows after that loop the {loops[t]} registers it raises to only "
                        "while the loop is exactly as ptxas wrote it, and those rows need them, so a "
                        "stamp there would get the whole build refused")
        return None
    return why


def _editor_error(function: str, why: str) -> KtimeError:
    return KtimeError(
        "ktime_setmaxnreg_editor",
        f"{function}: ktime refuses at plan time, because the SASS editor's register-budget "
        f"check refuses an edit of this kernel that changes none of its rows, and ktime's "
        f"edits keep them all: {why}",
        {"reason": "setmaxnreg"})
