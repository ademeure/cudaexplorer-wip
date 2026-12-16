"""Dual-copy direct capture, stage 1.

A narrow warp filter times few warps, but a single-copy build makes every warp run the
instrumented rows. The dual cubin has a prologue that branches each warp to the original body
(outside every range) or to a copy of it (inside one). Stage 2 instruments only the copy, whose
rows are the original's, so a register dead there is dead in the original too. The prologue
borrows SASS Trace's scratch (one R, two URs, one uniform predicate, none live into row 0).
"""
from __future__ import annotations

import contextlib
import contextvars
import functools
import inspect
import json
import os
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from .. import operation_budget as _budget
from . import dualcopy as _dc
from . import maxnreg as _maxnreg
from . import pristine as pristine_mod
from . import epilogue as _epi
from . import spell as _spell
from .model import (DUAL_COPY_MODES, KtimeError, row_ref, rows_list, scoreboarded,
                    ur_move_to_ualu_stall)

__all__ = ["DualCubin", "build_dual", "prologue_rows", "branch_tail", "DUAL_COPY_MODES",
           "copy_mode", "dual_on", "mode", "request_filter", "request_selection",
           "rows_refusal", "sized_as_built", "validate_dual_copy"]

# The stall the range chain's compare -> select pairs keep (direct.DEFAULT_FLOOR).
CHAIN_STALL = 12


# The request's dual_copy for this build (copy_mode).
_MODE = contextvars.ContextVar("ktime_dual_copy", default="auto")
# The single copy for this build (the dual copy refused and it falls back).
_SINGLE = contextvars.ContextVar("ktime_dual_single", default=False)
# Stage 2's stage-1 context while it builds; its waived pairs are judged against the original
# only when that was vouched.
_JUDGE = contextvars.ContextVar("ktime_dual_judge", default=None)


@dataclass
class DualJudge:
    """The original program and each stage-1 row's origin in it ("new" for prologue, copy and
    pads), which stage 2 composes its origins through. ``vouched``: the original input was
    vouched, so stage 2 may waive a pair judged against it; nothing vouches the stage-1 cubin."""
    facts: object
    mid_origins: List[str]
    vouched: bool = False
    # The copy map {stage-1 pc of a copy row: original pc} (DualCubin.copy_pcs): stage 2 judges
    # the copy's twin of a compiler-own pair on the copy image through it.
    copy_pcs: Dict[int, int] = field(default_factory=dict)


def current_judge() -> Optional[DualJudge]:
    return _JUDGE.get()


@contextlib.contextmanager
def judging(judge: Optional[DualJudge]):
    tok = _JUDGE.set(judge)
    try:
        yield
    finally:
        _JUDGE.reset(tok)


def request_selection(request: dict):
    """A request's Selection as the planner reads it, its warp filter from ``warps`` (the CLI's
    form) or from the Selection in ``points`` (the serve's), so both decide the dual copy alike."""
    from . import select as select_mod
    return select_mod.parse(request.get("points"), bool(request.get("quick")),
                            request.get("warps"))


def request_filter(request: dict):
    """A request's warp filter (request_selection)."""
    return request_selection(request).warps


@contextlib.contextmanager
def sized_as_built(sel):
    """Inside the block, size a direct request's record as its build makes it: a selection
    that names rows builds the single copy, so it sizes as dual_copy "off". The
    builder's dual try (driver.builder._dual_build) asks the same ``names_rows``."""
    with copy_mode("off" if sel is not None and sel.names_rows() else None, "direct"):
        yield


def rows_refusal() -> KtimeError:
    """The dual copy refused for a selection that names rows: stage 2 plans the copy with the
    request's selectors, which name the original's rows, so it would drop them."""
    return KtimeError("ktime_selection", "the selection names rows or PCs (force, skip, "
                      "anchor pcs, sass_blocks, marks or sections), which the dual copy cannot "
                      "yet map onto its copy; use dual_copy \"off\" or leave it out "
                      "for the single copy", {"option": "dual_copy", "reason": "names_rows"})


def validate_dual_copy(value, capture_mode: Optional[str] = None,
                       request: Optional[dict] = None) -> str:
    """The request key ``dual_copy`` (model.DUAL_COPY_MODES): None is "auto". Given the
    request's capture mode, a value other than "auto" goes with capture_mode direct only, and
    given the request, "on" with a warp filter that builds the dual copy only (request_filter).
    Anything else refuses by name."""
    if value is None:
        return "auto"
    if value not in DUAL_COPY_MODES:
        raise KtimeError("ktime_selection", f"dual_copy must be one of "
                         f"{', '.join(DUAL_COPY_MODES)}, not {value!r}",
                         {"option": "dual_copy", "value": value})
    if value != "auto" and capture_mode is not None and capture_mode != "direct":
        raise KtimeError("ktime_selection", f"dual_copy chooses how a warp-filtered "
                         f"direct capture builds, so it goes with capture_mode 'direct' "
                         f"only, not {capture_mode!r}",
                         {"option": "dual_copy", "value": value,
                          "capture_mode": capture_mode})
    sel = request_selection(request) if value == "on" and request is not None else None
    if sel is not None and sel.warps.dual_segments(1) is None:
        why = ("an SM filter (smids) cannot narrow a dual copy, whose warps are its ranges; "
               "drop 'smids', or name the warps by ctas" if sel.warps.smids is not None else
               "only a warp filter (warps.ctas, warp_ranges or cta_ranges) builds one; give "
               "one")
        raise KtimeError("ktime_selection", f"dual_copy \"on\" forces the dual copy, but {why}, "
                         f"or leave dual_copy out", {"option": "dual_copy", "value": value})
    if sel is not None and sel.names_rows():
        raise rows_refusal()
    return value


@contextlib.contextmanager
def copy_mode(value, capture_mode: Optional[str] = None, request: Optional[dict] = None):
    """The request's ``dual_copy`` inside the block. None keeps the enclosing one, so a
    nested build (the fallback, stage 2) keeps its request's; outside any it is "auto"."""
    if value is None:
        yield
        return
    tok = _MODE.set(validate_dual_copy(value, capture_mode, request))
    try:
        yield
    finally:
        _MODE.reset(tok)


def takes_dual_copy(fn):
    """Run ``fn``, a build or plan entry with a ``dual_copy`` keyword, inside that value,
    validated against the call's own arguments (its defaults included)."""
    sig = inspect.signature(fn)

    @functools.wraps(fn)
    def run(*args, **kw):
        call = sig.bind(*args, **kw)
        call.apply_defaults()
        with copy_mode(kw.get("dual_copy"), call.arguments["capture_mode"], call.arguments):
            return fn(*args, **kw)
    return run


def mode() -> str:
    """The request's ``dual_copy`` for this build: "auto", "on" or "off"."""
    return _MODE.get()


def dual_on() -> bool:
    """Build the dual copy for a warp-range direct capture: by default (falling back to the
    single copy on refusal), forced with ``dual_copy: "on"``, never with "off"."""
    return not _SINGLE.get() and mode() != "off"


@contextlib.contextmanager
def single_copy():
    """Build the single copy inside the block (the dual fallback)."""
    tok = _SINGLE.set(True)
    try:
        yield
    finally:
        _SINGLE.reset(tok)


@dataclass
class DualCubin:
    """Stage 1's product: the dual cubin and where its bodies are."""
    cubin: bytes
    n_prologue: int
    n_orig: int
    n_copy: int
    copy_origin: List[Optional[int]]
    segments: Tuple[Tuple[int, int], ...]
    warnings: List[str] = field(default_factory=list)
    # Stage 1's waived compiler-own pairs, each rechecked on stage 1's words.
    waived_pristine: List[dict] = field(default_factory=list)
    # The original's facts and each stage-1 row's origin in it (stage 2's judge).
    facts: object = None
    row_origins: List[str] = field(default_factory=list)
    # The copy map {stage-1 pc of a copy row: original pc}; rows of ours, the copy's tail and
    # the jump-table chain are left out.
    copy_pcs: Dict[int, int] = field(default_factory=dict)
    # A block range's: blocks.original_body_gate's record of the original body, and the
    # original's {CALL row: its return-pc baking row} the gate relocates; None and {} for the dual copy.
    original_gate: Optional[dict] = None
    calls: Dict[int, int] = field(default_factory=dict)
    # A block range's: the stage-1 row of the copy's entry NOP (copy[1], _copy_head).
    entry_nop: Optional[int] = None
    # {stage-1 row: slot mask} of the .reuse flags stage 1's apply-project says it cleared, which a
    # block range's original rows may lack (blocks.original_body_gate); stage 2's gate maps them to its rows.
    reuse_stated: Dict[int, int] = field(default_factory=dict)

    @property
    def copy_rows(self) -> Tuple[int, int]:
        """``[lo, hi)``: the copy's rows before stage 2 adds its own, its tail included. The
        copy is the function's last part, so it ends where the function does: the scheduler's
        NOP pads may sit among its rows, and ``n_copy`` does not count them."""
        return self.n_prologue + self.n_orig, len(self.row_origins)

    @property
    def timed_rows(self) -> Tuple[int, int]:
        """A block range's ``[lo, hi)`` that stage 2 times: from the copy's entry NOP (_copy_head;
        the anchor NOP before it is left out) to the function's end, the copy being its last part.
        The scheduler's NOP pads may sit among our rows, so both ends are read from the
        build, not counted from ``n_copy``."""
        return self.entry_nop, len(self.row_origins)


# A dual-copy refusal's kind -> ktime's refusal code.
_CODES = {"cfg_unresolved": "ktime_cfg_unresolved", "call": "ktime_call_rel",
          "live_in": "ktime_no_budget", "arch": "ktime_arch",
          "relocation": "ktime_param_append_unsupported",
          "unsupported_row": "ktime_cfg_unresolved", "regcount": "ktime_no_budget",
          "rows_cap": "ktime_no_budget", "copy_audit": "ktime_sched_verify",
          "warpgroup": "ktime_selection"}


def _fail(kind: str, message: str, **detail) -> KtimeError:
    return KtimeError(_CODES.get(kind, "ktime_identity_gate"),
                      f"dual copy: {message}", {"dual": kind, **detail})


# apply-project's exact-audit line, as the guard reads it.
AUDIT_TAG = "sched-audit@1"
AUDIT_ROWS_CAP = 16


def copy_audit_gate(function: str):
    """Copy audit: ``gate(apply_out, origins, n_prologue)`` for stage 1. The copy's rows
    keep the compiler's control words, but the rows stage 1 adds inside the copy, such as the
    copy's tail rows and the jump-table compare chain, are filled by the scheduler in exact
    mode, which trusts its own floors. A window of those new rows left under an nvidia_mimicry
    floor, an audit that could not run, or an unreadable line refuses
    the dual copy, and the fallback builds the single copy. Findings on the prologue (pinned)
    or the original (ptxas's) stay warnings. Refuses ``ktime_sched_verify`` with
    ``detail.dual = "copy_audit"``."""
    def gate(apply_out: str, origins: Sequence[str], n_prologue: int) -> None:
        rows: set = set()
        capped = False
        for line in (apply_out or "").splitlines():
            if not line.startswith(AUDIT_TAG + " "):
                continue
            try:
                rec = json.loads(line[len(AUDIT_TAG) + 1:])
                kernel = rec["kernel"]
                whole = "all_rows" in rec
                raw = rec["all_rows" if whole else "rows"]
                if not isinstance(raw, list) or not all(
                        isinstance(r, int) and not isinstance(r, bool) for r in raw):
                    raise ValueError("rows are not a list of integers")
                int(rec["findings"])
            except (ValueError, KeyError, TypeError, OverflowError) as e:
                # an audit cut off or garbled says nothing about the kernel (transient)
                raise _budget.transient(_fail(
                    "copy_audit", f"apply-project printed a {AUDIT_TAG} line ktime cannot "
                                  f"read ({e}): {line[:200]!r}; a window of the copy under "
                                  f"its nvidia_mimicry floor would go unseen",
                    reason="audit_unreadable")) from e
            if kernel != function:
                continue
            if rec.get("error"):
                raise _budget.transient(_fail(
                    "copy_audit", f"the exact audit of the copy could not run "
                                  f"({str(rec['error'])[:200]}), so no window the scheduler "
                                  f"filled in the copy was checked against its floors",
                    reason="audit_failed"))
            rows.update(raw)
            capped = capped or (not whole and len(raw) >= AUDIT_ROWS_CAP)
        if not rows:
            return
        new = [i for i, o in enumerate(origins) if o == "new"]
        copy = set(new[n_prologue:])
        bad = sorted(r for r in rows if r in copy)
        if bad:
            raise _fail("copy_audit",
                        f"the exact audit puts {len(bad)} row(s) of the timed "
                        f"copy under their nvidia_mimicry floors (applied rows "
                        f"{rows_list(bad[:8])}): the scheduler filled them on exact's own "
                        f"floor, so the copy may "
                        f"not hold the kernel's dependencies",
                        reason="copy_under_floor", rows=bad[:16])
        top = max(rows)
        if capped and any(r > top for r in copy):
            raise _fail("copy_audit",
                        f"the exact audit's list stops at {AUDIT_ROWS_CAP} rows "
                        f"(the last at applied row {row_ref(top)}) and may hide rows of "
                        f"the copy above it; this kernelbox prints no all_rows "
                        f"(an older install): update KernelBox",
                        reason="audit_capped")
    return gate


def _pick_urs(texts: Sequence[str], live: Sequence[str], n_urs: int,
              n: int = 2, what: str = "the prologue's warp index") -> List[int]:
    """``n`` URs not live into row 0 below ``n_urs``: those the function names first (it writes
    them before reading), then any other. ``what`` names their use in the refusal."""
    live = set(live)
    named = sorted({int(m) for t in texts for m in re.findall(r"\bUR(\d+)\b", t)})
    order = [u for u in named if u < n_urs] + list(range(n_urs))
    out: List[int] = []
    for u in order:
        if f"UR{u}" in live or u in out:
            continue
        out.append(u)
        if len(out) == n:
            return out
    raise _fail("live_in", f"no {n} uniform registers are free at row 0 for {what}")


def prologue_rows(*, arch: str, grid, block, segs, scratch: Tuple[int, int, int],
                  urs: Tuple[int, int], sb: int = 0):
    """-> ``(rows, index of the BRA.U to the original, index of the BRA to the copy)``."""
    from ..sasstrace.model import Row
    from .direct import _slot_chain
    _q, a, up = scratch
    t, one = urs
    move = ur_move_to_ualu_stall(arch)
    gx, gy, gz, bx, by, bz, wpb = _epi.launch_dims(grid, block)
    src = _epi.src_ctrl(sb)

    def use(stall: int = _epi.SETUP_ALU_STALL) -> dict:
        return _epi.use_ctrl(sb, stall)

    def alu(stall: int = _epi.SETUP_ALU_STALL) -> dict:
        return _epi.alu_ctrl(stall)
    r2ur_sb = scoreboarded("R2UR", arch)
    rows: List = []

    def put_r2ur(text: str) -> None:
        # The late source read, as SASS Trace's prologue.
        if r2ur_sb:
            from .emit import R2UR_STALL
            rows.append(Row(text, _epi.pinned_ctrl(R2UR_STALL, yld=0, wr=sb, wait=1 << sb)))
            rows.append(Row("NOP", _epi.pinned_ctrl(1, yld=0, wait=1 << sb)))
        else:
            rows.append(Row(text, use(move)))
    for kind, text in _epi.linear_tid_ops(a, t, one, (bx, by, bz)):
        if kind == "s2r":
            rows.append(Row(text, src))
        elif kind == "r2ur":
            put_r2ur(text)
        else:
            rows.append(Row(text, use() if r2ur_sb else alu()))
    rows.append(Row(f"S2UR UR{one}, SR_CTAID.X", src))
    rows.append(Row(f"UIMAD UR{t}, UR{one}, {hex(wpb)}, UR{t}", use()))
    if gy > 1 or gz > 1:
        rows.append(Row(f"S2UR UR{one}, SR_CTAID.Y", src))
        rows.append(Row(f"UIMAD UR{t}, UR{one}, {hex(gx * wpb)}, UR{t}", use()))
        if gz > 1:
            rows.append(Row(f"S2UR UR{one}, SR_CTAID.Z", src))
            rows.append(Row(f"UIMAD UR{t}, UR{one}, {hex(gx * gy * wpb)}, UR{t}", use()))
    n = sum(c for _f, c in segs)
    if len(segs) == 1:
        if segs[0][0]:
            rows.append(Row(f"UIADD3 UR{t}, UPT, UPT, UR{t}, -{hex(segs[0][0])}, URZ",
                            alu()))
    else:
        for text in _slot_chain(f"UR{t}", f"UR{one}", segs, gx * gy * gz * wpb,
                                uniform=True, pred=f"UP{up}"):
            rows.append(Row(text, alu(CHAIN_STALL)))
    # Keep the predicate-to-BRA.U gap at least 10 cycles across the drain NOP (stall 2).
    rows.append(Row(f"UISETP.GE.U32.AND UP{up}, UPT, UR{t}, {hex(n)}, UPT", alu(8)))
    return branch_tail(rows, up, arch)


def branch_tail(rows: List, up: int, arch: str, copy_label: Optional[str] = None):
    """Close a prologue whose last row sets UP{up} (true: run the original): the drains, the
    BRA.U to the original and the BRA to the copy, every row in ``arch``'s spelling. -> ``(rows,
    index of the BRA.U, index of the BRA)``; the prologue's and the block range's entry
    test's (ktime/blocks.py). ``copy_label``: the label of the copy's first row the identity
    gate checks the BRA against (None: SASS Trace's, the copy of row 0)."""
    from ..sasstrace import emit as _st
    from ..sasstrace.model import Row
    # The drain: both paths start with an empty scoreboard, and the BRA.U issues >= 2 cycles
    # after its UP producer.
    rows.append(Row("NOP", _epi.pinned_ctrl(2, yld=0, wait=0x3f)))
    orig_branch = len(rows)
    rows.append(Row(f"BRA.U UP{up}, __ORIG__", _epi.pinned_ctrl(2, yld=0),
                    ledger=f"BRA.U UP{up}, `({_st.ORIG_LABEL})"))
    rows.append(Row("NOP", _epi.pinned_ctrl(1, yld=0, wait=0x3f)))
    copy_branch = len(rows)
    rows.append(Row("BRA __COPY__", _epi.pinned_ctrl(1, yld=0),
                    ledger=f"BRA `({copy_label or _st.COPY_LABEL})"))
    for r in rows:
        r.sass = _spell.lower(r.sass, arch)
        if r.ledger is not None:
            r.ledger = _spell.lower(r.ledger, arch)
    return rows, orig_branch, copy_branch


def copy_map(origins: Sequence[str], pads, n_prologue: int,
             copy_origin: Sequence[Optional[int]], orig_addrs) -> Dict[int, int]:
    """The copy map of the applied stage-1 program: ``{row: original pc it copies}`` for each
    copy row with an origin. Copy rows are the inserted rows after the prologue's, NOP pads
    aside, in copy order (the layout ``sasstrace.driver.build_planned`` maps with)."""
    new = [i for i, o in enumerate(origins) if o == "new" and i not in pads]
    out: Dict[int, int] = {}
    for k, row in enumerate(new[n_prologue:]):
        o = copy_origin[k] if k < len(copy_origin) else None
        if o is not None:
            out[row] = int(orig_addrs[o])
    return out


def twin_keep_out(orig, copy_pcs: Dict[int, int]) -> Dict[int, dict]:
    """Copy twins in planning: ``{stage-1 row: record}``, the copy rows no stage-2 stamp may
    sit at: the window of each of the original's compiler-own pairs, carried to the copy rows
    that copy it (``copy_pcs``: {stage-1 pc: original pc}). The pristine waiver refuses an
    inserted store in a pair's window, so a stamp there costs the twin's waiver and the shard
    (a Llama-1B kernel had four S4 twins and an S5 run).

    Where the waiver accepts the pair on the original itself, the window is exactly the rows
    its recheck inspects (``rsi_core.pristine_waiver.pair_window``). For a pair it does not
    answer, a superset: a forward S1/S7 pair, producer through consumer (a backward one is
    never waived); S4 and S5, the producer through the end of its basic block, and through a
    later consumer (the straight line may cross a guarded BRA's fall-through); a loop-carried
    S4, the producer's block. On the copy the window spans every stage-1 row between the copies
    of its first and last rows, the fill's NOP pads included. Unreadable keys keep nothing out:
    the ship-time recheck stays the authority."""
    try:
        keys = pristine_mod.compiler_own_keys(orig)
    except Exception as e:                              # noqa: BLE001 — none
        _budget.transient_if_box(e)
        return {}
    exact = _pair_windows(orig, keys)
    by_orig: Dict[int, List[int]] = {}
    for pc1, pc0 in (copy_pcs or {}).items():
        by_orig.setdefault(int(pc0), []).append(int(pc1) // 16)
    row_of = {int(a): k for k, a in enumerate(orig.addrs)}
    cfg = getattr(orig, "cfg", None)
    out: Dict[int, dict] = {}
    for key in sorted(keys):
        rule, kind, reg, pj, pi = key
        j0, i0 = row_of.get(pj), row_of.get(pi)
        if j0 is None or i0 is None:
            continue
        if key in exact:
            lo, hi = exact[key]
        elif rule in ("S1", "S7"):
            if not j0 < i0:
                continue                                # never waived
            lo, hi = j0, i0
        else:
            # A forward pair's line may cross a guarded BRA's fall-through: to the consumer
            # at least; a loop-carried one, the producer's block.
            lo = j0
            end = (cfg.blocks[cfg.block_of[j0]][1] - 1 if cfg is not None
                   else max(j0, i0))
            hi = max(i0, end) if j0 < i0 else end
        rec = {"why": (f"a stamp here would sit in the window of the dual copy's "
                       f"twin of ptxas's own pair ({rule} {kind}"
                       f"{', ' + reg if reg else ''}, pc 0x{pj:x} -> 0x{pi:x}): "
                       f"the pristine waiver refuses an inserted store there"),
               "pair": {"rule": rule, "kind": kind, "reg": reg or None,
                        "producer": {"pc": f"0x{pj:x}",
                                     "text": orig.texts[j0].strip()},
                        "consumer": {"pc": f"0x{pi:x}",
                                     "text": orig.texts[i0].strip()}},
               "copy": True, "stamps": []}
        rows = [row for q in range(lo, hi + 1)
                for row in by_orig.get(int(orig.addrs[q]), ())]
        if rows:
            for row in range(min(rows), max(rows) + 1):
                out.setdefault(row, rec)
    return out


def _pair_windows(orig, keys) -> Dict[tuple, Tuple[int, int]]:
    """``{key: (first row, last row)}``: the original rows the waiver's recheck inspects for each
    compiler-own pair it accepts on the original itself (``pair_window`` over the identity
    edit); a key it does not answer is left out, and {} when the Program cannot be built."""
    from rsi_core import pristine_waiver as pw
    try:
        prog = pristine_mod._program(orig.texts, orig.his, list(orig.addrs),
                                     orig.addrs, pristine_mod.rw_for(orig.arch),
                                     resolved=pristine_mod.resolved_for(orig))
        pipe_of = pristine_mod.pipe_of_for(orig.arch)
    except Exception as e:                              # noqa: BLE001 — superset
        _budget.transient_if_box(e)
        return {}
    out: Dict[tuple, Tuple[int, int]] = {}
    for key in sorted(keys):
        try:
            win = pw.pair_window(prog, key, None, pipe_of, set(keys))
        except Exception as e:                          # noqa: BLE001 — superset
            _budget.transient_if_box(e)
            win = None
        if win:
            out[key] = (min(win), max(win))
    return out


def _program_carries_copy_origins(program_cls) -> bool:
    """Does SASS Trace's ``Program`` carry the copy op's ``copy_origins``
    (the copy row map KernelBox's jtcopy turns into COPYOF)?"""
    import dataclasses
    try:
        return "copy_origins" in {f.name for f in dataclasses.fields(program_cls)}
    except TypeError:
        return False


COPY_HEAD_LABEL = "kt_head"  # The anchor NOP, where the entry test's BRA lands


def _copy_head() -> list:
    """Two pinned NOPs ahead of the copy of row 0 (dualcopy.copy_body's ``head``). The entry
    test's BRA lands on the first, the anchor. A row inserted before a branch target is skipped
    by the branch (FunctionFacts.branch_target_rows), and the copy of row 0 is one when a loop
    starts at the kernel's first row, so stage 2 starts the timed warp at the second NOP, which
    nothing branches to: its entry stamp and every entry setup go in front of it, as in front
    of row 0 of a kernel no branch enters (DualCubin.timed_rows)."""
    from ..sasstrace.model import Row
    return [Row("NOP", _epi.pinned_ctrl(1, yld=0), label=COPY_HEAD_LABEL),
            Row("NOP", _epi.pinned_ctrl(1, yld=0))]


def build_dual(cubin: bytes, function: str, *, arch: str, grid, block, segs=None,
               workdir: str, blocks: Optional[Tuple[int, int]] = None) -> DualCubin:
    """Stage 1: the dual cubin through the edit lane and SASS Trace's build gates. Refusals are
    ``ktime_dual_*`` KtimeErrors. ``segs``: the warp ranges ``((first warp, count), ...)``.
    ``blocks`` (ktime/blocks.py): ``(first, last)`` instead, whose warps the segments
    become; the prologue is the block range's entry test, the copy starts with two NOPs
    (_copy_head), and the original body must pass blocks.original_body_gate."""
    from . import blocks as blocks_mod
    from ..sasstrace import driver as _sd
    from ..sasstrace import emit as _st
    from ..sasstrace import regs as _sregs
    from ..sasstrace.model import (PROFILE_VECTOR, Kit, Layout, SasstraceError)
    wpb = _epi.launch_dims(grid, block)[6]
    if blocks is not None:
        # every warp of a timed block, in the numbering of warps.ctas
        want = ((int(blocks[0]) * wpb, (int(blocks[1]) - int(blocks[0]) + 1) * wpb),)
        if segs is not None and tuple(tuple(int(v) for v in s) for s in segs) != want:
            raise KtimeError("ktime_identity_gate",
                             f"build_dual: blocks {list(blocks)} are warps {want}, not the "
                             f"segments {list(segs)} it was given (a fault in ktime)")
        segs = want
    segs = tuple((int(f), int(c)) for f, c in segs)
    os.makedirs(workdir, exist_ok=True)
    try:
        # The copy runs its USETMAXREG rows verbatim: each warp runs one body.
        cp = _sd.copy_prep(cubin, function, arch=arch, carry=("USETMAXREG",),
                           # a block range takes a cluster kernel (_blocks_build refuses a range
                           # that splits a cluster); the dual copy does not
                           clusters=blocks is not None)
        facts = cp.facts
        scratch = cp.prologue_scratch()
        if cp.pclass != "UP":
            raise _fail("arch", f"{arch} branches on no uniform predicate")
        # A block range sends whole blocks to one body, so it never splits a warpgroup.
        if blocks is None and any("USETMAXREG" in t for t in facts.texts) and (
                wpb % 4 or any(f % 4 or c % 4 for f, c in segs)):
            # setmaxnreg is .sync.aligned over a warpgroup: its four warps run one USETMAXREG row
            raise _fail("warpgroup", f"{function!r} sets its registers with USETMAXREG, which the "
                        f"four warps of a warpgroup run together, and the warp ranges "
                        f"{[[f, f + c - 1] for f, c in segs]} ({wpb} warps a block) split a "
                        f"warpgroup between the two bodies. Fix: ranges that start and end on a "
                        f"warpgroup (multiples of 4 warps), or dual_copy: \"off\" (the single copy)")
        # On path 2 the SASS editor's check judges stage 1 at the kernel's own
        # count, which stage 1 declares
        refused = _maxnreg.editor_refusal(facts.texts, int(facts.regcount), function)
        if refused is not None:
            raise refused
        urs = tuple(_pick_urs(facts.texts, cp.live, _sregs.ur_ceiling(arch),
                              what=("the prologue's warp index" if blocks is None
                                    else "the block range's entry test")))
        if blocks is None:
            pro, ob, cb = prologue_rows(arch=arch, grid=grid, block=block, segs=segs,
                                        scratch=scratch, urs=urs)
        else:
            pro, ob, cb = blocks_mod.entry_test_rows(arch=arch, grid=grid, first=blocks[0],
                                                     last=blocks[1], urs=urs, up=scratch[2],
                                                     copy_label=COPY_HEAD_LABEL)
        copy_pc0 = 16 * (len(pro) + len(facts.texts))
        got = _dc.copy_body(facts, cp.reach, copy_pc0=copy_pc0, fail=_fail,
                            calls=cp.calls, syscalls=cp.syscalls,
                            jump_tables=cp.jump_tables,
                            # THE VERBATIM COPY: the copy keeps ptxas's control words, and
                            # its twin of each compiler-own pair is waived on the copy image
                            # (rsi_core.pristine_waiver.copy_image, tagged "copy": true).
                            keep_controls=True,
                            # The copy's tail: the store block's anchor.
                            tail_loop=True,
                            head=() if blocks is None else _copy_head())
        # The copy map for KernelBox's fill waiver, which judges the copy's twins on the copy
        # image (a claim it checks row by row): the COPYOF row attr, unless the copy op carries
        # the map itself (Program.copy_origins; jtcopy refuses COPYOF in a recipe's attrs).
        if not _program_carries_copy_origins(_st.Program):
            for r, o in zip(got.copy, got.copy_origin):
                if o is not None:
                    r.attrs = ",".join(a for a in (r.attrs, f"COPYOF={facts.origin(o)}")
                                       if a)
        program = _st.Program(prologue=pro, copy=got.copy, copy_origin=got.copy_origin,
                              copy_first=got.copy_first, copy_user=got.copy_user,
                              copy_labels=got.labels(), orig_branch=ob,
                              copy_branch=cb, slots=[], rebaked=got.rebaked,
                              ret_bases=got.ret_bases,
                              # The copy row map on every dual copy.
                              copy_origins=_dc.copy_origins(facts, got))
        reg = int(facts.regcount)
        kit = Kit(profile=PROFILE_VECTOR, r_lane=scratch[1], ur_addr=urs[0],
                  ur_meta=urs[0], ur_t=urs[0], ur_base_lo=urs[1], sb=0,
                  declared_regcount=reg, base_regcount=reg)
        layout = Layout(ring_bytes=1 << 16, n_warps=1, profile=PROFILE_VECTOR)
        prepared = _sd.Prepared(arch=arch, function=function, facts=facts,
                                rows=list(cp.reach), slots=[], kit=kit, layout=layout,
                                program=program, grid=tuple(grid), block=tuple(block),
                                profile=PROFILE_VECTOR, warnings=list(cp.warnings),
                                ur_ceiling=_sregs.ur_ceiling(arch),
                                syscalls=dict(cp.syscalls),
                                jump_tables=dict(cp.jump_tables))
        # Pristine waiver for a vouched input; never stores-private (the copy holds the
        # kernel's own stores), and each pair is rechecked on the shipped words.
        waive = pristine_mod.armed_for(cubin)

        def recheck(apply_out, facts_, pf, origins, warns):
            # A copy twin ("copy": true) is judged on the copy image of the shipped words.
            pads = frozenset(_sd.nop_pads(apply_out, function))
            return pristine_mod.recheck(
                apply_out, facts_, pf, pf.his, origins, warns, stores_private=False,
                copy_of=copy_map(origins, pads, len(pro), got.copy_origin,
                                 facts_.addrs))
        built = _sd.build_planned(prepared, cubin, 0, function, arch=arch, grid=grid,
                                   block=block, workdir=workdir, root=os.getcwd(),
                                   waive_pristine=waive,
                                   pristine_recheck=recheck if waive else None,
                                   copy_audit=copy_audit_gate(function))
    except SasstraceError as e:
        kind = str(e.code).replace("sasstrace_", "")
        raise KtimeError(_CODES.get(kind, "ktime_identity_gate"),
                         f"dual copy of {function!r}: {e}",
                         dict(getattr(e, "detail", None) or {}, dual=kind)) from e
    original = None
    if blocks is not None:
        # an untimed block runs the compiler's rows, every bit but the two relocations
        original = blocks_mod.original_body_gate(
            facts, cp.calls, blocks_mod.text_words(built.cubin, function), built.origins, arch,
            at=len(pro), reuse_stated=built.reuse_stated)
    return DualCubin(cubin=built.cubin, n_prologue=len(pro), n_orig=len(facts.texts),
                     n_copy=len(got.copy), copy_origin=list(got.copy_origin),
                     segments=segs,
                     warnings=list(built.warnings),
                     waived_pristine=list(built.waived_pristine),
                     facts=facts, row_origins=list(built.origins),
                     # built.pc_map: {stage-1 pc of a copy row: original ROW}
                     copy_pcs={int(pc): int(facts.addrs[row])
                               for pc, row in built.pc_map.items()},
                     original_gate=original,
                     calls={} if blocks is None else dict(cp.calls),
                     entry_nop=None if blocks is None else int(built.copy_at[1]),
                     reuse_stated=dict(built.reuse_stated))
