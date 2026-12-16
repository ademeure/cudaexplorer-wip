"""ktime refusals raised by reused stages, reworded as SASS Trace refusals."""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

from ..ktime import plan as _kplan
from ..ktime.model import KtimeError, row_ref
from . import slots as _slots
from .model import SasstraceError


_CODE_MAP = {
    "ktime_param_append_unsupported": "sasstrace_param_append_unsupported",
    "ktime_sched_verify": "sasstrace_sched_verify",
    "ktime_identity_gate": "sasstrace_identity_gate",
    "ktime_arch": "sasstrace_arch",
    "ktime_cfg_unresolved": "sasstrace_cfg_unresolved",
    "ktime_call_rel": "sasstrace_call",
    "ktime_launch_mismatch": "sasstrace_launch_mismatch",
    "ktime_no_budget": "sasstrace_no_budget",
    "ktime_ring_budget": "sasstrace_no_budget",
    "ktime_smem_budget": "sasstrace_no_budget",
    "ktime_loop_immediate_budget": "sasstrace_no_budget",
    "ktime_dispatch_expand": "sasstrace_no_budget",
    "ktime_param_cap": "sasstrace_no_budget",
    "ktime_selection": "sasstrace_selection",
    "ktime_loop_mode_removed": "sasstrace_selection",
    "ktime_liveness_poisoned": "sasstrace_unsupported_row",
    "ktime_run_failed": "sasstrace_run_failed",
    "ktime_instrumented_fault": "sasstrace_run_failed",
}


def _call_refusal(function: str, e: KtimeError) -> SasstraceError:
    d = dict(e.detail)
    text = (d.get("first_text") or "").strip()
    callee = d.get("callee")
    hint = _kplan.call_hint(callee)
    named = (_kplan.callee_words(callee, hint, bool(d.get("labels_read")), text)
             if "labels_read" in d or callee else "")
    return SasstraceError(
        "sasstrace_call",
        f"function {function!r}: the CALL at row {d.get('row')} ({text!r})"
        f"{named} {d.get('why') or 'cannot be followed'}. "
        + (f"{hint}. If a rebuild still calls the helper, trace a build "
           "without it. " if hint else "")
        + "SASS trace follows "
        "two call forms: a local subroutine a CALL.REL.NOINC reaches (the copy carries "
        "its own copy and bakes its own return pcs), and a system call (vprintf from a "
        "printf, __assertfail from an assert), whose LEPC the copy points at its own "
        "return row. Any other call would return into the original rows."
        + ("" if hint else " Fix: trace a build without it"),
        detail=d)


def _is_jump_table_refusal(e: KtimeError) -> bool:
    return (e.code == "ktime_cfg_unresolved" and "term_indirect" in ((e.detail or {}).get("stats") or {}))


def _jump_table_refusal(function: str, e: KtimeError) -> SasstraceError:
    d = dict(e.detail or {})
    n = int((d.get("stats") or {}).get("term_indirect") or 0)
    return SasstraceError(
        "sasstrace_cfg_unresolved",
        f"function {function!r} has {n} indirect branch(es) (BRX/JMX: a jump table) without "
        f"compiler-proven targets ({d.get('why') or 'no record'}), so SASS trace cannot know where "
        "the copy must branch. Fix: trace the cubin ptxas wrote, whose EIATTR_INDIRECT_BRANCH_TARGETS "
        f"record lists the targets, or remove the indirect branch. {_kplan.JUMP_TABLE_ADVICE}",
        detail=d)


def ktime_to_sasstrace(e: KtimeError, body: Optional["_Body"] = None) -> SasstraceError:
    """A ktime refusal from a reused stage under this engine's code (unmapped: ``sasstrace_engine``).
    ``body`` locates the untouched original body, for a scheduler refusal."""
    detail = e.detail or {}
    # a baseline refusal is about the untouched function, whose message already names the reason
    words = (_uncovered_words(_scheduler_deps(detail), body)
             if e.code == "ktime_sched_verify" and not detail.get("baseline")
             else None)
    if words is None:
        # rebuilt rather than edited: ktime's capped message may cut the step, and an exact-string
        # removal would then miss
        from ..ktime.refusal_text import (INSERTED_STEP, PROBE_POINTER, WITHOUT_KTIME,
                                          step_refusal_words)
        words = (step_refusal_words(detail, inserted_step=False)
                 if e.code == "ktime_sched_verify" and not detail.get("baseline")
                 else None)
        if words is None:
            words = (str(e).replace(INSERTED_STEP, "").replace(WITHOUT_KTIME, "")
                     .replace(PROBE_POINTER, "")
                     .replace("ktime's timing rows would move",
                              "the trace's rows would move")
                     .replace("so ktime cannot time this kernel",
                              "so the SASS trace cannot record this kernel"))
    return SasstraceError(_CODE_MAP.get(e.code, "sasstrace_engine"), words, detail=dict(e.detail))


@dataclass(frozen=True)
class _Body:
    """The untouched original body's rows ``[lo, hi)`` in the applied program, its CALL/RET rows and
    how many of those go to a system routine."""
    lo: int
    hi: int
    calls: int
    syscalls: int = 0


# One dependency the scheduler of record could not cover without changing a pinned control word. A
# one-row rule (verify_barriers S2/S3/S5/S6) has no producer; older logs spell that ``dep -1->C``.
_UNCOVERED = re.compile(
    r"\[SCOREBOARD\] (?:dep (-1|\d+)->|row (?=\d))(\d+) cannot be covered "
    r"without changing a pin(?: \([^()\n]*\))?"
    r"(?: — ([^\n]*))?\n(?:\s*producer \[\d+\]: ([^;\n]*);?[^\n]*\n)?"
    r"\s*consumer \[\d+\]: ([^;\n]*)")
_ONE_ROW = {"S5": "carries no read barrier (rule S5: an asynchronous copy, "
                  "tensor op or mbarrier SYNCS.EXCH reads its registers late, "
                  "and a later write to them must wait on that barrier)"}


def _one_row(p: int, note: str):
    """``(rule, detail)`` of a one-row record (producer -1), else None."""
    if p != -1:
        return None
    m = re.search(r"verify_barriers ([A-Z]\d+)\):\s*(.*)", note)
    return (m.group(1), m.group(2).strip()) if m else ("?", "")


def _row_local(p: int, note: str) -> bool:
    """A pair, or a one-row record its row alone places (S2, S3, S5, and S6 with a bare-root detail).
    S6 token-index compares with the next group wait, which may sit in the copy, and X3 records follow
    paths, so neither is placed by its row."""
    one = _one_row(p, note)
    if one is None:
        return True
    rule, detail = one
    return rule in ("S2", "S3", "S5") or (rule == "S6" and re.fullmatch(r"[A-Z0-9_]+", detail) is not None)


def _dep_words(p: int, note: str, ptxt: str, ctxt: str) -> str:
    one = _one_row(p, note)
    if one is None:
        return f"{ptxt or f'row {p}'} -> {ctxt}"
    rule, detail = one
    if rule in _ONE_ROW:
        return f"{ctxt} {_ONE_ROW[rule]}"
    if _row_local(p, note):
        return f"{ctxt} (rule {rule}, on that row alone)"
    return f"{ctxt} (rule {rule}: {detail})"


def _scheduler_deps(detail: dict) -> list:
    """The uncovered scoreboard dependencies of a scheduler refusal as ``(producer, consumer, note,
    producer text, consumer text)``: ktime's ``detail.blocking``, else parsed from ``detail.stderr``."""
    blocking = detail.get("blocking")
    if blocking:
        out = []
        for rec in blocking:
            if rec.get("kind") != "scoreboard" or not rec.get("consumer"):
                continue
            p, c = rec.get("producer"), rec["consumer"]
            out.append((str(p["row"] if p else -1), str(c["row"]),
                        rec.get("note") or "", (p or {}).get("text") or "",
                        c.get("text") or ""))
        return out
    return [(p or "-1", c, n, pt, ct) for p, c, n, pt, ct
            in _UNCOVERED.findall(str(detail.get("stderr") or ""))]


def _uncovered_words(found: list, body: Optional[_Body] = None) -> Optional[str]:
    """The scheduler's refusal of the copy in the trace's words, or None. Its own text ends in advice
    ("raise the cap") a trace cannot take, so the dependency list leads. When every dependency lies inside
    the untouched body, the trace's rows are not the cause: the scheduler accepts an untouched body
    entered drained only in a program with no indirect branch whose calls it can follow (a system call
    it proves, or a local call whose callee lies in the body and whose RET the return-address proof
    ties to its CALLs: sass_sched.vouch._local_calls)."""
    deps, seen = [], set()
    rows = []
    for p, c, note, ptxt, ctxt in found:
        p, note = int(p), note or ""
        key = (p, c, note) if p == -1 else (p, c)
        if key not in seen:
            seen.add(key)
            rows.append((p, int(c)))
            deps.append((note, " ".join(ptxt.split()), " ".join(ctxt.split())))
    if not deps:
        return None
    pairs = "; ".join(_dep_words(p, n, pt, ct) for (p, _c), (n, pt, ct) in list(zip(rows, deps))[:6])
    more = f" and {len(deps) - 6} more" if len(deps) > 6 else ""
    if body is not None and all(
            _row_local(p, n) and all(body.lo <= r < body.hi
                                     for r in (p, c) if r >= 0)
            for (p, c), (n, _pt, _ct) in zip(rows, deps)):
        why = (f"This kernel calls a system routine ({body.syscalls} call(s): "
               "vprintf from a printf, __assertfail from an assert), which that tolerance follows "
               "only where it proves the routine returns to the row after its call, and only in a "
               "program that calls no subroutine of its own beside it, so a build without the call "
               f"may trace ({_slots.NDEBUG_FIX})"
               if body.syscalls else
               f"This kernel calls a subroutine of its own ({body.calls} CALL/RET row(s)), such as ptxas's "
               "trap-only helpers around tcgen05.dealloc or an FP64 divide's slow path. That tolerance "
               "follows such a call only in the form ptxas writes it, where it can prove the call returns "
               "to the row right after it: an unguarded CALL.REL right below the MOV that sets its return "
               "address, a subroutine on the same side as the CALL (both in the untouched body, or both "
               "in the trace's copy), and an unguarded RET whose row above clears the address's upper "
               "half. A CALL or RET of this program, in the body or in the copy, is not in that form or "
               "could not be proven, so this kernel does not trace. A build without the call may trace. "
               "If the calls are only ptxas's trap-only helpers, which no build can drop, the gap is the "
               "tools' own, so please report the kernel"
               if body.calls else
               "The body could not be proven to run exactly as the kernel as "
               "compiled does, so that tolerance does not apply")
        return (
            "the scheduler-of-record refuses the compiler's own schedule inside the untouched original "
            f"body, not the trace's rows: {len(deps)} dependenc{'y' if len(deps) == 1 else 'ies'} "
            f"there stay uncovered ({pairs}{more}). It accepts them in the kernel as compiled, and "
            "across an untouched body only in a program with no indirect branch whose calls it can "
            "follow: a system call it proves, or a local call that stays in the body and returns where "
            f"the return-address proof says. {why}")
    # ",held": a held reader's window (a DMMA, a 64-bit convert, D61's SYNCS) is never floor-met
    if all("S4" in n and "nosb" in n and ("floor-met" in n or ",held" in n) for n, _p, _c in deps):
        roots = ", ".join(sorted({pt.split()[0] for _n, pt, _c in deps if pt}))
        return (
            f"the scheduler-of-record will not accept the traced copy: in {len(deps)} place(s) a later "
            f"row overwrites a register that a variable-latency instruction ({roots}) reads, with no "
            f"read scoreboard between them ({pairs}{more}). The compiler relies on the cycles that pass "
            "there, and the scheduler accepts that only across rows it finds unchanged; the trace's "
            "record rows sit inside those windows, and the wait they would need changes a control word "
            "of the kernel as compiled, which a trace never does. Nothing in the request avoids it")
    return (f"the scheduler-of-record cannot place the trace's rows without "
            f"changing a control word of the kernel as compiled: {len(deps)} "
            f"dependenc{'y' if len(deps) == 1 else 'ies'} stay uncovered "
            f"({pairs}{more}). The scheduler said: {deps[0][0]}")


# The way forward for rows short of dead registers that the spill (ktime D19's STL/LDL) cannot help either
DEAD_SPILL_HINT = ("the spill fallback, which frees a register around a record by STL/LDL as ktime "
                   "direct capture's D19 does, could not help at these rows either, and each row's reason "
                   "says why (help {topic: \"keys\", tool: \"sass_trace\"}); "
                   "trace a range of other rows, or a kernel with fewer "
                   "live registers")


def dead_untraced_refusal(function: str, n_rows: int, untraced: list,
                          profile_note: Optional[str] = None) -> SasstraceError:
    """The dead profile found no recorded row of ``function`` with the dead registers a record needs."""
    first = untraced[0] if untraced else {}
    lead = (f"{profile_note}. But " if profile_note else "")
    # the row as the SASS pane's # column and the reason's own words name it (1-based)
    at = f" (first: {row_ref(first['row'])}, {first.get('why')})" if "row" in first else ""
    return SasstraceError(
        "sasstrace_dead_registers",
        f"{lead}the dead profile can trace none of the {n_rows} recorded row(s) of {function!r}: "
        f"at each, too few registers are dead for a record's rows, an even pair and one more"
        f"{at}. Fix: {DEAD_SPILL_HINT}",
        detail={"untraced": len(untraced), "rows": n_rows, "hint": DEAD_SPILL_HINT,
                "first": first})
