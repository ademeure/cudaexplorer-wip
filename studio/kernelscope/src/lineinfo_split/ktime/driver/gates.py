"""D7 gate 2: the built shard equals the original modulo ktime's declared insertions."""
from __future__ import annotations

import contextlib
import json
import os
import re
import struct
from typing import Dict, List, Optional

from ... import operation_budget as budget_clock, stages
from .. import emit as emit_mod
from .. import epilogue as epi_mod
from .. import pristine as pristine_mod
from .. import reuse as reuse_mod
from .. import schedule as schedule_mod
from .. import verify as verify_mod
from .. import waits as waits_mod
from ..model import row_ref, rows_list, KtimeError, SELF_FAULT_TAIL
from .cubin_io import elf_section, syscall_offsets


def identity_refusal(e: KtimeError, shard) -> KtimeError:
    """The gate's refusal in words a user can act on: it caught ktime's edit, not the kernel."""
    if e.code != "ktime_identity_gate" or str(e).startswith("shard "):
        return e
    where = f"shard {shard}" if shard is not None else "the instrumented copy"
    return KtimeError(e.code,
                      f"{where}: ktime's identity gate could not show the instrumented kernel "
                      f"equals yours apart from the rows ktime declared it adds, so it refuses "
                      f"rather than time a different program. The gate says: {str(e).rstrip('.')}."
                      + SELF_FAULT_TAIL, e.detail)


@contextlib.contextmanager
def identity_words(shard):
    """Rewrite identity gate errors (``identity_refusal``), chained to the original."""
    try:
        yield
    except KtimeError as e:
        new = identity_refusal(e, shard)
        if new is e:
            raise
        raise new from e


def restored_waits_note(k, removed, inherited, moved=None, forced=0) -> str:
    """The note for wait bits ktime took back off kernel rows (D7 (f)), the waits it moved onto
    its own rows in their place (``moved``: {row: wait bits}) and the ``forced`` records the
    recheck let through because force shipped them: bookkeeping."""
    n_moved = sum(bin(int(bits)).count("1") for bits in (moved or {}).values())
    return (f"shard {k}: ktime took back the wait bits the scheduler added to {len(removed)} of "
            f"the kernel's row(s)"
            + (f", moved {n_moved} wait(s) onto ktime's own rows" if n_moved else "")
            + f", and re-checked the dependencies ({len(inherited)} of the "
            f"kernel's own register-reuse window(s) carried over"
            + (f", and {forced} record(s) that schedule \"force\" shipped unproven let through "
               f"as shipped" if forced else "")
            + "); nothing to do")


def _refuse_suspended_words(blob, before, after) -> None:
    """No changed control word ships on a suspended arch."""
    from rsi_core import edit_suspension as _es
    try:
        _es.refuse_changed_words(_es.cubin_sm(bytes(blob)), list(before), list(after),
                                 "ktime restored waits")
    except _es.SuspendedEditError as e:
        raise KtimeError("ktime_identity_gate", str(e)) from None


CONTROL_FIELDS = ("stall", "yield", "wr_barrier", "rd_barrier", "wait_mask")


def freed_controls(em, pcs, origins, pf) -> dict:
    """{base row: shipped [stall, yield, wr, rd, wait]} of each kernel row the build freed
    (``Emitter.freed``, the reported case repair). Empty when nothing was freed, or when the shipped rows do
    not line up with the kernel's (the gate then judges those rows as declared by no one, and
    refuses any change)."""
    if not getattr(em, "freed", None):
        return {}
    kept = [i for i, o in enumerate(origins or ()) if o not in (None, "new")]
    if len(kept) != len(pcs):
        return {}
    row_of = {pc: b for b, pc in enumerate(pcs)}
    return {row_of[o]: list(emit_mod.decode_his(pf.his[kept[row_of[o]]])[:5])
            for o in sorted(em.freed, key=row_of.__getitem__)}


def changed_rows(freed: dict, base_ctrl, texts, pcs) -> List[dict]:
    """The freed or raised rows whose control changed: ``{"pc", "sass", "before", "after"}``,
    each side holding only the fields that differ (CONTROL_FIELDS)."""
    out = []
    for b, after in sorted(freed.items()):
        before = list(base_ctrl[b][:5])
        diff = [k for k, (x, y) in enumerate(zip(before, after)) if x != y]
        if diff:
            out.append({"pc": pcs[b], "sass": texts[b],
                        "before": {CONTROL_FIELDS[k]: int(before[k]) for k in diff},
                        "after": {CONTROL_FIELDS[k]: int(after[k]) for k in diff}})
    return out


# apply-project's scheduler, on a compiler row it otherwise left alone and raised the stall of to
# cover a timing floor at the edit. kerneltools sassedit/sched.py _note_raised words it the first
# way and resize.py's print_sched_raised the second. Each names the kernel with %r, so in single
# quotes, or in double quotes when the name holds a single quote and no double quote; an older
# sched.py named none. Each line lists every row it names; one from before the fix for the reported case
# listed eight rows at most.
_RAISED_LINE = re.compile(r"raised the stall of (\d+) (?:untouched|compiler) row\(s\)"
                          r"(?: in ('[^']*'|\"[^\"]*\"))? to cover a floor"
                          r"(?: at the edit \(never lowered\))?: (.*)$")
_RAISED_ROW = re.compile(r"row (\d+) (\d+)->(\d+)")
# Before the fix for the reported case both printers listed only the first eight rows of a longer line (and
# resize.py then ", ..."), so the refusal names that older apply-project for a line that names
# more than eight rows and lists exactly eight. Its words name no issue, because a "#N" in a
# refusal reads back as a row (warning_codes.parse_provenance).
_OLD_LINE_ROWS = 8
_OLD_LINE_WHY = ("apply-project's printers listed at most eight rows a line until they were "
                 "changed to list every row, so the kerneltools that ran may be older than this "
                 "ktime, and both should come from one checkout")


def _line_kernel(m):
    """The kernel a raise line names, or None for a line that names none (an older sched.py's)."""
    return m.group(2)[1:-1] if m.group(2) else None


def stated_raises(apply_out: str, name, shard=0) -> List[tuple]:
    """[(shipped row, old stall, new stall)] of each row of the kernel ktime edited that
    apply-project's scheduler says it raised the stall of to cover a floor at ktime's edit
   , each once. ``name`` is what the scheduler's lines call that kernel (_line_name: its
    workspace file's stem), or None when no line can be tied to it. A line that names any
    other kernel states that kernel's rows and is left out. A line that names
    none comes from an older apply-project, and nothing else an apply prints shows which kernels
    it scheduled (it prints an exact-audit line only for a kernel whose audit kept findings or
    failed), so that line may be another kernel's and the gate refuses. A gate that cannot read
    the fact must not take the raise, so a line that names more rows than it lists, that does not
    read whole, or that names a kernel whose printed name holds a backslash (which %r escapes),
    refuses."""
    text = apply_out or ""
    lines = [m for m in map(_RAISED_LINE.search, text.splitlines()) if m]
    whole = text.count("raised the stall of") == len(lines)
    cut = []      # {named, listed, not_rows} of each line, naming this kernel or no kernel, that
                  # does not read whole
    parts = []    # the refusal's words for those lines, then for the older printers
    ours = False  # whether one of those lines names this kernel, rather than no kernel
    out = []
    unnamed = False
    for m in lines:
        kernel = _line_kernel(m)
        if kernel is not None and "\\" in kernel:
            # %r escapes a backslash, so the printed name is not the kernel's own spelling (both
            # printers use %r, so a line printed any other way is not theirs). The words leave the
            # name out, because the provenance parser reads rows, pcs and warps from any
            # text it does not see as quoted, and a name can reach here cut: %r escapes the single
            # quotes of a name holding both kinds, and _RAISED_LINE ends the name at the first of
            # them when the text after it reads as the rest of a raise line, so that piece, in the
            # quotes the line printed, would not close. They point to the detail instead, which
            # keeps the name as captured. The guard refuses inside this loop, before the refusal
            # for a line that does not read whole, so the words' "a row" rests on neither printer
            # printing a line that names no row (kerneltools' test_sched_refusal_fact.py pins the
            # fill's guard and resize.py's callers' path).
            raise KtimeError("ktime_identity_gate",
                             f"shard {shard}: apply-project's scheduler says it raised the stall "
                             f"of a row to cover a floor at ktime's edit in a kernel whose "
                             f"printed name holds a backslash (the detail's \"kernel\" gives the "
                             f"name as ktime read it from the line), and its printout escapes such "
                             f"a name, so ktime cannot tell which kernel that is and refuses",
                             detail={"reason": "sched_raised_kernel_name", "shard": shard,
                                     "kernel": kernel})
        if kernel is not None and kernel != name:
            continue   # another kernel's line: its rows, cut or whole, are not this kernel's
        listing = m.group(3).strip()
        rows = [_RAISED_ROW.fullmatch(f) for f in listing.split(", ")]
        named, listed = int(m.group(1)), sum(bool(r) for r in rows)
        if named != len(rows) or listed != len(rows):
            whole = False
            # splitting an empty listing gives one empty fragment, which is no part; in any other
            # listing every fragment that is not a row counts, an empty one too
            not_rows = len(rows) - listed if listing else 0
            cut.append({"named": named, "listed": listed, "not_rows": not_rows})
            parts.append(f"a line names {named} row(s) and lists {listed}"
                         + (f", plus {not_rows} part(s) that are not a row" if not_rows else ""))
            ours = ours or kernel is not None
        unnamed = unnamed or kernel is None
        out += [tuple(int(x) for x in r.groups()) for r in rows if r]
    if not whole:
        if any(c["named"] > _OLD_LINE_ROWS and c["listed"] == _OLD_LINE_ROWS for c in cut):
            parts.append(_OLD_LINE_WHY)
        why = f" ({'; '.join(parts)})" if parts else ""
        # "your kernel" only when a line that names this kernel is cut: a line that names no
        # kernel, or one the gate cannot match at all (which may not even say "to cover a
        # floor"), may be another kernel's
        said = ("says it raised the stall of a row of your kernel to cover a floor at ktime's edit"
                if ours else "printed a line about raising the stall of a row, perhaps one of your "
                             "kernel's")
        raise KtimeError("ktime_identity_gate",
                         f"shard {shard}: apply-project's scheduler {said}, and ktime cannot read "
                         f"from what it printed which rows and stalls those are{why}, so it cannot "
                         f"vouch for the raise and refuses",
                         detail={"reason": "sched_raised_unreadable", "shard": shard,
                                 "lines": cut})
    if unnamed:
        raise KtimeError("ktime_identity_gate",
                         f"shard {shard}: apply-project's scheduler says it raised the stall of a "
                         f"row to cover a floor at ktime's edit in a line that names no kernel, "
                         f"and nothing else the apply printed shows which kernels it scheduled, so "
                         f"ktime cannot tell whose rows that line means and refuses; an "
                         f"apply-project whose scheduler names the kernel on that line is needed",
                         detail={"reason": "sched_raised_kernel_unknown", "shard": shard})
    return list(dict.fromkeys(out))


def raised_controls(apply_out: str, name, origins, pcs, base_ctrl, declared: dict,
                    shipped_stalls, shard=0) -> dict:
    """{base row: [stall, yield, wr, rd, wait]} of each row of the kernel ktime edited (which the
    scheduler's lines call ``name``, stated_raises) whose stall apply-project's scheduler raised
    to cover a floor at ktime's edit: the kernel's own
    control word with only its stall replaced, by exactly the stated one, so the gate's declared
    path passes that stall and nothing else.

    The printed lines can be stale: an earlier attempt's line stays beside the shipped one's,
    and a padded exact round's line keeps the row numbers from before the pads. So the
    lines count only where a raise can matter: on a kernel row whose shipped stall
    (``shipped_stalls``, by shipped row) is not the one the identity check expects, which is
    ktime's or the freed path's declared stall, else your kernel's own. When no kernel row is
    such, the lines are not read at all, as main never reads them, and the identity check judges
    the shipped words alone. Else only the stated raises on such a row that carry exactly its
    shipped stall count. The row is declared when one of them raises it from your kernel's own
    stall, and refuses when none does: when ktime declared that row's control itself, when the
    stated old stall is not the kernel's, or when it is not a raise. A declared raise also
    refuses under schedule "proven", which changes no row of your kernel. Every other stated
    raise is left out, so the identity check holds its row to the word it expects. Each refusal
    names the shard, and its detail says which check refused."""
    kept = [i for i, o in enumerate(origins or ()) if o not in (None, "new")]
    base_of = {p: b for b, p in enumerate(kept)} if len(kept) == len(pcs) else {}
    moved = {p for p, b in base_of.items() if p < len(shipped_stalls)
             and shipped_stalls[p] != (declared[b] if b in declared else base_ctrl[b])[0]}
    if not moved:
        return {}
    stated = [(row, old, new) for row, old, new in stated_raises(apply_out, name, shard)
              if row in moved and shipped_stalls[row] == new]
    out = {}
    for row, old, new in stated:
        b = base_of[row]
        own = base_ctrl[b][0]
        if b in out:
            continue
        if b not in declared and new > own and (row, own, new) in stated:
            # the shipped raise, from your kernel's own stall; an earlier attempt's line for
            # the same row from another stall is beside it
            out[b] = [new] + list(base_ctrl[b][1:5])
            continue
        what = f"patched row {row_ref(row)} ({old} -> {new})"
        if b in declared:
            check, why = "ktime_declared", "whose control word ktime set itself"
        elif old != own:
            check, why = "old_stall", f"whose stall in your kernel is {own}, not {old}"
        else:
            check, why = "not_raised", "and that is no raise"
        raise KtimeError("ktime_identity_gate",
                         f"shard {shard}: apply-project's scheduler says it raised the stall of "
                         f"{what} to cover a floor at ktime's edit, {why}, so ktime cannot vouch "
                         f"for the raise",
                         detail={"reason": "sched_raised_row", "check": check, "shard": shard,
                                 "row": row, "pc": pcs[b], "old": old, "new": new})
    if out and schedule_mod.current() == schedule_mod.PROVEN:
        rows = ", ".join(f"{pcs[b]} {base_ctrl[b][0]} -> {c[0]}" for b, c in sorted(out.items()))
        raise KtimeError("ktime_sched_verify",
                         f"shard {shard}: apply-project's scheduler raised the stall of "
                         f"{len(out)} row(s) of your kernel to cover a timing floor at ktime's "
                         f"edit ({rows}), and schedule \"proven\" changes no row of your kernel, "
                         f"so ktime refuses. A hang capture and the stage 2 of a dual copy or of a "
                         f"block range build as \"proven\" whatever schedule says, so there the "
                         f"raise always refuses. Fix: schedule \"repair\" (the default) times the "
                         f"kernel with that raise and labels the run as measured on a changed "
                         f"kernel; for a dual copy, dual_copy \"off\" builds the single copy, which "
                         f"repair can time; for a block range, a blocks value that names every "
                         f"block is the ordinary build, which repair can time",
                         detail={"reason": "sched_raised", "schedule": schedule_mod.PROVEN,
                                 "shard": shard, "rows": [pcs[b] for b in sorted(out)],
                                 "stalls": [[base_ctrl[b][0], c[0]]
                                            for b, c in sorted(out.items())]})
    return out


@stages.span("identity")
def identity_gate(job: dict, facts, pf, em, pcs, n_rows: int, function: str,
                  dump_dir: str, out_path: str, warnings: List[str], k,
                  ledger_out: Optional[dict] = None) -> dict:
    """D7 gate 2 over one built shard: restore the declared kernel waits, verify identity modulo
    the declared insertions and control deltas, then commit the restored words. Every capture
    mode runs it, hang included. ``ledger_out`` receives the shard's :func:`row_ledger`, made from
    the gate's own origins and read-back addresses."""
    base_ctrl = [emit_mod.decode_his(h) for h in facts.his]
    declared = {}
    for origin, c in em._replaced.items():
        declared[pcs.index(origin)] = [c["stall"], c["yield"], c["wr_barrier"], c["rd_barrier"],
                                       c["wait_mask"]]
    origin_notes: List[str] = []
    origins = read_origins(dump_dir, function, len(pf.texts), origin_notes)
    warnings.extend(origin_notes)
    # repair: a kernel row the build freed ships the control apply-project's scheduler
    # proved, so the restore keeps it and the gate takes it
    freed = freed_controls(em, pcs, origins, pf)
    declared.update(freed)
    # a kernel row whose stall the scheduler says it raised to cover a floor at ktime's
    # edit ships exactly that stall, and nothing else of its control changes
    stated = stated_reuse(job.get("apply_out", ""), dump_dir, function)
    raised = raised_controls(job.get("apply_out", ""), _line_name(dump_dir, function), origins,
                             pcs, base_ctrl, declared,
                             [emit_mod.decode_his(h)[0] for h in pf.his], shard=k)
    declared.update(raised)
    # D18 stage 2: origins in the original, through stage 1 (built when a judge asks).
    judge = job.get("dual_judge")
    stage = job.get("dual_stage") or judge
    composed = (pristine_mod.Composed(origins, facts, stage) if stage is not None else None)
    # no inserted branch ships under its nvidia_mimicry floor. Stage 1's rows count as ours,
    # but a copy row the copy image maps to its original is that kernel row.
    exit_vote_guard(job.get("apply_out", ""), function, pf.texts, origins,
                    compose=((lambda: composed.kernel_view(pf, facts.arch))
                             if composed is not None else None))
    ins_texts, ins_labels = em.inserted_ledger(n_rows)
    gate_kw = dict(patched_origins=origins, base_addrs=facts.addrs,
                   patched_addrs=pf.addrs, function=facts.function,
                   # the CALLs EIATTR_SYSCALL_OFFSETS lists get the system-call ABI
                   syscalls=frozenset(facts.syscalls or ()),
                   inserted_labels=ins_labels,
                   # a system call's LEPC form needs R20:R21 unwritten up to its CALL
                   base_writes=[m[1] for m in facts.metas],
                   patched_writes=[m[1] for m in pf.metas],
                   # the only rows a yield change may pass
                   yield_raised=frozenset(pcs.index(o)
                                          for o in em.yield_raised),
                   # the last stores whose read barrier the emitter set (D5)
                   read_barrier_set=frozenset(
                       pcs.index(o) for o in getattr(em, "read_barrier_set", ())))
    waived_restore: list = []
    # every listed system CALL waits on the lifetime entry timer's barrier (None: none)
    drain_bar = (getattr(em, "entry_timer", None) or (None, None))[1]
    # in force's second build, the records this shard's own apply-project shipped
    # unproven pass the restore's recheck again; without force there is no such list
    forced = None
    if schedule_mod.forcing_now():
        from . import workflow
        forced = waits_mod.forced_keys(workflow.forced_records(
            job.get("apply_out", ""), _line_name(dump_dir, function)))
    forced_passed: list = []
    # D18: a vouched original arms stage 2's restore with stage 2's judge.
    moved: dict = {}
    words, removed, inherited = waits_mod.restore(
        facts, pf, origins, declared,
        drains=verify_mod.syscall_drains(gate_kw["syscalls"], drain_bar),
        waive_pristine=bool(job.get("waive_pristine")),
        stores_private=bool(job.get("stores_private")),
        waived_out=waived_restore,
        against=(judge.facts, composed) if judge is not None else None,
        moved_out=moved, forced=forced, forced_out=forced_passed)
    # D7 pristine pairs: a hazard the original also has is the compiler's; every pair
    # apply-project waived is rechecked on the shipped words.
    waived = pristine_mod.report_waived(
        waived_restore, judge.facts if judge is not None else facts, warnings)
    if stage is not None:
        # D18: stage 2's waived pairs judged against the original through composed rows;
        # nothing waived means nothing composed and no new refusal.
        pairs = pristine_mod.waived_pairs(job.get("apply_out", ""))
        if pairs and judge is None:
            raise KtimeError("ktime_sched_verify",
                             f"apply-project waived {len(pairs)} pair(s) as "
                             f"{pristine_mod.PRISTINE_NOTE} in a dual copy's stage 2 whose "
                             f"original nobody vouched for, so there is nothing to judge them "
                             f"against; ktime refuses",
                             detail={"reason": "waived_pair_unvouched", "n": len(pairs)})
        if pairs:
            waived += pristine_mod.recheck(
                job.get("apply_out", ""), judge.facts, pf, words, composed(), warnings,
                private_rows=(pristine_mod.own_store_rows(pf.texts, origins)
                              if job.get("stores_private") else frozenset()),
                pc_map=pristine_mod.mid_pc_map(facts.addrs, judge.mid_origins),
                # the copy's twins, judged on the copy image (THE COPY MAP)
                copy_of=composed.copy_of(), copy_pcs=judge.copy_pcs)
    else:
        # ktime's own stamp stores, by row: every inserted row of a single-copy shard is ours.
        waived += pristine_mod.recheck(
            job.get("apply_out", ""), facts, pf, words, origins, warnings,
            private_rows=(pristine_mod.own_store_rows(pf.texts, origins)
                          if job.get("stores_private") else frozenset()))
    ctrl = [emit_mod.decode_his(h) for h in words]
    # THE UP SAVE: every save and restore of the uniform predicates stands in its site, on
    # the words that ship
    exit_up_pair_gate(pf.texts, origins, ctrl,
                      saved=bool(getattr(job.get("skit"), "up_saved", False)),
                      restore=epi_mod.EXIT_UP_RESTORE)
    # THE P SAVE: every save and restore of a vector P stands in its counting site
    exit_p_pair_gate(pf.texts, origins, ctrl,
                     saved=bool(getattr(job.get("skit"), "p_saved", False)),
                     restore=epi_mod.EXIT_P_RESTORE)
    with identity_words(k):
        # A jump table (D13): each BRX's record names the same rows, moved.
        tables = jump_table_gate(facts, pf, origins)
        kept_rows: list = []
        verdict = verify_mod.check_identity(
            facts.texts, base_ctrl, pf.texts, ctrl,
            ins_texts, declared, **gate_kw, syscall_drain_bar=drain_bar,
            jump_table_rows=frozenset(tables.get("rows", ())),
            base_indirect=getattr(facts, "brx_targets", None) or None,
            # the shard's own jump-table record (read_back_pending), for its LEPC proofs
            patched_indirect=getattr(pf, "brx_targets", None) or None,
            kept_out=kept_rows, reuse_cleared=frozenset(em.reuse_cleared),
            words=(facts.ics, pf.ics), freed_rows=frozenset(freed),
            # the flags apply-project's own .reuse check cleared: those bits may go, no other.
            # The arch names an inserted row's reuse ports; without one, a stated clear there refuses
            reuse_stated=stated, arch=getattr(facts, "arch", None))
        sys_record = _syscall_list_gate(facts, pf, out_path, function)
    # D17 THE GAP CHECK: a kernel row whose shipped stall is below the original's has at least
    # the difference in ktime's rows behind it on its fall-through (refuses "gap_shrunk"). A row
    # the reported case's schedule freed is judged from the compiler's stall too: the scheduler of record
    # runs in exact mode, which checks no latency floor (sass-isa KNOWN_DEFECTS D145, D148), so
    # only this check keeps a freed row's fixed-latency spacing.
    verdict["gaps"] = verify_mod.check_gaps(facts.texts, base_ctrl, pf.texts, ctrl, kept_rows)
    if freed:
        verdict["freed_rows"] = changed_rows(freed, base_ctrl, facts.texts, pcs)
    if raised:
        verdict["raised_rows"] = changed_rows(raised, base_ctrl, facts.texts, pcs)
    if sys_record:
        verdict["syscalls"] = sys_record
    if tables:
        verdict["jump_tables"] = tables
    if waived:
        verdict["waived_pristine"] = waived
    if words != list(pf.his):
        # Control-only edit after both checks: verify each source word before writing it.
        with open(out_path, "rb") as handle:
            blob = bytearray(handle.read())
        section = elf_section(blob, ".text." + function)
        if section is None:
            raise KtimeError("ktime_identity_gate", "missing shard text section")
        offset, size = section
        for row, (old, new) in enumerate(zip(pf.his, words)):
            if old == new:
                continue
            pc = pf.addrs[row]
            pos = offset + pc + 8
            if pc < 0 or pc + 16 > size or struct.unpack_from("<Q", blob, pos)[0] != old:
                raise KtimeError("ktime_identity_gate",
                                 "shard control word changed during verification")
            struct.pack_into("<Q", blob, pos, new)
        _refuse_suspended_words(blob, pf.his, words)
        with open(out_path, "wb") as handle:
            handle.write(blob)
        pf.his = words
        pf.ics = [(ic & ((1 << 64) - 1)) | (h << 64) for ic, h in zip(pf.ics, words)]
        for row, h in enumerate(words):
            pf.ctrl[row][4] = (h >> 52) & 63
    if forced_passed:
        # the records force shipped that the recheck found again and let through, also
        # when only the system-call drains made the recheck run
        from ..refusal_text import hazard_record
        verdict["forced_in_restore"] = [hazard_record(h, pf.texts, origins)
                                        for h in forced_passed]
    if removed or moved:
        verdict["restored_waits"] = removed
        verdict["original_war_observations"] = inherited
        if moved:
            # {shard row: wait bits} ktime put on its own rows for the kernel rows' sake
            verdict["moved_waits"] = moved
        warnings.append(restored_waits_note(k, removed, inherited, moved, len(forced_passed)))
    if job.get("timed_copy") is not None:
        # D20: an untimed block runs the entry test and the compiler's rows, checked on the
        # words that ship (after the restore above wrote them).
        from .. import blocks as blocks_mod
        with open(out_path, "rb") as handle:
            shipped = handle.read()
        verdict["original_body"] = blocks_mod.shipped_original_gate(
            blocks_mod.text_words(shipped, function), origins, job["timed_copy"], stage.facts,
            facts.arch, reuse_stated=stated)
    if ledger_out is not None:
        # the restore above rewrote control words only, so pf.addrs are the shipped cubin's
        ledger_out.update(row_ledger(origins, pf.addrs, verdict.get("inserted"), origin_notes))
    return verdict


def row_ledger(origins, addrs, inserted, notes: List[str]) -> dict:
    """D11's row ledger of one shard, ``{"led", "notes"}``. ``led`` is ``{"new_pcs", "pc_map"}`` or
    None: ``new_pcs`` are the rows the engine inserted, and ``pc_map`` maps every original row's
    address to its shard address, since the measured waits are keyed to the original program.
    ``origins`` are the gate's (:func:`read_origins`: the apply pass's workspace jsonl is the
    authority on each row's origin, since a text match would be fooled by a CS2R the user wrote),
    ``addrs`` the shard's addresses by row, ``inserted`` the identity gate's count of inserted rows
    and ``notes`` what reading the origins noted. A count that disagrees with the gate, or one
    original row named twice, records no map and says why."""
    notes = list(notes)
    if origins is None:
        return {"led": None, "notes": notes}
    new = [i for i, o in enumerate(origins) if o == "new"]
    if inserted is not None and len(new) != inserted:
        notes.append(f"the row ledger shows {len(new)} inserted rows and "
                     f"the identity gate counted {inserted}; no row is marked")
        return {"led": None, "notes": notes}
    pc_map: Optional[dict] = {}
    for i, o in enumerate(origins):
        if o == "new":
            continue
        if o in pc_map:
            notes.append(f"the row ledger names the original row at {o} twice; "
                         "no row map is recorded")
            pc_map = None
            break
        pc_map[o] = "0x%x" % int(addrs[i])
    return {"led": {"new_pcs": ["0x%x" % int(addrs[i]) for i in new], "pc_map": pc_map},
            "notes": notes}


# apply-project's exact-audit line: ``sched-audit@1 {"kernel", "findings", "rows", "all_rows"}``.
# ``rows`` is cut at AUDIT_ROWS_CAP without a word; ``all_rows`` lists every one.
AUDIT_TAG = "sched-audit@1"
AUDIT_ROWS_CAP = 16
# The control-flow roots ktime inserts.
_GUARDED_CF_ROOTS = ("BRA", "EXIT")
# What reading an exact-audit line raises when ktime cannot read it (_audit_line).
_UNREADABLE = (ValueError, KeyError, TypeError, OverflowError)


def _audit_line(line: str) -> tuple:
    """``(record, kernel, rows, whole)`` of one exact-audit line, every field checked; one of
    _UNREADABLE when ktime cannot read it. ``whole``: ``all_rows`` listed every row."""
    rec = json.loads(line[len(AUDIT_TAG) + 1:])
    kernel = rec["kernel"]
    if not isinstance(kernel, str):
        raise ValueError("the kernel is not a name")
    whole = "all_rows" in rec
    raw = rec["all_rows" if whole else "rows"]
    if not isinstance(raw, list) or not all(
            isinstance(r, int) and not isinstance(r, bool) for r in raw):
        raise ValueError("rows are not a list of integers")
    int(rec["findings"])
    return rec, kernel, list(raw), whole


def audit_unjudged(apply_out: str, function: str) -> bool:
    """Does ``apply_out`` hold an exact audit line that cannot be read, or one saying the audit
    of ``function`` could not run, or a waiver line that cannot be read? Their gates
    (exit_vote_guard, dual.copy_audit_gate, pristine.waived_pairs) note and refuse each, so the
    attempt memo keeps no such shard (memo.keep_shard): a retry asks a worker again instead of
    replaying it. Read as exit_vote_guard reads it: another kernel's audit error passes."""
    for line in (apply_out or "").splitlines():
        if line.startswith(AUDIT_TAG + " "):
            try:
                rec, kernel, _rows, _whole = _audit_line(line)
            except _UNREADABLE:
                return True
            if kernel == function and rec.get("error"):
                return True
    try:
        pristine_mod.waived_pairs(apply_out)
    except KtimeError as e:
        return (e.detail or {}).get("reason") == "waived_pair_unreadable"
    return False


def exit_vote_guard(apply_out: str, function: str, texts, origins, compose=None) -> None:
    """THE AUDIT GUARD: refuse a shard whose exact audit (the exact build against nvidia_mimicry's
    floors) has a finding whose consumer
    is a control-flow row ktime inserted: such a branch may read a stale predicate (on sm_90a
    exact spaced a counted site's ULOP3 -> BRA.U under the walk's floor). Kernel-row findings are
    the compiler's own: this guard passes them and warns of none.

    Fail closed: without ``all_rows`` a capped ``rows`` list may hide rows; an audit error, an
    unreadable line, or a control-flow finding without row origins all refuse. ``compose`` (D18
    stage 2, ``pristine.Composed.kernel_view``) maps rows to the original, read once a finding
    is listed: a row stage 1 inserted (the prologue's, the copy's tail, the jump-table chain, a
    copy row that is no faithful clone) counts as ours; a copy row the copy image maps to its
    original is that kernel row (ptxas's own branch, under the same floor there: passed)."""
    rows: set = set()
    capped = False
    for line in (apply_out or "").splitlines():
        if not line.startswith(AUDIT_TAG + " "):
            continue
        try:
            rec, kernel, got, whole = _audit_line(line)
        except _UNREADABLE as e:
            # as dual.copy_audit_gate's twins: an audit not read, or not run, judged nothing
            raise budget_clock.transient(KtimeError(
                "ktime_sched_verify",
                f"apply-project printed a {AUDIT_TAG} line ktime cannot read ({e}): "
                f"{line[:200]!r}; an inserted branch the exact audit flagged would "
                f"go unseen")) from e
        if kernel != function:
            continue
        if rec.get("error"):
            raise budget_clock.transient(KtimeError(
                "ktime_sched_verify",
                f"the exact audit of the shard could not run "
                f"({str(rec['error'])[:200]}), so no inserted branch's floor was "
                f"checked; the shard refuses"))
        rows.update(got)
        capped = capped or (not whole and len(got) >= AUDIT_ROWS_CAP)
    if not rows:
        return
    if compose is not None:
        try:
            origins = compose()
        except KtimeError:
            origins = None
    n = len(texts)

    def cf(i):
        return 0 <= i < n and emit_mod._root(str(texts[i])) in _GUARDED_CF_ROOTS

    def named(rows_):
        return ", ".join(f"patched {row_ref(i)} ({str(texts[i]).strip()})" for i in rows_[:8])

    if origins is None:
        bad = sorted(i for i in rows if cf(i))
        if bad:
            raise KtimeError("ktime_sched_verify",
                             f"the exact audit flags control flow at {named(bad)} and the build "
                             f"has no row origins to tell an inserted branch from the kernel's (a "
                             f"branch of ours under its floor may read a stale predicate)")
        if capped:
            # A cut list may hide a row above its last one, and without origins it may be ours.
            top = max(rows)
            hidden = [i for i in range(top + 1, n) if cf(i)]
            if hidden:
                raise KtimeError("ktime_sched_verify",
                                 f"the exact audit's list stops at {AUDIT_ROWS_CAP} rows (the "
                                 f"last at patched {row_ref(top)}) and may hide control flow "
                                 f"above it ({named(hidden)}); the build has no row origins to "
                                 f"tell an inserted branch from the kernel's and this kernelbox "
                                 f"prints no all_rows (an older install), so "
                                 f"the shard refuses: update KernelBox")
        return

    def inserted_cf(i):
        return cf(i) and i < len(origins) and origins[i] == "new"

    bad = sorted(i for i in rows if inserted_cf(i))
    if bad:
        raise KtimeError("ktime_sched_verify",
                         f"the exact audit puts inserted control flow at {named(bad)} under their "
                         f"nvidia_mimicry floor: a branch of ours may read a stale predicate (the "
                         f"exit-vote floor check)")
    if capped:
        top = max(rows)
        hidden = [i for i in range(top + 1, n) if inserted_cf(i)]
        if hidden:
            raise KtimeError("ktime_sched_verify",
                             f"the exact audit's list stops at {AUDIT_ROWS_CAP} rows (the last at "
                             f"patched {row_ref(top)}) and may hide inserted control flow above "
                             f"it ({named(hidden)}); this kernelbox prints no all_rows (an "
                             f"older install), so the shard refuses: update "
                             f"KernelBox")


# THE UP SAVE's rows as a shard's listing prints them.
_UP_SAVE_ROW = re.compile(r"UP2UR\.B3 UR(\d+), UPR, UR(\d+), 0xff")
_UP_RESTORE_ROW = re.compile(r"UR2UP UPR, UR(\d+)\.B3")
_UP_VOTE_ROW = re.compile(r"VOTEU\.ALL UP([0-6]), (!?P[0-6])")
_UP_BRANCH_ROW = re.compile(r"BRA\.U UP([0-6]), ")
_UP_SPACER_ROW = re.compile(r"UMOV UR(\d+), ")
_GUARDED_EXIT_ROW = re.compile(r"@(!?P[0-6]) (?:EXIT|KILL)")   # a KILL leaves too


def exit_up_pair_gate(texts, origins, ctrl, *, saved: bool, restore: bool = True) -> int:
    """THE UP SAVE on the rows that ship, so the pair is proven, never skipped: each save of
    the uniform predicates ktime inserted (``UP2UR.B3 URs, UPR, URs, 0xff``) sits in exactly the
    site epilogue.exit_site_rows builds. Behind our NOP, shipped at a stall of at least
    EXIT_UP_SETTLE_STALL, come the save, our vote into a UP (``VOTEU.ALL UPk, Pm``), our exit-word
    UMOV into another UR than URs at a stall of at least the vote spacer's, our ``BRA.U UPk``, our
    ``UR2UP UPR, URs.B3`` from the same UR at a stall of at least EXIT_UP_RESTORE_STALL, and then
    the kernel's own ``@Pm EXIT`` (or ``@Pm KILL``) with the vote's guard. Every restore
    ktime inserted belongs to such a site, no UP2UR or UR2UP of ours has any other form, a shard
    whose kit saves nothing
    (``saved`` False) has no pair, and in a shard whose kit saves, every vote of ours stands in a
    proven site, because its UP is one the kernel keeps live. ``ctrl``: the shipped control words
    ([stall, ...] per row). ``restore`` False checks a test's negative build, the same site with no
    restore (epilogue.EXIT_UP_RESTORE). Returns the number of sites proven."""
    n = len(texts)

    def text(i):
        return " ".join(str(texts[i]).split(";", 1)[0].split())

    if origins is None:
        if saved:
            raise KtimeError("ktime_sched_verify",
                             "the shard saves the uniform predicates around a guarded EXIT, and "
                             "the build has no row origins to tell its save and restore from a "
                             "pair the kernel wrote itself, so the pair is not proven; the shard "
                             "refuses")
        return 0

    def ours(i):
        return 0 <= i < n and i < len(origins) and origins[i] == "new"

    mine = [i for i in range(n) if ours(i) and (_UP_SAVE_ROW.fullmatch(text(i))
                                                or _UP_RESTORE_ROW.fullmatch(text(i)))]
    odd = [i for i in range(n) if ours(i) and i not in mine
           and emit_mod._root(text(i)) in ("UP2UR", "UR2UP")]
    if odd:
        raise KtimeError("ktime_sched_verify",
                         f"the shard ships a uniform predicate move at patched {row_ref(odd[0])} "
                         f"({text(odd[0])}) in a form THE UP SAVE does not use (emitter bug)")
    if mine and not saved:
        raise KtimeError("ktime_sched_verify",
                         f"the shard ships a save or restore of the uniform predicates at "
                         f"patched {row_ref(mine[0])} ({text(mine[0])}) and its kit saves none "
                         f"(emitter bug)")
    proven, paired, sites = 0, set(), set()   # sites: the vote row of each proven site
    for i in mine:
        save = _UP_SAVE_ROW.fullmatch(text(i))
        if save is None:
            continue   # a restore: checked with its save's site
        last = i + (4 if restore else 3)
        x = last + 1   # the kernel's EXIT or KILL
        ok = (save.group(1) == save.group(2) and ours(i - 1) and x < n and not ours(x)
              and all(ours(j) for j in range(i, last + 1)))
        if ok:
            vote = _UP_VOTE_ROW.fullmatch(text(i + 1))
            branch = _UP_BRANCH_ROW.match(text(i + 3))
            leave = _GUARDED_EXIT_ROW.fullmatch(text(x))
            spacer = _UP_SPACER_ROW.match(text(i + 2))
            ok = (text(i - 1) == "NOP" and int(ctrl[i - 1][0]) >= epi_mod.EXIT_UP_SETTLE_STALL
                  and vote is not None and branch is not None and leave is not None
                  and branch.group(1) == vote.group(1) and leave.group(1) == vote.group(2)
                  and spacer is not None and spacer.group(1) != save.group(1)
                  and int(ctrl[i + 2][0]) >= epi_mod.EXIT_VOTE_SPACER_STALL)
        if ok and restore:
            back = _UP_RESTORE_ROW.fullmatch(text(i + 4))
            ok = (back is not None and back.group(1) == save.group(1)
                  and int(ctrl[i + 4][0]) >= epi_mod.EXIT_UP_RESTORE_STALL)
            paired.add(i + 4)
        if not ok:
            raise KtimeError("ktime_sched_verify",
                             f"the save of the uniform predicates at patched {row_ref(i)} "
                             f"({text(i)}) does not stand in its site: a pinned NOP, the save, "
                             f"the vote, the spacer into another UR, the branch and the restore "
                             f"from the save's UR, right in front of the guarded EXIT the vote "
                             f"reads (epilogue.exit_site_rows); a stale or lost uniform predicate "
                             f"would follow, so the shard refuses")
        proven += 1
        sites.add(i + 1)
    if saved:
        # The kit's vote UP is live in the kernel, so a vote of ours outside a proven site (one
        # site's pair left out while another's stands) would change the kernel's predicate.
        bare = [i for i in range(n) if ours(i) and _UP_VOTE_ROW.fullmatch(text(i))
                and i not in sites]
        if bare:
            raise KtimeError("ktime_sched_verify",
                             f"the vote at patched {row_ref(bare[0])} ({text(bare[0])}) writes a "
                             f"uniform predicate the kernel keeps live, and no save and restore "
                             f"stand around it, so the shard refuses")
    stray = [i for i in mine if _UP_RESTORE_ROW.fullmatch(text(i)) and i not in paired]
    if stray:
        raise KtimeError("ktime_sched_verify",
                         f"the restore of the uniform predicates at patched {row_ref(stray[0])} "
                         f"({text(stray[0])}) follows no save of its site (emitter bug)")
    if saved and not proven:
        # Every guarded EXIT of a saving kit has a site, so a shard with none read its rows wrong.
        raise KtimeError("ktime_sched_verify",
                         "the shard's kit saves the uniform predicates around its guarded EXITs, "
                         "and no save stands in the rows that ship, so the pair is not proven; "
                         "the shard refuses")
    return proven


# THE P SAVE's completion test and restore as a shard's listing prints them.
_P_TEST_ROW, _P_RESTORE_ROW = epi_mod.P_SITE_ROW["test"], epi_mod.P_SITE_ROW["restore"]


def exit_p_pair_gate(texts, origins, ctrl, *, saved: bool, restore: bool = True) -> int:
    """THE P SAVE on the rows that ship, so the pair is proven, never skipped: each P2R
    ktime inserted sits in exactly the counting site epilogue._counting_site_rows builds
    (epilogue.p_save_site). ``P2R Rs, PR, RZ, 1 << k`` comes first, then our ballot
    (``VOTEU.ANY URt, UPT, Pm``) and count (``ULOP3.LUT URr, URr, URt, URZ, 0x30, !UPT``), our
    completion test into Pk from URr, our exit-word UMOV, our ``@Pk BRA`` and our
    ``ISETP.NE.AND Pk, PT, Rs, RZ, PT``, and then a kernel row: the EXIT, or the branch or BSYNC
    a copy of the site stands in front of. Pk is none of the predicates our ballot and a
    two-guard PLOP3 in front of the save name, nor that kernel row's guard. Every restore of
    that form ktime inserted belongs to such a site, a shard whose kit saves nothing (``saved``
    False) has neither, and in a shard whose kit saves, every completion test of ours stands in
    a proven site, because its P is one the kernel keeps live.
    The site's rows are SCHED, so the scheduler's words carry its timing and the verifier checks
    them like any rows of ours; this gate proves the shape, and on ``ctrl``, the shipped control
    words, that no row after the ballot, up to the branch, waits on a scoreboard (the counted
    site's window rule, KTIME_PLAN.md D5; a wait on the ballot is spent before it issues).
    ``restore`` False checks a test's negative build, the same
    site with no restore (epilogue.EXIT_P_RESTORE). Returns the number of sites proven."""
    n = len(texts)

    def text(i):
        return " ".join(str(texts[i]).split(";", 1)[0].split())

    if origins is None:
        if saved:
            raise KtimeError("ktime_sched_verify",
                             "the shard saves a predicate around its counting sites' completion "
                             "test, and the build has no row origins to tell its save and restore "
                             "from rows the kernel wrote itself, so the pair is not proven; the "
                             "shard refuses")
        return 0

    def ours(i):
        return 0 <= i < n and i < len(origins) and origins[i] == "new"

    saves = [i for i in range(n) if ours(i) and emit_mod._root(text(i)) == "P2R"]
    restores = [i for i in range(n) if ours(i) and _P_RESTORE_ROW.fullmatch(text(i))]
    if (saves or restores) and not saved:
        first = min(saves + restores)
        raise KtimeError("ktime_sched_verify",
                         f"the shard ships a save or restore of a predicate at patched "
                         f"{row_ref(first)} ({text(first)}) and its kit saves none (emitter bug)")
    proven, paired, sites = 0, set(), set()   # sites: the completion test of each proven site
    for i in saves:
        site = epi_mod.p_save_site(text, n, i, restore)
        x = n if site is None else site.last + 1   # the kernel's row the site stands in front of
        ok = (site is not None and x < n and not ours(x)
              and all(ours(j) for j in range(site.first, x)))
        if ok:
            named = set()
            if ours(site.first - 1) and emit_mod._root(text(site.first - 1)) == "PLOP3":
                named |= {int(p) for p in epi_mod.P_NAMED.findall(text(site.first - 1))}
            guard = text(x).split(None, 1)[0] if text(x).startswith("@") else ""
            named |= {int(p) for p in epi_mod.P_NAMED.findall(guard)}
            ok = site.k not in named
        if not ok:
            raise KtimeError("ktime_sched_verify",
                             f"the save of a predicate at patched {row_ref(i)} ({text(i)}) does "
                             f"not stand in its counting site: the save, the ballot, the count, "
                             f"the completion test into the saved P, the exit word, the branch on "
                             f"that P and the restore from the save's R, right in front of a row "
                             f"of the kernel, with the saved P no guard there and named neither by "
                             f"our ballot nor by anything of ours in front of the save "
                             f"(epilogue._counting_site_rows); a lost or stale predicate would "
                             f"follow, so the shard refuses")
        # The counted window runs from the ballot's issue to the branch. A wait on the ballot is
        # spent before it issues (any counted site's ballot may wait for the EXIT guard's
        # writer), so the rows after it are the ones that must not wait.
        waited = [j for j in range(site.first + 2, site.branch + 1) if int(ctrl[j][4])]
        if waited:
            raise KtimeError("ktime_sched_verify",
                             f"the counting site of the predicate save at patched {row_ref(i)} "
                             f"waits on a scoreboard at patched {row_ref(waited[0])} "
                             f"({text(waited[0])}), after its ballot and before its branch: the "
                             f"other lane group of a split warp could run there and miss the "
                             f"count, so the shard refuses")
        if restore:
            paired.add(site.last)
        proven += 1
        sites.add(site.test)
    if saved:
        # The kit's completion test writes a P the kernel keeps live, so a test of ours outside a
        # proven site (one site's pair left out while another's stands) would change it.
        bare = [i for i in range(n) if ours(i) and _P_TEST_ROW.fullmatch(text(i))
                and i not in sites]
        if bare:
            raise KtimeError("ktime_sched_verify",
                             f"the completion test at patched {row_ref(bare[0])} "
                             f"({text(bare[0])}) writes a predicate the kernel keeps live, and no "
                             f"save and restore stand around it, so the shard refuses")
    stray = [i for i in restores if i not in paired]
    if stray:
        raise KtimeError("ktime_sched_verify",
                         f"the restore of a predicate at patched {row_ref(stray[0])} "
                         f"({text(stray[0])}) follows no save of its site (emitter bug)")
    if saved and not proven:
        # Every EXIT of a saving kit has a counting site, so a shard with none read its rows wrong.
        raise KtimeError("ktime_sched_verify",
                         "the shard's kit saves a predicate around its counting sites' completion "
                         "test, and no save stands in the rows that ship, so the pair is not "
                         "proven; the shard refuses")
    return proven


def jump_table_gate(facts, pf, origins) -> dict:
    """D7/D13: the shard's jump tables jump where the base's did; ``{}`` with none."""
    base = dict(getattr(facts, "brx_targets", None) or {})
    got = dict(getattr(pf, "brx_targets", None) or {})
    if not base and not got:
        return {}
    brec = getattr(facts, "brx_record", None)
    prec = getattr(pf, "brx_record", None)
    a2i = {int(a): i for i, a in enumerate(facts.addrs)}
    order = {}
    for off, ts in (getattr(brec, "order", None) or {}).items():
        if off in a2i and all(t in a2i for t in ts):
            order[a2i[off]] = tuple(a2i[t] for t in ts)
    bc2 = getattr(brec, "const2", b"") or b""
    pc2 = getattr(prec, "const2", b"") or b""
    return verify_mod.check_jump_tables(facts.texts, facts.addrs, base, order, bc2, pf.texts,
                                        pf.addrs, origins, got, pc2)


def _syscall_list_gate(facts, pf, out_path: str, function: str) -> dict:
    """D13/D7: the shard's system calls are the base's, each still ptxas's idiom at its new pc,
    and EIATTR_SYSCALL_OFFSETS lists exactly those pcs (an entry left at an old pc would name a
    row that is no call). ``{}`` with none."""
    base = sorted(getattr(facts, "syscalls", None) or {})
    got = sorted(getattr(pf, "syscalls", None) or {})
    with open(out_path, "rb") as fh:
        listed = sorted(syscall_offsets(fh.read(), function))
    if not base and not got and not listed:
        return {}
    want = sorted(int(pf.addrs[c]) for c in got)
    if len(got) != len(base) or listed != want:
        raise KtimeError("ktime_identity_gate",
                         f"{function}: the calls to system routines do not survive the edit: the "
                         f"base has {len(base)} (rows {rows_list(base[:8])}), the shard's listing "
                         f"{len(got)} (patched rows {rows_list(got[:8])}), and its "
                         f"EIATTR_SYSCALL_OFFSETS lists {[hex(o) for o in listed[:8]]} where the "
                         f"CALL rows sit at {[hex(o) for o in want[:8]]}",
                         {"base_rows": base, "shard_rows": got, "listed": listed,
                          "call_pcs": want})
    return {"rows": got, "offsets": [hex(o) for o in listed],
            "lepc_rows": [int(pf.syscalls[c]) for c in got]}


def _manifest_kernels(dump_dir: str):
    """[(name, workspace file stem)] of every kernel the dump's manifest lists, or None when it cannot be read. A
    failure of the box to read the manifest is noted, even when read_origins read it a moment before: the build
    then carries on without the raise or the clear a healthy retry would declare, so the memo must not keep it."""
    try:
        with open(os.path.join(dump_dir, "manifest.json")) as f:
            manifest = json.load(f)
        return [(k["name"], os.path.basename(k["bin"])[:-len(".bin")])
                for c in manifest["cubins"] for k in c["kernels"]]
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as e:
        budget_clock.transient_if_box(e)
        return None


def _line_name(dump_dir: str, function: str):
    """The name apply-project's scheduler gives ``function`` on its raise lines: the stem of its
    workspace file, which is the kernel's own name unless cuda-edit shortened a long mangled one
   . None when the dump's manifest cannot show that this stem is the kernel's alone (no
    readable manifest, the kernel listed more than once, or another kernel whose file stem or name
    is the same), so that no raise line is tied to this kernel and a changed row stays
    undeclared, as on main."""
    files = _manifest_kernels(dump_dir)
    if files is None:
        return None
    own = [stem for name, stem in files if name == function]
    if len(own) != 1 or any(name != function and own[0] in (name, stem) for name, stem in files):
        return None
    return own[0]


def stated_reuse(apply_out: str, dump_dir: str, function: str) -> Dict[int, int]:
    """{shipped row: slot mask} of the .reuse flags apply-project's own check says it cleared in ``function``
    (reuse.stated_clears), which the identity gates let go and no other bit. Its lines name the kernel
    by its full name, never a file stem, so they are read only when the dump's manifest lists that name once:
    two cubins whose kernels share a name never pool their rows, and a file stem another kernel shares (which
    _line_name, reading the scheduler's raise lines, must refuse) does not matter. Empty then, and when a line
    that names the kernel is cut or does not parse, so a clear it made is an undeclared change that refuses."""
    files = _manifest_kernels(dump_dir)
    if files is None or [name for name, _stem in files].count(function) != 1:
        return {}
    return reuse_mod.stated_clears(apply_out, function) or {}


def read_origins(dump_dir: str, function: str, n: int, warnings: List[str]):
    """Per-row provenance from the post-apply workspace jsonl ("new" for inserted rows); None
    with a warning on any surprise (the gate then aligns by text). The manifest names each
    kernel's file stem, since cuda-edit hashes long mangled names."""
    import glob
    try:
        with open(os.path.join(dump_dir, "manifest.json")) as f:
            manifest = json.load(f)
        cands = [os.path.join(dump_dir, c["dir"], k["bin"][:-len(".bin")] + ".sass.jsonl")
                 for c in manifest.get("cubins", []) for k in c.get("kernels", [])
                 if k.get("name") == function]
        cands = [c for c in cands if os.path.isfile(c)]
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as e:
        budget_clock.transient_if_box(e)   # a manifest the box could not read or lost: every dump writes one
        cands = glob.glob(os.path.join(dump_dir, "**", f"{function}.sass.jsonl"), recursive=True)
    if len(cands) != 1:
        warnings.append(f"identity gate: {len(cands)} workspace jsonl "
                        f"candidates for {function}; origins not used")
        return None
    origins = []
    try:
        with open(cands[0]) as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                rec = json.loads(line)
                if not isinstance(rec, dict) or "_format" in rec:
                    continue  # the nvrt1 header row
                if not any(k in rec for k in ("s", "sass", "text")):
                    continue
                o = rec.get("origin", rec.get("old_pc"))
                if o is None:
                    origins.append("new")
                elif isinstance(o, int):
                    origins.append("0x%x" % o)
                else:
                    origins.append(str(o))
    except (OSError, ValueError) as e:
        budget_clock.transient_if_box(e)   # the build's own workspace: the box, not the kernel
        warnings.append(f"identity gate: workspace jsonl unreadable ({e}); origins not used")
        return None
    if len(origins) != n:
        warnings.append(f"identity gate: jsonl has {len(origins)} rows, "
                        f"decode has {n}; origins not used")
        return None
    return origins
