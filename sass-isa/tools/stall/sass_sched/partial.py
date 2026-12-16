"""Constrained partial fill and the reschedule tier ladder."""

from __future__ import annotations

import collections
import contextlib
import copy
import threading
from typing import Optional

import predict_stall
import repair_parts
import analyze_deps
import sass_rw
import silicon_rules
import verify_schedule
import contract_guard
import law_windows
import ldgsts_fill
import tryalloc_drain
from analyze_deps import classify_cached, refine_metas
from floor_bounds import FloorTable
from mine_floors_strict import full_sig as _full_sig
from rsi_core import serve_mode
from rsi_core.sass_text import may_fall_through
from . import barriers as _bargen
from . import surface as _surface
from . import vouch as _vouch
from .barriers import default_policy as _bargen_policy
from .padding import GUARD_PAD_ROUNDS, _pad_path, _pad_range
from .posture import _with_posture, fork_locks
from .results import UNPROVEN_REACH, PartialFillResult
from .words import (STALL_MASK, STALL_SHIFT, YIELD_SHIFT, pack_word, _refuse_reference_free,
                    _refuse_variant, check_barrier_indices)


#: a fill beside that makes no CPU progress this long is stuck on a lock another thread held at the
#: fork (one these forks do not hold), so its caller fills instead; a running fill never idles
BESIDE_STALL_S = 10.0
#: the room a fill beside needs, in resident sizes: its own copy, then the apply's two concurrent
#: speculations (the reference-free ladder and a tier's unpruned retry), which each charge every
#: live child, so with it alive they need 2 and 3
BESIDE_ROOM = 4

# roots whose stall may encode 0; any other free row issues at least a cycle later
_ZERO_STALL_ROOTS = frozenset({"NOP", "USETMAXREG", "ERRBAR", "MEMBAR", "BRA"})
# the transfers whose next row the CFG keeps when may_fall_through says they may not transfer
# (cfg.build_cfg; an indirect branch too): the raise fallback reads them by the CFG's edges, never
# by their spelling. This set and the may_fall_through gate in turns_away repeat what the
# join rule refuses anyway: a CALL's next row is a join point, and a row after an unconditional
# transfer is entered only through one. They stay as a second guard
_MAY_STAY_ROOTS = frozenset(("BRA", "JMP", "EXIT", "RET", "KILL"))

# vouch.reference_reach's answers by the reference's content. Without a row map the reach walks the
# whole pre-edit kernel (about 0.9 s on 15k rows at a loaded box's pace), and each fill of an
# iterate loop over one reference asks for it again, for the floor overlay.
_REACH_MEMO: "collections.OrderedDict" = collections.OrderedDict()
_REACH_LOCK = threading.Lock()


def _shared_reference_floors(mined):
    """mine_reference_floors' ``{cls: {key: floor}}`` as FloorTables, with what _unwritten checks
    them by, or ``(mined, None)`` for any other value: a fill then gets a deep copy of it, as on
    main. floor_bounds.state tracks FloorTables, so the memos keyed on a chain's state serve a
    fill that has a reference too. Every fill of one reference gets these same tables, and a
    write to one moves its revision. Only numbers are shared, because a row that can change in
    place (a list) would change without moving a revision."""
    if type(mined) is dict and mined and all(
            type(v) is dict and all(type(x) in (int, float) for x in v.values())
            for v in mined.values()):
        tables = {cls: FloorTable(v) for cls, v in mined.items()}
        return tables, (_MINED_HERE, tuple((cls, t, t.revision) for cls, t in tables.items()))
    return mined, None


#: marks a memo entry whose tables this process mined. A copy or a pickle of an engine makes
#: another object of it, and a forked child keeps this one.
_MINED_HERE = object()


def _unwritten(tables, start):
    """Nobody has replaced or written a shared reference table since this process mined it. A
    copied or unpickled memo fails this too: its tables are copies whose revisions start again,
    so it must be mined afresh. A value that is not shared (``start`` None) passes."""
    if start is None:
        return True
    mark, mined = start
    return mark is _MINED_HERE and len(tables) == len(mined) and all(
        tables.get(cls) is t and t.revision == rev for cls, t, rev in mined)


def _reference_reach(reference, lepc=None):
    """``vouch.reference_reach(reference, lepc)``, memoized by everything it reads: the reference's
    texts and addresses, its row map, the LEPC spelling, the R/W model's generation, and the
    context's proven jump-table targets and traps for the reference's texts, which the reach's CFG
    reads (cfg.proven_landings)."""
    from .wait_keep import _cfg_context
    rmap = reference[3] if len(reference) > 3 else None
    key = (sass_rw.rw_generation(), tuple(reference[0]),
           tuple(reference[2]) if len(reference) > 2 else None,
           tuple(rmap["rows"] or ()) if isinstance(rmap, dict) and "rows" in rmap else None, lepc,
           _cfg_context(list(reference[0])))
    with _REACH_LOCK:
        if key in _REACH_MEMO:
            return _REACH_MEMO[key]
    # a request that keeps nothing keeps its kernel in its batch's own memo only
    kept = serve_mode.memo(("partial", "reach"), _REACH_MEMO)
    if kept is not None and kept is not _REACH_MEMO:
        with _REACH_LOCK:
            if key in kept:
                return kept[key]
    reach = _vouch.reference_reach(reference, lepc=lepc)
    if kept is None:
        return reach
    with _REACH_LOCK:
        kept[key] = reach
        while len(kept) > 8:
            kept.popitem(last=False)
    return reach


def _loop_paths(infs, path_rows, metas, texts, addrs):
    """File each loop-carried record's loop body as its path rows: its window wraps the
    back edge, so O6 vouches for it only through the pristine region, the whole program or a
    closed prefix holding the loop (vouch.drop_vouched), never by the rows between its two
    ends. A record with no loop of the walks' left unfiled stays unvouched."""
    bodies = None
    for x in infs:
        if x.rule not in _vouch.LOOP_RULES or id(x) in path_rows or not (
                isinstance(x.i, int) and isinstance(x.j, int) and x.i >= 0 and x.j >= 0):
            continue
        if bodies is None:
            from stall_loops import loop_walk_bodies
            bodies = sorted(loop_walk_bodies(metas, texts, addrs), key=lambda hb: hb[1] - hb[0])
        lo, hi = min(x.i, x.j), max(x.i, x.j)
        hb = next(((h, b) for h, b in bodies if h <= lo and hi <= b), None)
        if hb is not None:
            path_rows[id(x)] = list(range(hb[0], hb[1] + 1))


def _every_stall_pinned(cons, n: int) -> bool:
    """Every stall is pinned, so fill_partial's solve would be overwritten."""
    return bool(n) and all(cons.stall_pinned(i) for i in range(n))


LADDER_TIERS = ("minimal-pin", "barrier-realloc", "full-refill")


def ladder_pins(n, tier, free, explicit_pin=(), stall_extra=()):
    """(stall_pin, bar_pin) masks of one ladder tier: minimal-pin pins stalls
    and SETs except on ``free`` rows (``stall_extra`` may also move a stall),
    barrier-realloc regenerates SETs kernel-wide, full-refill everything.
    ``explicit_pin`` rows are never freed.
    """
    exp = set(explicit_pin)
    stall_free = (set(free) | set(stall_extra)) - exp
    bar_free = set(free) - exp
    if tier == "minimal-pin":
        return ([i not in stall_free for i in range(n)],
                [i not in bar_free for i in range(n)])
    if tier == "barrier-realloc":
        return ([i not in stall_free for i in range(n)],
                [i in exp for i in range(n)])
    if tier == "full-refill":
        return ([i in exp for i in range(n)],
                [i in exp for i in range(n)])
    raise ValueError("unknown ladder tier %r" % (tier,))


# the timing records a pair of rows makes, which hold only where the pair runs
_RUN_RULES = frozenset(("raw", "waw", "war", "raw_or_dep", "contract", "guard"))


def _check_lepc(lepc):
    """sass_sched.cfg.check_lepc, imported where it is used, as this module's other cfg reads
    are."""
    from .cfg import check_lepc
    return check_lepc(lepc)


def _never_run(texts, addrs, n, recs, path_rows, lepc=None):
    """``recs`` without the timing records none of whose rows a run of this kernel may reach
    (sass_sched.cfg.may_rows, given the texts' LEPC spelling ``lepc``): such a pair never runs.
    """
    if not any(x.rule in _RUN_RULES for x in recs):
        return recs
    from .cfg import may_rows
    try:
        may = may_rows([t.split(";", 1)[0].strip() for t in texts], addrs, lepc=lepc)
    except Exception:  # noqa: BLE001 -- unknown: every row may run
        may = None
    if may is None:
        return recs

    def runs(x):
        rows = list(path_rows.get(id(x)) or (x.i, x.j))
        return x.rule not in _RUN_RULES or not all(0 <= k < n for k in rows) or \
            any(k in may for k in rows)
    return [x for x in recs if runs(x)]


class PartialFill:
    """Scheduler mixin: constrained partial fill and the tier ladder."""

    @_with_posture
    def fill_partial(self, texts: list, his: list,
                     addrs: Optional[list] = None,
                     stall_pin=None, bar_pin=None, reference=None,
                     want_yield: bool = True,
                     safety_strict: bool = True,
                     stall_raise=None,
                     stale_rows=None, stale_guard=None,
                     optimize=None,
                     inserted_windows: bool = False,
                     ptxas=None,
                     additive: bool = False, moved=None,
                     lepc: Optional[str] = None,
                     *,
                     words: Optional[list[int]] = None,
                     elf: Optional[bytes] = None,
                     reference_words: Optional[list[int]] = None,
                     origin: Optional[list] = None) -> "PartialFillResult":
        """Constrained partial fill: ``stall_pin`` / ``bar_pin`` rows keep those
        fields from ``his``, input waits are add-only, and the rest is filled;
        otherwise ``ok`` is False and ``warnings()`` names every site no
        pin-respecting fix exists for, except that a fill with a free stall whose
        barrier plan refuses (a pin-plan or foreign-wait record) reports only the
        plan's records and wait_keep's refusals. Masks are bools or index iterables.

        ``reference`` = ``(texts, his[, addrs])`` of the unedited kernel, whose
        clean-window floors tighten unseen pairs. Barriers are planned first,
        stalls solved under them, then both verifiers gate the result
        (``safety_strict`` INFO records are advisories only). ``stale_rows``:
        free rows whose planned waits may drop when every event they drain is
        retired on every path (``stale_pruned``); ``stale_guard``: rows that must
        never see an event the unpruned plan retired. ``ptxas`` = ``(texts, his, addrs, rows)``:
        ptxas's own program and each row's original row (None if inserted), when ``his`` is not it
        (a reorder cleared or an edit changed rows); its barriers no checked dependency explains are
        kept on ptxas's index (sass_sched.wait_keep).

        ``additive``: the additive tier, for a minimal-pin fill whose caller arms the pristine
        waiver. Every rule it adds is behind it, so a fill without it plans as before:
        ptxas's own strict-lint records are left to the waiver (the barrier plan adds no wait for
        them and the final gate reports them; sass_sched.ptxas_records, needs ``ptxas``); a free
        row's event avoids the indices a DEPBAR names ahead and those an event that may wait for
        other warps holds (barriers); an S7 the fill made may raise the pinned stalls
        ``stall_raise`` allows; and a wait for an event that may wait for other warps, where
        ptxas did not wait for it, refuses (sass_sched.foreign_wait). ``moved``: rows that guard
        counts as ones the edit moved or wrote although this fill pins them (a read-only refill of a
        fill's output names the rows that fill freed). ``lepc``: the LEPC spelling of ``texts`` and
        the reference's, "absolute" (nvdisasm's) or "displacement" (CUDA Explorer's decoder's, so
        KernelBox's); with it the reach, the vouch and the never-run drop follow the return of each
        system call sass_sched.cfg.proven_syscalls proves (CFG.md "System calls"), and without it
        they follow none and the raise fallback pads no pair across a transfer. An unknown spelling
        raises ValueError (cfg.check_lepc)."""
        _refuse_variant(self, "fill_partial")
        _refuse_reference_free(self, "fill_partial")
        _check_lepc(lepc)
        if getattr(self, "_rs_enabled", False):
            if words is None:
                raise RuntimeError(
                    "SASS_SCHED_RS=1 requires 128-bit instruction `words=` in Scheduler.fill_partial "
                    "(no Python fallback)"
                )
            if not want_yield:
                raise RuntimeError("SASS_SCHED_RS=1 requires want_yield=True in Scheduler.fill_partial")
            from . import rs_backend
            for opt_name, opt_val in (
                ("ptxas", ptxas),
                ("additive", additive),
                ("moved", moved),
                ("stale_rows", stale_rows),
                ("stale_guard", stale_guard),
                ("optimize", optimize),
                # Rust vouches no widened window, so the argument would be dropped. `lepc` is served the stricter
                # way: Rust proves no system call's return, and kerneltools' check passes it with every fill.
                ("inserted_windows", inserted_windows),
            ):
                if opt_val:
                    raise RuntimeError(
                        f"SASS_SCHED_RS=1 does not support `{opt_name}` in Scheduler.fill_partial: "
                        + rs_backend.PYTHON_ROUTE
                    )
            if reference is not None and reference_words is None:
                raise RuntimeError(
                    "SASS_SCHED_RS=1 requires `reference_words=` when `reference=` is passed to fill_partial"
                )
            merged_w = rs_backend.merge_his_onto_words(
                words,
                his,
                texts=texts,
                addrs=addrs,
                reference_free=False,
                where="Scheduler.fill_partial",
            )
            eff_origin = rs_backend.resolve_origin(
                len(merged_w),
                origin,
                reference,
                ref_len=(len(reference_words) if reference_words is not None else None),
            )
            return rs_backend.fill_partial_words(
                self.arch,
                getattr(self, "_rs_preset", self.mode),
                merged_w,
                elf=elf,
                stall_pin=stall_pin,
                bar_pin=bar_pin,
                stall_raise=stall_raise,
                reference=reference_words,
                origin=eff_origin,
                # as Python's fill (_drain_unvouched), a drain window is vouched only against a reference
                vouch_tryalloc=reference is not None,
                edit_refusal=self._edit_refusal(),
                texts=texts,
                data_dir=self.artifacts.data_dir,
                bundle=self.artifacts,
                pipe_extrapolation=self.posture.get("PIPE_EXTRAP"),
            )
        import sched_constraints as _sc
        n = len(texts)
        check_barrier_indices(his)
        for source in (reference, ptxas):
            if source is not None:
                check_barrier_indices(source[1])
        if addrs is None:
            addrs = [16 * i for i in range(n)]
        cons = _sc.Constraints.from_his(his, stall_pin, bar_pin,
                                        stall_raise=stall_raise)
        guessed = analyze_deps.refuse_guessed_rw(texts, arch=self.arch)
        metas = [classify_cached(t) for t in texts]
        rmetas = refine_metas(texts, metas)  # verify/repair dependency view
        fsig = [_full_sig(t) for t in texts]

        # Plan against the SET bits pinned rows really ship: a blind plan would
        # have O2 overwrite its SETs and strand its waits.
        pinned_bits = {}
        for i in range(n):
            if not cons.set_pinned(i):
                continue
            w = cons.pinned_wrtdb[i]
            r = cons.pinned_readb[i]
            pinned_bits[i] = (None if w in (None, 7) else w,
                              None if r in (None, 7) else r)
        # input waits all stay (O3), so they count as coverage; pin_stalls only
        # serves the S7 hoist check and must never overcount (a free row is >= 1
        # unless its root may encode 0)
        pin_stalls = []
        for i in range(n):
            if (cons.stall_pinned(i) and cons.pinned_stall is not None
                    and cons.pinned_stall[i] is not None):
                pin_stalls.append(int(cons.pinned_stall[i]))
            else:
                pin_stalls.append(0 if metas[i][3] in _ZERO_STALL_ROOTS else 1)
        # The realloc wait guard: ptxas's barriers that a wait relies on for an ordering no checked
        # dependency explains keep ptxas's index wherever this fill would regenerate them.
        keep = None
        if any(not cons.set_pinned(i) for i in range(n)):
            from . import wait_keep as _keep
            keep = _keep.plan(texts, addrs, metas, list(cons.input_watdb),
                              set_pinned=cons.set_pinned, arch=self.arch,
                              ptxas=(ptxas if ptxas is not None
                                     else (texts, his, addrs, list(range(n)))))
        keep_waits = keep.waits if keep is not None else {}
        keep_pins = keep.pins if keep is not None else {}
        leave = None
        if additive and ptxas is not None and any(cons.set_pinned(i) for i in range(n)):
            from . import ptxas_records as _own
            try:
                leave = _own.leave_set(texts, his, cons.set_pinned, ptxas, self.arch) or None
            except Exception:  # noqa: BLE001 -- ptxas's program unreadable: repair every record
                leave = None
        stale_free = None
        if stale_rows is not None:
            stale_free = frozenset(
                i for i in stale_rows
                if 0 <= i < n and not cons.set_pinned(i))
        plan = _bargen.generate_barriers(texts, his, [1] * n, [0] * n,
                                         metas=metas, arch=self.arch,
                                         addrs=addrs,
                                         pinned_bits=pinned_bits or None,
                                         input_waits=[w | keep_waits.get(i, 0) for i, w in
                                                      enumerate(cons.input_watdb)],
                                         pin_stalls=pin_stalls,
                                         policy=_bargen_policy(
                                             self.reference_free),
                                         stale_rows=stale_free,
                                         stale_guard=(
                                             None if stale_guard is None
                                             else frozenset(stale_guard)),
                                         optimize=optimize,
                                         keep_bits=keep_pins or None,
                                         leave_records=leave, additive=additive)
        # a pin-blind plan (v1 or a v1 fallback) would have its SETs overwritten
        # and wait on indices nothing sets, which the final gate can miss
        why_v1 = next((d[3] for d in plan.diags if d[0] == "cfg_fallback"),
                      None)
        for i, (pw, pr) in pinned_bits.items():
            for kind, planned, pin in (("wrtdb", plan.wrtdb[i], pw),
                                       ("readb", plan.readb[i], pr)):
                if planned != 7 and planned != pin:
                    cons.infeasibilities.append(_sc.Infeasibility(
                        rule="pin-plan", i=i, j=i,
                        note="%s planned on index %d, shipped word carries "
                             "%s (barrier engine %r cannot honour pins%s)"
                             % (kind, planned,
                                "none" if pin is None else "index %d" % pin,
                                plan.cflow,
                                "" if not why_v1 else
                                "; the CFG engine fell back: %s" % why_v1)))
        for i, kb in keep_pins.items():
            for kind, planned in (("w", plan.wrtdb[i]), ("r", plan.readb[i])):
                if kind in kb and planned != 7 and planned != kb[kind]:
                    cons.infeasibilities.append(_sc.Infeasibility(
                        rule="pin-plan", i=i, j=i,
                        note="%s planned on index %d where the fill keeps ptxas's index %d "
                             "(barrier engine %r cannot honour pins%s)"
                             % ("wrtdb" if kind == "w" else "readb", planned, kb[kind],
                                plan.cflow, "" if not why_v1 else
                                "; the CFG engine fell back: %s" % why_v1)))
        wrtdb, readb, watdb = list(plan.wrtdb), list(plan.readb), list(plan.watdb)
        for i in range(n):
            if cons.set_pinned(i):  # O2
                wrtdb[i] = cons.pinned_wrtdb[i]
                readb[i] = cons.pinned_readb[i]
            elif i in keep_pins:  # O2 for the kinds wait_keep keeps
                wrtdb[i] = keep_pins[i].get("w", wrtdb[i])
                readb[i] = keep_pins[i].get("r", readb[i])
            # O3: never drop an input wait, nor a ptxas wait the guard gave back
            watdb[i] |= cons.input_watdb[i] | keep_waits.get(i, 0)
        if additive:
            # the additive tier waits for an event that may wait for other warps only where ptxas
            # waited for it (sass_sched.foreign_wait), against ptxas's program when the caller
            # gave it, else the input
            from . import foreign_wait as _fw
            from .wait_keep import fields as _keep_fields
            if ptxas is not None:
                pt, ph, pa, prow = ptxas
                pf = [_keep_fields(h) for h in ph]
                fref = (list(pt), [f[0] for f in pf], [f[1] for f in pf], [f[2] for f in pf],
                        list(pa), list(prow))
            else:
                hf = [_keep_fields(h) for h in his]
                fref = (texts, [f[0] for f in hf], [f[1] for f in hf], list(cons.input_watdb),
                        addrs, list(range(n)))
            moved_rows = frozenset(moved or ())
            fpinned = [cons.set_pinned(i) and i not in moved_rows for i in range(n)]
            try:
                for row, x, p in _fw.check(texts, addrs, metas, wrtdb, readb, watdb,
                                           cons.input_watdb, ref=fref,
                                           sites=getattr(plan, "foreign_sites", None),
                                           pinned=fpinned):
                    cons.infeasibilities.append(_sc.Infeasibility(
                        rule="foreign-wait", i=p, j=row,
                        note=_fw.note(texts, row, x, p, free=not fpinned[p])))
            except Exception as e:  # noqa: BLE001 -- refuse, never fail open
                cons.infeasibilities.append(_sc.Infeasibility(
                    rule="foreign-wait", i=-1, j=-1,
                    note="the fill cannot follow every event that may wait for other warps "
                         "(%s: %s), so it cannot tell whether a wait it adds waits for one"
                         % (type(e).__name__, e)))
        # ptxas's own lint records this fill left to the caller (consumer row, producer row),
        # which its final gate still reports: a read-only audit judges them on the same terms
        left_records = sorted({(c, p) for _rule, _kind, c, p, _reg in leave or ()})
        if cons.infeasibilities and not _every_stall_pinned(cons, n):
            # A pin-plan or foreign-wait record decides the fill's verdict whatever the stalls are:
            # no later step of this fill drops either, and neither is forceable. So a fill with a
            # free stall refuses here with only the plan's records and wait_keep's own refusals,
            # before the whole-kernel solve and repair, which on a 12,776-row kernel walked for 40
            # minutes to this answer. An all-pinned fill solves nothing, and its callers
            # (the hazard gate's pin audit, the pristine waiver, the exact floor audit) read every
            # record it makes, so it goes on to the gates.
            cons.infeasibilities += [_sc.Infeasibility(rule=r, i=i, j=j, note=note)
                                     for r, i, j, note in (keep.refusals if keep else ())]
            return PartialFillResult(
                stalls=[(h >> STALL_SHIFT) & STALL_MASK for h in his],
                yields=[(h >> YIELD_SHIFT) & 1 for h in his], wrtdb=wrtdb, readb=readb,
                watdb=watdb, ok=False, infeasibilities=cons.infeasibilities, texts=texts,
                floor_layer=("none" if self._tbl.pair_floors is None
                             and self._tbl.floors_full is None else "conservative"),
                guessed_rw=guessed, stale_pruned=list(plan.stale_pruned),
                left_records=left_records, edit_refusal=self._edit_refusal())
        his_bar = [pack_word(h, wrtdb=wrtdb[i], readb=readb[i],
                              watdb=watdb[i])
                   for i, h in enumerate(his)]
        ctrls = [analyze_deps.decode_ctrl(h) for h in his_bar]

        ref = self._reference_floors(reference, lepc) if reference is not None else None

        # the overlay stays installed: verify and repair must read the same chain
        pf = self._tbl.pair_floors
        saved = pf.reference if pf is not None else None
        if pf is not None:
            pf.reference = ref
        try:
            if _every_stall_pinned(cons, n):
                # the pin loop overwrites every solved value; repair still records short windows
                if predict_stall._call_state().REASONS:
                    predict_stall._call_state().REASON_LOG.reset(n)
                if self.variant == "exact_fast":
                    self.last_fast_report = {
                        "rows": 0, "cycles": 0,
                        "pipes": sorted(silicon_rules.fast_pipes(self.arch)),
                        "skipped": "every stall pinned"}
                stalls, ylds = [0] * n, [0] * n
            else:
                stalls, ylds, _c, _h = self._solve_impl(
                    texts, his_bar, addrs, metas, n, want_yield, False, 3, fsig)
            for i in range(n):
                if cons.stall_pinned(i):
                    stalls[i] = cons.pinned_stall[i]  # O1
                    ylds[i] = (his[i] >> YIELD_SHIFT) & 1
            stalls = predict_stall.repair_schedule(
                self._tbl, texts, his_bar, stalls, rmetas, ctrls,
                addrs=addrs, constraints=cons)
            res = self._fill_partial_gates(
                texts, his, addrs, n, cons, stalls, ylds,
                wrtdb, readb, watdb, ctrls, rmetas, fsig, reference,
                safety_strict, inserted_windows=inserted_windows, additive=additive, lepc=lepc)
            res.guessed_rw = guessed
            res.left_records = left_records
            res.stale_pruned = list(plan.stale_pruned)
            if keep:
                self._keep_verdict(res, keep, texts, addrs, metas, wrtdb, readb, watdb, self.arch)
            return res
        finally:
            if pf is not None:
                pf.reference = saved

    def _drain_unvouched(self, texts, his, addrs, stalls, ylds, wrtdb, readb, watdb, rmetas,
                         fsig, reference, recs, cons=None, kept=None):
        """``[(record, Infeasibility)]`` of the TRY_ALLOC drain's short windows ``recs`` (the
        hazard surface's DRAIN records) that the pre-edit words ``reference`` do not vouch for
        (O6, vouch.drop_vouched, as every other fixed-latency record): a straight window the
        reference holds word for word, a path through a branch only in the pristine region,
        the whole program or a closed prefix. A reference-free Scheduler vouches nothing.

        The vouch reads no LEPC spelling, so every CALL stays unmodeled and no system call is
        proven. Scheduler.verify and preserve_reschedule decide the same windows with the same
        words and take none (main's verify and preserve read no spelling for any record), so a
        fill that proved a system call would vouch for windows their checks report.

        ``kept``: a list that receives the windows that stand only because the reach rule does
        not hold their rows, which main keeps at NVIDIA's spacing when no raise to the floor fits
        (drop_vouched's reach_kept, rule (b)); they are then not returned. Without it they are
        returned with the rest, so a caller that does not apply rule (b) refuses them.
        ``cons``: the fill's pins; without it every row is pinned, as the words are written."""
        import sched_constraints as _sc
        out, path_rows = [], {}
        for rec in recs:
            j = rec.consumer
            x = _sc.Infeasibility(
                rule=tryalloc_drain.ALLOC_DRAIN, i=rec.producer, j=j, floor=rec.floor,
                achieved=rec.spacing, reg=rec.reg,
                note="the %s write of %s may still be in flight when USETMAXREG.TRY_ALLOC "
                     "resizes the register file (law-val D2: %d cycles before it)"
                     % (rec.hazard.producer, rec.reg, rec.floor))
            if rec.path != tuple(range(rec.producer, j)):
                path_rows[id(x)] = [*rec.path, j]   # the TRY_ALLOC's row too
            out.append((rec, x))
        if not out or reference is None or getattr(self, "reference_free", False):
            return out
        n = len(texts)
        c = copy.copy(cons) if cons is not None else _sc.Constraints(
            stall_fixed=(True,) * n, set_fixed=(True,) * n)
        c.infeasibilities = [x for _r, x in out]
        held = []
        left = _vouch.drop_vouched(
            self.arch, texts, his, addrs, n, stalls, ylds, wrtdb, readb, watdb,
            rmetas, fsig, reference, c, path_rows, False, reach_kept=held)
        mine = {id(x) for _r, x in out}
        # a window rule (b) refuses because the control flow changed comes back as a copy whose
        # note says what changed: match it by its fields
        copies = {(x.i, x.j, x.reg, x.floor, x.achieved): x for x in left if id(x) not in mine}
        ids = {id(x) for x in left}
        held_ids = {id(x) for x in held} if kept is not None else set()
        res = []
        for r, x in out:
            if id(x) in held_ids:
                kept.append((r, x))
            elif id(x) in ids:
                res.append((r, x))
            elif (x.i, x.j, x.reg, x.floor, x.achieved) in copies:
                res.append((r, copies[(x.i, x.j, x.reg, x.floor, x.achieved)]))
        return res

    def _law_only(self, walk, texts):
        """vouch's law-only test: a fixed-latency record is the timing law's clamp
        alone when the gate's own walk (``walk()``, its surface records) with the clamp off makes
        no record for the pair (the same kernel, chain and context, jump-table landings
        included), no law window makes one either, and every answer the law gives the
        pair's registers above NVIDIA's spacing is inferred. A measured bound above NVIDIA's
        spacing stands, so NVIDIA's words below it relied on something else.
        The walk runs once, on first need: only a record vouch leaves standing asks."""
        got = []

        def off():
            if not got:
                with predict_stall.call_policy({"LAW_CLAMP": False, "REASONS": False}):
                    got.append({(r.producer, -1 if r.consumer is None else r.consumer)
                                for r in walk() if r.family == _surface.OPAQUE
                                or (r.kind == "raw" and r.producer is not None)})
            return got[0]

        def law_only(rec):
            return (rec.i, rec.j) not in off() and self._law_tier(texts, rec) == "inferred"
        return law_only

    def _law_tier(self, texts, rec):
        """"measured" when the law answers one of the pair's register reads from a silicon
        measurement, "inferred" when it answers only from bounds and class rules, None when it
        answers none. Only an answer above the record's spacing counts: one at or below
        NVIDIA's spacing does not make the record (IMAD.WIDE into SHF.L.U64.HI: the low half
        measured at 5, the high half inferred at 6, against NVIDIA's 5)."""
        import hardware_timing
        from analyze_deps import classify_cached
        from mine_floors_strict import guard_reg_of
        law = hardware_timing.law_floors(self.arch)
        if law is None:
            return None
        p, c = (texts[k].split(";", 1)[0].strip() for k in (rec.i, rec.j))
        try:
            regs = [rec.reg] if rec.reg else sorted(
                set(classify_cached(p)[1]) & set(classify_cached(c)[0]))
            sts = [a.get("status") for r in regs
                   for a in (law._law(p, c, r, g)
                             for g in ((False, True) if guard_reg_of(c) == r else (False,)))
                   if a is not None and (rec.achieved is None
                                         or not isinstance(a.get("value"), int)
                                         or a["value"] > rec.achieved)]
        except Exception:   # noqa: BLE001 - an unreadable pair is never the law's alone
            return None
        if not sts:
            return None
        return "measured" if any(s in ("CONFIRMED", "measured") for s in sts) else "inferred"

    def _law_labels(self, texts, kept):
        """PartialFillResult.law_kept: one entry per pair vouch kept below the law."""
        out = {}
        for r in sorted(kept, key=lambda x: (x.i, x.j, x.reg is None)):
            if (r.i, r.j) in out:
                continue
            tier = self._law_tier(texts, r) or "law"
            out[(r.i, r.j)] = {
                "producer": r.i, "consumer": r.j, "reg": r.reg, "spacing": r.achieved,
                "law": r.floor,
                "note": "compiler word below the timing law (%s), kept as NVIDIA wrote it: "
                        "a possible law bug" % tier}
        return list(out.values())

    def _reach_labels(self, kept, spacing, why):
        """PartialFillResult.law_kept entries, one per pair, for the pairs kept at NVIDIA's spacing
        because only the reach rule stood against them and no raise to their floor fits,
        so the cases can be counted. ``spacing(i, j, recs)``: the pair's shipped
        spacing, given its records; ``why(i, j)``: why no raise was made. "law" is the largest floor
        among the pair's records, and "rules" names them all."""
        pairs = {}
        for r in kept:
            pairs.setdefault((r.i, r.j), []).append(r)
        out = []
        for (i, j), recs in sorted(pairs.items()):
            top = max(recs, key=lambda x: (x.floor, x.reg is not None))
            out.append({
                "producer": i, "consumer": j, "reg": top.reg, "spacing": spacing(i, j, recs),
                "law": top.floor, "rules": sorted({x.rule for x in recs}), "arch": self.arch,
                "rule": UNPROVEN_REACH, "case": UNPROVEN_REACH,
                "note": "kept as main does: the scheduler could not prove the window is NVIDIA's "
                        "own, and %s" % why(i, j)})
        return out

    def _reference_floors(self, reference, lepc=None):
        """The floors mined from ``reference`` (fill_partial's), for the pair-floor overlay.
        ``lepc``: the reference texts' LEPC spelling (fill_partial's), so the reach follows each
        proven system call's return."""
        import mine_floors_strict as _mfs
        rt, rh = reference[0], reference[1]
        ra = reference[2] if len(reference) > 2 else [16 * i for i in range(len(rt))]
        # mining is pure and an iterate loop repeats the reference (~100 ms a fill). The fills of
        # one reference share its mined tables (_shared_reference_floors), so the memos keyed on
        # the chain's state hit across them. The overlay lands on that shared state, so a hit
        # whose tables a fill wrote to is mined afresh, and a shape that cannot be tracked is
        # deep-copied for each fill.
        # only the rows a run reaches: the row map's, or cfg.reachable_rows of a reference
        # that is the whole program, past each proven system call given lepc; unknown (a fragment
        # with no map) mines them all, as before
        reached = _reference_reach(reference, lepc)
        key = (self.arch, sass_rw.rw_generation(),
               tuple(rt), tuple(rh), tuple(ra), reached)
        kept = self._ref_floor_memo
        hit = kept.get(key)
        if hit is None:
            # a request that keeps nothing keeps its kernel in its batch's own memo only, keyed
            # by this engine
            kept = serve_mode.memo(("partial", "ref_floors", id(self)), self._ref_floor_memo)
            if kept is not None and kept is not self._ref_floor_memo:
                hit = kept.get(key)
        if hit is not None and not _unwritten(*hit):
            hit = None
        if hit is None:
            mined = _mfs.mine_reference_floors(
                self.arch, rt, ra, [classify_cached(t) for t in rt],
                [_full_sig(t) for t in rt],
                [analyze_deps.decode_ctrl(h) for h in rh], reached=reached)
            if kept is None:
                return mined                # nothing is kept, so this fill has the only one
            hit = _shared_reference_floors(mined)
            kept.pop(key, None)             # a written entry is replaced where it was found
            if len(kept) >= 8:
                kept.pop(next(iter(kept)))
            kept[key] = hit
        ref, start = hit
        return ref if start is not None else copy.deepcopy(ref)

    @staticmethod
    def _keep_verdict(res, keep, texts, addrs, metas, wrtdb, readb, watdb, arch):
        """Refuse a fill wait_keep cannot vouch for, and name the kept barriers a failed fill held."""
        import sched_constraints as _sc
        from . import wait_keep as _keep
        refusals = list(keep.refusals)
        if not refusals:
            refusals = _keep.output_check(keep, texts, addrs, metas, wrtdb, readb, watdb, arch)
        for rule, i, j, note in refusals:
            res.infeasibilities.append(_sc.Infeasibility(rule=rule, i=i, j=j, note=note))
        if hasattr(res, "ok"):
            if refusals:
                res.ok = False
            ok = res.ok
        else:  # a KernelSchedule: its hazard lists are the verdict
            ok = not (res.hazards or res.barrier_hazards or res.infeasibilities)
        if ok or not keep.pins:
            return
        # a failed fill: name each kept barrier whose producer or consumer a refusal names. The
        # note claims only what is known: the pin is ptxas's index, kept because a wait of ptxas's
        # on it is not one the scheduler checks, and the fill found no schedule with it kept (the
        # pin may not be the cause).
        hit = set()
        for x in list(res.infeasibilities) + list(getattr(res, "barrier_hazards", None) or []):
            for a in ("i", "j"):
                v = getattr(x, a, None)
                if isinstance(v, int):
                    hit.add(v)
        for (p, kind), why in sorted(keep.why.items()):
            c, t, q = why
            if p not in hit and c not in hit:
                continue
            what = "write" if kind == "w" else "read"
            idx = keep.pins.get(p, {}).get(kind)
            if c is not None and q is not None:
                note = ("row %d's wait on index %s, which a register dependency on row %d explains, "
                        "also retires row %d's %s barrier, which shares the index, so the fill "
                        "keeps row %d's barrier on that index, and the fill found no schedule with "
                        "it kept" % (c, idx, q, p, what, p))
            elif c is not None:
                note = ("row %d waits on row %d's %s barrier (index %s) for an ordering the "
                        "scheduler does not check (memory, a fence, EXIT, a branch or a DEPBAR "
                        "count), so the fill keeps that barrier on its index, and the fill found "
                        "no schedule with it kept" % (c, p, what, idx))
            else:
                note = ("row %d's %s barrier (index %s) is still pending at row %d, a transfer "
                        "the control flow cannot resolve, so the fill keeps it on its index, and "
                        "the fill found no schedule with it kept" % (p, what, idx, t))
            res.infeasibilities.append(_sc.Infeasibility(
                rule="keep-barrier", i=p, j=c if c is not None else t, note=note))

    def _fill_partial_gates(self, texts, his, addrs, n, cons, stalls, ylds,
                            wrtdb, readb, watdb, ctrls, rmetas, fsig,
                            reference, safety_strict, inserted_windows=False, additive=False,
                            lepc=None):
        """fill_partial's fail-closed tail, run with the reference overlay installed (``lepc``: see
        fill_partial)."""
        import sched_constraints as _sc

        # a raise past 11 on a y=1 free row is unencodable: clear its yield (pinned rows surface at O5)
        for i in range(n):
            if cons.stall_movable(i) and ylds[i] == 1 and stalls[i] >= 12:
                ylds[i] = 0

        # S7 set->wait repair on free slots
        for h in self._bhaz_scan(texts, stalls, ylds, wrtdb, readb, watdb,
                                 addrs=addrs, info=False):
            if h.rule != "S7" or h.j < 0:
                continue
            # a raise-only compiler row pads only a site touching new code, or one the fill made:
            # a set it planned, or a wait bit the input did not have (a lint, keep or merge wait)
            new_code = any(not cons.stall_pinned(k)
                           for k in range(min(h.j, h.i), max(h.j, h.i) + 1))
            made = additive and (not cons.set_pinned(h.j) or (
                0 <= h.bar <= 5 and not (cons.input_watdb[h.i] >> h.bar) & 1))
            _pad_range(stalls, ylds, h.j, h.i,
                       can_touch=(cons.stall_movable if new_code or made else
                                  (lambda k: not cons.stall_pinned(k))),
                       respect_yield=True)

        a2i = {ad: i for i, ad in enumerate(addrs)}
        import fill_ctrl as _fc
        for i in range(n):  # O5 encoding legality
            # A pin attests a label in ptxas tail padding. Numeric targets still name a PC.
            try:
                pin_i = cons.stall_pinned(i)
                _fc.assert_legal_encoding(
                    [texts[i].split(";", 1)[0].strip()] if pin_i
                    else [texts[i]],
                    [stalls[i]], [ylds[i]],
                    addrs=[addrs[i]], trusted_unresolved_bra=pin_i)
            except AssertionError as e:
                cons.infeasibilities.append(_sc.Infeasibility(
                    rule="encoding", i=i, j=i,
                    note="illegal control word: %s"
                         % str(e).split(" at ", 1)[0]))
        # floor breaches repair could not cover, on repair's chain; a conservative
        # Scheduler without floors is a bundle defect
        floors = self._tbl.pair_floors if self._tbl.pair_floors is not None \
            else self._tbl.floors_full
        if floors is None and self.mode != "exact":
            raise RuntimeError(
                "fill_partial: Scheduler(%r, %r) carries no floor tables "
                "(floors_full and pair_floors are both None) — the bundle "
                "under SASS_SCHED_DATA is incomplete; re-install it or use "
                "mode='exact', which has no floor layer by definition"
                % (self.arch, self.mode))
        floor_layer = "none" if floors is None else "conservative"
        # id -> rows of a record timed on a path
        path_rows = {}

        def walk(*families, **kw):
            return _surface.hazard_surface(
                self, texts, his, addrs, families=families, stalls=stalls, ylds=ylds,
                ctrls=ctrls, wrtdb=wrtdb, metas=rmetas, fsig=fsig, **kw)
        # the walk's records, then the law windows: every one where no floor chain is
        # walked, else those still open where the walk stops
        recs = walk(_surface.VERIFY, _surface.LAW if floors is None else _surface.OPAQUE,
                    floors=floors)
        # verify judges contract records: one it does not repeat drops
        rep_ct = {(x.i, x.j, x.reg): x for x in cons.infeasibilities
                  if x.rule == "contract"}
        seen_ct = set()
        law_g = [None]  # built once per fill

        def _norm(t):
            return t.split(";", 1)[0].strip()

        # each edited row's own reference row: the evidence a pinned window is NVIDIA's
        origin = _vouch.own_rows(reference, n, addrs, lepc=lepc) if reference is not None else {}
        if reference is not None:
            r_t = [_norm(t) for t in reference[0]]
            r_h = list(reference[1])
            r_a = (list(reference[2]) if len(reference) > 2
                   else [16 * k for k in range(len(r_t))])
            r_st = [(h >> STALL_SHIFT) & STALL_MASK for h in r_h]
            r_y = [(h >> YIELD_SHIFT) & 1 for h in r_h]
            r_at = {a: q for q, a in enumerate(r_a)}

        def _lands_alike(k, q):
            # the same word, whose branch target is the row's own reference row's target (each
            # program's literals are in its own frame, as in the vouch's _flow_in)
            (ct, tk), (rt, tq) = _vouch._target_of(_norm(texts[k])), _vouch._target_of(r_t[q])
            if ct != rt or (tk is None) != (tq is None):
                return False
            if tk is None:
                return True
            rq = r_at.get(tq)
            return rq is not None and origin.get(a2i.get(tk, -1)) == rq

        def _own_run(rows):
            # every row is its own reference row, word for word, and two rows that run back to
            # back here did so in the original, with no row deleted between them
            rows = set(rows)
            for k in rows:
                q = origin.get(k)
                if q is None or (stalls[k], ylds[k]) != (r_st[q], r_y[q]) or not _lands_alike(k, q):
                    return False
                if k - 1 in rows and (origin.get(k - 1) != q - 1 or r_a[q] - r_a[q - 1] != 16):
                    return False
            return True
        for walked in recs:
            hz = walked.raw
            ci = a2i.get(hz[1], -1)
            if hz[0] == ldgsts_fill.LDGSTS_FILL:
                cons.infeasibilities.append(_sc.Infeasibility(
                    rule=hz[0], i=ci, j=ci, floor=1, achieved=0,
                    note="the shared store %s reaches this LDGSTS with no "
                         "@!PT LDS RZ, [RZ] filler between them: it may land "
                         "after the copy; put a filler after the store"
                         % hz[2]))
                continue
            if hz[0] in (law_windows.LAW_WINDOW, law_windows.LAW_WINDOW_WAW):
                waw = hz[0] == law_windows.LAW_WINDOW_WAW
                if hz[4] and law_g[0] is None:
                    law_g[0] = (law_windows.law_graph(texts, addrs, rmetas),)
                rows_ = law_windows.law_window_rows(
                    texts, addrs, rmetas, hz[7], ci, stalls, hz[6],
                    graph=law_g[0][0]) if hz[4] and law_g[0][0] is not None else None
                if rows_ is not None and all(cons.stall_pinned(k) for k in rows_) and (
                        reference is None or _own_run(list(rows_) + [ci])):
                    # every row timing the path is the caller's own, and with a
                    # reference, NVIDIA's own rows as they ran: its row map, or the
                    # identity on the rows a run reaches when it is the whole program here
                    continue
                # the floor rule lets a pad tier insert rows
                cons.infeasibilities.append(_sc.Infeasibility(
                    rule="waw" if waw else "raw", i=hz[7], j=ci, floor=hz[6],
                    achieved=hz[5],
                    reg=hz[4],
                    note="law window %s -> %s on %s: %d cycles, the law needs %d "
                         "(%s below it); the rows between them cannot carry it "
                         "here: add padding rows or free them (%s)"
                         % (hz[2], hz[3], hz[4], hz[5], hz[6],
                            "the producer's late write clobbers the overwrite"
                            if waw else "it reads stale",
                            "waw-law" if waw else "raw-law")))
                continue
            own = isinstance(hz, contract_guard.ContractRecord)
            ctf = contract_guard.contract_record_floor(self.arch, hz) \
                if own else None
            dup = rep_ct.get((hz[7], ci, hz[4])) if own else None
            if dup is not None:
                # the repair names it already: keep that record, add these rows
                seen_ct.add(id(dup))
                if walked.route is not None:
                    path_rows[id(dup)] = [*walked.path, ci]
                continue
            rec = _sc.Infeasibility(
                rule=hz[0], i=hz[7] if hz[7] is not None else ci, j=ci,
                floor=hz[6], achieved=hz[5], reg=hz[4],
                note=("fixed-latency floor breach the pins prevent fixing "
                      "(producer %s -> consumer %s)" % (hz[2], hz[3]))
                if ctf is None else
                ("spacing %d is below NVIDIA's STRONG contract %d for %s -> "
                 "%s on a path its miner counts; the pinned rows leave the "
                 "rows every such path runs no room" % (hz[5], ctf, hz[2],
                                                        hz[3])))
            cons.infeasibilities.append(rec)
            if walked.route is not None and hz[7] is not None:
                path_rows[id(rec)] = [*walked.path, ci]
        cons.infeasibilities = [x for x in cons.infeasibilities
                                if x.rule != "contract" or id(x) in seen_ct]
        # Guard law in every mode: short guard windows take cycles on
        # movable rows, latest first. Without a reference only windows with a
        # free row count; with one, every window it does not vouch for (its own
        # reference window, which holds the same record).
        free_rows = None if reference is not None else {
            k for k in range(n) if not cons.stall_pinned(k)}
        ref_recs = set()
        if reference is not None:
            # only a straight read vouches
            for g in _surface.hazard_surface(self, r_t, r_h, r_a, families=(_surface.GUARD,)):
                if getattr(g.raw, "straight", True) and all(
                        r_a[k + 1] - r_a[k] == 16 for k in range(g.producer, g.consumer)):
                    ref_recs.add((g.producer, g.consumer, g.reg))
        guard_rows = {}  # (producer, reader, reg) -> rows timing it

        def _short_windows():
            recs = walk(_surface.GUARD, rows=free_rows, touching=True)
            for g in recs:
                guard_rows[(g.producer, g.consumer, g.reg)] = g.path
            return [g for g in recs
                    if not (getattr(g.raw, "straight", True)
                            and _own_run(range(g.producer, g.consumer + 1))
                            and (origin[g.producer], origin[g.consumer], g.reg) in ref_recs)]

        def _short_guards():
            return [_sc.Infeasibility(
                rule="guard", i=g.producer, j=g.consumer, floor=g.floor, achieved=g.spacing,
                reg=g.reg, note="the guard read of %s may see its old value (guard law: "
                                "%d cycles after a fixed-latency write)" % (g.reg, g.floor))
                for g in _short_windows()]

        def _pad_guards(can_touch, recs=None):
            # pad, re-walk, pad: padding one arm can leave the other short
            for _round in range(GUARD_PAD_ROUNDS):
                recs = _short_windows() if recs is None else recs
                if not recs:
                    return
                before = (list(stalls), list(ylds))
                for rec in recs:
                    # a standing Infeasibility pads the rows its window had when it was walked
                    rows_ = guard_rows.get((rec.i, rec.j, rec.reg), list(range(rec.i, rec.j))) \
                        if hasattr(rec, "rule") else rec.path
                    _pad_path(stalls, ylds, rows_, rec.floor, can_touch=can_touch)
                if (list(stalls), list(ylds)) == before:
                    return
                recs = None
        # free rows only; raisable pinned rows pad after O6
        _pad_guards(lambda k: not cons.stall_pinned(k))
        cons.infeasibilities.extend(_short_guards())
        # law-val D2 on every path: a short TRY_ALLOC drain window takes cycles on
        # its free rows here, and on its raisable pinned ones after O6 (below). Without a
        # reference a window of pinned rows alone is the caller's own words; with one,
        # every window counts that the reference does not vouch for
        def _drain_records():
            return walk(_surface.DRAIN, rows=free_rows, touching=True)

        def _pad_drain(short, can_touch):
            # pad, re-walk, pad, as the guard law does
            for _round in range(GUARD_PAD_ROUNDS):
                recs = short()
                before = (list(stalls), list(ylds))
                for rec in recs:
                    _pad_path(stalls, ylds, rec.path, rec.floor, can_touch=can_touch)
                if not recs or (list(stalls), list(ylds)) == before:
                    return
        _pad_drain(_drain_records, lambda k: not cons.stall_pinned(k))
        # scoreboard coverage: HAZ blocks, INFO records are advisories
        for h in self._bhaz_scan(texts, stalls, ylds, wrtdb, readb, watdb,
                                 addrs=addrs, info=safety_strict,
                                 blocking=False):
            if h.sev == "HAZ":
                cons.infeasibilities.append(_sc.scoreboard_record(h))
        law_kept = []
        reach_kept = []
        if reference is not None and cons.infeasibilities:
            _loop_paths(cons.infeasibilities, path_rows, rmetas, texts, addrs)
            cons.infeasibilities = _vouch.drop_vouched(
                self.arch, texts, his, addrs, n, stalls, ylds, wrtdb, readb, watdb,
                rmetas, fsig, reference, cons, path_rows, inserted_windows,
                law_only=self._law_only(
                    lambda: walk(_surface.VERIFY, _surface.OPAQUE, floors=floors), texts)
                if floors is not None and predict_stall._call_state().LAW_CLAMP else None,
                law_kept=law_kept, lepc=lepc, reach_kept=reach_kept)
        reach_ids = {id(x) for x in reach_kept}
        # a record the walk timed along a route out of its window, which the vouch keeps only in
        # the original's own program with its returns proven (vouch's _routes_own), is spaced by
        # that route: its timed spacing, before any raise below
        reach_routed = {id(x): x.achieved for x in reach_kept
                        if x.achieved != sum(stalls[min(x.i, x.j):max(x.i, x.j)])}

        # a standing guard record may still take cycles on a raisable pinned row
        short = [x for x in cons.infeasibilities if x.rule == "guard"]
        if short and any(cons.stall_raisable(k) for k in range(n)):
            _pad_guards(cons.stall_movable, short)
            # raised rows re-decide every window: a raise can move one off its reference
            cons.infeasibilities = [
                x for x in cons.infeasibilities if x.rule != "guard"] + _short_guards()

        cons.infeasibilities = _never_run(texts, addrs, n, cons.infeasibilities, path_rows,
                                          lepc=lepc)
        # a standing straight fixed-latency record may still take its cycles on a raisable pinned
        # row: the fill raises NVIDIA's stall and reports it rather than refuse. Only
        # minimal-pin may raise ptxas's stalls (fill_ladder's raise_reference), so no other tier
        # pads, apart from the rows of a stall_floor, which every tier may raise. A raise
        # only lengthens spacing, so the pad's own distance re-decides the record; only a record
        # the walk timed on the straight line, with no transfer inside, is padded
        # there. A BSYNC that resumes only at itself or its next row leaves the line straight
        # (nvcc's call-result MOV, BSYNC and use after a CALL, a return no evidence follows). So
        # does a transfer the CFG reads as one that may not transfer (a guard, a predicate operand,
        # .DIV or .CONV), when the CFG names every edge of the program and no branch target or
        # join point lies on a row after the producer through the consumer. A lane at the consumer
        # then came along the line from the producer, whichever way the transfer went, so the pad
        # times every way the consumer runs (a join point there would let a taken path
        # reach the consumer sooner). This reads only edges, so a branch from before
        # the producer to a row in the window turns the pad off as well, though the lanes that
        # arrive there never ran the producer: the fill then refuses the pair, fail-closed.
        resume, joins = [], []

        def leaves_line(k):
            if not rmetas[k][3].startswith("BSYNC"):
                return rmetas[k][3].startswith(_vouch._TRANSFER_ROOTS + ("WARPSYNC",))
            if not resume:
                from .cfg import bsync_resume
                resume.append(bsync_resume([_norm(t) for t in texts], addrs, rmetas))
            ts, unresolved = resume[0].get(k, ((), True))
            return unresolved or any(t not in (k, k + 1) for t in ts)

        def turns_away(k, x):
            from .cfg import indirect
            root = rmetas[k][3]
            if not (root in _MAY_STAY_ROOTS or indirect(root)) or \
                    not may_fall_through(_norm(texts[k]), root):
                return False
            if not joins:
                try:
                    # the LEPC spelling the caller declares (KernelBox's fills: "displacement").
                    # With none, or with texts spelt another way, no system call is proven, so a
                    # function with an absolute call or an LEPC has unknown join points and
                    # nothing is padded; a function with neither has known ones whatever the
                    # spelling
                    joins.append(_vouch.join_rows(texts, addrs, rmetas, lepc=lepc))
                except Exception:  # noqa: BLE001 -- unknown edges may enter any row
                    joins.append(None)
            return joins[0] is not None and not any(x.i < y <= x.j for y in joins[0])

        def straight(x):
            # the walk times a record by the stall counts along its rows (verify_schedule adds
            # each row's stall), so a record it timed on the straight line has exactly their sum,
            # whatever a clear yield bit adds to the issue distance of a 0- or 1-cycle row
            return 0 <= x.i < x.j < n and x.achieved == sum(stalls[x.i:x.j]) and not any(
                leaves_line(k) and not turns_away(k, x) for k in range(x.i + 1, x.j))

        def pad(x):
            # raise until the stall counts the walk reads meet the floor, so a walk of the padded
            # rows meets it too; the issue distance is never shorter than that sum
            _pad_range(stalls, ylds, x.i, x.j, x.floor, can_touch=cons.stall_movable)
            return sum(stalls[x.i:x.j]) >= x.floor

        # a pair one of whose records only the reach keeps from vouching is decided as one pair:
        # raised to the largest floor among its standing records only when that raise meets it,
        # tried on a copy, else not raised at all, so a raise that cannot leaves NVIDIA's stalls
        # as they are (a RAW of 8 is not met while a WAR of 24 on the same rows is kept)
        reach_pairs = {(x.i, x.j) for x in cons.infeasibilities if id(x) in reach_ids}
        pair_floor = {}
        for x in cons.infeasibilities:
            if (x.i, x.j) in reach_pairs and x.floor is not None:
                pair_floor[(x.i, x.j)] = max(pair_floor.get((x.i, x.j), 0), x.floor)
        fit_memo = {}

        def fits(x):
            key = (x.i, x.j)
            if key not in reach_pairs:
                return True
            if key not in fit_memo:
                trial, tylds = list(stalls), list(ylds)
                _pad_range(trial, tylds, x.i, x.j, pair_floor[key], can_touch=cons.stall_movable)
                fit_memo[key] = sum(trial[x.i:x.j]) >= pair_floor[key]
            return fit_memo[key]
        if any(cons.stall_raisable(k) for k in range(n)):
            # judged before any pad: one pair can stand twice (raw and raw_or_dep)
            pads = [x for x in cons.infeasibilities if x.rule in ("raw", "raw_or_dep", "war", "waw")
                    and id(x) not in path_rows and x.floor is not None and straight(x)]
            met = {id(x) for x in pads if fits(x) and pad(x)}
            cons.infeasibilities = [x for x in cons.infeasibilities if id(x) not in met]






        kept_reach = [x for x in cons.infeasibilities if id(x) in reach_ids]
        cons.infeasibilities = [x for x in cons.infeasibilities if id(x) not in reach_ids]

        def kept_spacing(i, j, recs=()):
            # the shipped stall counts along the pair, which another pair's raise may have moved,
            # or the route's timed spacing for a record timed along a route
            routed = [reach_routed[id(x)] for x in recs if id(x) in reach_routed]
            if routed:
                return min(routed)
            return sum(stalls[i:j]) if 0 <= i < j <= n else None

        def kept_why(i, j):
            if not any(cons.stall_raisable(k) for k in range(n)):
                return "this tier may not raise the compiler's stalls"
            if not any(cons.stall_raisable(k) for k in range(i, j)):
                return "no row of its window may be raised"
            return "raising it to the law does not fit"

        # the drain's windows are decided on the final rows: what the reference does not vouch
        # for takes cycles on raisable pinned rows, as the guard's do, and the rest refuses
        def _drain_left(held):
            return self._drain_unvouched(
                texts, his, addrs, stalls, ylds, wrtdb, readb, watdb, rmetas, fsig, reference,
                _drain_records(), cons=cons, kept=held)
        if any(cons.stall_raisable(k) for k in range(n)):
            _pad_drain(lambda: [r for r, _x in _drain_left([])], cons.stall_movable)
            # a window only the reach rule keeps from vouching is raised as main raises such a
            # pair: to its floor when that raise fits, tried on a copy, else not at all, so
            # NVIDIA's stalls stay as they are
            held = []
            _drain_left(held)
            for r, _x in held:
                trial, tylds = list(stalls), list(ylds)
                if _pad_path(trial, tylds, r.path, r.floor, can_touch=cons.stall_movable):
                    stalls[:], ylds[:] = trial, tylds
        held = []
        cons.infeasibilities.extend(x for _r, x in _drain_left(held))
        for _r, x in held:
            # kept at the spacing the walk timed on the final rows, and logged as main logs its
            # pairs (UNPROVEN_REACH)
            reach_routed[id(x)] = x.achieved
            kept_reach.append(x)
        pin_viol = cons.check(stalls, wrtdb, readb, watdb)
        raised = [(i, cons.pinned_stall[i], stalls[i]) for i in range(n)
                  if cons.stall_raisable(i) and cons.pinned_stall is not None
                  and cons.pinned_stall[i] is not None
                  and stalls[i] > cons.pinned_stall[i]]
        return PartialFillResult(
            stalls=stalls, yields=ylds, wrtdb=wrtdb, readb=readb, watdb=watdb,
            ok=not cons.infeasibilities and not pin_viol,
            infeasibilities=cons.infeasibilities, pin_violations=pin_viol,
            texts=texts, floor_layer=floor_layer, raised=raised,
            law_kept=self._law_labels(texts, law_kept)
            + self._reach_labels(kept_reach, kept_spacing, kept_why),
            edit_refusal=self._edit_refusal())

    @_with_posture
    def fill_ladder(self, texts: list, his: list,
                    addrs: Optional[list] = None, *,
                    free, explicit_pin=(), reference=None,
                    tiers=LADDER_TIERS, raise_reference=False,
                    prune_stale: bool = False, merge_opt: bool = False,
                    inserted_windows: bool = False,
                    failed_results: Optional[list] = None,
                    speculate: bool = False, ptxas=None,
                    additive: bool = False, additive_fallback: bool = True, moved=None,
                    lepc: Optional[str] = None, stall_floor=(), stall_exact=(), bar_exact=()):
        """Run the reschedule ladder over ``fill_partial`` -> (result, tier,
        failures), or (None, None, failures) when every tier fails; raises are
        recorded, not propagated, except a repair_parts.RepairBudgetExceeded from a tier's plain
        attempt (a pruned or additive attempt is optional: it runs on the fill's optional budget,
        and its refusal counts as that attempt failing, with no records). The unpruned retry that
        ``speculate`` forks is forked in its own budget scope and reads no spend of the optional
        budget (optional_attempt reads it only at an optional attempt's entry), so its answer is the
        serial one.

        ``raise_reference``: minimal-pin may raise the compiler's pinned stalls.
        ``prune_stale``: each tier drops stale waits of the rows it regenerates
        and retries unpruned on failure, so it never refuses what the default
        takes; ``speculate`` runs that retry in a forked child alongside.
        ``merge_opt``: optimize="merge". ``failed_results`` gets (tier, result). ``ptxas``: see
        ``fill_partial``. ``additive``: minimal-pin tries ``fill_partial``'s additive tier first
        (named ``minimal-pin+additive`` among the failures); when that fails, minimal-pin runs as
        without it, so nothing minimal-pin passes without it escalates. The deeper tiers renumber
        ptxas's SETs, and run as without it. ``additive_fallback`` False returns the additive
        result alone, for a caller that judges it before running anything else. ``moved``: see
        ``fill_partial``, for the additive tier's guard. ``lepc``: see ``fill_partial``.
        ``stall_floor`` (empty by default): rows whose stall in ``his`` every tier may raise
        but never lower, while their barrier fields follow the tier. ktime frees a kernel row's
        control word for the scheduler this way and keeps the compiler's stall: exact mode checks
        no latency floor, so a stall below the compiler's is one nothing
        proves. ``stall_exact`` keeps both stall and yield unchanged while the tier assigns
        barriers. ``bar_exact`` is its mirror: the row's write and read barriers and its wait mask stay
        as in ``his`` in every tier, while the tier assigns its stall and yield. An ``explicit_pin`` row
        stays pinned whole."""
        if getattr(self, "_rs_enabled", False):    # a host that is no Scheduler has no _refuse_if_rs
            self._refuse_if_rs("fill_ladder")
        _refuse_variant(self, "fill_ladder")
        _refuse_reference_free(self, "fill_ladder")
        # before the tiers, which record a raise as a failure
        _check_lepc(lepc)
        n = len(texts)
        # A caller may supply one-shot iterators. Every attempt needs the same masks.
        free, explicit_pin = frozenset(free), frozenset(explicit_pin)
        exact = frozenset(stall_exact) - explicit_pin
        floor = frozenset(stall_floor) - explicit_pin - exact
        bars = frozenset(bar_exact) - explicit_pin
        failures = []
        stale = free - explicit_pin if prune_stale else None
        guard = frozenset(range(n)) - free - explicit_pin if prune_stale else None
        steps = []
        for tier in tiers:
            if additive and tier == "minimal-pin":
                steps.append((tier, True))
                if not additive_fallback:
                    break  # the caller judges the additive result alone
            steps.append((tier, False))
        for tier, add in steps:
            stall_pin, bar_pin = ladder_pins(n, tier, free, explicit_pin)
            raise_mask = None
            if floor or (raise_reference and tier == "minimal-pin"):
                raise_mask = [i in floor or (raise_reference and tier == "minimal-pin" and pin
                                             and i not in explicit_pin and i not in exact)
                              for i, pin in enumerate(stall_pin)]
            for i in exact | floor:
                if not isinstance(i, int) or not 0 <= i < n:
                    raise ValueError(f"stall pin index {i!r} outside the listing")
                stall_pin[i] = True
            for i in bars:
                if not isinstance(i, int) or not 0 <= i < n:
                    raise ValueError(f"barrier pin index {i!r} outside the listing")
                bar_pin[i] = True
            raise_kw = {} if raise_mask is None else {"stall_raise": raise_mask}
            def attempt(rows, stall_pin=stall_pin, bar_pin=bar_pin,
                        raise_kw=raise_kw, add=add):
                # only opt-ins add kwargs, so an older fill_partial still works
                kw = dict(raise_kw)
                if merge_opt:
                    kw["optimize"] = "merge"
                if inserted_windows:
                    kw["inserted_windows"] = True
                if rows is not None:
                    kw.update(stale_rows=rows, stale_guard=guard)
                if ptxas is not None:
                    kw["ptxas"] = ptxas
                if lepc is not None:
                    kw["lepc"] = lepc
                if add:
                    kw["additive"] = True
                    if moved:
                        kw["moved"] = moved
                return self.fill_partial(texts, his, addrs,
                                         stall_pin=stall_pin,
                                         bar_pin=bar_pin,
                                         reference=reference, **kw)
            spec = None
            try:
                for rows in ((stale, None) if stale else (None,)):
                    name = tier + ("+additive" if add else "") + (
                        "+stale" if rows is not None else "")
                    if rows is not None and speculate:
                        from rsi_core.speculate import Speculation
                        # forked in the budget scope the retry runs in below, so the child walks on
                        # the serial retry's cap; a retry that fails unrun there forks nothing
                        with contextlib.suppress(repair_parts.RepairBudgetExceeded), \
                                repair_parts.optional_attempt(add and additive_fallback):
                            spec = Speculation(lambda: attempt(None))
                    # a pruned or additive attempt has a fallback: an optional attempt, on the
                    # fill's optional budget (repair_parts.optional_attempt)
                    optional = rows is not None or (add and additive_fallback)
                    try:
                        with repair_parts.optional_attempt(optional):
                            r = (spec.result() if rows is None and spec is not None
                                 else attempt(rows))
                    except repair_parts.RepairBudgetExceeded as e:
                        if not optional:
                            raise  # the tier's own attempt: its failure is the fill's answer
                        failures.append((name, [e.failure()]))  # its fallback runs
                        continue
                    except Exception as e:
                        failures.append((name, ["fill_partial raised: %r" % e]))
                        continue
                    if r.ok:
                        return r, tier, failures
                    failures.append((name, list(r.warnings())))
                    if failed_results is not None:
                        failed_results.append((name, r))
            finally:
                if spec is not None:
                    spec.cancel()
        return None, None, failures

    def fill_partial_beside(self, texts: list, his: list, addrs: Optional[list] = None, **kw):
        """``fill_partial(texts, his, addrs, **kw)`` started in a forked child beside the caller's
        other work (rsi_core.speculate), or None when no child starts. Its ``answer()`` is the
        child's ``(result, stdout, stderr)``, or None when the child gave none; ``cancel()`` stops it.

        It forks only while this thread holds every lock fork_locks names (the engine's posture
        lock, the stall verifier's timing lock and the row reading's), because a lock another thread
        held at the fork stays held in the child forever. It never waits for one: while another
        thread holds one it returns None, and the caller
        fills in its turn. A child stuck on any other such lock makes no CPU progress, so after
        BESIDE_STALL_S its answer is None. It forks only with room for BESIDE_ROOM resident sizes, so
        it never takes the room the apply's own speculations need; that room is read before the
        fork's admission lock, so a fork admitted on another thread meanwhile is not counted."""
        return self.beside(lambda: self.fill_partial(texts, his, addrs, **kw))

    def beside(self, fn, *, stall_s: Optional[float] = None):
        """``fn()``, work on this engine, started in a forked child as fill_partial_beside starts its
        fill (the same locks, room and refusals): a ``rsi_core.speculate.Speculation``, or None when
        no child starts. ``stall_s`` defaults to BESIDE_STALL_S."""
        import contextlib
        from rsi_core import speculate
        with contextlib.ExitStack() as held:
            for lock in fork_locks():
                if not lock.acquire(blocking=False):
                    return None
                held.callback(lock.release)
            spec = speculate.Speculation(
                fn, min_free=BESIDE_ROOM * speculate.room_needed(),
                stall_s=BESIDE_STALL_S if stall_s is None else stall_s)
        return spec if spec.pid is not None else None
