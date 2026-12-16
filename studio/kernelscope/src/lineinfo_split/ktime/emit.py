"""ktime recipe emission: planned points -> qrc-sass-recipe-v1 ops (docs/KTIME_PLAN.md D4/D5/D7).

Ops select by origin (old_pc, shift-immune) and every capture row carries a fully pinned
control word, so apply-project's all-pinned fill only verifies the user's schedule. Epilogue
rows (except the NANOSLEEP chain) go in control-less for the scheduler of record to fill.

- Control fields are decoded here from the raw high words (``his``): sassflow inverts the
  yield bit and the recipe wants it raw. Fields: [stall, yield, wr, rd, wait, reuse].
- The issue, gift and yield laws: see emit_law.
- A branch lands on the original row's new pc, after anything inserted before it. So at a
  target region points insert after the row, pairs demote to a post-only single, and
  wait-move is refused (a path skipping the moved wait would leave a consumer unprotected).
- After-inserts at one row land right behind it, so they read in reverse emission order
  (``_capture_after`` emits last-first).
"""
from __future__ import annotations

import contextlib
import re
from typing import Optional

from .emit_exit import _ExitBlock
from .emit_law import (  # noqa: F401 - re-exported: emit is the public seam
    CF_ROOTS, R2UR_STALL, STORE_RD_FLOOR, UNIFORM_GAP, UNPACED_GAP, VECTOR_GAP,
    WAW_FLOOR, YIELD_MAX_STALL, _DIRECT_BRANCH_ROOTS, _HEX_TGT_RE, _Row, _breaks_chain,
    _cs2r, _ctrl, _dest_units, _expect_root, _first_dest, _floor, _is_uniform, _no_credit,
    _prod_row, _r2ur, _reads_gpr, _root, _stamp, decode_his, waitmove_why,
)
from .emit_loops import _LoopModes
from .spell import lower
from .regplan import desc_plain, ptxas_desc_rows
from .model import (
    KtimeError, PlannedPoint, Point, SHAPE_BRACKET, SHAPE_SINGLE, SHAPE_WAITMOVE, SPAN_KINDS,
    CS2R_RESULT_FLOOR, CS2R_TO_R2UR_FLOOR, STORAGE_STORE, BAR_RELEASE_ROW,
    bar_release_floor, defers_barrier, user_stall_floor, depbar_floors, paced_roots,
    plain_bar_release_keep,
    point_homes, row_ref, rows_list, record_chain_note, record_shard_note, set_shape, shape_of,
    scoreboarded, ULDC_FIXED_STALL, S7_NOP_OWNER, producer_owner, WAIT_KINDS,
    branch_target_cause, branch_target_note,
)
from .reuse import reuse_windows, window_rows

# A labelled branch's displacement, as _ExitBlock._branch_disp writes it at the text's end.
_DISP_TAIL_RE = re.compile(r"(-?0x[0-9a-fA-F]+)\s*;?\s*$")


def _unbar_uldc(control: dict) -> None:
    """LDCU lowered to ULDC is fixed latency (S3 forbids its barrier): it arms none and holds
    its reader off by stall. In place."""
    control["wr_barrier"] = 7
    control["stall"] = max(int(control["stall"]), ULDC_FIXED_STALL)
    if control["stall"] > YIELD_MAX_STALL:
        control["yield"] = 0  # a stall of 12 or more encodes only yield 0


def _branch_crosses_runs(placed, ledger, runs) -> bool:
    """Does a labelled branch of a group target a row of another run (``runs``: the group's
    (lo, hi) runs)? Either way counts: before-inserts go in first-run-first, after-inserts
    last-first. A branch out of the group is refused before this (``_resolve_group_labels``),
    so the clamp only keeps a bad target from wrapping round to another row's run."""
    run_of = {i: k for k, (lo, hi) in enumerate(runs) for i in range(lo, hi)}
    last = len(placed) - 1
    for i, (text, declared) in enumerate(zip(placed, ledger)):
        if "`(" not in declared or _root(declared) != "BRA":
            continue
        m = _DISP_TAIL_RE.search(text)
        if m is None:
            continue
        target = i + int(m.group(1), 16) // 16
        if run_of[min(max(target, 0), last)] != run_of[i]:
            return True
    return False


class Emitter(_LoopModes, _ExitBlock):
    """One function's instrumentation ops. The emitter never reorders its ops: they apply in
    sequence and select by origin, so emission order is placement order."""

    def __init__(self, texts, pcs, his, kernel: str,
                 branch_targets=frozenset(), arch=None,
                 shape_by_cost: bool = False, reuse_ports=None,
                 reuse_succ=None, brx_targets=None, timed_rows=None, call_restores=None):
        """``his``: raw high words per row. ``branch_targets``: rows any branch can land on.
        ``brx_targets``: {BRX row: compiler-proven targets}, mapped back by
        ``_branch_sources``. ``arch`` keys the measured stall floors (None: conservative).
        ``reuse_ports``: schema-named (port, register) reads per row (model.schema_ports), or
        None to end reuse windows on learned rows only. ``reuse_succ``: CFG successors that
        make the windows a dataflow over every path (model.reuse_flow); None = text scan.
        ``timed_rows``: ``(lo, hi)``, a block range's copy from its entry NOP on (D20,
        blocks.py), the only rows ours may go beside; every entry setup goes in front of ``lo``
        (``entry_row``, else row 0). None: every row. ``call_restores``:
        ``FunctionFacts.call_restores``, the return addresses to write back (``_write_returns_back``)."""
        self.texts = texts
        self.window = None if timed_rows is None else (int(timed_rows[0]), int(timed_rows[1]))
        self.entry_row = 0 if self.window is None else self.window[0]
        self.pcs = pcs
        self.ctrl = [decode_his(h) for h in his]
        self.kernel = kernel
        self.arch = arch
        self._named_ports = reuse_ports
        self._reuse_succ = reuse_succ
        # None: an unknown arch, every row counts as paced.
        self.paced = paced_roots(arch)
        self.branch_targets = frozenset(branch_targets)
        self._brx_sources = {}
        for b, ts in sorted((brx_targets or {}).items()):
            for t in ts:
                self._brx_sources.setdefault(int(t), []).append(int(b))
        self.ops = []
        # The pid each op was placed for (None: ktime's own rows, S7_NOP_OWNER: a D7.3 NOP,
        # model.producer_owner: a direct point's held producer stamp); D7 names refused pairs by it.
        self.op_owner = []
        self._owner = None
        # origin -> replacement control already issued (a stall gift edits it in place)
        self._replaced = {}
        self._inline_moves = set()
        self.inserted_by_origin = {}   # origin -> [sass texts], the identity gate
        # origin -> [{offset: label}]: inserted rows a branch may name (the exit block)
        self._labels_by_origin = {}
        # (row the store block sits in front of, rows already there when it went in)
        self._exit_block = None
        self.notes = []
        self._before = {}              # row -> [_Row]
        self._after = {}               # row -> [_Row]
        # --wait-shape auto: a wait-move point takes the bracket where that is cheaper.
        self.shape_by_cost = shape_by_cost
        self._capture = {}             # id(home) -> (_Row, anchor row, pos)
        self._reuse_inside = None      # reuse.reuse_windows, recomputed after a clear
        # Rows whose .reuse flags ``_clear_reuse`` cleared: the identity gate's only reuse change.
        self.reuse_cleared = set()
        # Origins of the kernel rows whose control word went to the scheduler of record
        # (``_free_ops``, the reported case repair): the identity gate takes their shipped control.
        self.freed = set()
        self._capture_rows = {}        # id(home) -> every _Row of an after-capture
        self._couriers = []            # (cap, cap_row, cap_pos, move_row, pp)
        self._pairs = []               # (first stamp, second stamp, pp)
        self._chained = {}             # id(pp) -> (clear row, x, moved)
        # (pre stamp, user row its window runs to, fixed extra cycles, pp): the spin and
        # peeled mbar constants, settled on the final layout like the pairs.
        self._spans = []
        # (pre stamp, post stamp, the pair's own rows between them, the formula's constant, pp)
        # per D8 ring pair: what other points put between its stamps is settled on the final
        # layout.
        self._ring_spans = []
        # D2.3 (pre stamp, post stamp, pp) per SASS block span: ktime's own cycles only.
        self._blocks = []
        self._loop_store_texts = {}   # D17 THE LOOP STORE: {store: its word's MOV}, for the path gate
        # Points whose producer stamp constant settles on the final layout (D4.6).
        self._totals = []
        # Origins of user rows whose yield we raised to 1 (bracket waiters, D4.1): the only
        # yield change the identity gate accepts.
        self.yield_raised = set()
        # Origins of the kernel's last stores whose read barrier we set (D5): the only
        # barrier change the identity gate accepts.
        self.read_barrier_set = set()
        # row -> the stall a user row keeps in front of our rows; a gift never takes it back: a
        # deferred barrier's (model.defers_barrier) in front of its release NOP, a hang
        # capture's scoreboard setter (S7), or a plain BAR.SYNC where the hold model may free
        # the stores' sources (D187: our row behind it must stay the measured gap behind it).
        # A function with no STS has no store hold to free, so its barriers keep nothing.
        self._bar_held = {}
        if any(_root(t) == "STS" for t in texts):
            for x, t in enumerate(texts):
                keep = plain_bar_release_keep(t, arch, self.ctrl[x][0])
                if keep:
                    self._bar_held[x] = keep
        # sm_80/sm_89 (model.scoreboarded): an R2UR queued behind others reads its source 8+
        # cycles after issue (L4, A100; never H100). No stamp is couriered there; the R2URs
        # left are held on one index the kernel never touches: a pinned R2UR arms it, a NOP
        # behind waits on it, and every pinned UR reader of ours waits on it too
        # (_scoreboard_r2ur). None: the kernel uses all six indices, a pinned R2UR refuses.
        self._r2ur_sb = scoreboarded("R2UR", arch)
        used = set()
        for c in self.ctrl:
            used.update(i for i in (c[2], c[3]) if 0 <= i < 6)
            used.update(i for i in range(6) if c[4] >> i & 1)
        free = [i for i in range(6) if i not in used]
        self._r2ur_bar = free[-1] if free else None
        self._holding = False
        self._write_returns_back(call_restores or {})


    def _op(self, d):
        d.setdefault("kernel", self.kernel)
        self.ops.append(d)
        self.op_owner.append(self._owner)

    @contextlib.contextmanager
    def _owned(self, pp, owner=None):
        """Every op placed inside is ``owner``'s when given, else ``pp``'s; neither keeps the
        current owner."""
        prev = self._owner
        if owner is not None:
            self._owner = owner
        elif pp is not None:
            self._owner = pp.point.pid
        try:
            yield
        finally:
            self._owner = prev

    def _record_insert(self, origin, texts, position="before",
                       labels=None):
        self.inserted_by_origin.setdefault(origin, []).append(
            (position, list(texts)))
        self._labels_by_origin.setdefault(origin, []).append(
            dict(labels or {}))

    def inserted_ledger(self, n_rows: int) -> tuple:
        """``(texts, labels)``: every inserted row in final program order (per base row: its
        before-inserts in emission order, the row, its after-inserts reversed) and
        {label: index into texts} for the rows a branch names."""
        by_row = {}
        for origin, groups in self.inserted_by_origin.items():
            row = self._row_of_origin(origin)
            slot = by_row.setdefault(row, {"before": [], "after": []})
            for (pos, texts), labs in zip(groups,
                                          self._labels_by_origin[origin]):
                slot[pos].append((texts, labs))
        out, labels = [], {}
        for r in range(n_rows):
            g = by_row.get(r)
            if not g:
                continue
            for pos in ("before", "after"):
                groups = g[pos] if pos == "before" else g[pos][::-1]
                # A label's offset counts rows already in this slot, not groups.
                start = len(out)
                base = 0
                for texts, labs in groups:
                    for k, v in labs.items():
                        labels[v] = start + base + k
                    out += texts
                    base += len(texts)
        return out, labels

    def layout_index(self, row: int) -> int:
        """Index of base row ``row`` after every insert so far (before-inserts at rows <= row,
        after-inserts at rows < row)."""
        n = row
        for origin, groups in self.inserted_by_origin.items():
            r = self._row_of_origin(origin)
            for pos, texts in groups:
                if r < row or (r == row and pos == "before"):
                    n += len(texts)
        return n

    def _row_of_origin(self, origin: str) -> int:
        try:
            return self.pcs.index(origin)
        except ValueError:
            raise KtimeError(
                "ktime_identity_gate",
                f"insertion ledger names unknown origin {origin}")

    def _has_reuse(self, row: int) -> bool:
        """Does user row ``row`` carry operand-reuse flags (bits 58..61)? Unknown counts as yes.

        The reuse law (E0521/E0531): a reuse-cache entry is keyed by (operand slot, bank) and
        only the next read of the same key by any warp replaces it; writes and control-word
        changes never do. So a flagged row may be bracketed, wait-moved and gifted stall (the
        control-only replace keeps bits 58..61 and the identity gate checks them). What ktime
        must not do is put a GPR-reading row (R2UR, MOV Rd, Rs) between the flagged row and its
        reuser (model.reuse_windows, E0526). ``_place`` and ``_insert_grouped`` keep it by
        clearing the flags such a row would split (``_clear_reuse``)."""
        c = self.ctrl[row]
        return len(c) < 6 or bool(c[5])

    def _reuse_flags(self, row: int):
        """The reuse nibble (bits 58..61), or True when the word has no sixth field."""
        c = self.ctrl[row]
        return True if len(c) < 6 else int(c[5])

    def _windows(self) -> tuple:
        """reuse.reuse_windows' arguments: the kernel's own flags, so a row ``_clear_reuse``
        cleared still teaches its ports and only its own window goes (``cleared``)."""
        n = len(self.texts)
        return (self.texts, [self._reuse_flags(i) for i in range(n)],
                [_root(self.texts[i]) in CF_ROOTS or i in self.branch_targets
                 for i in range(n)])

    def _window_rows(self, row: int, position: str) -> frozenset:
        """The flagged rows whose reuse window an insert at (row, position) would split."""
        k = row + 1 if position == "after" else row
        return window_rows(*self._windows(), k, named=self._named_ports,
                           succ=self._reuse_succ, cleared=self.reuse_cleared)

    def _reuse_behind(self, row: int, position: str) -> bool:
        """Is (row, position) inside a live reuse window (reuse.reuse_windows)? An
        after-insert at ``row`` lands before ``row + 1``."""
        if self._reuse_inside is None:
            self._reuse_inside = reuse_windows(*self._windows(), named=self._named_ports,
                                               succ=self._reuse_succ, cleared=self.reuse_cleared)
        k = row + 1 if position == "after" else row
        return 0 <= k < len(self._reuse_inside) and self._reuse_inside[k]

    def _clear_reuse(self, row: int, position: str) -> None:
        """THE REUSE WINDOW kept where a GPR-reading row of ours must go inside one (the exit
        block in front of the last EXIT): clear the .reuse flags of every row whose window it
        would split, so a reuser reads the register file (a bank read, the same result). The
        planner still keeps rows off windows where it can; the gate accepts these clears."""
        rows = sorted(self._window_rows(row, position))
        where = f"{self.pcs[row]} ({position})"
        self.reuse_cleared.update(rows)
        self._reuse_inside = None
        if self._reuse_behind(row, position):
            raise KtimeError(
                "ktime_sched_verify",
                f"a reuse window at {where} stayed open after ktime cleared the .reuse flags "
                f"of {rows_list(rows)} (emitter bug)")
        self.notes.append(
            f"cleared .reuse on {len(rows)} kernel row(s) ({', '.join(self.pcs[f] for f in rows)}) "
            f"so ktime's rows at {where} sit outside their reuse windows: the reuser reads its "
            f"register from the register file instead (a bank read, no change in results)")

    def _reuse_ops(self) -> None:
        """The recipe for ``reuse_cleared``: a replace that clears the word's reuse bits and
        keeps every other bit (``clear_reuse``), on the row's control replace when it has one."""
        for f in sorted(self.reuse_cleared):
            origin = self.pcs[f]
            op = next((o for o in self.ops
                       if o["op"] == "replace" and o["origin"] == origin), None)
            if op is None:
                self._op({"op": "replace", "origin": origin,
                          "expect": [_expect_root(self.texts[f])], "clear_reuse": True})
            else:
                op["clear_reuse"] = True

    def _free_ops(self) -> None:
        """#4482 REPAIR: each kernel row the build frees (schedule.freed_pcs) hands its control
        word to the scheduler of record (recipe ``schedule``), on the row's own replace when it
        has one. A row whose control ktime sets itself (a D5 read barrier, a stall gift) keeps
        what ktime sets, and the note says so."""
        from . import schedule as schedule_mod
        want = schedule_mod.freed_pcs()
        if not want:
            return
        # a row may carry more than one replace (a clear_reuse first, a settle's control later):
        # any op that sets its control or text keeps the row ktime's
        replaces: dict = {}
        for o in self.ops:
            if o["op"] == "replace":
                replaces.setdefault(o["origin"], []).append(o)
        for row, origin in enumerate(self.pcs):
            if int(origin, 16) not in want:
                continue
            ops = replaces.get(origin, [])
            if origin in self._replaced or any("control" in o or "sass" in o for o in ops):
                self.notes.append(f"repair could not free the kernel row at {origin}: ktime sets "
                                  f"its control word itself")
                continue
            op = ops[0] if ops else None
            if op is None:
                self._op({"op": "replace", "origin": origin,
                          "expect": [_expect_root(self.texts[row])], "schedule": True})
            else:
                op["schedule"] = True
            self.freed.add(origin)

    def _replace_control(self, row: int, new_ctrl: dict):
        origin = self.pcs[row]
        if origin in self._replaced:
            raise KtimeError(
                "ktime_sched_verify",
                f"the row at {origin} would get two control changes — planner "
                f"bug; each user row may be touched once")
        self._replaced[origin] = new_ctrl
        # Control-only (no ``sass``): a row's text does not round-trip through the assembler
        # (nvdisasm prints an absolute BSSY target the assembler reads as a displacement).
        self._op({"op": "replace", "origin": origin,
                  "expect": [_expect_root(self.texts[row])], "control": new_ctrl})

    def set_read_barrier(self, row: int, idx: int) -> None:
        """D5: user row ``row``, a store setting no barrier, sets read barrier ``idx``; the rest
        of the word stays. The driver proved nothing after it waits on ``idx`` or writes its
        sources (driver._final_store_barriers)."""
        c = self.ctrl[row]
        from .verify import FINAL_STORE_ROOTS
        if (c[2] != 7 or c[3] != 7 or not 0 <= int(idx) <= 5
                or _root(self.texts[row]) not in FINAL_STORE_ROOTS):
            raise KtimeError(
                "ktime_sched_verify",
                f"the row at {self.pcs[row]} ({self.texts[row]!r}) cannot take read "
                f"barrier {idx}: it sets a barrier already (driver bug)")
        cur = self._replaced.get(self.pcs[row])
        if cur is None:
            self._replace_control(row, self._ctrl_of(row, rd_barrier=int(idx)))
        else:
            cur["rd_barrier"] = int(idx)
        self.read_barrier_set.add(self.pcs[row])

    def _insert(self, row: int, sass_list, control, position="before",
                attrs=None, ledger=None, labels=None, floors=None, controls=None):
        """``ledger``: the texts the identity gate expects when they differ from the op's (a
        branch goes in as a displacement, declared by its label). ``labels``: {offset: label}
        for rows a later branch names. ``floors``: per-row least stalls for the cost ledger
        (default: the pinned stall, nothing given away). ``controls``: one control word per row
        (None for a SCHED row) in place of ``control``, so rows with different words go in as
        ONE op. A site whose branch has a row of ours behind it on the fall-through path needs
        that: the editor fixes an inserted branch's inserted target when the branch's op goes
        in, and refuses a row a later op puts between them
        (sassedit/edits.py:_annotate_inserted_branch_targets)."""
        if not self._timed(row):
            # D20: untimed blocks run every row outside the window word for word
            from .blocks import outside_window
            raise outside_window(row, self.pcs[row], position, self.window, sass_list)
        if controls is not None:
            if control is not None or len(controls) != len(sass_list):
                raise KtimeError("ktime_sched_verify",
                                 f"an op takes one control word or one per row, not both and "
                                 f"not {len(controls)} for {len(sass_list)} rows (emitter bug)")
            if any(_root(t) in ("R2UR", "ULDC", "LDCU") for t in sass_list):
                # Those rows get their words adjusted one op at a time below.
                raise KtimeError("ktime_sched_verify",
                                 f"an op with a control word per row carries a row that needs "
                                 f"an op of its own: {list(sass_list)} (emitter bug)")
            for t, c in zip(sass_list, controls):
                if c is not None:
                    self._scoreboard_r2ur([t], c)
        if (self._r2ur_sb and len(sass_list) > 1
                and any(_root(t) == "R2UR" for t in sass_list)):
            # One op per row: each R2UR is held on its own below.
            out = []
            n = len(sass_list)
            order = range(n) if position == "before" else reversed(range(n))
            for i in order:
                one = self._insert(
                    row, [sass_list[i]],
                    dict(control) if control is not None else None,
                    position=position,
                    attrs=([attrs[i]] if attrs is not None else None),
                    ledger=([ledger[i]] if ledger is not None else None),
                    labels=({0: labels[i]} if labels and i in labels else None),
                    floors=([floors[i]] if floors else None))
                out = (out + one) if position == "before" else (one + out)
            return out
        if (self._r2ur_sb and len(sass_list) == 1
                and _root(sass_list[0]) == "R2UR" and not self._holding):
            # An R2UR inserted outside _place: hold its source here (pinned: the NOP waits on
            # _r2ur_bar; scheduled: the NOP drains).
            if control is None:
                nop_ctrl = _ctrl(1, wait=0x3f)
            else:
                nop_ctrl = _ctrl(1, wait=1 << self._r2ur_hold_bar())
            self._holding = True
            try:
                kw = dict(attrs=attrs, ledger=ledger, labels=labels,
                          floors=floors)
                if position == "after":
                    # After-ops land right behind the row: the NOP first, so the R2UR reads ahead.
                    nop_rows = self._insert(row, ["NOP"], nop_ctrl,
                                            position="after")
                    return self._insert(row, sass_list, control,
                                        position="after", **kw) + nop_rows
                first = self._insert(row, sass_list, control, **kw)
                return first + self._insert(row, ["NOP"], nop_ctrl)
            finally:
                self._holding = False
        if control is not None:
            self._scoreboard_r2ur(sass_list, control)
        origin = self.pcs[row]
        # The arch's own spelling (a no-op on Blackwell), for the assembler and the ledger.
        sass_list = [lower(t, self.arch) for t in sass_list]
        if ledger is not None:
            ledger = [lower(t, self.arch) for t in ledger]
        if (control is not None and int(control.get("wr_barrier", 7)) != 7
                and any(_root(t) == "ULDC" for t in sass_list)):
            if len(sass_list) != 1:
                raise KtimeError(
                    "ktime_sched_verify",
                    f"a pinned ULDC shares its control word with other rows "
                    f"({sass_list}) (emitter bug)")
            _unbar_uldc(control)
        op = {"op": "insert", "origin": origin, "position": position,
              "instructions": list(sass_list)}
        if control is not None:
            op["control"] = control
        if controls is not None:
            # The same dicts as the rows' below, as with ``control``: a later insertion that
            # takes cycles from a row's word changes the op's too.
            op["controls"] = list(controls)
        if attrs is not None:
            op["attrs"] = attrs
        return self._put_insert(row, op, ledger, position, labels,
                                list(controls) if controls is not None
                                else [control] * len(sass_list), floors)

    def _put_insert(self, row: int, op: dict, ledger, position, labels, controls,
                    floors=None) -> list:
        """Record insert ``op`` (its instructions already in the arch's spelling) at base row
        ``row``: sm_80/sm_89's ptxas words, the op, the ledger and the layout rows, each row
        with its control word from ``controls``. -> the placed rows."""
        texts = op["instructions"]
        # sm_80/sm_89: a row naming desc[URk] ships ptxas's word (bit 101 clear,
        # regplan.ptxas_desc_rows), which nvdisasm prints without desc[URk]; the identity gate
        # reads that text.
        ptxas = ptxas_desc_rows(texts, self.arch)
        if ptxas is not None:
            op["ptxas_desc"] = ptxas[0]
            ledger = [desc_plain(t) if f else t for f, t in
                      zip(ptxas[0], ledger if ledger is not None else texts)]
        self._op(op)
        self._record_insert(op["origin"], ledger if ledger is not None
                            else texts, position, labels)
        rows = [_Row(t, c,
                     (floors[i] if floors else
                      (c["stall"] if c else VECTOR_GAP)))
                for i, (t, c) in enumerate(zip(texts, controls))]
        if position == "before":
            self._before.setdefault(row, []).extend(rows)
        else:
            self._after.setdefault(row, [])[0:0] = rows
        return rows

    def _insert_whole(self, row: int, rows, position, ledger, placed, labels) -> list:
        """D21: ``rows`` as ONE insert op with a control word per row (the recipe's
        ``controls``), for a group a branch of which targets a row of another run. The editor
        anchors an inserted branch from the rows in place when its op goes in (kerneltools
        ``sassedit.edits._annotate_inserted_branch_targets``), so in an op of its own such a
        branch found its target not yet placed: past the program's end it got no anchor (the
        the reported case build's "has no recorded target anchor"), and on a kernel row the wrong one.
        -> the placed rows."""
        if not self._timed(row):
            # D20, as _insert: untimed blocks run every row outside the window word for word
            from .blocks import outside_window
            raise outside_window(row, self.pcs[row], position, self.window, placed)
        controls = [r["control"] for r in rows]
        if self._r2ur_sb and any(_root(t) == "R2UR" for t in placed):
            raise KtimeError(
                "ktime_sched_verify",
                "a group whose branch crosses its runs holds an R2UR, and the R2UR's hold NOP "
                "would move the branch's target (emitter bug)")
        for t, c in zip(placed, controls):
            if c is not None:
                self._scoreboard_r2ur([t], c)
        texts = [lower(t, self.arch) for t in placed]
        ledger = [lower(t, self.arch) for t in ledger]
        for k, (t, c) in enumerate(zip(texts, controls)):
            if c is not None and int(c.get("wr_barrier", 7)) != 7 and _root(t) == "ULDC":
                # A copy: the dict may be another row's too, which keeps its barrier.
                controls[k] = dict(c)
                _unbar_uldc(controls[k])
        op = {"op": "insert", "origin": self.pcs[row], "position": position,
              "instructions": texts, "controls": controls}
        attrs = [r.get("attrs") or "" for r in rows]
        if any(attrs):
            op["attrs"] = attrs
        return self._put_insert(row, op, ledger, position, labels, controls)

    def _timed(self, row: int) -> bool:
        """May a row of ours go beside ``row``? (``timed_rows``)"""
        return self.window is None or self.window[0] <= row < self.window[1]

    def _r2ur_hold_bar(self) -> int:
        """The index our pinned R2URs arm and their hold NOPs wait on; refuses if all six are used."""
        if self._r2ur_bar is None:
            raise KtimeError(
                "ktime_no_budget",
                f"on {self.arch} a pinned R2UR must be held on a scoreboard "
                f"index the kernel never uses (it reads its source late), "
                f"and this kernel uses all six. Fix: "
                f"loops='last'")
        return self._r2ur_bar

    def _scoreboard_r2ur(self, texts, control: dict) -> None:
        """The scoreboarded R2UR on a pinned control word, in place: an R2UR alone in its op arms
        ``_r2ur_bar``; every other UR reader waits on it (a wait on an unarmed index is free).
        Scheduled readers get their wait from the scheduler."""
        if not self._r2ur_sb:
            return
        if len(texts) == 1 and _root(texts[0]) == "R2UR":
            control["wr_barrier"] = self._r2ur_hold_bar()
            return
        if self._r2ur_bar is None:
            return
        for t in texts:
            body = t.split(None, 1)[1] if t.strip().startswith("@") else t
            ops = body.split(None, 1)[1].split(",") if " " in body.strip() else []
            # The first operand is a destination unless the row writes none (a store).
            srcs = ops[1:] if _dest_units(t) else ops
            if re.search(r"\bUR\d+\b", ",".join(srcs)):
                control["wait_mask"] = (int(control.get("wait_mask", 0))
                                        | (1 << self._r2ur_bar))
                return


    def _user(self, row: int) -> _Row:
        """The user row as a layout row, with its live control."""
        c = self._replaced.get(self.pcs[row])
        r = _Row(self.texts[row], c if c is not None else
                 self._ctrl_of(row), 1, user=row)
        r.yld0 = self.ctrl[row][1] == 0
        return r


    def _is_paced(self, text) -> bool:
        """Is ``text`` in the pacing class? Unknown text or arch: yes."""
        if text is None or self.paced is None:
            return True
        return _root(text) in self.paced

    def _gap(self, text: str, nxt) -> int:
        """Issue cycles inserted row ``text`` takes before ``nxt``."""
        if _is_uniform(text):
            return UNIFORM_GAP
        if self._is_paced(text) and self._is_paced(nxt):
            return VECTOR_GAP
        return UNPACED_GAP

    def _next_text(self, row: int, position: str):
        """The text that follows the last row of a new insert at (row, position): the user row
        for a before-insert; for an after-insert the after-inserts already there, the next
        row's before-inserts, then the next row (None past the end)."""
        if position == "before":
            return self.texts[row]
        aft = self._after.get(row)
        if aft:
            return aft[0].text
        bef = self._before.get(row + 1)
        if bef:
            return bef[0].text
        return self.texts[row + 1] if row + 1 < len(self.texts) else None

    def _back_chain(self, row: int, position: str) -> list:
        """The rows behind an insert at (row, position), nearest first, through the first user
        row."""
        if position == "after":
            return [self._user(row)]
        out = list(reversed(self._before.get(row, [])))
        if row >= 1:
            out += list(reversed(self._after.get(row - 1, [])))
            out.append(self._user(row - 1))
        return out

    def _setter_behind(self, row: int, position: str, mask: int):
        """The kernel row right behind an insert at (row, position) when it sets a scoreboard in
        ``mask``, else None. A wait in the insert's first row on that scoreboard comes as early
        as the setter's stall after the set, and S7 ignores one under 2 cycles."""
        chain = self._back_chain(row, position)
        p = chain[0] if chain and chain[0].user is not None and chain[0].ctrl is not None else None
        if p is not None and any(0 <= int(p.ctrl[k]) < 6 and (mask >> int(p.ctrl[k])) & 1
                                 for k in ("wr_barrier", "rd_barrier")):
            return p
        return None

    def _donor(self, row: int, position: str, first_text: str):
        """The row that pays for the inserted rows: the nearest row behind with spare cycles,
        else the nearest user row (our pinned rows crossed on the way cancel out). A SCHED row
        ends the walk. -> (donor, whether a uniform first row sits in its gap, crossed rows)"""
        first_uniform = _is_uniform(first_text)
        chain = self._back_chain(row, position)
        for i, r in enumerate(chain):
            if r.ctrl is None:
                return None, False, chain[:i]
            credit = first_uniform and i == 0
            # A candidate's keep is judged against the row right behind it: an IADD3 before an
            # existing CS2R once gave 2 for a UMOV placed behind that CS2R.
            behind = chain[i - 1].text if i else first_text
            if r.user is not None or self._giftable(r, credit, behind) > 0:
                return r, credit, chain[:i]
        return None, False, chain

    def _behind_text(self, crossed, first_text):
        """The row right behind the donor: the nearest crossed row of ours, else the new first."""
        return crossed[-1].text if crossed else first_text

    def _keep(self, p, first_uniform: bool, first_text) -> int:
        """The stall ``p`` keeps in front of ``first_text`` (the issue law). A user row keeps 1
        at yield 0 (its gap is 2 anyway), 2 at yield 1 for a paced pair (they issue 2 apart
        regardless, so a lower pin would lie), else 1, and 1 with a uniform row in its gap. A
        row of ours keeps its dependency floor and its own gap to ``first_text``."""
        fits = first_uniform and not _no_credit(p.text)
        if p.user is not None:
            # A deferred BAR keeps its release NOP at the floor, whatever lands between later.
            held = max(self._bar_held.get(p.user, 1),
                       user_stall_floor(self.texts[p.user], self.arch,
                                        first_text))
            if fits or p.y0_now:
                return held
            if self._is_paced(p.text) and self._is_paced(first_text):
                return max(VECTOR_GAP, held)
            return held
        issue = UNIFORM_GAP if (p.uniform or fits) else \
            self._gap(p.text, first_text)
        if p.y0_now:
            issue = max(issue, VECTOR_GAP)
        return max(p.floor, issue)

    def _giftable(self, p, first_uniform: bool = False,
                  first_text=None) -> int:
        """Cycles ``p`` can give: its stall above ``_keep``. A user row gives only where a
        replace is legal (not control flow); a SCHED row of ours gives nothing."""
        if p is None or p.ctrl is None:
            return 0
        if p.user is not None and _root(p.text) in CF_ROOTS:
            return 0
        return max(0, p.stall - self._keep(p, first_uniform, first_text))

    def _waw_slack(self, p, texts) -> int:
        """The most a user donor may give before a register we write lands too soon after a
        fixed-latency writer before the donor (the gift pulls the capture closer). Our rows in
        between only add distance."""
        units = frozenset().union(*[_dest_units(t) for t in texts])
        if not units or p.user is None:
            return 10 ** 6
        dist = p.stall
        best = 10 ** 6
        r = p.user - 1
        while r >= 0 and dist < WAW_FLOOR:
            u = self._user(r)
            dist += u.cycles
            if _dest_units(u.text) & units:
                best = min(best, dist - WAW_FLOOR)
            r -= 1
        return max(0, best)

    def _courier_slack(self, p) -> int:
        """The most a user donor between a capture and its courier may give: the feed floor must
        survive every later gift."""
        best = None
        for cap, cap_row, cap_pos, move_row, _pp in self._couriers:
            inside = (cap_row < p.user < move_row or
                      (p.user == cap_row and cap_pos == "before"))
            if inside:
                s = self._elapsed_lb(cap, cap_row, cap_pos, move_row) \
                    - CS2R_TO_R2UR_FLOOR
                best = s if best is None else min(best, s)
        return best

    def _give(self, p, cycles: int) -> None:
        """Take ``cycles`` out of ``p``'s stall (creating or updating its replace op)."""
        if not cycles:
            return
        if p.user is not None and self.pcs[p.user] not in self._replaced:
            self._replace_control(p.user, self._ctrl_of(
                p.user, stall=p.stall - cycles))
            return
        p.ctrl["stall"] = p.stall - cycles

    def _place(self, row: int, specs, position: str = "before",
               pp: PlannedPoint = None, max_gift=None, nxt=None, owner=None) -> list:
        """``_place_rows`` with its ops owned by ``owner`` when given, else by ``pp``."""
        with self._owned(pp, owner):
            return self._place_rows(row, specs, position, pp, max_gift, nxt)

    def _place_rows(self, row: int, specs, position: str = "before",
                    pp: PlannedPoint = None, max_gift=None, nxt=None) -> list:
        """Insert rows before ``row`` (or right after it) and hide their issue cycles in the
        stall of the row they land behind.

        ``specs``: ``[(text, floor, extra)]`` in program order; ``floor`` is the row's
        dependency floor, ``extra`` more control fields. Each row is pinned at the cycles it
        takes (``_gap``), or its floor when that is more. ``nxt``: the row that will follow
        when the caller knows better than the layout. A row of ours right behind the insert is
        re-pinned when the new first row paces it, and that deficit is asked of the donor too.
        The donor gives up to ``max_gift``; "after" keeps the rows right behind ``row`` in one
        op carrying the leftover, so the next row never issues early. What the donor cannot
        give goes to ``pp``'s ledger. Returns the layout rows."""
        if self._r2ur_sb:
            # A scoreboarded R2UR arms a barrier whose wait must come >= 2 cycles later (S7),
            # and its source is held until read: its NOP is placed and booked like ours.
            out = []
            for t, f, x in specs:
                if _root(t) != "R2UR":
                    out.append((t, f, x))
                    continue
                out.append((t, max(f, R2UR_STALL), x))
                out.append(("NOP", 1, {"wait": 1 << self._r2ur_hold_bar()}))
            specs = out
        texts = [t for t, _f, _x in specs]
        if any(_reads_gpr(t) for t in texts) and self._reuse_behind(row, position):
            self._clear_reuse(row, position)
        uni = [_is_uniform(t) for t in texts]
        p, first_uniform, crossed = self._donor(row, position, texts[0])
        if nxt is None:
            nxt = self._next_text(row, position)
        stalls = []
        for i, (t, floor, _x) in enumerate(specs):
            after = texts[i + 1] if i + 1 < len(specs) else nxt
            nxt_uniform = uni[i + 1] if i + 1 < len(specs) else False
            base = UNIFORM_GAP if (uni[i] or nxt_uniform) else \
                self._gap(t, after)
            stalls.append(max(base, floor))
        need = sum(stalls)
        # The row of ours right behind the insert, pinned for the row it used to precede.
        behind = None
        chain = self._back_chain(row, position)
        if chain and chain[0].user is None and chain[0].ctrl is not None \
                and chain[0] is not p:
            behind = chain[0]
            deficit = max(0, self._keep(behind, first_uniform, texts[0])
                          - behind.stall)
            need += deficit
        else:
            deficit = 0
        give, spare = 0, 0
        if p is None:
            cost = need
        else:
            behind_t = self._behind_text(crossed, texts[0])
            avail = self._giftable(p, first_uniform, behind_t)
            if p.user is not None and any(
                    _dest_units(p.text) & _dest_units(t)
                    for t in texts + [r.text for r in crossed]):
                # The write-order law: the donor writes a dead register one of ours also
                # writes, and only its stall keeps that late write ahead of ours (k_dvid: a
                # DFMA's R2 under a CS2R R2). It gives nothing.
                avail = 0
            if p.user is not None:
                slack = self._courier_slack(p)
                if slack is not None:
                    avail = min(avail, max(0, slack))
                avail = min(avail, self._waw_slack(p, texts + [r.text
                                                               for r in crossed]))
            if max_gift is not None:
                avail = min(avail, max(0, max_gift))
            give = avail if position == "after" else min(avail, need)
            if p.user is not None and not crossed:
                # model.depbar_le_floor: a DEPBAR.LE right in front of us keeps its floor, and
                # one below it is raised: a negative gift, booked as cost.
                fl = user_stall_floor(p.text, self.arch, texts[0])
                if fl > 1:
                    give = min(give, p.stall - fl)
            p_new = p.stall - give
            # The donor's original gap to the next row and its new gap to our first row
            # (gap_min: no later row issues early; gap_max: never under-report).
            y1_user = p.user is not None and not p.y0_now
            was = max(p.stall, 1 if y1_user else 2)
            if first_uniform and not _no_credit(p.text):
                gap_min = gap_max = p_new
            else:
                # Issue cadence is not a dependency guarantee: on B200 FMUL{1}, CS2R{2}, FFMA
                # can leave three cycles for a RAW that ptxas covered with FMUL{4}. Carry the
                # whole stall remainder onto the inserted tail.
                gap_min = p_new
                paced = self._is_paced(p.text) and self._is_paced(behind_t)
                gap_max = max(p_new, 2) if (p.y0_now or paced) else p_new
            spare = max(0, was - (gap_min + need))
            if position == "after":
                # The leftover rides on the last inserted row so the next user row never issues
                # early; the ledger counts it against the gap the donor really takes.
                stalls[-1] += spare
                cost = max(0, gap_max + need + spare - was)
            else:
                cost = max(0, gap_max + need - was)
        if p is not None:
            self._give(p, give)
        if deficit:
            behind.ctrl["stall"] = behind.stall + deficit
            if behind.ctrl["stall"] > YIELD_MAX_STALL:
                behind.ctrl["yield"] = 0  # a stall of 12 or more encodes only yield 0
            behind.floor = max(behind.floor, behind.stall)
        held, self._holding = self._holding, True
        try:
            if position == "after":
                # After-inserts land right behind the row: emit last-first, one word each.
                rows = []
                for (t, floor, extra), s_ in reversed(list(zip(specs, stalls))):
                    rows[0:0] = self._insert(row, [t], _ctrl(s_, **(extra or {})),
                                             position="after",
                                             floors=[max(floor, 1)])
            else:
                rows = []
                for (t, floor, extra), s_ in zip(specs, stalls):
                    rows += self._insert(row, [t], _ctrl(s_, **(extra or {})),
                                         floors=[max(floor, 1)])
        finally:
            self._holding = held
        if pp is not None:
            self._add_cost(pp, cost)
        return rows

    def _settle_depbar_floors(self) -> None:
        """The DEPBAR.LE issue floor on the final layout, whoever placed the rows: a row of
        ours under its S10 floor behind a user DEPBAR.LE raises that DEPBAR's stall by the
        shortfall. The walk counts stalls as S10 does and ends at the floor, a control-flow
        row or the next DEPBAR.LE. The kernel's own rows only count."""
        got = depbar_floors(self.arch)
        if got is None:
            return
        floors, is_depbar = got
        n = len(self.texts)
        for r in range(n):
            if _root(self.texts[r]) != "DEPBAR" or not is_depbar(self.texts[r]):
                continue
            dep = self._user(r)
            cum, short = dep.stall, 0
            seq = list(self._after.get(r, []))
            k = r + 1
            while k < n:
                seq += list(self._before.get(k, []))
                seq.append(None)
                seq += list(self._after.get(k, []))
                if _root(self.texts[k]) in CF_ROOTS or (
                        _root(self.texts[k]) == "DEPBAR"
                        and is_depbar(self.texts[k])):
                    break
                k += 1
            k = r + 1
            for x in seq:
                if cum >= floors.max:
                    break
                if x is None:
                    if _root(self.texts[k]) in CF_ROOTS or (
                            _root(self.texts[k]) == "DEPBAR"
                            and is_depbar(self.texts[k])):
                        break
                    cum += self._user(k).stall
                    k += 1
                    continue
                f = floors.floor_for(_root(x.text))
                if f and cum < f:
                    short = max(short, f - cum)
                cum += x.stall
            if short:
                self._give(dep, -short)

    def _elapsed_lb(self, cap, cap_row: int, cap_pos: str,
                    to_row: int, exact: bool = False) -> int:
        """A lower bound on the issue cycles from capture ``cap`` to a before-insert at
        ``to_row``: every row's stall. ``exact``: as it runs (a y=0 user row takes
        max(stall, 2), a y=1 row its stall)."""
        def ustall(r):
            u = self._user(r)
            return u.cycles if exact else u.stall
        total = 0
        if cap_pos == "before":
            lst = self._before.get(cap_row, [])
            total += sum(r.stall for r in lst[lst.index(cap):])
            total += ustall(cap_row)
            total += sum(x.stall for x in self._after.get(cap_row, []))
        else:
            lst = self._after.get(cap_row, [])
            total += sum(r.stall for r in lst[lst.index(cap):])
        for r in range(cap_row + 1, to_row):
            total += sum(x.stall for x in self._before.get(r, []))
            total += ustall(r)
            total += sum(x.stall for x in self._after.get(r, []))
        return total

    def _capture_after(self, row: int, home, pp: PlannedPoint,
                       lead=()) -> int:
        """Insert ``home``'s capture in the fall-through slot after ``row`` (an immediate
        courier's R2UR right behind it, emitted last-first). ``lead``: ``_place`` specs in
        front of the capture in the same slot. Returns the capture's stall."""
        placed = self._capture.get(id(home))
        if placed is not None and not home.sites:
            # The shared capture: another point placed this home's CS2R already. A multi-site
            # home (D9) is captured at every site.
            if lead:
                raise KtimeError(
                    "ktime_sched_verify",
                    f"the stamp after {self.pcs[row]} rides a capture "
                    f"placed already, so nothing can go in front of it "
                    f"(planner bug: a deferred barrier's post shares a "
                    f"stamp)")
            return placed[0].stall
        texts = [_stamp(home)]
        floor = 1
        if home.courier_immediate and len(home.regs) > 1:
            texts.append(_r2ur(home))
            self._inline_moves.add(id(home))
            floor = CS2R_TO_R2UR_FLOOR
        specs = (list(lead) + [(texts[0], floor, None)]
                 + [(t, 1, None) for t in texts[1:]])
        rows = self._place(row, specs, position="after", pp=pp)
        cap = rows[len(lead)]
        self._capture[id(home)] = (cap, row, "after")
        self._capture_rows[id(home)] = rows
        return cap.stall

    def bar_release(self, x: int, pp: Optional[PlannedPoint],
                    charge: bool = True) -> list:
        """The deferred barrier (model.defers_barrier): the specs a stamp right after the BAR at
        ``x`` needs to read the barrier's release, not the warp's arrival: one NOP at the BAR's
        issue floor (model.bar_release_floor). A shorter BAR is raised and no later gift takes
        it back. ``charge``: book the raise on ``pp``. [] for any other row."""
        if not defers_barrier(self.texts[x]):
            return []
        floor = bar_release_floor(self.arch)
        u = self._user(x)
        raised = floor - u.stall
        if raised > 0:
            # _give edits an existing replace op in place (u reads it): raise first.
            self._give(u, -raised)
            if charge and pp is not None:
                self._add_cost(pp, raised)
        self._bar_held[x] = floor
        return [(BAR_RELEASE_ROW, 1, None)]

    def _bar_hold(self, x: int, pt: Point) -> int:
        """The deferred barrier in the D8 loop modes (no gift ledger): the stall the BAR at ``x``
        keeps in front of its release NOP, or 0."""
        if pt.kind != "bar" or not defers_barrier(self.texts[x]):
            return 0
        floor = bar_release_floor(self.arch)
        self._bar_held[x] = floor
        return floor

    def _capture_before(self, row: int, home, pp: PlannedPoint,
                        wait: int = 0, yld=None, nxt=None):
        """Insert ``home``'s capture before ``row``, hidden in the donor's stall. ``nxt``: the
        row that will follow when the caller is about to place one."""
        placed = self._capture.get(id(home))
        if placed is not None and not home.sites:
            if wait:
                raise KtimeError("ktime_sched_verify",
                                 f"{row_ref(row)}: a capture that carries a wait "
                                 f"cannot ride a shared capture (planner bug)")
            return placed[0]  # the shared capture
        specs = [(_stamp(home), _floor(home),
                  {"wait": wait} if wait else None)]
        if home.courier_immediate and len(home.regs) > 1:
            specs.append((_r2ur(home), 1, None))
            self._inline_moves.add(id(home))
        rows = self._place(row, specs, pp=pp, nxt=nxt)
        if yld is not None:
            rows[0].ctrl["yield"] = yld
        self._capture[id(home)] = (rows[0], row, "before")
        return rows[0]

    def _bracket_yields(self, x: int, y_x: int, post, pp: PlannedPoint,
                        charged: int = 0, took: int = None,
                        rows=None):
        """The yield law of a bracket: the waiter runs yield 1 so the post stamp issues as soon
        as the wait ends; a waiter that was yield 0 hands its yield to the post (stall >= 2).
        The waiter's half of the cost is then exact: what the waiter and post take now minus
        what the waiter took before (``charged``: what the generic ledger booked for the
        post, which double-counted the pacing cycle and the y=0 credit)."""
        if took is None:
            took = max(int(self.ctrl[x][0]), VECTOR_GAP) if y_x == 0 \
                else int(self.ctrl[x][0])
        cur = self._replaced.get(self.pcs[x])
        stall = self.ctrl[x][0] if cur is None else cur["stall"]
        if y_x == 0 and stall <= YIELD_MAX_STALL:
            if cur is None:
                self._replace_control(x, self._ctrl_of(x, **{"yield": 1}))
                cur = self._replaced[self.pcs[x]]
            else:
                cur["yield"] = 1
            self.yield_raised.add(self.pcs[x])
            # Now yield 1, the waiter keeps its gap to the post; the post's leftover pays it back.
            keep = self._keep(self._user(x), False, post.text)
            if cur["stall"] < keep:
                back = keep - cur["stall"]
                cur["stall"] = keep
                if keep > YIELD_MAX_STALL:
                    cur["yield"] = 0  # a stall of 12 or more encodes only yield 0
                    self.yield_raised.discard(self.pcs[x])
                spare = max(0, post.stall - max(post.floor, VECTOR_GAP))
                post.ctrl["stall"] = post.stall - min(back, spare)
            post.ctrl["yield"] = 0
            if post.stall < VECTOR_GAP:
                post.ctrl["stall"] = VECTOR_GAP
            post.floor = max(post.floor, VECTOR_GAP)
        # The whole after-capture runs now; ``took`` is what the waiter took before this
        # point touched it (an earlier point's take is not ours to count again).
        now = self._user(x).cycles + sum(r.cycles for r in (rows or [post]))
        self._add_cost(pp, max(0, now - took) - charged)

    def _ctrl_of(self, row: int, **override):
        d = dict(zip(("stall", "yield", "wr_barrier", "rd_barrier",
                      "wait_mask"), self.ctrl[row][:5]))
        d.update(override)
        return d


    def emit_point(self, pp: PlannedPoint):
        """Route one point to its shape; for a point a mark names (D2.4) record where its first
        stamp landed (``PlannedPoint.mark_stamp``)."""
        with self._owned(pp):
            self._emit_point(pp)
        if pp.point.marks:
            pp.mark_stamp = self._mark_side(pp)
        pt = pp.point
        if pt.kind in WAIT_KINDS and shape_of(pp) == SHAPE_SINGLE:
            # one stamp measures no wait; the driver counts it as unmeasured.
            pp.wait_stamp = self._mark_side(pp) or pp.wait_stamp
            if (pp.wait_lost is None and pp.wait_stamp == "after" and pp.smem_ring is None
                    and pt.row in self.branch_targets):
                # A post-only immediate ring, or a single the planner put behind a branch
                # target (_single). The shared-memory ring says its own cause (ring_arrival).
                pp.wait_lost = branch_target_cause(pt.kind, self.texts[pt.row])
                record_shard_note(pp, branch_target_note(pp.wait_lost, pt.nop_fix,
                                                         producer=pp.home_prod is not None))

    def _mark_side(self, pp: PlannedPoint) -> Optional[str]:
        """D2.4: "before" or "after" the row for the stamp a mark names (a pair's pre, a single's
        only stamp); None when the emitter kept no record (the plan's prediction stands)."""
        pt = pp.point
        if pt.kind == "exit":
            return "before"  # the exit block reads it at the EXIT
        if pp.ring is not None:
            return ("after" if shape_of(pp) == SHAPE_SINGLE
                    and pp.ring.after else "before")
        home = pp.home_pre if pp.home_pre is not None else pp.home
        placed = self._capture.get(id(home)) if home is not None else None
        if placed is None:
            return None
        _obj, anchor, pos = placed
        # "before row r" is slot r, "after row r" slot r + 1 (a shared capture sits at its
        # owner's row; the slot is what counts).
        slot = anchor if pos == "before" else anchor + 1
        x = pt.span[0] if pt.span else pt.row
        return "before" if slot <= x else "after"

    def _emit_point(self, pp: PlannedPoint):
        """Route one point to its shape. D8 modes first: they own the rows."""
        pt = pp.point
        # The ledger is not reset: a zero init emitted before the point already charged it.
        if pt.kind == "exit":
            return  # captured inside the epilogue payload
        if pp.ring is not None:
            return self.emit_immediate_point(pp)
        home = pp.home if pp.home is not None else pp.home_pre
        if home is not None and home.storage == STORAGE_STORE:
            return self.emit_direct_point(pp)
        self._emit_shape(pp)
        self._emit_producer(pp)

    def _emit_producer(self, pp: PlannedPoint):
        """D4.6 latency='total': the producer stamp, one capture in the fall-through slot right
        after the producer row, so it fires when the producer issued. A shared stamp is another
        point's row; only its constant settles here (``_settle_totals``)."""
        home = pp.home_prod
        prow = _prod_row(pp)
        if home is None or prow is None:
            return
        if not pp.prod_shared:
            if _root(self.texts[prow]) in CF_ROOTS:
                # No fall-through slot: the word reads as unfired (the planner never picks one).
                pp.home_prod = None
                record_shard_note(pp, "producer stamp dropped: the "
                                      "producer row is control flow")
                return
            self._capture_after(prow, home, pp)
        self._totals.append(pp)

    @staticmethod
    def _cost_of(pp: PlannedPoint) -> int:
        m = re.match(r"\+(\d+) cy", pp.perturbation or "")
        return int(m.group(1)) if m else 0

    def _add_cost(self, pp: PlannedPoint, cycles: int) -> None:
        """Add issue cycles to a point's ledger (negative takes a booking back)."""
        total = max(0, self._cost_of(pp) + cycles)
        pp.perturbation = "free" if total == 0 else f"+{total} cy"

    def _waitmove_legal(self, pt: Point) -> str:
        return waitmove_why(pt)

    def _emit_shape(self, pp: PlannedPoint):
        pt = pp.point
        if pp.chain_pre is not None and shape_of(pp) != SHAPE_WAITMOVE:
            raise KtimeError("ktime_sched_verify",
                             f"chained wait at {self.pcs[pt.row]} lost its "
                             f"wait-move shape (planner/emitter disagree)")
        row = pt.span[0] if pt.span else pt.row
        if shape_of(pp) == SHAPE_SINGLE:
            self._single(row, pp.home, pp)
            return
        if pt.kind in SPAN_KINDS:
            # D2.3: pre before the block's first row, post after its last. A back edge inside
            # lands on the first row and skips the pre: the stamp is the block's entry.
            first, last = pt.span
            pre = self._capture_before(first, pp.home_pre, pp)
            # A block ending in a deferred BAR ends when the barrier releases.
            self._capture_after(last, pp.home, pp,
                                lead=self.bar_release(last, pp))
            self._blocks.append((pre, self._capture[id(pp.home)][0], pp))
            return
        f_pre, f_post = _floor(pp.home_pre), _floor(pp.home)
        if pt.span and pt.post_rows:
            # D9 peeled try + out-of-line retry loop: pre before the first try, post after each
            # way out (the try's branch, the retry loop's back edge). Immediate couriers inline.
            head = pt.span[0]
            if head in self.branch_targets:
                record_shard_note(pp, "partial coverage: the first try "
                                      "is a branch target, so taken "
                                      "entries skip the pre stamp")
            pre = self._capture_before(head, pp.home_pre, pp)
            first_post = None
            for r in pt.post_rows:
                self._capture_after(r, pp.home, pp)
                if first_post is None:
                    first_post = self._capture[id(pp.home)][0]
            # The window holds the first try and its branch on every path: the no-wait span
            # from the pre to the post behind the try's branch.
            self._pairs.append((pre, first_post, pp))
            return
        if pt.span:
            # Spin loop: bracket outside it, pre before the head, post after the back edge.
            head, back = pt.span
            pre = self._capture_before(head, pp.home_pre, pp)
            self._capture_after(back, pp.home, pp)
            if head == back:
                # A lone try row: the post sits right behind it, a plain pair span.
                self._pairs.append((pre, self._capture[id(pp.home)][0], pp))
            else:
                # The loop body is wait: the constant spans up to the head plus its own cycles.
                self._spans.append((pre, head, pp))
            return
        x = pt.row
        s_x, y_x, wr_x, rd_x, wait_x = self.ctrl[x][:5]
        # Control flow first: a CF waiter must never get a ``replace`` op (a branch row's text
        # does not round-trip through the assembler). Reuse-flagged waiters bracket normally.
        if _root(self.texts[x]) in CF_ROOTS:
            # No fall-through slot for the post: pre-only (partial when X is also a target).
            self._demote_to_single(
                pp, f"waiter at {self.pcs[x]} is control flow "
                    f"({_root(self.texts[x])}): pre-only stamp", "control_flow")
            self._capture_before(x, pp.home, pp)
            if x in self.branch_targets:
                record_shard_note(pp, "partial coverage: the waiter is "
                                      "a branch target too, so taken "
                                      "entries skip the stamp")
            return
        if x in self.branch_targets:
            # A branch lands on X after our inserts: the pre would be skipped and a moved wait
            # lost. Demote to a post-only single after X, which every path runs.
            lead = self.bar_release(x, pp)
            cause = "branch_target_release" if lead else "branch_target"
            self._demote_to_single(pp, f"waiter at {self.pcs[x]} is a "
                                       f"branch target: post-only "
                                       + ("release stamp behind a NOP "
                                          "the deferred barrier holds"
                                          if lead else "arrival stamp"), cause)
            record_shard_note(pp, branch_target_note(cause, pt.nop_fix,
                                                     producer=pp.home_prod is not None))
            self._capture_after(x, pp.home, pp, lead=lead)
            return
        # A wait-move point was housed with both stamps before X; as a bracket its post (and an
        # immediate courier's R2UR) lands behind X, where the R2UR would split a reuse pair.
        post_imm = (pp.home is not None and pp.home.courier_immediate
                    and len(pp.home.regs) > 1)
        reuse_x = self._has_reuse(x) and post_imm
        if shape_of(pp) == SHAPE_WAITMOVE:
            why = self._waitmove_legal(pt)
            if why and reuse_x:
                self._demote_to_single(
                    pp, f"waiter at {self.pcs[x]}: not a wait-move ({why}) "
                        f"and its post courier cannot sit behind the "
                        f"reuse-flagged row", "reuse")
                self._capture_before(x, pp.home, pp)
                return
            if why:
                set_shape(pp, SHAPE_BRACKET)
                record_shard_note(pp, f"bracket, not wait-move: {why}")
        if (shape_of(pp) == SHAPE_WAITMOVE and pp.chain_pre is None
                and self.shape_by_cost and not reuse_x):
            # The shape by cost (k_dvid on B200: a wait-move paid 4 cycles where the bracket,
            # whose post rides the waiter's stall, paid 0): a wait-move takes 4 from the row
            # before, a bracket 2 from it and 2 from X. A chained wait has no pre to move.
            stamp = _stamp(pp.home)
            p, credit, _ = self._donor(x, "before", stamp)
            give = 0 if p is None else self._giftable(p, credit, stamp)
            xg = self._giftable(self._user(x), False, stamp)
            g_x = self._gap(stamp, self.texts[x])
            wm_cost = max(0, VECTOR_GAP + g_x - give)
            br_cost = max(0, g_x - give) + \
                max(0, self._gap(stamp, self._next_text(x, "after")) - xg)
            if br_cost < wm_cost:
                set_shape(pp, SHAPE_BRACKET)
                record_shard_note(pp, f"bracket, not wait-move: cheaper "
                                      f"here (the row before gives {give}, "
                                      f"the waiter gives {xg})")
        if shape_of(pp) == SHAPE_BRACKET:
            # [pre | X(wait, yield 1) | post]: the pre pinned at its gap to X, X at its gap to
            # the post, flipped to yield 1 before the gift so the ledger sees it as it runs;
            # the post carries X's leftover (yield 0 when X was, _bracket_yields).
            pre = self._capture_before(x, pp.home_pre, pp)
            took = self._user(x).cycles
            if y_x == 0 and s_x <= YIELD_MAX_STALL \
                    and self.pcs[x] not in self._replaced:
                self._replace_control(x, self._ctrl_of(x, **{"yield": 1}))
            # The deferred barrier: the post goes behind a NOP the barrier holds.
            lead = self.bar_release(x, pp, charge=False)
            if lead:
                record_shard_note(pp, "deferred barrier: the post stamp "
                                      "sits behind a NOP the barrier "
                                      "holds, so it reads the release")
            c0 = self._cost_of(pp)
            self._capture_after(x, pp.home, pp, lead=lead)
            self._bracket_yields(x, y_x, self._capture[id(pp.home)][0], pp,
                                 charged=self._cost_of(pp) - c0, took=took,
                                 rows=self._capture_rows.get(id(pp.home)))
            # The constant is the no-wait span pre -> post over the final layout
            # (_settle_pairs), including X's gap to the post: 1 at yield 1 (a co-issue), 2 at
            # yield 0, all of it when X keeps its stall.
            self._pairs.append((pre, self._capture[id(pp.home)][0], pp))
            return
        if shape_of(pp) == SHAPE_WAITMOVE:
            moved = 0
            for b in pt.wait_bits:
                moved |= (1 << b)
            if not moved or (wait_x & moved) != moved:
                raise KtimeError(
                    "ktime_sched_verify",
                    f"waitmove at {self.pcs[x]}: wait bits {pt.wait_bits} "
                    f"not all present in the row's mask {wait_x:#x}")
            # [pre | clear(wait=moved) | X(wait minus moved)]: both stamps in one shadow before
            # X. A chained wait (D4.5) uses the previous wait's stamp as its pre.
            if pp.chain_pre is not None:
                cap = self._capture.get(id(pp.chain_pre.home))
                if cap is None:
                    raise KtimeError(
                        "ktime_sched_verify",
                        f"chained wait at {self.pcs[x]}: the stamp of pid "
                        f"{pp.chain_pre.point.pid} is not emitted yet")
                clear = self._capture_before(x, pp.home, pp, wait=moved)
                pre = cap[0]
                bad = self._chain_break(pre, clear)
                if bad is not None:
                    self._unchain(pp, clear, x, moved, bad, "at placement")
                    return
                self._chained[id(pp)] = (clear, x, moved)
            else:
                pre = self._capture_before(x, pp.home_pre, pp,
                                           nxt=_stamp(pp.home))
                clear = self._capture_before(x, pp.home, pp, wait=moved)
            # X may already carry a replace (a gift to the next wait's stamps): join it.
            cur = self._replaced.get(self.pcs[x])
            if cur is None:
                self._replace_control(
                    x, _ctrl(s_x, y_x, wr_x, rd_x, wait_x & ~moved))
            else:
                cur["wait_mask"] = wait_x & ~moved
            self._pairs.append((pre, clear, pp))
            return
        raise KtimeError("ktime_sched_verify",
                         f"unknown shape {shape_of(pp)}")

    def _single(self, row: int, home, pp: PlannedPoint):
        """One clock read at ``row``, hidden in the donor's stall. A branch target cannot take a
        before-insert (the taken path skips it), so the capture goes after the row."""
        if row in self.branch_targets:
            if _root(self.texts[row]) in CF_ROOTS:
                # No after-slot and the before-slot is skipped by branches: keep it and say the
                # coverage is partial (taken entries read as unfired).
                self._capture_before(row, home, pp)
                record_shard_note(pp, "partial coverage: row is control "
                                      "flow AND a branch target, so taken "
                                      "entries skip the stamp")
                return
            # A stamp behind a deferred BAR waits for the release: the NOP goes first.
            lead = (self.bar_release(row, pp)
                    if pp is not None and pp.point.kind == "bar" else [])
            self._capture_after(row, home, pp, lead=lead)
            record_shard_note(pp, "capture after target row (before-slot "
                                  "skipped by inbound branches)")
            if lead:
                record_shard_note(pp, "behind a NOP the deferred barrier "
                                      "holds, so it reads the release")
            return
        self._capture_before(row, home, pp)

    def _insert_grouped(self, row: int, rows, position="before",
                        ledger=None, placed=None, labels=None, one_op: bool = False,
                        whole: bool = False):
        """Insert ``rows`` ({"sass", "control"}) at ``row``, one op per run sharing a control
        word and attrs. Before-inserts at one origin stack in emission order.

        ``placed``: the op texts where they differ from the rows' (a label turned into a
        displacement); ``ledger``: texts declared to the identity gate; ``labels``:
        {offset: label} over the whole list. A row's ``attrs`` ride its op. ``one_op``: all the
        rows in ONE op with a control word per row (``_insert``'s ``controls``). ``whole`` (D21's
        groups): when a branch targets a row of another run, the group goes in as one op
        instead (``_insert_whole``)."""
        if any(_reads_gpr(r["sass"]) for r in rows) and self._reuse_behind(row, position):
            self._clear_reuse(row, position)
        placed = placed or [r["sass"] for r in rows]
        ledger = ledger or [r["sass"] for r in rows]
        labels = labels or {}
        if one_op:
            attrs = [r.get("attrs") or "" for r in rows]
            return self._insert(row, placed, None, position=position,
                                attrs=(attrs if any(attrs) else None), ledger=ledger,
                                labels=labels, controls=[r["control"] for r in rows])
        keys = [(r["control"], r.get("attrs") or "") for r in rows]
        runs, start = [], 0
        for i in range(1, len(rows) + 1):
            if i == len(rows) or keys[i] != keys[start]:
                runs.append((start, i))
                start = i
        if whole and _branch_crosses_runs(placed, ledger, runs):
            return self._insert_whole(row, rows, position, ledger, placed, labels)
        # After-ops land right behind the row, so they go in last-first.
        chunks = []
        for lo, hi in (reversed(runs) if position == "after" else runs):
            attrs = [rows[i].get("attrs") or "" for i in range(lo, hi)]
            chunks.append(self._insert(
                row, placed[lo:hi], keys[lo][0], position=position,
                attrs=(attrs if any(attrs) else None),
                ledger=ledger[lo:hi],
                labels={k - lo: v for k, v in labels.items()
                        if lo <= k < hi}))
        # The rows in program order (D14 anchors): runs reversed, each run in order.
        if position == "after":
            chunks.reverse()
        return [r for chunk in chunks for r in chunk]

    # Hang mode (D15).

    def emit_hang_capture(self, row: int, position: str, capture: str,
                          store: str, sb: int, pp: Optional[PlannedPoint] = None,
                          tail=(), floor: int = CS2R_RESULT_FLOOR, wait: int = 0,
                          max_gift: Optional[int] = None,
                          bar_post: bool = False, head=()) -> Optional[list]:
        """One stamp stored at once: ``head`` specs (a per-site kit's copy of the record base),
        ``capture`` (the clock into the kit's stamp registers, waiting on ``sb`` so the previous
        store has read them) then ``store`` (its STG, read-armed on ``sb``) and ``tail`` specs,
        placed at (row, position) in the donor's stall (at most ``max_gift``). ``wait``: more
        scoreboards to wait on (hang's guard law). ``bar_post``: the post of a barrier at
        ``row`` (a deferred one gets its NOP).

        None, placing nothing, inside a live reuse window: the store reads GPRs. The caller
        names the stamp it lost."""
        if self._reuse_behind(row, position):
            return None
        lead = (self.bar_release(row, pp)
                if bar_post and position == "after" else [])
        mask = (1 << sb) | int(wait)
        p = None if lead else self._setter_behind(row, position, mask)
        if p is not None:
            # S7: a wait less than 2 cycles after its setter is not honoured: a NOP behind a
            # stall-1 setter, else the setter keeps 2 (no later gift takes it either)
            if p.stall < 2:
                lead = [("NOP", 1, None)]
            else:
                self._bar_held[p.user] = max(self._bar_held.get(p.user, 1), 2)
        # the first of our rows waits on what the capture waits on: an EXIT's own waits come
        # before any row of ours (the guard law), and the S7 lead above protects that wait
        head = [(t, f, {"wait": mask} if i == 0 else x) for i, (t, f, x) in enumerate(head)]
        specs = lead + head + [(capture, floor, {"wait": mask}),
                               (store, STORE_RD_FLOOR, {"rd": sb})] + list(tail)
        return self._place(row, specs, position=position, pp=pp,
                           max_gift=max_gift)

    # Counters capture (D22).

    def emit_counter_point(self, first: int, pre_specs, posts, site) -> None:
        """One counted point of capture_mode "counters" (counters.py): ``pre_specs`` in front of
        row ``first`` and, for each ``(row, specs)`` of ``posts``, a deferred barrier's release
        NOP and ``specs`` behind ``row``, each hidden in the donor's stall like a capture. No
        point owns these rows, so a gate that refuses one refuses the build. The pre's clock
        read and the clock read of the first post behind it settle like a SASS block's stamps
        (D2.3): ``site.wait_const`` is the cycles ktime added between them."""
        pre = self._place(first, pre_specs, position="before")
        end = None
        for row, specs in posts:
            lead = self.bar_release(row, None)
            rows = self._place(row, lead + list(specs), position="after")
            if end is None and row >= first:
                end = rows[len(lead)]
        if end is not None:
            self._blocks.append((pre[0], end, site))

    # Direct capture (D17).

    # (direct.DirectContext, direct.DirectPlan) of the shard, set by the driver.
    direct = None

    def emit_direct_point(self, pp: PlannedPoint) -> None:
        """Place every site of a direct point (``direct.site_specs``) in the donor's stall and
        register the capture like a register home's, so pair, span and block constants settle
        on the final layout. A post behind a deferred BAR gets the release NOP first."""
        from . import direct as direct_mod
        if self.direct is None:
            raise KtimeError("ktime_sched_verify",
                             "a direct point reached an emitter with no direct "
                             "context (driver bug)")
        ctx, dp = self.direct
        pt = pp.point
        home0 = pp.home_pre if pp.home_pre is not None else pp.home
        info = home0.store
        caps = {}
        for k, (role, row, pos) in enumerate(info["sites"]):
            specs, i, tail = direct_mod.specs_for(pp, k, ctx, dp)
            if pt.kind != "entry":
                specs = direct_mod.ablate_specs(specs)
                tail = direct_mod.ablate_specs(tail)
            lead = (self.bar_release(row, pp)
                    if pt.kind == "bar" and role == "post" and pos == "after"
                    else [])
            rows = self._place(row, lead + specs, position=pos, pp=pp)
            if tail:
                # The deferred store: past the reuse window at the stamp.
                trow, tpos = direct_mod.tail_of(pp, k)
                if self._reuse_behind(trow, tpos):
                    raise KtimeError(
                        "ktime_sched_verify",
                        f"the deferred store of pid {pt.pid} lands inside a "
                        f"reuse window at {self.pcs[trow]} ({tpos}) "
                        f"(planner bug: direct.tail_site)")
                self._place(trow, tail, position=tpos, pp=pp)
                record_shard_note(pp, f"direct: the store of the stamp at "
                                      f"{self.pcs[row]} waits past a reuse "
                                      f"window, to {self.pcs[trow]}")
            w = direct_mod.wait_of(pp, k)
            if w is not None:
                # The late wait: the store's read overlaps the rows between.
                wt, wx = direct_mod.wait_row(info["sb"])
                late = [(wt, 1, wx)]
                if pt.kind != "entry":
                    late = direct_mod.ablate_specs(late)
                self._place(w[0], late, position=w[1], pp=pp)
            for v in direct_mod.spill_of(pp, k):
                # D19: an early STL (its read overlaps the kernel rows up to the site) and a
                # late wait on the LDL.
                from ..regsite import spill as spill_mod
                if v["stl"] is not None:
                    self._place(v["stl"][0], [(
                        spill_mod.stl_text(spill_mod.frame_bytes(dp.spill.book.slots),
                                           v["slot"], v["reg"]),
                        direct_mod.STORE_STALL, {"rd": info["sb"]})],
                        position=v["stl"][1], pp=pp)
                if v["wait"] is not None:
                    wt, wx = direct_mod.wait_row(info["sb"])
                    self._place(v["wait"][0], [(wt, 1, wx)],
                                position=v["wait"][1], pp=pp)
            cap = rows[len(lead) + i]
            home = (pp.home_pre if role == "pre" and pp.home_pre is not None
                    else pp.home)
            caps.setdefault(role, cap)
            if id(home) not in self._capture:
                self._capture[id(home)] = (cap, row, pos)
                self._capture_rows[id(home)] = rows
        got = direct_mod.prod_capture(pp)
        if got is not None:
            # THE HELD PRODUCER STAMP (D4.6): right behind the producer row, so it fires when
            # the producer issued; the post site stores it, and its constant settles with the
            # detailed captures' (_settle_totals). Its ops have an owner of their own, so a refused
            # pair resting only on them drops this stamp and keeps the wait (D7.1).
            p_row, specs = got
            prows = self._place(p_row, specs, position="after", pp=pp,
                                owner=producer_owner(pt.pid))
            self._capture[id(pp.home_prod)] = (prows[0], p_row, "after")
            self._capture_rows[id(pp.home_prod)] = prows
            self._totals.append(pp)
        for n in info.get("notes") or ():
            record_shard_note(pp, n)
        if info["variant"] == direct_mod.VARIANT_SPLIT and "pre" in caps:
            record_shard_note(pp, "direct split: the pre stamp is stored at "
                                  "its own site, so its store and the wait "
                                  "for the store's read are inside the "
                                  "measured interval")
        if pp.home_pre is not None and "pre" in caps and "post" in caps:
            if pt.kind in SPAN_KINDS:
                self._blocks.append((caps["pre"], caps["post"], pp))
            elif pt.span and not pt.post_rows and pt.span[0] != pt.span[1]:
                self._spans.append((caps["pre"], pt.span[0], pp))
            else:
                self._pairs.append((caps["pre"], caps["post"], pp))
        elif shape_of(pp) != SHAPE_SINGLE:
            set_shape(pp, SHAPE_SINGLE)

    def direct_path_gate(self, kernel_writes, edges=None) -> list:
        """The path gate (``direct.path_gate``) on the final layout: [(row, pos, text, why)] per
        direct store whose address or data some path leaves to a kernel row."""
        from . import direct as direct_mod
        n = len(self.texts)

        def rows(d, r):
            return [(x.text, x.ctrl) for x in d.get(r, [])]

        def ours(t, c):
            return (t.lstrip().startswith("STG") and c is not None
                    and int(c.get("rd_barrier", 7)) != 7)
        if edges is None:
            raise KtimeError("ktime_sched_verify",
                             "the direct path gate needs the CFG's row edges "
                             "(direct.row_edges; driver bug)")
        return direct_mod.path_gate(
            n, edges,
            [rows(self._before, r) for r in range(n)],
            [rows(self._after, r) for r in range(n)], kernel_writes, ours,
            loop_stores=self._loop_store_texts)

    def emit_direct_entry(self) -> None:
        """The direct entry setup (``direct.entry_rows``) in front of the entry row, before any
        capture."""
        from . import direct as direct_mod
        if self.direct is None:
            return
        ctx, dp = self.direct
        rows = direct_mod.entry_rows(dp, ctx)
        if rows:
            self._insert_grouped(self.entry_row, rows)

    def can_hold_r2ur(self) -> bool:
        """Can a pinned R2UR of ours go in? Always where R2UR is fixed latency; on sm_75/80/89
        only while a scoreboard index is free for its hold."""
        return not self._r2ur_sb or self._r2ur_bar is not None

    def capture_after(self, pp: PlannedPoint) -> bool:
        """Did ``pp``'s capture go behind its row (a branch target) rather than in front? Only
        ``emit_point(pp)`` decides, so asking before it is a driver bug (a
        refusal asked first never saw a branch-target row 0)."""
        if pp.home is None:
            return False
        placed = self._capture.get(id(pp.home))
        if placed is None:
            raise KtimeError("ktime_sched_verify",
                             "capture_after asked before the point was placed (driver bug)")
        return placed[2] == "after"

    def emit_entry_timer(self, pp: PlannedPoint, dest: str,
                         scratch: Optional[str] = None) -> dict:
        """The warp's entry global timer (lifetime word 1; detailed capture's D5 entry timer),
        read into ``dest`` right behind the entry stamp at the same anchor. -> its control word.

        ``CS2R.32``, the fixed-latency read ptxas emits for ``%globaltimer_lo``: no barrier, no
        wait. A UR ``dest`` goes through ``scratch`` and a courier R2UR at the feed floor. On
        B200 the variable-latency S2UR read up to ~280 ns late for warps entering while others
        ran their exit blocks; the CS2R never did, so no capture reads the timer that way
       . ``entry_timer`` keeps (the row, None): the read arms no barrier."""
        home = pp.home
        placed = self._capture.get(id(home)) if home is not None else None
        if pp.point.kind != "entry" or placed is None:
            raise KtimeError("ktime_sched_verify",
                             "the entry timer goes in behind the placed entry "
                             "stamp (emitter bug)")
        _obj, anchor, pos = placed
        if dest.startswith("UR"):
            if scratch is None:
                raise KtimeError("ktime_sched_verify",
                                 "the entry timer into a UR reads through "
                                 "a scratch R (driver bug: none given)")
            specs = [(f"CS2R.32 {scratch}, SR_GLOBALTIMERLO", CS2R_TO_R2UR_FLOOR, None),
                     (f"R2UR {dest}, {scratch}", 1, None)]
        else:
            specs = [(f"CS2R.32 {dest}, SR_GLOBALTIMERLO", 1, None)]
        rows = self._place(anchor, specs, position=pos, pp=pp)
        self.entry_timer = (rows[0], None)
        return rows[0].ctrl


    def _demote_to_single(self, pp: PlannedPoint, why: str, cause: str):
        """Turn a pair into a single: the stamp lives in the pre home; the post home is dropped
        so its slot is never stored. A pre that rode another point's capture stays that
        point's to move and store. ``cause``: the WAIT_LOST_CAUSES key the plan records."""
        pp.wait_lost = cause
        pp.home = pp.home_pre
        pp.stamp_shared = bool(pp.pre_shared)
        pp.pre_shared = False
        pp.home_pre = None
        pp.wait_const = None
        set_shape(pp, SHAPE_SINGLE)
        record_shard_note(pp, f"demoted to single: {why}")
        self.notes.append(f"demoted: {why}")

    def emit_r2ur_moves(self, points: list[PlannedPoint]):
        """R->UR promotions by move row, each hidden in the donor's stall as far as
        CS2R_TO_R2UR_FLOOR allows."""
        moves = []
        for pp in points:
            for home in point_homes(pp):
                if home is pp.home_pre and pp.chain_pre is not None:
                    continue  # the previous wait's stamp, moved once there
                if home.r2ur_row is not None:
                    if id(home) in self._inline_moves:
                        continue  # rode in its capture's op
                    if pp.point.kind == "exit" and home is pp.home:
                        # The epilogue reads the R staging register itself: a move here would run
                        # before the capture and carry stale bits.
                        continue
                    moves.append((home.r2ur_row, home, pp))
        for row, home, pp in sorted(moves, key=lambda m: m[0]):
            cap = self._capture.get(id(home))
            # The gift must not bring the move closer to its CS2R than the feed floor.
            slack = (None if cap is None else
                     self._elapsed_lb(*cap, row) - CS2R_TO_R2UR_FLOOR)
            self._place(row, [(_r2ur(home), 1, None)], pp=pp,
                        max_gift=slack)
            if cap is not None:
                self._couriers.append((*cap, row, pp))

    def _settle_couriers(self) -> None:
        """The feed floor on the final layout: a capture whose courier came closer than
        CS2R_TO_R2UR_FLOOR (a late bracket fallback, a gift the slack cap missed) holds and
        pays the deficit itself."""
        for cap, cap_row, cap_pos, move_row, pp in self._couriers:
            short = CS2R_TO_R2UR_FLOOR - self._elapsed_lb(
                cap, cap_row, cap_pos, move_row)
            if short > 0:
                cap.ctrl["stall"] += short
                if cap.ctrl["stall"] > YIELD_MAX_STALL:
                    cap.ctrl["yield"] = 0
                cap.floor = max(cap.floor, cap.ctrl["stall"])
                self._add_cost(pp, short)
                self.notes.append(
                    f"courier of pid {pp.point.pid}: the capture holds "
                    f"{short} more cycle(s) for the R2UR feed floor")

    def emit_sentinels(self, inits, points=()) -> None:
        """Zero inits (``regplan.SentinelInit``), each hidden before its row and charged to its
        point, where the planner put it (the latest row before every EXIT the capture misses,
        D3).

        Call before the captures: before-inserts stack in emission order, so a zero emitted
        after a capture at the same row wipes the stamp (dsv4_mhc: the entry stamp read 0 and
        the merge dropped every clock word). A row already in front that writes the init's
        register is refused by name."""
        by_pid = {pp.point.pid: pp for pp in points}
        for si in sorted(inits, key=lambda s: s.row):
            ahead = list(self._after.get(si.row - 1, ())) \
                + list(self._before.get(si.row, ()))
            for r in ahead:
                if _first_dest(r.text) == si.unit:
                    raise KtimeError(
                        "ktime_sched_verify",
                        f"the zero init {si.text!r} of point {si.pid} would "
                        f"land behind {r.text!r} at {row_ref(si.row)} and zero "
                        "it: zero inits go in before every capture "
                        "(emitter call order bug)")
            self._place(si.row, [(si.text, 1, None)], pp=by_pid.get(si.pid))

    def emit_s7_nops(self, rows) -> None:
        """D7.3: a NOP in front of each kernel row in ``rows``, where the scheduler of record
        waits on a scoreboard the row before sets one cycle earlier (S7 asks two), or (D7.4)
        where no other row of ktime's carries a wait the scheduler put on the row. Call first:
        our rows at that row then land behind the NOP, outside any bracket of the waiter. It is
        pinned at the cycles it takes and no row gives it any (the row before keeps its own stall);
        a span around it counts it as ours (``_layout``)."""
        prev, self._owner = self._owner, S7_NOP_OWNER
        try:
            for row in sorted(rows):
                self._place(row, [("NOP", 1, None)], max_gift=0)
        finally:
            self._owner = prev

    def _write_returns_back(self, restores) -> None:
        """D13: right after each CALL of ``restores`` (``FunctionFacts.call_restores``:
        ``{CALL row: (baked return pc, registers)}``), one `MOV Rn, <that pc>` per register. The
        edit lane re-bakes the address so the callee returns to these rows, and they put the
        original value back before a kernel row reads the register. The constructor calls it, so
        it is the first op: the editor anchors a branch of ours onto another row of ours by the rows
        between them when the branch's op goes in, so rows that arrived between the two later
        left its landing unproven, and with a return address live the editor then refuses the
        branch (eight kernels of the reported case did). The proof asks for these rows right after the CALL
        (sass_sched RETADDR.md "An address the edit writes back"). A later op that went behind
        the same CALL would land in front of them, and the proof then fails and the build
        refuses; no stamp does, because a wait right at a CALL gets no point (points.py, D13).
        The op's ``restores_return`` marks them for the edit lane."""
        from .verify import restore_rows
        for row, (baked, registers) in sorted(restores.items()):
            self._insert(row, restore_rows(registers, baked), None, position="after")
            self.ops[-1]["restores_return"] = True

    def _layout(self) -> list:
        """Every final-layout row with its cycles: ours pinned, a user row its stall (>= 2 at
        y=0, E0460)."""
        out = []
        for row in range(len(self.texts)):
            out += [(r, r.cycles) for r in self._before.get(row, [])]
            u = self._user(row)
            out.append((u, u.cycles))
            out += [(r, r.cycles) for r in self._after.get(row, [])]
        return out

    def _chain_break(self, stamp, clear):
        """The chain rule (D4.5): every row between the previous point's ``stamp`` and this
        ``clear`` must run at yield 1, stall <= 2. None when it holds, else the first breaker."""
        lay = self._layout()
        ia = next(i for i, (r, _s) in enumerate(lay) if r is stamp)
        ib = next(i for i, (r, _s) in enumerate(lay) if r is clear)
        return next((r.text.strip() for r, cyc in lay[ia + 1:ib]
                     if _breaks_chain(r, cyc)), None)

    def _unchain(self, pp: PlannedPoint, clear, x: int, moved: int,
                 bad: str, when: str) -> None:
        """The chain broke for ``pp``, which has no pre home: keep one arrival single at its row
        (the driver inserts a pre when it sees the break; this catches our own rows placed
        between). The moved wait goes back onto X."""
        pp.chain_pre = None
        pp.home_pre = None
        pp.wait_const = None
        pp.wait_lost = "chain_broken"
        set_shape(pp, SHAPE_SINGLE)
        # recipe()'s late break comes after emit_point recorded no side for this pair
        pp.wait_stamp = self._mark_side(pp) or pp.wait_stamp
        # Replaces the wiring's "pre stamp: pid N's" note for this shard.
        record_chain_note(pp, f"chain broken {when}: {bad} between the "
                              f"two reads is not S<=2 Y1, so one read "
                              f"(arrival)")
        self.notes.append(f"chain broken at {self.pcs[x]} {when}: {bad}")
        self._chained.pop(id(pp), None)
        if moved:
            clear.ctrl["wait_mask"] = int(clear.ctrl["wait_mask"]) & ~moved
            cur = self._replaced.get(self.pcs[x])
            if cur is not None:
                cur["wait_mask"] = int(cur["wait_mask"]) | moved

    def _settle_pairs(self) -> None:
        """Every pair's constant: the no-wait span from its first stamp to its second over the
        final layout, so rows that landed inside or gifts taken later count, never as wait."""
        lay = self._layout()
        for a, b, pp in self._pairs:
            ia = next(i for i, (r, _s) in enumerate(lay) if r is a)
            ib = next(i for i, (r, _s) in enumerate(lay) if r is b)
            if ib <= ia:
                raise KtimeError("ktime_sched_verify",
                                 f"pair {pp.point.pid}: its second stamp "
                                 f"is not behind its first (emitter bug)")
            if pp.chain_pre is not None:
                # The chain rule again on the final layout (a courier may have landed since).
                bad = next((r.text.strip() for r, cyc in lay[ia + 1:ib]
                            if _breaks_chain(r, cyc)), None)
                if bad is not None:
                    clear, x, moved = self._chained[id(pp)]
                    self._unchain(pp, clear, x, moved, bad,
                                  "on the final layout")
                    continue
            pp.wait_const = sum(s_ for _r, s_ in lay[ia:ib])
        # A spin/peeled mbar window: everything from the pre to the head row as finally
        # pinned, plus the shape's fixed part.
        for pre, head, pp in self._spans:
            ia = next(i for i, (r, _s) in enumerate(lay) if r is pre)
            ih = next(i for i, (r, _s) in enumerate(lay)
                      if r.user == head)
            pp.wait_const = sum(s_ for _r, s_ in lay[ia:ih + 1])
        # D2.3: the block's own cycles are the measurement, so the constant is what ktime
        # changed in [pre, post): every inserted row, and each user row's cycles now less
        # before (a stall the post took from the last row comes back negative).
        for pre, post, pp in self._blocks:
            ia = next(i for i, (r, _s) in enumerate(lay) if r is pre)
            ib = next(i for i, (r, _s) in enumerate(lay) if r is post)
            if ib <= ia:
                raise KtimeError("ktime_sched_verify",
                                 f"SASS block {pp.point.pid}: its exit "
                                 f"stamp is not behind its entry stamp "
                                 f"(emitter bug)")
            pp.wait_const = sum(
                cyc - (self._orig_cycles(r.user) if r.user is not None
                       else 0) for r, cyc in lay[ia:ib])

    def _orig_cycles(self, row: int) -> int:
        """Issue cycles user row ``row`` took before instrumentation (``_layout``'s law)."""
        return _Row(self.texts[row], self._ctrl_of(row), 1, user=row).cycles

    def total_const(self, pp: PlannedPoint, lay=None) -> tuple:
        """The producer-stamp constant of one point on the final layout (D4.6): ``(const,
        why)``, const None with the reason when it cannot be measured.

        total = (post - producer stamp) - const, from the producer's issue to the wait's end:
        const = (waiter issue -> post; 0 for a wait-move's clear) - (producer issue ->
        producer stamp). The stamp must sit behind the producer with no user row between, and
        the wait's stamp behind the waiter or be a wait-move's clear."""
        pt = pp.point
        lay = lay if lay is not None else self._layout()
        idx = {id(r): i for i, (r, _s) in enumerate(lay)}
        user_idx = {r.user: i for i, (r, _s) in enumerate(lay)
                    if r.user is not None}
        cap = self._capture.get(id(pp.home_prod)) \
            if pp.home_prod is not None else None
        end = self._capture.get(id(pp.home)) if pp.home is not None else None
        if cap is None or end is None:
            return None, "its stamps were not placed as plain captures"
        ia, ie = idx[id(cap[0])], idx[id(end[0])]
        ip, ix = user_idx[_prod_row(pp)], user_idx[pt.row]
        if ia <= ip:
            return None, "the producer stamp sits before the producer row"
        if any(lay[j][0].user is not None for j in range(ip + 1, ia)):
            return None, "a user row sits between the producer and its stamp"
        if ie > ix:
            g_x = sum(s_ for _r, s_ in lay[ix:ie])
        elif shape_of(pp) == SHAPE_WAITMOVE:
            g_x = 0  # the clear is the end of the wait
        else:
            return None, ("the wait's own stamp sits before the waiting "
                          "row (a pre-only stamp)")
        c_p = sum(s_ for _r, s_ in lay[ip:ia])
        return g_x - c_p, ""

    def _settle_totals(self) -> None:
        """Every producer stamp's constant (D4.6), on the final layout."""
        if not self._totals:
            return
        lay = self._layout()
        for pp in self._totals:
            const, why = self.total_const(pp, lay)
            pp.total_const = const
            if why:
                record_shard_note(pp, f"total latency not measured: "
                                      f"{why}")
                self.notes.append(f"pid {pp.point.pid}: total latency not "
                                  f"measured: {why}")

    def recipe(self) -> dict:
        self._reuse_ops()
        self._settle_couriers()
        self._settle_pairs()
        self._settle_ring_spans()
        self._settle_totals()
        self._settle_depbar_floors()
        # last: a settle above may give a row a control replace, and then that row stays ktime's
        self._free_ops()
        return {"format": "qrc-sass-recipe-v1",
                "description": "ktime instrumentation",
                "operations": list(self.ops)}
