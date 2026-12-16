"""The D8 loop modes (immediate rings, the loop clock of "last") and the D14 shared-memory ring, as an
Emitter mixin: they place their own rows around the ordinary shapes."""
from __future__ import annotations

from . import epilogue as epi
from .emit_law import (
    CLOCK, R2UR_STALL, UNIFORM_GAP, YIELD_MAX_STALL, _DIRECT_BRANCH_ROOTS, _HEX_TGT_RE, _cs2r,
    _ctrl, _r2ur, _root,
)
from .model import (
    BAR_RELEASE_ROW, CS2R_RESULT_FLOOR, CS2R_TO_R2UR_FLOOR, KtimeError, PlannedPoint,
    SHAPE_BRACKET, SHAPE_SINGLE, STORAGE_RING, STS_DATA_FEED, STS_UADDR_FEED, UALU_RAW_STALL,
    cs2r_to_iadd3_raw, cs2r_to_iadd3_waw, pair_const, record_shard_note, ring_data_feed,
    ring_uaddr_feed, row_ref, shape_of, user_stall_floor,
)

# The only kernel rows a batch-local drain's wait is handed on past (the reported case,
# emit_smem_ring_local_drains): plain ALU ops of fixed latency, which neither leave the block,
# synchronise, resize the register file nor run on asynchronously. Every other row, and any row
# here that writes a batch register or touches a scoreboard, keeps the wait on the NOP.
DRAIN_PASS_ROOTS = frozenset("""
    FADD FADD32I FFMA FFMA32I FMNMX FMUL FMUL32I FSEL FSET FSETP
    HADD2 HFMA2 HMNMX2 HMUL2 HSET2 HSETP2
    IABS IADD IADD3 IADD32I IMAD IMNMX IMUL ISCADD ISETP LEA LOP LOP3 LOP32I MOV MOV32I NOP
    P2R PLOP3 PRMT PSETP R2P SEL SHF SHL SHR VIABSDIFF VIADD VIADDMNMX VIMNMX VIMNMX3
    UIADD3 UIMAD UISETP ULEA ULOP ULOP3 UMOV UPLOP3 UPRMT UPSETP USEL USHF USHL USHR
""".split())

# D14 test hook: tails landing at the next row go in ahead of every head. False reproduces
# the batch-boundary ordering bug the phase-2 self-check refuses. Read at call time from
# here, its one home: set emit_loops.RING_TAILS_FIRST (emit does not re-export it).
RING_TAILS_FIRST = True


class _LoopModes:
    def emit_ring_entry(self, rows):
        """Every ring's entry setup (D8), first, so the setup's cycles stay out of every
        entry-relative number."""
        if rows:
            self._insert_grouped(self.entry_row, rows)

    def _ring_capture_rows(self, home, stall: int, wait: int = 0) -> list:
        """An immediate point's capture: ``CS2R`` then the courier ``R2UR``, two pinned records.

        ``wait``: the ring barrier's mask when the ring owns its scoreboard. The previous
        firing's stores may still read the data UR the R2UR overwrites, so the CS2R drains
        them, ending the wait before the stamp. A ring on a shared index passes 0: the
        kernel's own wait drains the store (``RingPlan.capture_wait``)."""
        self._courier_only(home, "an immediate ring")
        self._inline_moves.add(id(home))  # emit_r2ur_moves must not repeat it
        return [{"sass": _cs2r(home.regs[0]),
                 "control": _ctrl(stall, wait=wait)},
                {"sass": _r2ur(home), "control": _ctrl(R2UR_STALL)}]

    def _insert_ring_rows(self, row: int, rows: list, position: str) -> list:
        """A firing's rows at ``row``, as they were placed. An STG row declares nvdisasm's
        spelling of its address to the identity gate (epilogue.ring_store_rows); every other row
        declares its own text."""
        return self._insert_grouped(row, rows, position=position,
                                    ledger=[r.get("ledger", r["sass"]) for r in rows])

    def _settle_ring_spans(self) -> None:
        """A ring pair's span on the final layout. A ring point takes its own captures
        (THE RING'S OWN CAPTURES), so another point at the same row puts its capture beside the
        ring's, and its rows can land between the pair's two stamps. They run inside every
        firing's span. Their pinned cycles go into the pair's constant, as ``_settle_pairs``
        does for a plain pair, and the point's note says how many rows they are. A row among
        them that waits on a scoreboard, or that the scheduler times, has no fixed length, so
        the note says the wait can read long by it."""
        if not self._ring_spans:
            return
        lay = self._layout()
        at = {id(r): i for i, (r, _cyc) in enumerate(lay)}
        for pre, post, own, const, pp in self._ring_spans:
            if at[id(post)] <= at[id(pre)]:
                raise KtimeError("ktime_sched_verify",
                                 f"ring pair {pp.point.pid}: its second stamp is not behind "
                                 f"its first (emitter bug)")
            mine = {id(r) for r in own}
            inside = [(r, cyc) for r, cyc in lay[at[id(pre)] + 1:at[id(post)]]
                      if r.user is None and id(r) not in mine]
            cycles = sum(cyc for _r, cyc in inside)
            pp.wait_const = const + cycles          # set, not added: recipe() may run twice
            if not inside:
                continue
            note = (f"its span holds {len(inside)} row(s) that another point put between its "
                    f"two stamps (+{cycles} cy, counted in its constant and not as wait)")
            loose = sum(1 for r, _cyc in inside if r.ctrl is None or r.ctrl["wait_mask"])
            if loose:
                # one clause: a note's clauses are parted by "; " (model.add_note)
                note += (f", and {loose} of them wait on a scoreboard or are timed by the "
                         f"scheduler, so its wait can read longer than it was")
            record_shard_note(pp, note)

    def _ring_perturbation(self, pp: PlannedPoint, cost: int) -> None:
        """Issue cycles per firing; a shared scoreboard adds the kernel's wait, which may now also
        wait for the ring store (D8). THE STG STORE adds its own wait for the stores, which no
        count of rows gives."""
        ring = pp.ring
        if ring.shared:
            where = (f" at {self.pcs[ring.wait_row]}"
                     if ring.wait_row is not None else "")
            pp.perturbation = (f"+{cost} cy, plus the kernel's wait on "
                               f"scoreboard {ring.sb}{where}")
        elif ring.stg:
            pp.perturbation = f"+{cost} cy, plus the wait for the ring's STG stores"
        elif ring.borrowed:
            pp.perturbation = f"+{cost} cy, plus the wait for the ring's stores"
        else:
            pp.perturbation = f"+{cost} cy"

    @staticmethod
    def _courier_only(home, what: str) -> None:
        """D8 rings read their stamp through a courier UR at UALU feed floors: the capture is a
        CS2R into the courier R and an R2UR into the UR. A direct CS2UR home has no courier R
        and an R home has no UR, so neither can take those rows, and the planner never hands
        one over (regplan._housing, THE RING'S OWN CAPTURES). Fail closed, as ktime's own edit fault:
        the rows written for an R home held ``R2UR R33, R33``, which no assembler takes
       ."""
        if home is not None and not home.courier:
            kind = ("a direct UR home" if home.direct
                    else f"a home with no courier ({home.storage})")
            raise KtimeError(
                "ktime_edit_fault",
                f"{what} point got {kind} {', '.join(home.regs)} "
                "(planner bug: D8 modes take the courier form)")

    def emit_immediate_point(self, pp: PlannedPoint):
        """D8 ``loops: immediate``: store every firing of a loop point.

        Single shape, before row X::

            CS2R.32 Rc, SR_CLOCKLO      {S6 wait sb}      pinned
            R2UR URd, Rc                {S2}              pinned
            ULOP3.LUT URm, URi, 0xf, URZ, 0xc0, !UPT      SCHED
            UIMAD.WIDE.U32 URa, URm, 0x4, URbase          SCHED
            USTGR.E.NA.STRONG.GPU [URa+-0x20], URd  {rd sb} pinned
            UIADD3 URi, URi, 0x1, URZ                     SCHED

        A ring on a shared index waits on nothing at the CS2R. Pair shape: pre before X, the
        post and the store block before the row after X, as words 0 and 1 of one entry.
        ``ring.after``: the rows go behind X instead (a single at a branch target, or a pair
        whose next row is one)."""
        ring = pp.ring
        pt = pp.point
        wait = ring.capture_wait
        if shape_of(pp) == SHAPE_SINGLE:
            row = pt.row
            rows = self._ring_capture_rows(pp.home, CS2R_TO_R2UR_FLOOR, wait)
            rows += epi.ring_address_rows(ring)
            rows += epi.ring_store_rows(ring, [pp.home.regs[-1]])
            rows.append(epi.ring_bump_row(ring))
            # A stamp behind a deferred BAR waits for the release: the NOP first.
            hold = self._bar_hold(row, pt) if ring.after else 0
            raised = 0
            if hold:
                s_r, y_r, wr_r, rd_r, wait_r = self.ctrl[row][:5]
                raised = max(0, hold - s_r)
                self._replace_control(row, _ctrl(max(s_r, hold), y_r, wr_r,
                                                 rd_r, wait_r))
                rows = [{"sass": BAR_RELEASE_ROW, "control": _ctrl(1)}] + rows
            self._insert_ring_rows(row, rows, "after" if ring.after else "before")
            # Cost: the capture's stall, the courier, one y=0 gap per store row (D4.3), and 1
            # for a release NOP.
            nop = 1 if hold else 0
            cost = (CS2R_TO_R2UR_FLOOR + R2UR_STALL
                    + 2 * (len(rows) - 2 - nop) + nop)
            self._ring_perturbation(pp, cost + raised)
            return
        x = pt.row
        s_x, y_x, wr_x, rd_x, wait_x = self.ctrl[x][:5]
        pre = self._insert_grouped(
            x, self._ring_capture_rows(pp.home_pre, CS2R_TO_R2UR_FLOOR, wait))
        # The deferred barrier: the post goes behind the NOP the BAR holds.
        hold = self._bar_hold(x, pt)
        # model.user_stall_floor: a DEPBAR keeps 2, a DEPBAR.LE its arch's floor (D81); a
        # plain BAR.SYNC keeps the gap its STS release needs (_bar_held, D187).
        keep = max(user_stall_floor(self.texts[x], self.arch), hold,
                   self._bar_held.get(x, 1), 1)
        self._replace_control(x, _ctrl(keep, y_x, wr_x, rd_x, wait_x))
        post_stall = max(s_x - 1, 1, CS2R_TO_R2UR_FLOOR)
        lead = ([{"sass": BAR_RELEASE_ROW, "control": _ctrl(1)}]
                if hold else [])
        rows = lead + self._ring_capture_rows(pp.home, post_stall)
        rows += epi.ring_address_rows(ring)
        rows += epi.ring_store_rows(ring, [pp.home_pre.regs[-1], pp.home.regs[-1]])
        rows.append(epi.ring_bump_row(ring))
        if ring.after:
            placed = self._insert_ring_rows(x, rows, "after")
        else:
            placed = self._insert_ring_rows(x + 1, rows, "before")
        # The span also carries the pre courier's move and a deferred BAR's floor and NOP.
        extra = keep - 1 + len(lead)
        pp.wait_const = pair_const(SHAPE_BRACKET,
                                   CS2R_TO_R2UR_FLOOR) + R2UR_STALL + extra
        # The two stamps, the pair's own rows between them (the pre courier and the lead) and
        # the constant so far: what other points put in between is settled on the final layout.
        self._ring_spans.append((pre[0], placed[len(lead)], pre[1:] + placed[:len(lead)],
                                 pp.wait_const, pp))
        cost = (CS2R_TO_R2UR_FLOOR + R2UR_STALL + 1 + post_stall
                + R2UR_STALL + 2 * (len(rows) - len(lead) - 2) - s_x + extra)
        self._ring_perturbation(pp, cost)

    # D14 "ring".

    def emit_smem_ring_entry(self, rows):
        """The shared-memory ring's entry setup (D14.5), before any capture."""
        if rows:
            self._insert_grouped(self.entry_row, rows)

    def _layout_cycles(self, start, stop) -> int:
        """Issue cycles from layout row ``start`` to ``stop`` (exclusive), each
        ``(row obj or None, origin row, position)``; None: the end of that list."""
        return sum(self._user(r).stall if obj is None else obj.stall
                   for obj, r in self._layout_walk(start, stop))

    def _layout_walk(self, start, stop):
        """``(row obj, origin row)`` of each row issued from ``start`` to ``stop`` (exclusive), as
        :meth:`_layout_cycles` takes them; obj is None for the kernel's own row."""
        def seq(r):
            out = [(x, "before") for x in self._before.get(r, [])]
            out.append((None, "user"))
            out += [(x, "after") for x in self._after.get(r, [])]
            return out
        a_obj, a_row, a_pos = start
        b_obj, b_row, b_pos = stop
        started = a_obj is None and a_pos == "before"
        for r in range(a_row, b_row + 1):
            for obj, kind in seq(r):
                at_b = (r == b_row and (
                    (b_obj is not None and obj is b_obj)
                    or (b_obj is None and b_pos == "before" and kind == "user")
                    or (b_obj is None and b_pos == "after" and kind == "after"
                        and obj is None)))
                if at_b:
                    return
                if r == a_row and a_obj is not None and obj is a_obj:
                    started = True
                if started:
                    yield obj, r
            if b_obj is None and b_pos == "after" and r == b_row:
                return

    def _raise_own_stall(self, obj, short: int, pp) -> None:
        """Raise our own row ``obj``'s pinned stall by ``short`` cycles, none when it is 0 or
        less, and book them on ``pp``'s ledger. A stall of 12 or more encodes only yield 0
       ."""
        if short <= 0:
            return
        obj.ctrl["stall"] += short
        if obj.ctrl["stall"] > YIELD_MAX_STALL:
            obj.ctrl["yield"] = 0
        obj.floor = max(obj.floor, obj.ctrl["stall"])
        self._add_cost(pp, short)

    # D21 THE RING DRAIN (sr.drain, driver/ringdrain.py): a head also counts the batch's waits and
    # tests whether a chunk is due; a tail that may copy branches past its copy block.

    def _ring_head(self, sr, b) -> list:
        head = epi.smem_ring_head_rows(sr, b)
        dp = getattr(sr, "drain", None)
        if dp is None:
            return head
        from . import ringdrain_rows as drain_rows
        return drain_rows.drain_head_rows(sr, dp, b.tag, head, test=b.tag not in dp.deferred)

    def _insert_ring_tail(self, sr, b, row: int, tail: list) -> list:
        """The tail's rows in front of ``row``; in drain mode with the branch, the copy block and
        the landing row after them, as one labelled group, unless the tail sits in the kernel's
        open bulk group (``dp.deferred``: its due chunk waits for a later tail)."""
        dp = getattr(sr, "drain", None)
        if dp is None or b.tag in dp.deferred:
            return self._insert_grouped(row, tail)
        from . import ringdrain_rows as drain_rows
        rows = drain_rows.drain_tail_rows(
            sr, dp, b.tag, tail, site=dp.sites.get(b.tag), fixed_param=dp.fixed_param,
            pool_param=dp.pool_param, desc_param=dp.desc_param, sb=b.sb)
        return self.emit_labelled_group(row, rows)

    def _book_ring_tail(self, sr, b, head: tuple, tail_rows: list, tail: list, at: tuple,
                        pp) -> None:
        """Book a placed tail on ``pp``: its rows' stalls, then D21's branch feed and branch.
        The order matters. The feed raises the stall of the tail's last row, whose control word
        the emitter shares with ``tail`` (``Emitter._insert_whole`` keeps the dict it is given,
        and copies only a ULDC row's), and
        books that rise itself, so the tail's stalls are summed first.
        ``head`` and ``at``: (rows, origin row, position) of the batch's head and its tail."""
        self._add_cost(pp, sum(r["control"]["stall"] for r in tail))
        self._drain_branch_feed(sr, b, head, tail_rows, at, pp)

    def _drain_branch_feed(self, sr, b, head: tuple, tail_rows: list, tail: tuple, pp) -> None:
        """D21: the head's due test issues at least PRED_GUARD_STALL cycles before the tail's
        branch reads its predicate; a shortfall goes on the row in front of the branch, which
        is past every capture of the batch. ``head`` and ``tail`` are (rows, origin row,
        position)."""
        dp = getattr(sr, "drain", None)
        if dp is None or b.tag in dp.deferred:
            return
        from . import ringdrain_rows as drain_rows
        test = next(r for r in head[0] if r.text.startswith(f"UISETP.LT.U32.AND UP{dp.up},"))
        i = next(i for i, r in enumerate(tail_rows) if r.text.startswith(f"BRA.U UP{dp.up},"))
        have = self._layout_cycles((test, head[1], head[2]), (tail_rows[i], tail[1], tail[2]))
        self._raise_own_stall(tail_rows[i - 1], drain_rows.PRED_GUARD_STALL - have, pp)
        # The branch and the landing NOP it lands on; the copy block runs once per chunk.
        self._add_cost(pp, 1 + drain_rows.LANDING_STALL)

    def _tail_after(self, b) -> bool:
        """Does batch ``b``'s last capture sit after ``last_row``? (``RingBatch``'s rule.)"""
        return b.capture_after_last_row(self.branch_targets)

    @staticmethod
    def _ring_sample_home(pp, role: str):
        """The Home a ring sample of ``pp`` goes to (pre, post/single or producer), or None. A
        packed bracket's ``wait`` word is its pre stamp's register (D14.6)."""
        home = (pp.home_pre if role in ("pre", "wait") else
                pp.home_prod if role == "prod" else pp.home)
        return home if (home is not None
                        and home.storage == STORAGE_RING) else None

    def _ring_caps(self, sr, b, by_pid) -> list:
        """Batch ``b``'s captures in order: ``(row obj, origin row, pos, pp)`` per word, None
        while not emitted. A producer sample whose point lost its stamp refuses."""
        caps, seen = [], set()
        for smp in b.samples:
            pp = by_pid.get(smp["pid"])
            if pp is None:
                continue
            home = self._ring_sample_home(pp, smp["role"])
            if home is None:
                if smp["role"] == "prod":
                    raise KtimeError(
                        "ktime_sched_verify",
                        f"ring batch tag {b.tag}: pid {smp['pid']} has no "
                        f"producer stamp for its producer sample (word "
                        f"{smp['word']}); the word would be stale")
                continue
            cap = self._capture.get(id(home))
            if cap is None:
                return None
            if id(cap[0]) in seen:
                continue
            seen.add(id(cap[0]))
            caps.append((cap[0], cap[1], cap[2], pp))
        return caps

    def _other_batches_rows(self, sr, b, heads: dict, by_pid: dict) -> set:
        """The ids of the rows every batch but ``b`` has put in: its head and its captures."""
        rows = {id(r) for tag, (head, *_r) in heads.items() if tag != b.tag for r in head}
        for ob in sr.batches:
            if ob.tag == b.tag:
                continue
            for smp in ob.samples:
                opp = by_pid.get(smp["pid"])
                home = self._ring_sample_home(opp, smp["role"]) if opp is not None else None
                cap = self._capture.get(id(home)) if home is not None else None
                if cap is not None:
                    rows.add(id(cap[0]))
        return rows

    def emit_smem_ring_heads(self, sr, planned: list, r_writes=None) -> None:
        """Place tag/address/count setup before the batch's last point, outside its bracket.
        Branch-target placement waits for phase 2, when the capture's place is known.
        ``r_writes``: ``row -> {"R7", ...}``, the R units each kernel row writes. With it, a plain
        ring's batch-local drain may hand its wait on (``emit_smem_ring_local_drains``)."""
        self._ring_heads = {}
        self._ring_tails = {}
        self._ring_r_writes = (r_writes if sr.local_regs and getattr(sr, "drain", None) is None
                               else None)
        self._ring_drains = []
        # Tails landing at the next row go in first. A batch whose last capture sits after X
        # stores at "before X + 1", where another batch's head and capture may also go;
        # before-inserts stack in emission order, so a phase-2 tail would land behind them
        # and store the next batch's tag and clock. Here it is X + 1's first before-insert.
        for b in sr.batches:
            if not RING_TAILS_FIRST:
                break
            # The builder's verdict on whether the last capture sits after ``last_row``
            # (None: read off the samples).
            if self._tail_after(b):
                t_row = b.last_row + 1
                if t_row in self.branch_targets:
                    raise KtimeError(
                        "ktime_sched_verify",
                        f"ring batch tag {b.tag}: its tail would sit "
                        f"before branch-target {row_ref(t_row)} (eligibility "
                        f"should have refused it)")
                tail = epi.smem_ring_tail_rows(sr, b, self.arch)
                self._ring_tails[b.tag] = (self._insert_ring_tail(sr, b, t_row, tail),
                                           t_row, tail)
        # Hand the index back before the kernel uses it (these rows lie outside every bracket).
        for r in (sr.sb_shared or {}).get("drain_rows", ()):
            self._insert_grouped(r, epi.smem_ring_drain_rows(sr))
        for b in sr.batches:
            if b.last_row in self.branch_targets:
                continue
            head = self._ring_head(sr, b)
            if not head:
                self._ring_heads[b.tag] = ([], b.last_row, "before", 0)
                continue
            # One op with a control word per row: rows of one control share its dict, so a wait
            # or a raised stall on the tag or the address would land on the bump too.
            rows = self._insert_grouped(b.last_row, head, one_op=True)
            self._ring_heads[b.tag] = (rows, b.last_row, "before",
                                       sum(r["control"]["stall"] for r in head))

    def emit_smem_ring_batches(self, sr, planned: list) -> None:
        """D14 phase 2, after every capture: the heads phase 1 could not place, the tails, and
        the floors on our own rows."""
        by_pid = {pp.point.pid: pp for pp in planned}
        heads = getattr(self, "_ring_heads", {})
        for b in sr.batches:
            caps = self._ring_caps(sr, b, by_pid)
            if caps is None:
                raise KtimeError(
                    "ktime_sched_verify",
                    f"ring batch tag {b.tag}: a capture was not emitted "
                    f"before the batch rows (emitter bug)")
            if not caps:
                continue
            if b.packed and (len(caps) != 2 or shape_of(caps[0][3]) != SHAPE_BRACKET):
                # The fold reads the pre stamp from word 0's register: without both captures the
                # stored wait would be stale, so refuse rather than store it (D14.6).
                raise KtimeError(
                    "ktime_sched_verify",
                    f"ring batch tag {b.tag} packs a bracket, but its pre and post captures "
                    f"were not both emitted (emitter bug)")
            first, last = caps[0], caps[-1]
            f_obj, f_row, f_pos, f_pp = first
            l_obj, l_row, l_pos, l_pp = last
            got = heads.get(b.tag)
            if got is None:
                # A batch ending at a branch target ends in one capture behind that row; the
                # head goes right behind the row too, ahead of it.
                anchor = caps[-1]
                head = self._ring_head(sr, b)
                if head:
                    rows = self._insert_grouped(anchor[1], head, position=anchor[2], one_op=True)
                    got = (rows, anchor[1], anchor[2],
                           sum(r["control"]["stall"] for r in head))
                else:
                    got = ([], anchor[1], anchor[2], 0)
                heads[b.tag] = got
            head_rows, h_row, h_pos, h_cost = got
            self._add_cost(l_pp, h_cost)
            # Only a real GPR rewrite needs the STS read barrier. A packed batch writes no tag in
            # its head: its first rewrite is the pre stamp.
            tag = next((r for r in head_rows if r.text.startswith("MOV ")), None)
            first_write = f_obj
            if f_row == h_row:
                slot = self._before.get(f_row, []) + self._after.get(f_row, [])
                first_write = next(r for r in slot if r is f_obj or r is tag)
            if not sr.local_regs:
                # Batch-local registers: the previous tail drained its store on every path, so
                # this wait could only stall the kernel's own event.
                first_write.ctrl["wait_mask"] |= 1 << (
                    sr.sb if b.sb is None else b.sb)
            placed = getattr(self, "_ring_tails", {}).get(b.tag)
            if l_pos == "before":
                t_row, t_pos = l_row, "before"
                if placed is not None:
                    raise KtimeError(
                        "ktime_sched_verify",
                        f"ring batch tag {b.tag}: its tail went in at "
                        f"{row_ref(placed[1])} for a capture after the row, "
                        f"but the last capture is before {row_ref(l_row)} "
                        f"(emitter bug)")
                tail = epi.smem_ring_tail_rows(sr, b, self.arch)
                stop = (None, t_row, t_pos)
                # Fail closed, as below: this tail goes in last at its origin, so a row another
                # batch put behind this batch's head there would sit between the head and the
                # tail, and the store would read that batch's address and tag. A batch whose
                # captures all sit after this row puts its head before it too.
                foreign = self._other_batches_rows(sr, b, heads, by_pid)
                own_head = {id(r) for r in head_rows}
                behind = h_row < t_row
                for obj in self._before.get(t_row, []):
                    if id(obj) in own_head:
                        behind = True
                    elif behind and id(obj) in foreign:
                        raise KtimeError(
                            "ktime_sched_verify",
                            f"ring batch tag {b.tag}: another batch's row ({obj.text!r}) sits "
                            f"between its head and its tail at {row_ref(t_row)}: the store "
                            f"would read that batch's registers (emitter bug)")
            else:
                t_row, t_pos = l_row + 1, "before"
                if placed is not None:
                    if placed[1] != t_row:
                        raise KtimeError(
                            "ktime_sched_verify",
                            f"ring batch tag {b.tag}: its tail went in "
                            f"at {row_ref(placed[1])}, its last capture is "
                            f"after {row_ref(l_row)} (emitter bug)")
                    tail_rows, _t, tail = placed
                elif RING_TAILS_FIRST:
                    raise KtimeError(
                        "ktime_sched_verify",
                        f"ring batch tag {b.tag}: its last capture is "
                        f"after {row_ref(l_row)}, but no tail went in at "
                        f"{row_ref(t_row)} in phase 1 (emitter bug)")
                else:
                    tail = epi.smem_ring_tail_rows(sr, b, self.arch)
                    tail_rows = self._insert_ring_tail(sr, b, t_row, tail)
                if t_row in self.branch_targets:
                    raise KtimeError(
                        "ktime_sched_verify",
                        f"ring batch tag {b.tag}: its tail would sit "
                        f"before branch-target {row_ref(t_row)} (eligibility "
                        f"should have refused it)")
                stop = (tail_rows[0], t_row, t_pos)
                # Fail closed: no other batch's head or capture may precede this tail at its
                # origin, or the store reads that batch's tag, address and clock.
                foreign = self._other_batches_rows(sr, b, heads, by_pid)
                mine = {id(r) for r in tail_rows}
                for obj in self._before.get(t_row, []):
                    if id(obj) in mine:
                        break
                    if id(obj) in foreign:
                        raise KtimeError(
                            "ktime_sched_verify",
                            f"ring batch tag {b.tag}: another batch's "
                            f"row ({obj.text!r}) precedes its tail at "
                            f"{row_ref(t_row)}: the store would read that "
                            f"batch's registers (emitter bug)")
            if b.packed and l_pos == "before":
                raise KtimeError(
                    "ktime_sched_verify",
                    f"ring batch tag {b.tag} packs a bracket whose post capture is not "
                    f"after {row_ref(l_row)} (emitter bug)")
            # The tail's rows ahead of its row k: the latch and a packed batch's fold
            # issue before the first STS, so their stalls count toward both feeds.
            def ahead(k: int) -> int:
                return sum(int(r["control"]["stall"]) for r in tail[:k])
            pipelined = epi.smem_ring_pipelined(sr)
            latch = 1 if epi.smem_ring_latches_in_tail(sr) else 0
            first_st = next(k for k, r in enumerate(tail) if r["sass"].startswith(("STS", "STG")))
            if pipelined:
                if b.packed:
                    # The fold reads the post stamp (RAW) and, with no spare register, rewrites
                    # the pre stamp's (WAW). Both shortfalls go on the post capture, which sits
                    # between the pre capture and the fold: a stall on the pre capture would sit
                    # inside the bracket and eat the wait it times.
                    iadd3_idx = next(k for k, r in enumerate(tail) if r["sass"].startswith("IADD3 "))
                    have = self._layout_cycles((l_obj, l_row, l_pos), stop) + ahead(iadd3_idx)
                    short = cs2r_to_iadd3_raw(self.arch) - have
                    if b.fold_tmp is None:
                        have_pre = self._layout_cycles((f_obj, f_row, f_pos), stop) + ahead(iadd3_idx)
                        short = max(short, cs2r_to_iadd3_waw(self.arch) - have_pre)
                    self._raise_own_stall(l_obj, short, l_pp)
                else:
                    need = ring_data_feed(self.arch, is_global=sr.is_global, src="cs2r")
                    # Check each capture against the specific store that writes its word so early
                    # words stored in later STG/STS runs do not force over-stalling before first_st.
                    runs = epi.sts_runs(epi.batch_store_regs(sr, b))
                    st_rows = [k for k, r in enumerate(tail) if r["sass"].startswith(("STS", "STG"))]
                    st_by_word = {}
                    for run_idx, (bits, w0, _reg) in enumerate(runs):
                        for w in range(w0, w0 + bits // 32):
                            st_by_word[w] = st_rows[run_idx]
                    short = 0
                    for smp in b.samples:
                        pp = by_pid.get(smp["pid"])
                        if pp is None:
                            continue
                        home = self._ring_sample_home(pp, smp["role"])
                        if home is None:
                            continue
                        cap = self._capture.get(id(home))
                        if cap is None:
                            continue
                        st_idx = st_by_word[int(smp["word"])]
                        have = self._layout_cycles((cap[0], cap[1], cap[2]), stop) + ahead(st_idx)
                        short = max(short, need - have)
                    if short > 0:
                        self._raise_own_stall(l_obj, short, l_pp)
                    if tag is not None:
                        mov_need = ring_data_feed(self.arch, is_global=sr.is_global, src="mov")
                        have_mov = self._layout_cycles((tag, h_row, h_pos), stop) + ahead(first_st)
                        self._raise_own_stall(tag, mov_need - have_mov, l_pp)
                if not sr.is_early and sr.prefix_slots and not epi.smem_ring_head_in_tail(sr, b):
                    bump = next((r for r in head_rows
                                 if r.text.startswith(f"UIADD3 UR{sr.ur_p},")), None)
                    pre_idx = next((k for k, r in enumerate(tail)
                                    if r["sass"].startswith(f"ULOP3.LUT UR{sr.ur_t},")), None)
                    if bump is not None and pre_idx is not None:
                        have_u = self._layout_cycles((bump, h_row, h_pos), stop) + ahead(pre_idx)
                        self._raise_own_stall(bump, UALU_RAW_STALL - have_u, l_pp)
                elif sr.is_early and sr.early_mode == "up" and not epi.smem_ring_head_in_tail(sr, b):
                    # The head's UISETP writes the UP the tail's @UP UIADD3 reads.
                    from . import ringdrain_rows as drain_rows
                    test = next(r for r in head_rows
                                if r.text.startswith(f"UISETP.LT.U32.AND UP{sr.up_clamp},"))
                    guarded = next(k for k, r in enumerate(tail)
                                   if r["sass"].startswith(f"@UP{sr.up_clamp} "))
                    # Fail closed: another batch's head between them would set the UP this tail
                    # reads, one batch early, and the last slot's tail would step past the ring.
                    others = {id(r) for tag, (rows, *_r) in heads.items() if tag != b.tag
                              for r in rows}
                    if any(id(obj) in others for obj, _r in self._layout_walk((test, h_row, h_pos), stop)
                           if obj is not None):
                        raise KtimeError(
                            "ktime_sched_verify",
                            f"ring batch tag {b.tag}: another batch's head sits between its "
                            f"clamp test and its tail, so the two batches' tests and tails "
                            f"interleave and one tail would read a stale UP{sr.up_clamp} "
                            f"(emitter bug)")
                    have_p = self._layout_cycles((test, h_row, h_pos), stop) + ahead(guarded)
                    self._raise_own_stall(test, drain_rows.PRED_GUARD_STALL - have_p, l_pp)
                # The previous batch's tail moved URa after its stores, and this batch's first
                # store reads it: the rows between, from this batch's first, keep the feed.
                starts = [(f_obj, f_row, f_pos)] + [(r, h_row, h_pos) for r in head_rows[:1]]
                have_a = max(self._layout_cycles(s, stop) for s in starts) + ahead(first_st)
                self._raise_own_stall(l_obj, epi.smem_ring_cursor_gap(sr, self.arch) - have_a, l_pp)
            else:
                have = self._layout_cycles((l_obj, l_row, l_pos), stop) + ahead(latch)
                self._raise_own_stall(
                    l_obj, (CS2R_RESULT_FLOOR if b.packed else STS_DATA_FEED) - have, l_pp)
                u = next(r for r in head_rows
                         if r.text.startswith(f"ULOP3.LUT UR{sr.ur_a},"))
                have = self._layout_cycles((u, h_row, h_pos), stop) + ahead(first_st)
                self._raise_own_stall(u, ring_uaddr_feed(self.arch) - have, l_pp)
                if latch:
                    bump = next(r for r in head_rows
                                if r.text.startswith(f"UIADD3 UR{sr.ur_p},"))
                    have = self._layout_cycles((bump, h_row, h_pos), stop)
                    self._raise_own_stall(l_obj, UALU_RAW_STALL - have, l_pp)
            if l_pos == "before":
                tail_rows = self._insert_ring_tail(sr, b, t_row, tail)
            self._book_ring_tail(sr, b, (head_rows, h_row, h_pos), tail_rows, tail,
                                 (None, t_row, t_pos), l_pp)
            if sr.local_regs and getattr(sr, "drain", None) is None:
                self._ring_drains.append((b, tail_rows[-1]))
        self._drain_smem_ring_at_calls(sr)

    def emit_smem_ring_local_drains(self, sr) -> None:
        """#5240 THE DRAIN'S WAIT HANDED ON. A batch-local tail ends in a NOP that waits for its
        own STS's read barrier, so every batch stalled there until the store had read its
        registers. The NOP stays, so no row moves, and only its wait may move later, onto our own
        next row, if that row can carry it with nothing changed but the time the store's read
        overlaps. The wait has three jobs:

        1. the store has read the batch's borrowed registers before anything writes them again:
           the scheduler's rule for a store's source read (sass_sched/README.md, "A pinned read
           barrier holds its R-class sources until retired; the first writer on each path waits
           it"; the verifier's S4);
        2. the batch's scoreboard is clear before a later kernel event on that index;
        3. it is clear before a call or a return, and before the exit copy, which wait for
           nothing of a batch-local ring's (``_drain_smem_ring_at_calls``,
           ``epilogue._ring_stores_waited``).

        So the scan from the NOP passes only plain ALU rows of fixed latency (``DRAIN_PASS_ROOTS``)
        that write no batch register (job 1), set and wait on no scoreboard (job 2), and do not
        end the block. A branch, a call or return, a collective's end, a register-file resize, a
        synchronisation or any asynchronous op ends the scan (job 3, and the wait must overlap no
        op's latency, which a later wait or a producer stamp would then read short). It passes our
        scheduler-filled rows, which the scheduler gives the wait by the same rule when they write
        a batch register, and stops at our first pinned row. That row takes the wait if it
        reads no clock, waits on nothing yet, has a control word of its own, and stands in front
        of a kernel row or before any kernel row the scan passed. Any clock read of ours ends the
        scan, so the wait never crosses a stamp, and every span ktime measures (pairs, chains,
        totals) holds it exactly when it held the NOP's. In every other case the wait stays on
        the NOP. Moving it counts no cycle.

        The builder calls this once the kernel's control words are final, after D5."""
        writes = getattr(self, "_ring_r_writes", None)
        drains = getattr(self, "_ring_drains", [])
        if writes is None or not drains:
            return
        n = len(self.texts)
        lay = [r for r, _c in self._layout()]
        at = {id(r): i for i, r in enumerate(lay)}
        behind = {id(x) for rows in self._after.values() for x in rows}
        # rows of one op share a control word, and the wait would land on all of them
        words = {}
        for r in lay:
            if r.ctrl is not None:
                words[id(r.ctrl)] = words.get(id(r.ctrl), 0) + 1
        for b, nop in drains:
            sb = sr.sb if b.sb is None else b.sb
            regs = {f"R{r}" for r in b.regs[:b.words]}
            passed = False
            for obj in lay[at[id(nop)] + 1:]:
                if obj.user is not None:
                    r, c = obj.user, obj.ctrl
                    if (_root(self.texts[r]) not in DRAIN_PASS_ROOTS or writes(r) & regs
                            or int(c.get("wr_barrier", 7)) != 7
                            or int(c.get("rd_barrier", 7)) != 7
                            or int(c.get("wait_mask", 0))
                            or r + 1 >= n or r + 1 in self.branch_targets):
                        break
                    passed = True
                    continue
                if CLOCK in obj.text or "SR_GLOBALTIMER" in obj.text:
                    break                           # a stamp of ours: the wait never crosses one
                if obj.ctrl is None:
                    # a SCHED row of ours: the scheduler of record gives it the wait if it
                    # writes a batch register, by the same rule
                    continue
                if (not int(obj.ctrl.get("wait_mask", 0))
                        and not (passed and id(obj) in behind)
                        and words[id(obj.ctrl)] == 1):
                    nop.ctrl["wait_mask"] = int(nop.ctrl["wait_mask"]) & ~(1 << sb)
                    obj.ctrl["wait_mask"] = int(obj.ctrl.get("wait_mask", 0)) | 1 << sb
                break

    def _drain_smem_ring_at_calls(self, sr) -> None:
        """A CALL or RET drains the ring's scoreboard first (D14.4): the scheduler drains every
        pending barrier there (S11), so a pending batch store puts a wait on that user row and
        the identity gate refuses (dsv4_mhc). Our own row takes the wait instead, free when
        clear. A CALL/RET that is a branch target also gets the drain before each branch
        landing on it (direct, or a BRX whose table names it); D13 refused any other landing.
        Batch-local registers drain each store in their own tail. A block range's original
        (D20) holds nothing of ours, so its CALLs and RETs have nothing to drain."""
        for r, text in enumerate(self.texts if not sr.local_regs else ()):
            if _root(text) in ("CALL", "RET") and self._timed(r):
                self._insert_grouped(r, epi.smem_ring_drain_rows(sr))
                if r in self.branch_targets:
                    for src in self._branch_sources(r):
                        self._insert_grouped(self._drain_row(src),
                                             epi.smem_ring_drain_rows(sr))

    def emit_jump_table_drains(self) -> list:
        """A jump table drains ktime's own scoreboards first (D13), as a CALL or RET does the
        ring's. The scheduler cannot follow a BRX (X3), so it would put a wait for our pending
        barriers on the BRX row, and restoring the kernel's mask then refuses the build. One
        pinned NOP before each proven BRX waits on every index our pinned rows set instead.
        Call once every row of ours is placed; a block range's original (D20) holds nothing of
        ours, so only its timed rows' BRX drain. A BRX with an index tail drains in front of
        the tail's clamp row instead (``_drain_row``). -> the BRX rows drained."""
        brx = sorted({b for bs in self._brx_sources.values() for b in bs if self._timed(b)})
        at = {b: self._drain_row(b) for b in brx}
        drained = self._drain_own_before(brx, "each jump table's BRX ({n})", "a BRX",
                                         at=at.get)
        moved = [b for b in drained if at[b] != b]
        if moved:
            self.notes.append(
                f"{len(moved)} BRX drain(s) wait in front of the index tail's clamp row, first "
                f"{row_ref(at[moved[0]])} for the BRX at {row_ref(moved[0])}: "
                "kerneltools proves where a BRX lands only from an untouched tail")
        return drained

    def _drain_row(self, row: int) -> int:
        """The row a drain for the branch at ``row`` goes in front of. For a BRX with an index
        tail (``clamp; scale; LDC; [sign]; BRX``, ``inline_sass.patch.brx_index_tails``) that is
        the tail's clamp row: kerneltools proves where a BRX lands only while its tail is
        untouched, so a drain NOP right before the BRX cost bh03's immediate and direct builds
        their landings. Nothing of ours issues inside the tail (``points.
        _with_index_tails`` keeps every stamp out, ``direct.late_wait`` stops at it), so nothing
        of ours is in flight at the BRX either way. ``row`` itself when the branch has no tail,
        either row is not timed, a branch lands on the clamp row or inside the tail (that path
        would reach the BRX past the drain, since a branch lands after the rows inserted in
        front of its target) or a row of ours sits inside it (the drain must be our last row
        before the BRX)."""
        clamp = self._index_tails().get(row)
        if clamp is None or not (self._timed(clamp) and self._timed(row)):
            return row
        if any(r in self.branch_targets for r in range(clamp, row + 1)):
            return row
        if any(self._before.get(r) for r in range(clamp + 1, row + 1)):
            return row
        if any(self._after.get(r) for r in range(clamp, row)):
            return row
        return clamp

    def _index_tails(self) -> dict:
        """{BRX row: its index tail's clamp row}, read once. A function with no BRX never
        imports kerneltools here."""
        tails = getattr(self, "_brx_tails", None)
        if tails is None:
            tails = {}
            if any("BRX" in str(t) for t in self.texts):
                from ..inline_sass import patch as _patch
                tails = _patch.brx_index_tails(self.texts)
            self._brx_tails = tails
        return tails

    def emit_syscall_drains(self, rows) -> list:
        """A system call drains ktime's own scoreboards first, as a BRX does: the
        routine is not in the cubin, so the scheduler of record refuses a register event of ours
        still pending into it (verify_barriers X3 call-unresolved). Call once every row of ours
        is placed. A plain NOP goes first: the row in front may set an index the kit shares, and a
        wait less than 2 cycles after its set is not seen (S7). -> the CALL rows drained."""
        return self._drain_own_before(sorted(rows), "each system call ({n})", "a system call",
                                      lead=True)

    def _drain_own_before(self, rows, what: str, where: str, lead: bool = False,
                          at=None) -> list:
        """One pinned NOP before each of ``rows`` waiting on every index our pinned rows set
        (after a plain one with ``lead``). ``at(row)``: the row the NOPs go in front of, when
        that is not ``row`` itself; a plain NOP leads there too, because the row in front may
        then be one of ours that sets an index the drain waits on, and a wait less than 2
        cycles after its set is not seen (S7)."""
        if not rows:
            return []
        bars = 0
        for placed in list(self._before.values()) + list(self._after.values()):
            for r in placed:
                if r.user is not None or r.ctrl is None:
                    continue
                for k in ("wr_barrier", "rd_barrier"):
                    i = int(r.ctrl.get(k, 7))
                    if 0 <= i < 6:
                        bars |= 1 << i
        if not bars:
            return []
        nop = lambda wait: {"sass": "NOP", "control": {  # noqa: E731
            "stall": 1, "yield": 0, "wr_barrier": 7, "rd_barrier": 7, "wait_mask": wait}}
        for b in rows:
            there = at(b) if at else b
            self._insert_grouped(there, [nop(0)] * (lead or there != b) + [nop(bars)])
        self.notes.append(
            f"{what.format(n=len(rows))} waits first for ktime's own scoreboards (mask "
            f"0x{bars:x}): the scheduler cannot follow {where}, so nothing of ours may be in "
            "flight there; a warp that reaches one before they clear waits")
        return list(rows)

    def _branch_sources(self, row: int) -> list:
        """The rows whose branch lands on ``row``, in order: direct branches and BRX tables."""
        pc = int(str(self.pcs[row]), 16)
        out = set(r for r in self._brx_sources.get(row, ()) if r != row)
        for r, t in enumerate(self.texts):
            if r == row or _root(t) not in _DIRECT_BRANCH_ROOTS:
                continue
            m = _HEX_TGT_RE.search(t.strip())
            if m is not None and int(m.group(1), 16) == pc:
                out.add(r)
        return sorted(out)

    # D8 THE LOOP CLOCK ("last").

    @staticmethod
    def _loop_zero_row(reg: str) -> dict:
        if reg.startswith("UR"):
            return {"sass": f"UMOV {reg}, URZ", "control": _ctrl(UNIFORM_GAP)}
        return {"sass": f"MOV {reg}, RZ", "control": _ctrl(1)}

    def emit_loop_zero(self, loops) -> None:
        """Zero every loop clock's two registers once in the entry block, so a warp that never
        enters a loop stores 0 (unfired). Pinned like the ring setup: a SCHED row before the
        first user row makes the scheduler re-derive nearby user wait masks (D7 gate 2). Not a
        loop that stores its own words (D17 THE LOOP STORE): it borrows its registers."""
        rows = [self._loop_zero_row(r) for lp in loops if not lp.ends for r in lp.names()]
        if rows:
            self._insert_grouped(self.entry_row, rows)

    def emit_loop_start(self, lp):
        """The rows in front of the loop's header row, which only an entry runs (the back edge
        lands ON the header row, past them)::

            UMOV URc, URZ                 the counter restarts (MOV Rc, RZ for an R)
            CS2R.32 Rt, SR_CLOCKLO   {S6}  the start clock, read last: the clock just before
            R2UR URs, Rt             {S2}  the loop (CS2UR.32 URs, or CS2R.32 Rs, alone)

        Call before the points: before-inserts at one row stack in emission order, so a
        capture at the header row stays behind them. -> None, or why the loop records nothing
        (its rows are then not placed)."""
        rows = [self._loop_zero_row(lp.reg_count)]
        start = lp.reg_start
        if not start.startswith("UR"):
            rows.append({"sass": _cs2r(start), "control": _ctrl(1)})
        elif lp.direct:
            rows.append({"sass": f"CS2UR.32 {start}, {CLOCK}", "control": _ctrl(1)})
        elif lp.scratch is None:
            return "no R is dead at its header row for the start clock's courier"
        elif not self.can_hold_r2ur():
            return (f"on {self.arch} the R2UR into {start} needs a scoreboard index for its hold "
                    f"and the kernel uses all six")
        else:
            rows += [{"sass": _cs2r(lp.scratch), "control": _ctrl(CS2R_TO_R2UR_FLOOR)},
                     {"sass": f"R2UR {start}, {lp.scratch}", "control": _ctrl(R2UR_STALL)}]
        for row in lp.starts or (lp.header,):
            self._insert_grouped(row, [dict(r) for r in rows])
        lp.entry_cost = sum(r["control"]["stall"] for r in rows)
        # D17: a store behind a row goes in before the points, so a stamp taken behind the same
        # row lands in front of it and times none of it (after-inserts stack in reverse)
        self._emit_loop_stores(lp, "after")
        return None

    def emit_loop_latches(self, lp) -> None:
        """One more iteration, before every back-edge BRA (one of them runs per iteration).
        Call after the points, so a capture before the same row stays in front. SCHED, like a
        ring's bump: nothing reads the counter until the next iteration. A loop that counts its
        passes has its rows already (``emit_loop_start``)."""
        if lp.pass_row is not None:
            return
        reg = lp.reg_count
        text = (f"UIADD3 {reg}, UPT, UPT, {reg}, 0x1, URZ" if reg.startswith("UR")
                else f"IADD3 {reg}, PT, PT, {reg}, 0x1, RZ")
        for latch in lp.latches:
            self._insert_grouped(latch, [{"sass": text, "control": None}])
        # one issue slot at yield 0 (D4.3) per iteration
        lp.cost = 2
        self._emit_loop_stores(lp, "before")

    def _emit_loop_stores(self, lp, pos: str) -> None:
        """D17 THE LOOP STORE: the loop's words at its sites on that side of their row. Where a
        warp leaves the loop they cost ``entry_cost``, once per entry; behind the latch's bump (a
        loop tested at its top) or behind ``pass_row`` they cost ``cost``, in every pass. A warp
        runs one of the sites, so the cheapest is the least it pays."""
        from . import direct_rows
        cycles = []
        for st in (st for st in lp.stores if st["pos"] == pos):
            ctx, dp = self.direct
            specs = direct_rows.loop_store_rows(lp, st, ctx, dp)
            words = [t for t, _s, _x in specs if t.startswith("STG")]
            count, start = st["data"][:2]
            # the last pass's clock is the third word, and its data a clock read like any stamp's
            self._loop_store_texts.update(zip(words, (f"MOV R{count}, {lp.reg_count}",
                                                      f"MOV R{start}, {lp.reg_start}")))
            self._insert_grouped(st["row"], [{"sass": t, "control": _ctrl(s, **x)}
                                             for t, s, x in specs], position=pos)
            cycles.append(sum(s for _t, s, _x in specs))
        if pos == "after" and lp.pass_row is None:
            lp.entry_cost += min(cycles, default=0)
        else:
            lp.cost += min(cycles, default=0)
