"""Jump-table landings laid on an edited program: a BRX keeps its targets only when no edit can change
where it jumps."""
from __future__ import annotations

import heapq
import re

from kerneltools.sassedit.landings_base import _END_ROOTS, _LandingsBase, _RegisterMasks, _shape
from kerneltools.sassedit.landings_copy import _CopyClones
from kerneltools.sassedit.landings_proofs import _AddedRegion, _CallProofs, _ControlProof

# past this many steps the walk falls back to the whole-function slice
_DISPATCH_WALK_STEPS = 200_000


# one walk from every BRX decides when all keep; it agrees with the per-BRX walks only while every
# refusal test is monotone in the open set (test_landings_union_guard.py)
_LANDINGS_UNION_WALK = True


def jtcopy_offset(cubin: bytes, kernel: str | None) -> int | None:
    """Where cuda-edit jtcopy writes a dual copy's jump-table run: the input's ``.nv.constant2.<kernel>``
    size rounded up to max(sh_addralign, 16), as cudaparsers computes it; or None."""
    import struct
    if not kernel:
        return None
    try:
        from rsi_core.elf_sections import iter_sections
        for name, hdr, _off, size in iter_sections(bytes(cubin), strict=True):
            if name == ".nv.constant2." + kernel:
                a = max(struct.unpack_from("<Q", cubin, hdr + 0x30)[0], 16)
                return (size + a - 1) // a * a
    except (ValueError, struct.error):
        return None
    return None


_KEEP, _REFUSE, _FALLBACK = "keep", "refuse", "fallback"


_LANDINGS_REASONS = 8


class Dropped(dict):
    """landings_by_addr's answer when the kernel's tables are dropped: no landing, as ``{}`` is, with
    ``why`` and ``added_row``, the control row the edit added that dropped them (None for any other
    cause), for the refusals that name a route (sched._budget_refusal)."""

    def __init__(self, why: str, added_row: int | None = None):
        super().__init__()
        self.why, self.added_row = why, added_row

    def __reduce__(self):
        return (Dropped, (self.why, self.added_row))


def _note_landings_refusal(why: str) -> None:
    rec = _session._RECORD.get()
    if rec is None:
        return
    got = rec.facts.setdefault("landings_refusal", [])
    if why not in got and len(got) < _LANDINGS_REASONS:
        got.append(why)


def landings_by_addr(records: dict | None, origins: list[str], words: list[int],
                     base_words: list[int], sm: int | None = None,
                     why: list | None = None, copy_landings: dict | None = None,
                     copy_table_offset: int | None = None, *, require_bounded: bool = False) -> dict:
    """``{16 * BRX row: (16 * target row, ...)}``: the cubin's EIATTR jump-table records laid on the
    edited program. A BRX keeps its landings only when it and every target survive, its text is the
    compiler's, and either no added, changed or deleted row defines a register its target is computed
    from on a path into it, or its index is clamped inside its own table run (``index_bounded``, which
    needs ``records.runs``: a ``jumptables.JumpRecords``). When none is kept, ``why`` and the
    ``landings_refusal`` fact name the row. With ``require_bounded``, every dispatch must prove its
    bounds using an already baked row reader, even when the original instructions are unchanged.

    BSYNC resumes come from sass_sched's pairing. Each precondition fails closed: P1 the
    pairing reads the walk's rows and landings; P2 every BSYNC and collective region resolves; P3 the
    control is the original's except the proven shapes (a deleted clock-marker loop, ktime's exit
    hooks, a closed added region before the first row), or else a table keeps by its clamp alone
    (``index_bounded`` in an untouched tail); P4 every surviving BRX keeps or none does; P5 a
    crossed resume edge is the base program's; P6 a followed CALL's extent keeps the name pairing, except
    at a BSYNC its callee alone arms (``callee_resume``)."""
    if not records:
        return {}
    return _LandingsCall(records, origins, words, base_words, sm=sm, why=why,
                         copy_landings=copy_landings,
                         copy_table_offset=copy_table_offset).run(require_bounded=require_bounded)


class _WalkTables:
    """Per row x: its predecessors (None: the CALL above x now enters another row), jump predecessors,
    and each predecessor's kind (0 a followed CALL or its RET, 1 another CALL or RET, 2 data)."""

    def __init__(self, call):
        P = call.program()
        self.call = call
        self.mine, self.jumps, self.base = P.mine, P.jumps, P.base
        self.calls, self.moved, self.entries, self.inside = call.proven_calls()
        self.preds: dict = {}
        self.kind: dict = {}
        self.gone: dict = {}  # followed CALL -> its gone base rows' writes
        self.edge: dict = {}  # (k, x) -> new_edge(k, x)
        self.jset = {x: frozenset(v) for x, v in P.jumps.items()}

    def preds_of(self, x):
        got = self.preds.get(x, self.preds)
        if got is not self.preds:
            return got
        call, mine, calls = self.call, self.mine, self.calls
        ps = list(self.jumps.get(x, ()))
        ps += self.entries.get(x, [])
        if x > 0 and (x - 1) in calls:
            ps += calls[x - 1][1]
        elif x > 0 and (x - 1) in self.moved:
            ps = None
        elif x > 0 and call.falls(mine[x - 1]) or x > 0 and call.root(mine[x - 1]) not in _END_ROOTS:
            ps.append(x - 1)
        self.preds[x] = ps
        return ps

    def kind_of(self, k):
        got = self.kind.get(k)
        if got is None:
            root = self.call.root(self.mine[k])
            if k in self.calls or (root == "RET" and k in self.inside):
                got = 0
            elif root in self.call.pw.CALL_ROOTS or root == "RET":
                got = 1
            else:
                got = 2
            self.kind[k] = got
        return got

    def gone_of(self, c):
        # an unreadable gone row refuses too
        got = self.gone.get(c)
        if got is None:
            got = 0
            for b in self.calls[c][2]:
                got |= self.call.base_writes(self.base[b])
            self.gone[c] = got
        return got

    def edge_new(self, k, x):
        got = self.edge.get((k, x))
        if got is None:
            got = self.edge[(k, x)] = bool(self.call.new_edge(k, x))
        return got


class _DispatchWalks:
    """No added, changed or deleted row may define a register a BRX's target is computed from on any path
    into it."""

    def base_writes(self, t):
        # a deleted CALL's callee may have written any register
        return self.bits.every() if self.root(t) in self.pw.CALL_ROOTS else self.bits.writes(t)

    def was_def(self, k, need):
        o = self.origins[k]
        if o == "new":
            return False
        pc, base = int(o, 0), self.program().base
        return pc % 16 == 0 and 0 <= pc // 16 < len(base) and \
            bool(self.base_writes(base[pc // 16]) & need)

    def walk_rows(self) -> _WalkTables:
        if "walk" not in self.memo:
            self.memo["walk"] = _WalkTables(self)
        return self.memo["walk"]

    def _walk(self, pend, budget):
        # Backward walk of the open registers (``pend``: {row: mask open before it}) -> (_KEEP, opens),
        # (_REFUSE, None) or (_FALLBACK, every register opened). Latest rows first with merged opens, so
        # a join propagates once (the Llama-1B shard overran the budget otherwise). Every refusal and
        # fallback test must be monotone in ``need`` or the union walk breaks
        # (test_landings_union_guard.py).
        P = self.program()
        mine, changed, gap = P.mine, P.changed, P.gap
        kept_pcs, base, opaque = P.kept, P.base, P.opaque
        _calls, _moved, _entries, inside = self.proven_calls()
        tables = self.walk_rows()
        preds_of, kind_of, gone_of, edge_new = (tables.preds_of, tables.kind_of,
                                                tables.gone_of, tables.edge_new)
        jset = tables.jset
        wb, sb, kb = self.bits.writes, self.bits.reads, self.bits.kills
        base_writes, was_def, guarded = self.base_writes, self.was_def, self.guarded
        heap = [-x for x in pend]
        heapq.heapify(heap)
        live: dict[int, int] = {}
        steps = 0
        seen_all = 0  # every register the walk had open
        for m in pend.values():
            seen_all |= m
        while heap:
            x = -heapq.heappop(heap)
            need = pend.pop(x, None)
            if need is None:
                continue
            if budget:
                steps += 1
                if steps > _DISPATCH_WALK_STEPS:
                    return _FALLBACK, seen_all | need
            # base rows deleted just above x were on its paths
            for q in gap[x]:
                if 16 * q not in kept_pcs and base_writes(base[q]) & need:
                    return _REFUSE, None
            # a followed CALL is walked through its callee (the Llama-1B divide helper: the
            # whole-function fallback dropped 18 of 22 landings)
            for c in inside.get(x, ()):
                if gone_of(c) & need:
                    return _REFUSE, None
            preds = preds_of(x)
            if preds is None:
                return _REFUSE, None  # the compiler's CALL enters another row
            if x == 0 and not preds:
                continue  # the launch
            if opaque:
                return _FALLBACK, seen_all | need
            into = jset.get(x, ())
            for k in preds:
                if k in into and edge_new(k, x):
                    # an added or retargeted branch is a path the original did not have
                    return _REFUSE, None
                kd = kind_of(k)
                if kd == 0:
                    # control only, no write
                    after = need
                elif kd == 1:
                    # a callee runs between and may write what is open
                    return _FALLBACK, seen_all | need
                else:
                    t = mine[k]
                    hit = wb(t) & need
                    if changed[k] and (hit or was_def(k, need)):
                        return _REFUSE, None  # a definition added, or the base's replaced
                    if hit and not guarded(t):
                        after = (need & ~kb(t)) | sb(t)
                    elif hit:
                        after = need | sb(t)
                    else:
                        after = need
                    seen_all |= after
                seen = live.get(k)
                if seen is not None and not after & ~seen:
                    continue
                live[k] = (seen or 0) | after
                if after:
                    if k not in pend:
                        heapq.heappush(heap, -k)
                    pend[k] = pend.get(k, 0) | after
        return _KEEP, live

    def dispatch_kept(self, r, origin):
        # the records name the original computation's targets, so a rewritten table load or index jumps
        # where none says
        mine = self.program().mine
        # memoised: control_refusal read it first
        self.proven_calls()
        self.walk_rows()
        verdict, got = self._walk({r: self.bits.reads(mine[r])}, budget=True)
        if verdict == _FALLBACK:
            return self.flow_insensitive_clean(got, r)
        return verdict == _KEEP

    def every_walk_keeps(self, starts):
        # True only when one walk from all BRXs meets no refusal or fallback; each own walk is contained
        # in it. An exception drops the memo entries it added.
        added = set(self.memo)
        try:
            mine = self.program().mine
            self.proven_calls()
            self.walk_rows()
            pend: dict[int, int] = {}
            for r_ in starts:
                pend[r_] = pend.get(r_, 0) | self.bits.reads(mine[r_])
            verdict, live = self._walk(pend, budget=False)
            if verdict != _KEEP:
                return False
            return 1 + sum(m.bit_count() for m in live.values()) <= _DISPATCH_WALK_STEPS
        except Exception:  # each walks alone
            for key in set(self.memo) - added:
                del self.memo[key]
            return False

    def slice_rows(self):
        # edited and deleted base rows, their writes, and whether each is a far CALL
        if "slice" not in self.memo:
            P = self.program()
            rows = list(P.mine) + [t for q, t in enumerate(P.base) if 16 * q not in P.kept]
            nm = len(P.mine)
            far = [k in P.ext if k < nm else self.root(t) in self.pw.CALL_ROOTS
                   for k, t in enumerate(rows)]
            ws = [self.bits.every() if f else self.bits.writes(t) for t, f in zip(rows, far)]
            self.memo["slice"] = (rows, far, ws)
        return self.memo["slice"]

    def closed_slice(self, need):
        rows, far, ws = self.slice_rows()
        every, sb = self.bits.every, self.bits.reads
        grew = True
        while grew:
            grew = False
            for t, w, f in zip(rows, ws, far):
                if w & need:
                    add = (every() if f else sb(t)) & ~need
                    if add:
                        need |= add
                        grew = True
        return need

    def flow_insensitive_clean(self, need, r):
        # no changed row writes ``need`` or anything it is computed from (a callee's unchanged
        # ``LDC R4, c[..][R5]`` carries R5 in); a far CALL may touch every register
        P = self.program()
        calls, moved, _entries, _inside = self.proven_calls()
        if moved or any(v[2] for v in calls.values()):
            return False  # a CALL entering another row, or a callee row gone
        _rows, _far, ws = self.slice_rows()
        need = self.closed_slice(need)
        for k, t in enumerate(P.mine):
            if not P.changed[k]:
                continue
            if ws[k] & need or self.was_def(k, need):
                return False
            if self.origins[k] == "new" and self.guarded(P.mine[r]) and self.root(t) in ("R2P", "UR2UP"):
                return False
        for q, t in enumerate(P.base):
            if 16 * q not in P.kept and self.base_writes(t) & need:
                return False
        return True

    def slice_untouched(self, need):
        P = self.program()
        _rows, _far, ws = self.slice_rows()
        need = self.closed_slice(self.bits.of(need))
        nm = len(P.mine)
        if any(P.changed[k] and (ws[k] & need or self.was_def(k, need)) for k in range(nm)):
            return False
        return not any(16 * q not in P.kept and self.base_writes(t) & need for q, t in enumerate(P.base))

    def index_bounded(self, r, origin, targets) -> bool:
        """Does the BRX at row ``r`` (``origin``, its recorded ``targets`` in table order) load its target
        from its own table run whatever its index was computed from? True only for ptxas's
        dispatch tail ``clamp; scale; LDC; [sign]; BRX`` on straight rows, read backward from the BRX:

        - the last writer of each BRX operand before it is the 32-bit table load ``LDC Ra,
          c[0x2][Ri+off]`` and, when the BRX reads Ra+1 too, ``SHF.R.S32.HI Ra+1, RZ, 0x1f, Ra``
          after it (the entry sign-extended);
        - the last writer of Ri before the load is ``Ri = Rj * 4``, and the last writer of Rj before
          that is an unsigned min with an immediate K (``VIADDMNMX.U32 Rj, x, y, K, PT``,
          ``VIMNMX.U32 Rj, PT, PT, x, K, PT`` or ``IMNMX.U32 Rj, x, K, PT``), so 0 <= Rj <= K;
        - every row after the clamp up to the BRX is entered only from the row above it (no jump,
          landing, BSYNC resume or callee entry lands there, and every RET of the kernel belongs to a
          followed CALL, so none returns there) and no row from the clamp to the BRX
          transfers control, so the clamp dominates the BRX and nothing between redefines the chain
          (a guarded write is a last writer that matches no form, which refuses);
        - the load's offsets off .. off + 4K fall on the entries of this record's own run in
          ``.nv.constant2`` (``self.records.runs``, jumptables.input_runs).

        The whole-kernel refusals (``_bounded_frame``) are the transfers ``_read_program`` calls opaque
        (a register jump, an unrecorded table, a target off the rows, a last row falling off), an
        unpaired BSYNC or collective, and a RET no followed CALL owns. A trap's continuation
        (``RPCMOV`` then ``BPT.TRAP``) is not counted, since only a debugger resumes there.

        Then every target the BRX can take is a recorded one, and no edit upstream of the clamp can
        move it, so the backward slice need not be clean. Anything else refuses."""
        return self.bounded_why(r, origin, targets)[0] is None

    def _bounded_frame(self):
        # (why or None, every CALL's callee entry): index_bounded's whole-kernel conditions, read once
        if "bounded_frame" in self.memo:
            return self.memo["bounded_frame"]
        P = self.program()
        why = P.opaque and (P.why_opaque or "an unresolved transfer") or P.refuse
        if not why:
            # a RET no followed CALL owns may return to any row, the load below the clamp included; a
            # followed one returns below its CALL, and a CALL inside the tail refuses as control
            followed = {q for v in self.proven_calls()[0].values() for q in v[1]}
            k = next((k for k, t in enumerate(P.mine) if self.root(t) == "RET" and k not in followed), None)
            why = k is not None and "%s belongs to no followed CALL, so it may return below the " \
                "clamp" % _shape(P.mine, k)
        # every CALL's callee entry, followed or not: P.jumps leaves CALL targets out
        entries = frozenset(self.target_of(P.absolute, k) for k, t in enumerate(P.mine)
                            if self.root(t) in self.pw.CALL_ROOTS)
        self.memo["bounded_frame"] = (why or None, entries)
        return self.memo["bounded_frame"]

    def bounded_why(self, r, origin, targets):
        # (None, clamp row) when index_bounded holds for the BRX at row r, else (why, None)
        P = self.program()
        mine, jumps = P.mine, P.jumps
        stop: list = []

        def plain(t):
            return re.sub(r"\.reuse\b", "", (t or "").split(";", 1)[0]).strip()

        def last_writer(x, regs):
            # the row above x that last writes one of regs, on the straight rows above it
            for k in range(x - 1, max(-1, x - 1 - _INDEX_TAIL_ROWS), -1):
                if jumps.get(k + 1) or k + 1 in entries:
                    stop.append("%s is entered from elsewhere too" % _shape(mine, k + 1))
                    return None
                if self.is_control(mine[k]):
                    stop.append("%s transfers control inside the tail" % _shape(mine, k))
                    return None
                if self.writes(mine[k]) & regs:
                    return k
            stop.append("no row within %d above it writes %s" % (_INDEX_TAIL_ROWS, min(regs)))
            return None

        try:
            run = (getattr(self.records, "runs", None) or {}).get(origin)
            if run is None:
                return "no table run is known for it", None
            why, entries = self._bounded_frame()
            if why:
                return why, None
            m = _BRX_REG.match(plain(mine[r]))
            opnd = {g for g in self.sources(mine[r]) if g.startswith("R")}
            ra, rb = ("R%d" % int(m.group(1)), "R%d" % (int(m.group(1)) + 1)) if m else (None, None)
            if m is None or not opnd <= {ra, rb} or ra not in opnd:
                return "it reads more than one register pair", None
            x = r
            if rb in opnd:
                k = last_writer(x, {ra, rb})
                s = _SIGN_EXTEND.match(plain(mine[k])) if k is not None else None
                if s is None or (s.group(1), s.group(2)) != (rb, ra) or self.writes(mine[k]) != {rb}:
                    return (stop or ["its high half is not the load's sign (SHF.R.S32.HI)"])[0], None
                x = k
            k = last_writer(x, {ra})
            ld = _INDEX_LOAD.match(plain(mine[k])) if k is not None else None
            if ld is None or ld.group(1) != ra or self.writes(mine[k]) != {ra}:
                return (stop or ["its target is not loaded by LDC from c[0x2]"])[0], None
            ri, off = ld.group(2), int(ld.group(3) or "0", 0)
            k = last_writer(k, {ri})
            sc = next((f.match(plain(mine[k])) for f in _INDEX_SCALES
                       if k is not None and f.match(plain(mine[k]))), None)
            if sc is None or sc.group(1) != ri or self.writes(mine[k]) != {ri}:
                return (stop or ["its table index is not scaled by 4"])[0], None
            rj = sc.group(2)
            k = last_writer(k, {rj})
            cl = next((f.match(plain(mine[k])) for f in _INDEX_CLAMPS
                       if k is not None and f.match(plain(mine[k]))), None)
            if cl is None or cl.group(1) != rj or not self.writes(mine[k]) <= {rj, "PT"}:
                return (stop or ["its index has no unsigned clamp with an immediate bound"])[0], None
            bound = int(cl.group(2), 0)
        except self.pw.Unread:
            return "a row the data cannot read", None
        first = off - int(run)
        if not (first >= 0 and first % 4 == 0 and first // 4 + bound <= len(targets) - 1):
            return "its clamp to 0x%x reads past its %d recorded entries" % (bound, len(targets)), None
        return None, k

    def tail_untouched(self, lo, hi) -> bool:
        # rows lo..hi are base rows in base order with no row added, changed or deleted between them
        o = self.origins[lo:hi + 1]
        return "new" not in o and not any(self.program().changed[lo:hi + 1]) and \
            [int(x, 0) - int(o[0], 0) for x in o] == list(range(0, 16 * len(o), 16))


#: how far above a BRX its dispatch tail may start (index_bounded)
_INDEX_TAIL_ROWS = 32
_BRX_REG = re.compile(r"^(?:@!?P[0-6T]\s+)?BRX\s+R(\d+)\s+-?0x[0-9a-f]+$")
_SIGN_EXTEND = re.compile(r"^SHF\.R\.S32\.HI\s+(R\d+),\s*RZ,\s*0x1f,\s*(R\d+)$")
_INDEX_LOAD = re.compile(r"^LDC\s+(R\d+),\s*c\[0x2\]\[(R\d+)(?:\s*\+\s*(0x[0-9a-f]+))?\]$")
_INDEX_SCALES = (re.compile(r"^IMAD\.SHL\.U32\s+(R\d+),\s*(R\d+),\s*0x4,\s*RZ$"),
                 re.compile(r"^SHF\.L\.U32\s+(R\d+),\s*(R\d+),\s*0x2,\s*RZ$"))
#: unsigned minima with an immediate bound (a trailing PT selects the minimum, !PT the maximum)
_INDEX_CLAMPS = (
    re.compile(r"^VIADDMNMX\.U32\s+(R\d+),\s*-?(?:R\d+|RZ),\s*-?(?:R\d+|RZ|0x[0-9a-f]+),\s*(0x[0-9a-f]+),\s*PT$"),
    re.compile(r"^VIMNMX\.U32\s+(R\d+),\s*PT,\s*PT,\s*(?:R\d+|RZ),\s*(0x[0-9a-f]+),\s*PT$"),
    re.compile(r"^IMNMX\.U32\s+(R\d+),\s*(?:R\d+|RZ),\s*(0x[0-9a-f]+),\s*PT$"))


def index_tails(texts) -> dict:
    """``{BRX row: clamp row}`` for each register BRX whose dispatch tail (``clamp; scale; LDC; [sign];
    BRX``) reads from the text alone, walked back link by link as bounded_why walks it: each link is
    the nearest row within ``_INDEX_TAIL_ROWS`` above the one below it that has the link's form and
    writes the register the link below reads.

    Where bounded_why proves a tail, this finds the same clamp, so the rows clamp..BRX are the tail. A
    row added between them leaves the tail no longer untouched (``tail_untouched``), and the BRX
    loses its landings, so an instrumenter keeps its own rows out of them (ktime's
    ``points.discover_points``). Nothing here proves the tail: a BRX whose chain does not read has no
    entry, and bounded_why refuses it anyway."""
    rows = [re.sub(r"\.reuse\b", "", str(t or "").split(";", 1)[0]).strip() for t in texts]

    def above(x, forms, reg):
        # the nearest row above x, within the reach, that one of forms matches writing reg
        for k in range(x - 1, max(-1, x - 1 - _INDEX_TAIL_ROWS), -1):
            m = next((m for m in (f.match(rows[k]) for f in forms) if m), None)
            if m is not None and m.group(1) == reg:
                return k, m
        return None, None

    def clamp_from(x, ra):
        # the load of ra above row x, its scale, and the scale's clamp: the clamp's row, or None
        k, ld = above(x, (_INDEX_LOAD,), ra)
        if ld is not None:
            k, sc = above(k, _INDEX_SCALES, ld.group(2))
            if sc is not None:
                k, cl = above(k, _INDEX_CLAMPS, sc.group(2))
                return k if cl is not None else None
        return None

    out = {}
    for r, t in enumerate(rows):
        m = _BRX_REG.match(t)
        if m is None:
            continue
        ra, rb = "R%d" % int(m.group(1)), "R%d" % (int(m.group(1)) + 1)
        clamp = clamp_from(r, ra)
        if clamp is None:
            # the load may sit up to the reach above the sign extension rather than the BRX
            k, s = above(r, (_SIGN_EXTEND,), rb)
            clamp = clamp_from(k, ra) if s is not None and s.group(2) == ra else None
        if clamp is not None:
            out[r] = clamp
    return out


class _LandingsCall(_DispatchWalks, _ControlProof, _AddedRegion, _CallProofs,
                    _CopyClones, _LandingsBase):

    def dropped(self, why_):
        if self.why is not None:
            self.why.append(why_)
        _note_landings_refusal(why_)
        # a drop under P3's refusal over an added control row starts with its words (_kept_landings)
        added = self.memo.get("added_control")
        return Dropped(why_, added[1] if added and why_.startswith(added[0]) else None)

    def same_text(self, row, origin):
        words, base_words = self.words, self.base_words
        if origin % 16 or not 0 <= origin // 16 < len(base_words) or row >= len(words):
            return False
        new, old = _text._decode_words([words[row], base_words[origin // 16]])
        return new == old and "<no-variant>" not in new

    def run(self, *, require_bounded: bool = False) -> dict:
        sm = self.sm
        try:
            arch = _sched._sched_arch_for_sm(sm if sm is not None else _session.material_sm())
            rw = _sched.row_rw(arch, baked_only=True) if require_bounded else _sched.row_rw(arch)
        except Exception as e:  # no reading, and why (a stale classifier asks for a restart)
            return self.dropped("no row reading for sm %s: %s" % (sm, e))
        # a row-less Program that holds the reading for the row helpers
        self.reading = self.pw.Program(texts=[], pcs=[], stall=[], wbar=[], rbar=[], wait=[], rw=rw)
        self.bits = _RegisterMasks(self.pw, self.reading)
        got_ = self.external_calls_return_below()
        if got_ is not True:
            return self.dropped(got_)
        kept_pcs = [int(o, 0) for o in self.origins if o != "new"]
        if any(a >= b for a, b in zip(kept_pcs, kept_pcs[1:])):
            # a definition may now sit past the rows that need it
            return self.dropped("the edit moved kept rows out of their order")
        try:
            why_ = self.control_refusal()
        except self.pw.Unread:
            why_ = "a row the data cannot read"
        return self._kept_landings(why_, require_bounded)

    def _kept_landings(self, p3_why, require_bounded) -> dict:
        # P4: every surviving BRX keeps, or none does. When P3 refused (``p3_why``) a table keeps
        # only by its clamp in a tail the edit left alone: by induction over a run, each BRX came through
        # its clamp, so the pairing that assumed the records holds. A ktime copy table needs P3's region.
        P = self.program()
        pre = "%s; " % p3_why if p3_why else ""
        if p3_why and P.copy_land:
            return self.dropped(pre + "a ktime copy table needs the closed added region")
        out = {}
        fast: list = []  # read once
        brx_rows = [self.row_of.get(int(b)) for b in (self.records or {})]
        for (b, ts), r in zip((self.records or {}).items(), brx_rows):
            rows = [self.row_of.get(int(t)) for t in ts]
            if r is None:
                continue  # the BRX is gone
            if not ts or None in rows or not self.same_text(r, int(b)):
                return self.dropped(pre + "the BRX at %s: a target row gone, or the BRX "
                                    "rewritten" % _shape(P.mine, r))
            if p3_why or require_bounded:
                why_, clamp = self.bounded_why(r, int(b), ts)
                if why_ is None and not self.tail_untouched(clamp, r):
                    why_ = "the edit added, changed or deleted a row from its clamp %s to it" \
                        % _shape(P.mine, clamp)
                if why_:
                    return self.dropped(p3_why if why_ == p3_why else "%sthe BRX at %s keeps no "
                                        "landing by its clamp: %s" % (pre, _shape(P.mine, r), why_))
            else:
                if not fast:
                    fast.append(_LANDINGS_UNION_WALK and self.every_walk_keeps(
                        [x for x in brx_rows if x is not None]))
                try:
                    kept = fast[0] or self.dispatch_kept(r, int(b))
                except self.pw.Unread:
                    kept = False  # a row the data cannot read
                # an index clamped inside the table's own run lands on a recorded target whatever it
                # was computed from, so its other landings proofs still read exact edges
                if not (kept or self.index_bounded(r, int(b), ts)):
                    # a dropped table may land anywhere, and the other walks read its records as their
                    # only edges
                    return self.dropped("the BRX at row %d: a row the edit added, changed or "
                                        "deleted may define what its target is computed "
                                        "from" % r)
            out[16 * r] = tuple(16 * x for x in rows)
        if p3_why:
            return out or self.dropped(p3_why)
        # the copy tables ride along; control_refusal proved the copy region closed
        if out:
            for b, ts in P.copy_land.items():
                out[16 * b] = tuple(16 * t for t in ts)
        return out


from kerneltools.sassedit import session as _session  # noqa: E402
from kerneltools.sassedit import text as _text  # noqa: E402
from kerneltools.sassedit import sched as _sched  # noqa: E402
