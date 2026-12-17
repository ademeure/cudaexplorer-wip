"""``landings_by_addr``'s control proofs: the followed CALLs, the closed added region, and P3."""
from __future__ import annotations

import itertools
import re
from typing import NamedTuple, Optional

from kerneltools.sassedit.landings_base import (
    _ADDRESS_OPERAND, _ANY_GUARD, _ARMS_BARRIER, _BAR_FIXED, _BALLOT_ALL, _BREAK_ROW, _CONSTANT_REGS,
    _COPY_BRANCH, _COPY_JUMP_U, _END_ROOTS, _ENTRY_ANY_BRA, _ENTRY_BRA, _ENTRY_UP_BRA, _HOOK_BRA, _HOOK_ISETP,
    _HOOK_PBRA, _HOOK_ULOP, _HOOK_ULOP_UR, _HOOK_VOTE, _JOIN_PLOP3, _LANESET, _MARKER_TAIL, _P_GUARD, _P_RESTORE,
    _P_SAVE, _PLAIN_CALL, _PLAIN_COPY, _REGION_BODY_ROOTS, _REGION_WHY, _RET_BAKE, _RET_BASE, _RET_REG, _ROW_HEAD,
    _RUN_BANNED, _UNIFORM_REG, _WARPSYNC_ALL, _WIDE_UR_LOAD, _first, _shape)
from kerneltools.sassedit.landings_copy import _CopyDispatchProof

# an EXIT row's guard (`@P0 `, `@!UP1 `), cut off before its own operands are read
_EXIT_GUARD = re.compile(r"^\s*@!?U?P[0-6]\s+")

# a trap row, guarded or not (ptxas's `__trap()`), as region_admits admits it, and a row that sets the pc a
# trap resumes at (`RPCMOV.32 Rpc.LO, Rn`, sass_sched cfg.FLOW_EXTRA_ROOTS), in any case
_TRAP_ROW = re.compile(r"^(?:@!?U?P[0-7T]\s+)?BPT\.TRAP\b")
_RPC_WRITE = re.compile(r"^(?:@!?U?P[0-7T]\s+)?RPCMOV(?:\.\w+)*\s+Rpc\b", re.IGNORECASE)


def _paired_noreturn(absolute, land_rows):
    """The trap rows sass_sched's BSYNC pairing ends a path at (cfg.noreturn_traps: barrier_flow's
    bsync_pairs_traps proves them never returning from ptxas's own layout), asked exactly as the program's
    pairing is (landings_base._bsync_pairs: the same texts and the same tables ``land_rows``, in the records'
    order, since the probe of a trap walks a case's landings in that order under a visit budget), or None
    when it cannot be read."""
    from kerneltools.sassedit import sched as _sched
    if not _sched.stall_on_path():
        return None
    try:
        from sass_sched.cfg import metas_for, noreturn_traps
        ctx = [(t or "").split(";", 1)[0].strip() for t in absolute]
        return noreturn_traps(ctx, [16 * i for i in range(len(ctx))], metas_for(ctx),
                              landings={int(b): tuple(int(t) for t in ts) for b, ts in land_rows.items()})
    except Exception:  # noqa: BLE001 - unread
        return None


class _HookSite(NamedTuple):
    """ktime's counted exit hook (``hook_site``): its vote's row, its narrowing ULOP3's row, the live mask
    URm, the ballot register URb, and on the UP site the uniform flag UPy its branch reads (None on the P
    site, whose Pk is per lane, so another group cannot change it)."""
    vote: int
    narrow: int
    urm: str
    urb: str
    flag: Optional[str]


class _CallProofs:
    """The CALLs the walk follows into a callee that returns to the row after them; all or nothing per
    function."""

    def returns_below(self, k, f, rows) -> bool:
        # the CALL's block bakes row k + 1's pc into a register that a must-dataflow carries into every
        # RET.REL it reaches (sass_sched's ReturnProof)
        bake = self._bake_above(k)
        if bake is None:
            self.memo[("call_why", k)] = "no bake of the row after it (`MOV Rn, 0x%x`) " \
                "runs on every path into it (an un-rewritten bake, or a write or " \
                "a branch between)" % (16 * (k + 1))
            return False
        return self._bake_reaches_rets(k, f, rows, bake)

    def _bake_above(self, k):
        # the register the CALL's block bakes its return pc into on every path, or None
        P = self.program()
        mine = P.mine
        q, bake = k - 1, None
        while q >= 0 and self.root(mine[q]) not in _END_ROOTS \
                and self.root(mine[q]) not in self.pw.CALL_ROOTS:
            m = _RET_BAKE.match(mine[q] or "")
            if m is not None:
                # nothing may land between the bake and the CALL
                if int(m.group(2), 16) == 16 * (k + 1) and \
                        not any(m.group(1) in self.writes(mine[x]) for x in range(q + 1, k)) \
                        and not any(x in P.jumps for x in range(q + 1, k + 1)):
                    bake = m.group(1)
                    self.bakes[k] = q
                break
            if q in P.jumps:
                break  # a path joins above the CALL
            q -= 1
        return bake

    def _bake_reaches_rets(self, k, f, rows, bake) -> bool:
        P = self.program()
        mine, absolute = P.mine, P.absolute
        state = {f: frozenset((bake,))}
        todo = [f]
        while todo:
            q = todo.pop()
            cur = state[q]
            t = mine[q]
            root = self.root(t)
            out = cur - self.writes(t)
            m = _PLAIN_COPY.match(t or "")
            if m is not None and not self.pw.guard_text(t) and (m.group(2) or m.group(4)) in cur:
                out = out | {m.group(1) or m.group(3)}
            if root == "RET":
                r = _RET_REG.match(t or "")
                if r is None or r.group(1) not in cur or r.group(2) is None:
                    self.memo[("call_why", k)] = "%s returns through a register that " \
                        "is not its bake %s on every path (loaded, or written " \
                        "between bake and RET)" % (_shape(mine, q), bake)
                    return False
                # the decoder spells the displacement from the RET's own pc (``0x0`` at 0x70 is base
                # 0x70)
                if 16 * q + int(r.group(2), 0) != 0:
                    self.memo[("call_why", k)] = "%s adds its register to another " \
                        "pc than the function's first" % _shape(mine, q)
                    return False
                if not self.falls(t):
                    continue
            nxt = []
            mq = self.st.PCREL_RE.match(_first(absolute[q]))
            if mq is not None and root != "BSSY":
                nxt.append(int(mq.group("target"), 0) // 16)
            if root == "BSYNC":
                reg = re.search(r"\bB(\d+)\b", t)
                nxt.extend(self.callee_resume(absolute, f, q)
                           or self.mine_bssy().get(reg.group(0) if reg else "?", {-1}))
            if root == "ENDCOLLECTIVE":
                if P.own.get(q) is None:
                    return False
                nxt.extend(P.own[q])
            if not (root in ("EXIT", "KILL", "BRA") and not self.falls(t)):
                nxt.append(q + 1)
            for x in nxt:
                if x not in rows:
                    self.memo[("call_why", k)] = "a path from its callee leaves the " \
                        "callee's rows at %s" % _shape(mine, q)
                    return False
                got = state.get(x)
                new = out if got is None else (got & out)
                if got is None or new != got:
                    state[x] = new
                    todo.append(x)
        return True

    def callee_rows(self, k):
        # (edited rows, base rows) of the callee the compiler's CALL at k runs; False when it now enters
        # another row
        P = self.program()
        memo, origins = self.memo, self.origins
        key = ("callee", k)
        if key in memo:
            return memo[key]
        memo[key] = None
        o = origins[k]
        if o == "new":
            return self.copied_callee_rows(k)
        if k in P.ext or not _PLAIN_CALL.match(P.mine[k] or ""):
            return None
        bo = int(o, 0)
        if bo % 16 or not 0 <= bo // 16 < len(P.base):
            return None
        bo //= 16
        absolute, babsolute = P.absolute, self.base_absolute()
        ma = self.st.PCREL_RE.match(_first(absolute[k]))
        mb = self.st.PCREL_RE.match(_first(babsolute[bo]))
        if ma is None or mb is None or ma.group("head") != mb.group("head") \
                or self.root(P.base[bo]) not in self.pw.CALL_ROOTS:
            return None
        f, bf = self.target_of(absolute, k), self.target_of(babsolute, bo)
        if f is None or bf is None or not 0 <= f < P.n:
            return None
        if origins[f] == "new" or int(origins[f], 0) != 16 * bf:
            # a row between them deleted, or one inserted at its entry
            memo[key] = False
            return False
        bbssy, mbssy = self.base_bssy(), self.mine_bssy()
        self.rows_entry[k] = f
        rows = self.extent(absolute, f, mbssy, P.own)
        brows = self.extent(babsolute, bf, bbssy)
        if rows is None or brows is None:
            return None
        memo[key] = (rows, brows)
        return memo[key]

    def copied_callee_rows(self, k):
        # (a): an added CALL of the region into a copied callee wholly inside it; else None, the
        # reason under ("call_why", k)
        P = self.program()
        memo = self.memo
        mine, absolute = P.mine, P.absolute
        # R's rows as admitted, also when an unresolved transfer leaves R open
        self.region_rows()
        reg = memo.get("region_try")
        if reg is None or k not in reg[0]:
            memo[("call_why", k)] = "an added CALL outside the closed added region"
            return None
        if k in P.ext or not _PLAIN_CALL.match(mine[k] or ""):
            memo[("call_why", k)] = "not a plain CALL.REL to a row"
            return None
        f = self.target_of(absolute, k)
        if f is None or f not in reg[0]:
            memo[("call_why", k)] = "its callee entry %s is no row of the added " \
                "region" % _shape(mine, f)
            return None
        mbssy = self.mine_bssy()
        self.rows_entry[k] = f
        rows = self.extent(absolute, f, mbssy, P.own)
        if rows is None:
            memo[("call_why", k)] = "its callee's rows cannot be named from its " \
                "entry (a nested CALL, a jump, or a path off the rows)"
            return None
        if not rows <= reg[0]:
            memo[("call_why", k)] = "its callee runs %s, outside the added region" \
                % _shape(mine, min(rows - reg[0]))
            return None
        memo[("callee", k)] = (rows, frozenset())
        return memo[("callee", k)]

    def proven_calls(self):
        # -> (calls, moved, entries, inside): {CALL: (callee rows, RET rows, base callee rows not run as
        # written)}, the CALLs now entering another row, {entry: CALLs}, {callee row: CALLs}
        memo = self.memo
        if "calls" in memo:
            return memo["calls"]
        calls, moved = self._followable_calls()
        # all or nothing per function, since a per-CALL rule cascades
        bad = self._why_no_call_is_followed(calls)
        if bad:
            memo["calls_why"] = bad
            calls = {}
        entries, inside = {}, {}
        for k, (rows, _rets, _gone) in calls.items():
            entries.setdefault(self.rows_entry[k], []).append(k)
            for q in rows:
                inside.setdefault(q, []).append(k)
        memo["calls"] = (calls, moved, entries, inside)
        return memo["calls"]

    def _followable_calls(self):
        P = self.program()
        mine, changed, origins = P.mine, P.changed, self.origins
        calls, moved = {}, set()
        for k, t in enumerate(mine):
            if self.root(t) not in self.pw.CALL_ROOTS:
                continue
            got = self.callee_rows(k)
            if got is False:
                moved.add(k)
            if not got:
                continue
            rows, brows = got
            if not self.returns_below(k, self.rows_entry[k], rows):
                continue
            ran = set()
            for q in rows:
                o = origins[q]
                if o != "new" and not changed[q] and int(o, 0) % 16 == 0 and int(o, 0) // 16 in brows:
                    ran.add(int(o, 0) // 16)
            rets = [q for q in rows if self.root(mine[q]) == "RET"]
            calls[k] = (rows, rets, frozenset(b for b in brows if b not in ran))
        return calls, moved

    def _why_no_call_is_followed(self, calls):
        # a CALL not followed may enter anything, a followed one only its callee's entry, and no edge may
        # enter a callee from outside (it reaches the RETs with another return pc)
        P = self.program()
        mine, absolute, jumps = P.mine, P.absolute, P.jumps
        rows_entry, bakes = self.rows_entry, self.bakes
        # an unrecorded register-target transfer may land anywhere
        bad = P.opaque and (P.why_opaque or "an unresolved transfer")
        for c, t in enumerate(mine):
            if bad or self.root(t) not in self.pw.CALL_ROOTS:
                continue
            if c not in calls:
                bad = "%s is not followed (%s)" % (
                    _shape(mine, c), self.memo.get(("call_why", c))
                    or "its callee or return is unproven")
                break
            tgt = self.target_of(absolute, c)
            if tgt is None or any((tgt in v[0] and tgt != rows_entry[k])
                                  or bakes[k] < tgt <= k
                                  for k, v in calls.items()):
                bad = "%s enters a followed callee past its entry, or a " \
                    "followed CALL past its bake" % _shape(mine, c)
                break
        for k in ([] if bad else list(calls)):
            rows = calls[k][0]
            if 0 in rows:
                # the launch enters row 0 with no CALL and no bake
                bad = "the launch enters the callee of the CALL at row %d at row 0" % k
                break
            for q in rows:
                into = list(jumps.get(q, ()))
                if q > 0 and (self.falls(mine[q - 1]) or self.root(mine[q - 1]) not in _END_ROOTS):
                    into.append(q - 1)
                out_ = [x for x in into if x not in rows]
                if out_:
                    bad = "%s enters the callee of the CALL at row %d at %s, " \
                        "not by a CALL" % (_shape(mine, out_[0]), k, _shape(mine, q))
                    break
            if bad:
                break
        # a RET of no followed callee returns through a register no walk reads
        if not bad:
            own = {q for v in calls.values() for q in v[1]}
            for q, t in enumerate(mine):
                if self.root(t) == "RET" and q not in own:
                    bad = "%s is no followed callee's RET" % _shape(mine, q)
                    break
        return bad


class _AddedRegion:
    """The closed added region R the launch runs before the original's first row x0
    (sasstrace's prologue, ktime's dual copy)."""

    def region_admits(self, q, x0):
        # None when added row q may sit in R by its own text and edges, else why. Of ``region_opaque``
        # only these: an unguarded WARPSYNC.ALL, a collective region all R's own, a BREAK, a
        # plain CALL.REL into an added row, a RET.REL that adds its register to the function's first pc,
        # and a BPT.TRAP
        P = self.program()
        mine, absolute, n = P.mine, P.absolute, P.n
        origins = self.origins
        t = mine[q]
        root = self.root(t)

        def added(x):
            return x is not None and 0 <= x < n and origins[x] == "new" and x != x0
        if root in self.pw.CALL_ROOTS:
            if q in P.ext or not _PLAIN_CALL.match(t or ""):
                return "%s: a CALL that is not a plain CALL.REL to a row (an " \
                    "external or predicated CALL returns through registers no " \
                    "walk reads)" % _shape(mine, q)
            f = self.target_of(absolute, q)
            if not added(f):
                return "%s: a copied CALL into %s, not into a callee of the " \
                    "added region" % (_shape(mine, q), _shape(mine, f))
            return None
        if root == "RET":
            m = _RET_REG.match(t or "")
            if m is None or m.group(2) is None or 16 * q + int(m.group(2), 0) != 0:
                return "%s: a RET that does not add its register to the " \
                    "function's first pc" % _shape(mine, q)
            return None
        if root == "WARPSYNC":
            return self._admits_warpsync(q, t, added)
        if root == "ENDCOLLECTIVE":
            ws = P.own.get(q)
            if not ws or not all(added(x) for x in ws):
                return "%s: an ENDCOLLECTIVE whose region or label leaves the " \
                    "added region" % _shape(mine, q)
            return None
        if root == "BREAK":
            if not _BREAK_ROW.match(t or ""):
                return "%s: a BREAK the walk cannot read" % _shape(mine, q)
            return None
        if root == "BRA" and not self.falls(t) and self.target_of(absolute, q) == q:
            # lanes would spin on a reachable BRA to itself; the copy's trailing trap is on no
            # path
            return "%s: a BRA to itself the added region reaches" % _shape(mine, q)
        if root in ("BRX", "BRXU"):
            # a derived copy jump table, its landings checked in ``region_rows``
            if q in P.copy_land:
                return None
            return P.copy_why.get(q) or (
                "%s: a jump table in the added region whose landings no record "
                "derives (per-copy tables need a copied record)" % _shape(mine, q))
        if root == "BPT" and _TRAP_ROW.match(_first(t)):
            # A copied __trap() either ends the launch or, under a debugger, resumes at the next row,
            # and the region's walk follows that row (succ: BPT is no end root), so R stays closed only if
            # the row after the trap is R's too. A program with a row that writes Rpc may set where a trap
            # resumes, and an RTT returns to the pc a trap left, which no walk follows; another BPT form still
            # refuses. And the BSYNC pairing the proofs read must follow the trap too: barrier_flow ends a trap
            # whose fall-through alone would reach a BSYNC unarmed, a reading of ptxas's layout that added
            # rows need not follow, and the resumes it pairs would then skip the trap's path.
            if any(_RPC_WRITE.match(_first(x)) for x in mine):
                return "%s: a trap whose resume pc an RPCMOV of the program may set" % _shape(mine, q)
            if any(self.root(x) == "RTT" for x in mine):
                return "%s: a trap beside an RTT, which returns to the pc a trap left" % _shape(mine, q)
            # asked once per program, with the tables the pairing reads, rebuilt as the program's build files
            # them: the records whose rows survive, then the copy's derived tables
            if "paired_noreturn" not in self.memo:
                land_rows = self._record_edges({})
                for b, ts in P.copy_land.items():
                    land_rows[b] = tuple(ts)
                self.memo["paired_noreturn"] = _paired_noreturn(absolute, land_rows)
            ended = self.memo["paired_noreturn"]
            if ended is None:
                return "%s: a trap whose BSYNC pairing cannot be read" % _shape(mine, q)
            if q in ended:
                return "%s: a trap the BSYNC pairing reads as never returning, while the region's walk " \
                    "follows the row after it" % _shape(mine, q)
            return None
        if root in self.region_opaque:
            return "%s: %s" % (_shape(mine, q), _REGION_WHY.get(root, "a transfer no walk names"))
        if root == "BSSY":
            tq = self.target_of(absolute, q)
            if tq is None or tq == x0:
                return "%s: a BSSY that arms a point outside the added region" % _shape(mine, q)
        return None

    def _admits_warpsync(self, q, t, added):
        P = self.program()
        mine = P.mine
        if _WARPSYNC_ALL.match(t or ""):
            return None
        if q not in P.label:
            return "%s: a WARPSYNC with a mask (only WARPSYNC.ALL and a " \
                "collective region are admitted)" % _shape(mine, q)
        lab = P.label[q]
        if lab is None or lab <= q or not all(added(x) for x in range(q, lab + 1)):
            return "%s: a collective region whose label or rows leave the " \
                "added region" % _shape(mine, q)
        return None

    def break_armed(self, region):
        # every BREAK breaks a barrier a BSSY of R armed on every path; the launch arms nothing
        P = self.program()
        mine = P.mine
        breaks = sorted(q for q in region if self.root(mine[q]) == "BREAK")
        if not breaks:
            return None
        back = {c + 1 for c in region if self.root(mine[c]) in self.pw.CALL_ROOTS}
        state, todo = {0: 0}, [0]
        while todo:
            q = todo.pop()
            out, t = state[q], mine[q]
            root = self.root(t)
            if root in ("BSSY", "BSYNC"):
                m = re.search(r"\bB(\d+)\b", (t or "").split(";", 1)[0])
                if root == "BSYNC":
                    out &= ~(1 << int(m.group(1))) if m else 0
                elif _ARMS_BARRIER.match(t or ""):
                    out |= 1 << int(_ARMS_BARRIER.match(t or "").group(1))
            nxt = self.succ(q) | (back if root == "RET" else set())
            for x in nxt:
                if x not in region:
                    continue
                got = state.get(x)
                new = out if got is None else got & out
                if got is None or new != got:
                    state[x] = new
                    todo.append(x)
        for q in breaks:
            b = int(_BREAK_ROW.match(mine[q]).group(1))
            if not state.get(q, 0) >> b & 1:
                return "%s: no BSSY of the added region arms B%d on every path " \
                    "to it" % (_shape(mine, q), b)
        return None

    def exit_sink(self):
        # ktime's dual exit block, entered from every EXIT of both bodies, runs after a body: a
        # sink, so an original EXIT's edge into it is no entry into R
        memo = self.memo
        if "exit_sink" in memo:
            return memo["exit_sink"]
        P = self.program()
        mine, n = P.mine, P.n

        def sink_shape(q):
            return self.root(mine[q]) in ("EXIT", "KILL", "BRA") or not self.is_control(mine[q])
        cand = [q for q in range(n) if self.origins[q] == "new" and sink_shape(q)]
        sink: set = set()
        changed = True
        while changed:
            changed = False
            for q in cand:
                if q not in sink and all(x < 0 or x in sink or self.kept_exit(x) for x in self.succ(q)):
                    sink.add(q)
                    changed = True
        memo["exit_sink"] = frozenset(sink)
        return memo["exit_sink"]

    def region_rows(self):
        # (R, x0), the added rows reached from row 0 without passing x0; None without a prologue;
        # else why not
        P = self.program()
        memo = self.memo
        if "region_rows" in memo:
            return memo["region_rows"]
        memo["region_rows"] = None
        x0 = self.row_of.get(0)
        if not x0 or self.origins[0] != "new":
            return None
        region, why = self._region_reach(x0)
        if why is None:
            why = self._region_collectives_why(region)
        if why is None:
            why = self._region_copy_tables_why(region, x0)
        if why is None:
            why = self.break_armed(region)
        if why is not None:
            memo["region_rows"] = why
            return why
        # an unresolved transfer leaves R open; region_try lets the proofs name a more exact refusal
        memo["region_try"] = (frozenset(region), x0)
        why = P.refuse or (P.opaque and (P.why_opaque or "an unresolved "
                                         "transfer")) or None
        memo["region_rows"] = why if why is not None else memo["region_try"]
        return memo["region_rows"]

    def _region_reach(self, x0):
        P = self.program()
        mine, origins = P.mine, self.origins
        why = None
        region, todo = set(), [(0, None)]
        while todo and why is None:
            q, frm = todo.pop()
            if q == x0 or q in region:
                continue
            if not 0 <= q < P.n:
                why = "%s: a path off the rows" % _shape(mine, frm)
            elif origins[q] != "new":
                why = "%s: enters %s, an original row other than the first" \
                    % (_shape(mine, frm), _shape(mine, q))
            else:
                why = self.region_admits(q, x0)
            if why is None:
                region.add(q)
                todo.extend((x, q) for x in self.succ(q))
        return region, why

    def _region_collectives_why(self, region):
        P = self.program()
        for q in sorted(region):
            lab = P.label.get(q)
            if lab is not None and not region.issuperset(range(q, lab + 1)):
                return "%s: a collective region holding a row the added region " \
                    "does not run" % _shape(P.mine, q)
        return None

    def _region_copy_tables_why(self, region, x0):
        # every derived landing, and a guarded copy BRX's fall-through, lies in R
        P = self.program()
        mine = P.mine
        for q in sorted(region):
            if self.root(mine[q]) not in ("BRX", "BRXU"):
                continue
            out_ = [t for t in P.copy_land.get(q, ()) if t not in region and t != x0]
            if out_:
                return "%s: a copy jump table's landing %s leaves the added " \
                    "region" % (_shape(mine, q), _shape(mine, out_[0]))
            if self.falls(mine[q]) and q + 1 not in region and q + 1 != x0:
                return "%s: a guarded copy jump table's fall-through leaves the " \
                    "added region" % _shape(mine, q)
        return None

    def lane_split(self, q) -> bool:
        # a vector predicate or register may split a warp's lanes; uniform ones and votes pick one way
        #
        P = self.program()
        t = (P.mine[q] or "").strip()
        if len(self.succ(q)) < 2:
            return False
        if re.search(r"\.(?:ANY|ALL)\b", t.split(None, 2)[1] if t.startswith("@")
                     else t.split(None, 1)[0]):
            return False
        g = self.pw.guard_text(t)
        if g is not None and not re.match(r"^@!?UP", g):
            return True
        return re.search(r"(?:BRX|JMX)U?(?:\.\w+)*\s+R\d", t) is not None

    def copy_brx_paths(self, b):
        return _CopyDispatchProof(self, b).why_not()

    def closed_region(self):
        # (R, x0) when R is closed, else None with ``memo["region_why"]``: no unresolved
        # transfer, every row admitted, (a) every CALL followed into a copied callee of R, (b) every RET
        # returns below its CALL, (c, d) nothing outside R enters it. A path into x0 from R then ran only
        # added rows.
        self.program()  # before the region writes its memo
        memo = self.memo
        if "region" in memo:
            return memo["region"]
        memo["region"] = None
        got = self.region_rows()
        if got is None:
            return None
        if "region_try" not in memo:
            return self._region_refused(got)  # a row of R not admitted
        region, x0 = memo["region_try"]
        why = self._region_calls_why(region, x0)
        if why is None:
            why = self._region_copy_paths_why(region)
        if why is None and not isinstance(got, tuple):
            why = got  # an unresolved transfer: R is open
        if why is None:
            why = self._region_entered_why(region, x0)
        if why is not None:
            return self._region_refused(why)
        memo["region"] = (frozenset(region), x0)
        return memo["region"]

    def _region_refused(self, why):
        self.memo["region_why"] = why
        return None

    def _region_calls_why(self, region, x0):
        P = self.program()
        mine = P.mine
        calls, _moved, _entries, inside = self.proven_calls()
        for q in sorted(region):
            root = self.root(mine[q])
            if root in self.pw.CALL_ROOTS:
                if q not in calls:
                    return "%s: a copied CALL not followed: %s" % (
                        _shape(mine, q), self.memo.get(("call_why", q))
                        or self.memo.get("calls_why") or "its callee or return is unproven")
                if not calls[q][0] <= region or not (q + 1 in region or q + 1 == x0):
                    return "%s: its callee or the row after it leaves the " \
                        "added region" % _shape(mine, q)
            elif root == "RET" and not any(q in calls[c][1] for c in inside.get(q, ())):
                return "%s: a RET of the added region that no followed " \
                    "CALL returns through" % _shape(mine, q)
        return None

    def _region_copy_paths_why(self, region):
        for b in sorted(self.program().copy_land):
            if b in region:
                why_ = self.copy_brx_paths(b)
                if why_:
                    return why_
        return None

    def _region_entered_why(self, region, x0):
        P = self.program()
        mine = P.mine
        calls, _moved, _entries, inside = self.proven_calls()
        seen, todo = set(region), [x0]
        while todo:
            q = todo.pop()
            if q in seen or not 0 <= q < P.n:
                continue
            seen.add(q)
            nxt = self.succ(q)
            if self.root(mine[q]) == "RET":
                cs = [c for c in inside.get(q, ()) if q in calls[c][1]]
                if not cs:
                    return "%s: a RET outside the added region that no " \
                        "followed CALL proves (it lands where its " \
                        "register says)" % _shape(mine, q)
                nxt = nxt | {c + 1 for c in cs}
            # except into the dual exit block
            hit = (nxt & region) - self.exit_sink()
            if hit:
                return "%s: enters the added region at %s" % (_shape(mine, q), _shape(mine, min(hit)))
            todo.extend(nxt)
        return None


class _ControlProof:
    """P3 (``control_refusal``): each deletion, addition and rewrite of control is proven harmless or
    refused."""

    def new_edge(self, k, x):
        # a literal moved with its rows is the same edge
        P = self.program()
        origins = self.origins
        reg = self.closed_region()
        if reg is not None and k in reg[0] and (x in reg[0] or x == reg[1]):
            # the walk climbs the closed added region's rows
            return False
        if k in P.resumes:
            return self.new_resume(k, x)
        if self.root(P.mine[k]) not in ("BRA", "JMP"):
            return False  # jump tables: the records'
        o = origins[k]
        if o == "new" or origins[x] == "new":
            return True
        bo = int(o, 0)
        if bo % 16 or not 0 <= bo // 16 < len(P.base):
            return True
        bt = self.target_of(self.base_absolute(), bo // 16)
        return bt is None or int(origins[x], 0) != 16 * bt

    def new_resume(self, k, x):
        # a changed arming or rerouted path may give a BSYNC a resume that skips a definition
        self.program()
        origins = self.origins
        if origins[k] == "new" or origins[x] == "new":
            return True
        bk, bx = int(origins[k], 0), int(origins[x], 0)
        if bk % 16 or bx % 16:
            return True
        got = (self.base_pairs() or {}).get(bk // 16)
        return got is None or got[1] or bx // 16 not in got[0]

    def ret_base(self, t, k):
        m = _RET_BASE.match((t or "").strip())
        return None if m is None else (m.group(1), 16 * k + int(m.group(2), 16))

    def same_control(self, k, q):
        # a PC-relative literal names the same original row, a RET adds to the same pc, else the same
        # text
        P = self.program()
        origins = self.origins
        babsolute = self.base_absolute()
        me = self.st.PCREL_RE.match(_first(P.absolute[k]))
        mb = self.st.PCREL_RE.match(_first(babsolute[q]))
        if me is not None or mb is not None:
            if me is None or mb is None or " ".join(me.group("head").split()) \
                    != " ".join(mb.group("head").split()) \
                    or " ".join(me.group("tail").split()) != " ".join(mb.group("tail").split()):
                return False
            te, tb = self.target_of(P.absolute, k), self.target_of(babsolute, q)
            if te is None or tb is None:
                return False
            if not 0 <= tb < len(P.base):
                # off the function: the same address
                return not 0 <= te < P.n and te == tb and \
                    me.group("target") == mb.group("target") and k == q
            return 0 <= te < P.n and origins[te] != "new" and int(origins[te], 0) == 16 * tb
        re_, rb = self.ret_base(P.mine[k], k), self.ret_base(P.base[q], q)
        if re_ is not None or rb is not None:
            if re_ is None or rb is None or re_[0].split() != rb[0].split():
                return False
            pe = re_[1]
            if pe == rb[1] == 0:
                return True  # the function's first pc, both
            return pe % 16 == 0 and 0 <= pe // 16 < P.n and \
                origins[pe // 16] != "new" and int(origins[pe // 16], 0) == rb[1]
        return (P.mine[k] or "").split() == (P.base[q] or "").split()

    def kept_exit(self, q):
        # an unchanged unguarded EXIT has no successor
        P = self.program()
        return 0 <= q < P.n and self.origins[q] != "new" and not P.changed[q] \
            and self.root(P.mine[q]) == "EXIT" and not self.falls(P.mine[q])

    def exit_block(self, f):
        # every path from a new branch into f runs only new rows to an EXIT (ktime's exit hooks; the dual copy
        # allows a ``kept_exit``)
        P = self.program()
        mine, absolute, seen, todo = P.mine, P.absolute, set(), [f]
        while todo:
            q = todo.pop()
            if q in seen:
                continue
            if q is not None and self.kept_exit(q):
                seen.add(q)
                continue
            if q is None or not 0 <= q < P.n or self.origins[q] != "new":
                return False
            seen.add(q)
            t = mine[q]
            root = self.root(t)
            if root == "EXIT":
                if self.falls(t):
                    todo.append(q + 1)
                continue
            if root == "BRA":
                todo.append(self.target_of(absolute, q))
                if self.falls(t):
                    todo.append(q + 1)
                continue
            if self.is_control(t):
                return False
            todo.append(q + 1)
        if not self._every_row_exits(seen):
            return False
        self.memo[("exit_rows", f)] = frozenset(seen)
        return True

    def _every_row_exits(self, seen) -> bool:
        # a loop with no way out leaves lanes spinning
        P = self.program()
        mine, absolute = P.mine, P.absolute
        succ_ = {}
        for q in seen:
            t = mine[q]
            nx = []
            if self.root(t) == "BRA":
                nx.append(self.target_of(absolute, q))
            if self.root(t) not in ("BRA", "EXIT") or self.falls(t):
                nx.append(q + 1)
            succ_[q] = [x for x in nx if x in seen]
        exits = {q for q in seen if self.root(mine[q]) == "EXIT" or self.kept_exit(q)}
        grew = True
        while grew:
            grew = False
            for q in seen:
                if q not in exits and any(x in exits for x in succ_[q]):
                    exits.add(q)
                    grew = True
        return exits == seen

    def reachable(self, untaken=None, stop=frozenset()):
        # the rows a run reaches from row 0, never going from a branch row k to row untaken[k] and never into
        # a row of ``stop``; None when an unresolved transfer may land anywhere
        untaken = untaken or {}
        key = ("reach", frozenset(untaken.items()), frozenset(stop))
        memo = self.memo
        if key in memo:
            return memo[key]
        P = self.program()
        if P.opaque:
            memo[key] = None
            return None
        back = {c + 1 for c, t in enumerate(P.mine) if self.root(t) in self.pw.CALL_ROOTS}
        seen, todo = set(), [0]
        while todo:
            q = todo.pop()
            if q in seen or q in stop or not 0 <= q < P.n:
                continue
            seen.add(q)
            todo.extend(x for x in self.succ(q) if untaken.get(q) != x)
            if self.root(P.mine[q]) == "RET":
                todo.extend(back)
        memo[key] = frozenset(seen)
        return memo[key]

    def unreachable_trap(self, k):
        # the dual copy's mirror of the original's trailing trap runs on no path
        P = self.program()
        t = P.mine[k]
        if self.root(t) != "BRA" or self.falls(t) or self.target_of(P.absolute, k) != k:
            return False
        r = self.reachable()
        return r is not None and k not in r

    def hook_keeps_lanes(self, k):
        # an exit hook keeps the original's lanes when it diverts exactly those the EXIT after it
        # takes; otherwise only when nothing outside the sink depends on the lane set
        P = self.program()
        mine = P.mine
        g = self.pw.guard_text(mine[k])
        q = self.exit_after(k)
        if self.kept_exit(q):
            return True  # an unguarded EXIT takes every lane the hook may divert (ktime's P site)
        # the same guard is the same lanes only while nothing between writes its predicate (an EXIT
        # that never runs, `@!PT EXIT`, takes none), the added rows above the branch included: there the guard
        # is the edit's, as the P site's completion test is (a `@P2 BRA` after an ISETP of P2, in front of
        # `@P2 EXIT`, would send the voted lanes on past the EXIT)
        pg = re.fullmatch(r"@!?(U?P[0-6])", g) if g else None
        if pg is not None and self.exit_takes_its_guard(q) and self.pw.guard_text(mine[q]) == g:
            try:
                rewritten = any(pg.group(1) in self.writes(mine[x]) for x in range(self.site_top(k), q))
            except self.pw.Unread:
                rewritten = True  # an added row the data cannot read: not the same lanes, so the exit
                # protocol or the lane-set check below decides, and the site proof refuses a site it cannot read
            if not rewritten:
                return True  # it diverts exactly the EXIT's lanes
        if self.uniform_exit_hook(k):
            return True  # ktime's warp-uniform exit protocol
        sink = self.memo.get(("exit_rows", self.target_of(P.absolute, k)), frozenset())
        return not any(self.root(t) in _LANESET for x, t in enumerate(mine) if x not in sink)

    def exit_after(self, k):
        # the row an exit hook branching at row k stands before: the first after it that is no new row
        # transferring nothing
        P = self.program()
        q = k + 1
        while q < P.n and self.origins[q] == "new" and not self.is_control(P.mine[q]):
            q += 1
        return q

    def exit_takes_its_guard(self, q):
        # a kept, unchanged EXIT at q that takes every lane its guard names. The hook proofs read only the
        # guard, so an EXIT whose own predicate operand may be false (`EXIT !PT` takes no lane, `EXIT P1` only
        # those where P1 holds) is no EXIT they may match. Its guard is cut off first; a guard
        # the cut misses keeps may_skip true, so it fails closed.
        P = self.program()
        return q < P.n and self.origins[q] != "new" and not P.changed[q] and self.root(P.mine[q]) == "EXIT" \
            and not self.st.may_skip(_EXIT_GUARD.sub("", (P.mine[q] or "").split(";", 1)[0], count=1))

    def uniform_exit_hook(self, k):
        # ktime's warp-uniform exit protocol: the counted exit hook whose branch is row k (``hook_site``)
        # sends the warp to its sink only when no lane of the live mask URm is left once it removed the lanes
        # its vote names, which are exactly those its EXIT ends. URm holds every live lane, which
        # ``live_mask_why`` proves of the whole program, so no lane the EXIT keeps is diverted.
        site = self.hook_site(k)
        if site is None:
            return False
        why = self.live_mask_why(site.urm)
        if why is not None:
            self.memo["hook_why"] = (k, why)  # _added_control_why quotes it
            return False
        return True

    def hook_site(self, k):
        # the ``_HookSite`` of ktime's counted exit hook whose branch is row k, or None:
        #     VOTEU.ANY URb, UPT, Pe
        #     ULOP3.LUT UPy, URm, URm, URb, URZ, 0x30, !UPT    (URm &= ~URb)
        #     BRA.U !UPy, <sink>                              (row k)
        # or, on a vector P where no UP is free (ktime's exit kit, ``EpilogueKit.vote_p``):
        #     VOTEU.ANY URb, UPT, Pe
        #     ULOP3.LUT URm, URm, URb, URZ, 0x30, !UPT         (URm &= ~URb)
        #     ISETP.EQ.U32.AND Pk, PT, RZ, URm, PT            (no lane of URm left)
        #     @Pk BRA <sink>                                  (row k)
        # then only new rows that transfer nothing, up to the row the site stands in front of. From there the
        # lanes the site counts run kept rows to an EXIT that ends them (``exit_lanes``: the site's own EXIT,
        # or the BSYNC or WARPSYNC.COLLECTIVE ktime moves it in front of, or a copy's edge into one, ktime's
        # C8), which says those lanes as a conjunction of vector-P guards. The vote names exactly them
        # (``vote_names``): PT before an EXIT that takes every lane, Pe before `@Pe EXIT`, !Pe before
        # `@!Pe EXIT`, or a dead vector P ktime's PLOP3s join several guards in. No row from the vote to the
        # rows that read those guards writes one, none but the ULOP3 writes URm, none from the vote to the
        # branch is entered but from the row above it, every vector register the site's rows write is dead after
        # them, and no kept row reads a uniform one (``site_writes_dead``). A row the data cannot read leaves the
        # hook unknown.
        key = ("hook_site", k)
        if key not in self.memo:
            try:
                self.memo[key] = self._hook_site(k)
            except self.pw.Unread:
                self.memo[key] = None
        return self.memo[key]

    def exit_lanes(self, q):
        # (the EXIT, the literals, the rows on the way) or None: every lane at row q for which all literals
        # hold (vector Ps, each (register, holds when true)) runs the rows on the way, once each, and leaves
        # at that EXIT. A lane for which one fails may stay, or leave uncounted, which only keeps it in the
        # live mask. Each row is a kept one of these, and a row met twice refuses (a cycle):
        #   - the EXIT, which takes its guard (``exit_takes_its_guard``); its guard is a literal;
        #   - a BRA to a fixed target (``_COPY_BRANCH``), or an unguarded BRA.U (``_COPY_JUMP_U``): its guard
        #     and its predicate operand are literals, and the lanes go on at its target;
        #   - an unguarded BSYNC whose only successor is the next row (``succ``, from the pairing): the lanes
        #     go on there;
        #   - an unguarded WARPSYNC.COLLECTIVE whose region, up to the row it names, is kept NOPs and shuffles
        #     (``_REGION_BODY_ROOTS``, rows a warp sent to its exit block early may skip) and then the one
        #     ENDCOLLECTIVE that closes it alone: every lane goes on at that row.
        # A guard is read from the row's text: `@PT` and `@UPT` hold in every lane, and any guard but a vector
        # P's refuses, `@!PT`, which no lane takes, among them.
        # These are the rows ktime puts between a counting site and its EXIT (it moves the site in front of
        # such a BSYNC or WARPSYNC.COLLECTIVE) and the edges its copies stand in front of (C8,
        # ktime/driver/cfgfacts.py:_site_copies). A kept branch the edit points elsewhere than its original row
        # fails ``_edited_control_why``'s edge checks anyway. Still refused, each with a reason: a
        # uniform guard or operand, which another group of the warp could rewrite between the vote and the row
        # that reads it; a BRA.U under a vector P, whose `.U` is only the compiler's promise that the guard is
        # uniform; and a copy's JMP, CALL or RET edge, which no tested layout follows yet.
        P = self.program()
        mine, literals, path, seen = P.mine, set(), [], set()

        def literal(guard):
            # adds a vector-P guard (`@P0`, `@!P0`) or operand (`P0`, `!P0`) to the literals; False for any other
            g = _P_GUARD.fullmatch(guard if guard.startswith("@") else "@" + guard)
            if g is not None:
                literals.add((g.group(2), not g.group(1)))
            return g is not None

        while q is not None and 0 <= q < P.n and q not in seen and self.origins[q] != "new":
            seen.add(q)
            t = mine[q]
            head = (t or "").split(";", 1)[0]
            cut = _ANY_GUARD.match(head)
            guard = cut.group(0).strip() if cut else ""
            if guard in ("@PT", "@UPT"):
                guard = ""
            elif guard and not literal(guard):
                return None
            if self.exit_takes_its_guard(q):
                return (q, frozenset(literals), tuple(path)) if guard or self.kept_exit(q) else None
            path.append(q)
            body = head[cut.end():].strip() if cut else head.strip()
            root = self.root(t)
            mb = _COPY_BRANCH.match(body)
            if mb is not None or (not guard and _COPY_JUMP_U.match(body)):
                if mb is not None and mb.group(2) and not literal(mb.group(1) + mb.group(2)):
                    return None
                q = self.target_of(P.absolute, q)
            elif guard:
                return None
            elif root == "BSYNC":
                q = q + 1 if not P.refuse and self.succ(q) == {q + 1} else None
            elif root == "WARPSYNC" and ".COLLECTIVE" in body:
                # the region's ENDCOLLECTIVE goes back to this WARPSYNC or on to its label alone (``P.own``
                # holds those pairs), and a warp that has not converged branches to the label straight away
                lab = P.label.get(q)
                end = lab - 1 if lab is not None else None
                if end is None or end <= q or tuple(P.own.get(end) or ()) != (q, lab) \
                        or self.origins[end] == "new" or self.root(mine[end]) != "ENDCOLLECTIVE" \
                        or _ANY_GUARD.match(mine[end] or "") \
                        or any(self.origins[r] == "new" or self.root(mine[r]) not in _REGION_BODY_ROOTS
                               for r in range(q + 1, end)):
                    return None
                path.extend(range(q + 1, lab))
                q = lab
            else:
                return None
        return None

    def vote_names(self, j, literals) -> bool:
        # does the hook's vote at row j ballot exactly the lanes where every literal holds? Its predicate is read
        # as a truth table over the literals' registers, as they stand at the vote (no row from it to the rows
        # that read them writes one, ``_hook_site``): PT, one of those registers, or else a vector P that
        # ktime's join PLOP3s (``_JOIN_PLOP3``) set from them in the new rows above the vote that transfer
        # nothing. A source's bit in a PLOP3's index is 4, 2 or 1 by position, as ktime's epilogue writes the
        # table. Those rows are read only for such a P, and only the site's own (``site_head``), whose writes
        # ``site_writes_dead`` checks. Any other write of a P leaves it unknown, a write of a
        # literal's register leaves every P computed before it unknown, and an unknown predicate names no lanes
        # the proof can check.
        P = self.program()
        mine = P.mine
        mv = _HOOK_VOTE.match((mine[j] or "").split(";", 1)[0])
        if mv is None:
            return False
        regs = sorted({r for r, _ in literals})
        cases = frozenset(itertools.product((False, True), repeat=len(regs)))
        want = frozenset(c for c in cases if all(c[regs.index(r)] == holds for r, holds in literals))
        bare = {r: frozenset(c for c in cases if c[i]) for i, r in enumerate(regs)}
        known = dict(bare)

        def table(s):
            # the truth table of a source or vote operand, or None when it is unknown
            v = cases if s.lstrip("!") == "PT" else known.get(s.lstrip("!"))
            return v if v is None or not s.startswith("!") else cases - v

        op = mv.group(2).lstrip("!")
        if op not in ("PT", *regs):
            joined = {}
            for x in range(self.site_head(j), j):
                w = self.writes(mine[x])
                mj = _JOIN_PLOP3.match((mine[x] or "").split(";", 1)[0])
                ins = [table(s) for s in mj.group(2, 3, 4)] if mj else None
                if any(r in w for r in regs):
                    known = dict(bare)
                for r in w:
                    known.pop(r, None)
                known.update(bare)
                if ins is not None and None not in ins and mj.group(1) not in bare:
                    lut = int(mj.group(5), 16)
                    known[mj.group(1)] = frozenset(
                        c for c in cases if lut >> (4 * (c in ins[0]) + 2 * (c in ins[1]) + (c in ins[2])) & 1)
                    joined[mj.group(1)] = x
            # (that the join's P is dead where it is written, as ktime picks it, ``_hook_site`` checks with every
            # other register the site's rows write)
            if op not in joined:
                return False
        return table(mv.group(2)) == want

    def site_top(self, j):
        # the first of the new rows that transfer nothing right above row j, from the nearest a transfer may
        # enter, since a lane entering there skips the rows above it: a site's rows, from its join to its vote
        P = self.program()
        top, landed = j, self.landed_rows()
        while top > 0 and top not in landed and self.origins[top - 1] == "new" \
                and not self.is_control(P.mine[top - 1]):
            top -= 1
        return top

    def site_head(self, j):
        # the first row of the site whose vote is row j: the NOPs, join PLOP3s and P save's P2R ktime puts right
        # above the vote, no higher than ``site_top``. ``vote_names`` reads a join and ``site_writes_dead``
        # checks writes over these same rows, so a join above a MOV cannot certify the vote while the write
        # check, stopping at the MOV, never sees its write
        mine, head, top = self.program().mine, j, self.site_top(j)
        while head > top:
            above = (mine[head - 1] or "").split(";", 1)[0]
            if not (self.root(above) == "NOP" or _JOIN_PLOP3.match(above) or _P_SAVE.match(above)):
                break
            head -= 1
        return head

    def kept_rw(self, t):
        # (the registers kept row t reads, those it replaces whole where its guard holds), or None when the
        # data cannot read it. A partial write (a byte-masked MOV, a sub-register) replaces nothing
        # (rsi_core.sass_text.definite_writes). An unread row on the allow-list (``allowed_unread``) reads
        # what the classifier's rule says and replaces nothing.
        try:
            return self.sources(t), self.st.definite_writes(t, self.writes(t))
        except self.pw.Unread:
            got = self.allowed_unread(t)
            return None if got is None else (frozenset(got[0]), frozenset())

    def allowed_unread(self, t):
        # the classifier's (reads, writes) for a row the data cannot read, on the allow-list: every uniform
        # register its text names sits inside an address operand (``_ADDRESS_OPERAND``), and the rule writes
        # none. None for any other unread row.
        rule = getattr(getattr(self.reading, "rw", None), "rule", None)
        got = rule(t) if rule is not None and self.uniform_only_in_addresses(t) else None
        if got is None or any(_UNIFORM_REG.match(r) for r in got[1]):
            return None
        return got

    def kept_reader(self, r):
        # the first kept row of the function that reads register r, as (row, True), or that the data cannot
        # read (off the allow-list), as (row, False); None when there is none
        key = ("kept_reader", r)
        if key not in self.memo:
            found = None  # stored only after the whole walk, so a walk cut short never reads as "no reader"
            for x, t in enumerate(self.program().mine):
                if self.origins[x] == "new":
                    continue
                rw = self.kept_rw(t)
                if rw is None or r in rw[0]:
                    found = (x, rw is not None)
                    break
            self.memo[key] = found
        return self.memo[key]

    def dead_after(self, x, r) -> bool:
        # is vector register ``r``, which the new row x writes, dead there: does no kept row read it, on any
        # path from x, before a kept row replaces it whole and unguarded (``kept_rw``)? A kept row the data
        # cannot read, a path off the rows, an unresolved transfer, an external callee and a RET whose CALL is
        # not proven count as reads; a proven RET goes on after each CALL it returns to, and a BSSY, which
        # transfers nothing, at the next row. New rows are not read: they are the edit's own, each held to its
        # own proof.
        key = ("dead_after", x, r)
        if key in self.memo:
            return self.memo[key]
        P = self.program()
        dead, seen, todo = not P.opaque, {x}, [x]
        while dead and todo:
            q = todo.pop()
            t = P.mine[q]
            nxt = self.succ(q)
            if -1 in nxt or q in P.ext:
                dead = False
                break
            if self.origins[q] != "new" and self.root(t) == "RET":
                # succ() has no edge back to the caller: the rows after the CALLs this RET returns to, or a
                # callee's join could reach the caller's bounds check uncounted
                after = self._followed_return(q)
                if after is None:
                    dead = False
                    break
                nxt = {c + 1 for c in after} | ({q + 1} if self.falls(t) else set())
            elif self.origins[q] != "new" and self.root(t) == "BSSY":
                nxt = {q + 1}  # succ() adds its label, which only the region's own rows lead to
            for s in nxt - seen:
                seen.add(s)
                if self.origins[s] != "new":
                    rw = self.kept_rw(P.mine[s])
                    if rw is None or r in rw[0]:
                        dead = False
                        break
                    if r in rw[1] and not _ANY_GUARD.match(P.mine[s] or ""):
                        continue  # replaced before any read on this path
                todo.append(s)
        self.memo[key] = dead
        return dead

    def site_writes_dead(self, j, k, q, pk) -> bool:
        # does the site whose vote is row j and whose branch is row k, in front of row q, change nothing a kept
        # row reads? Its rows run from ``site_head`` to q, as ktime picks the registers they write: its join P,
        # ballot, live mask, flag, exit word and save register.
        #   - A uniform register (UR, UP) is one for the whole warp, and while this group of the warp is between
        #     the site and its EXIT another group may run any kept row, so no kept row of the function may read
        #     one the site writes, the live mask URm among them (a copy's exit word could reach a BRXU's table
        #     index on another arm, and a kept row could read the narrowed mask).
        #   - A vector register is each lane's own, so it must be dead where it is written (``dead_after``), but
        #     Pk at the two rows THE P SAVE covers: given a P2R of Pk alone into Rs above the vote and Rs not
        #     written again before the branch, the completion test's write of Pk and the ISETP that sets Pk back
        #     from Rs right after the branch. Any other write of Pk is checked as any write is, since the save
        #     would keep its value, not the kernel's.
        # Without these checks a join's other P, a join into a guard the vote names, or the P site's completion
        # test could overwrite a kernel predicate and take lanes past a bounds check, and a join into Pk above
        # the save would be excused with the rows the save covers. A refusal says why in
        # memo[("site_why", k)], which ``_added_control_why`` quotes.
        P = self.program()
        mine = P.mine

        def head(x):
            return (mine[x] or "").split(";", 1)[0]

        def completion_test(x):
            mi = _HOOK_ISETP.match(head(x))
            return mi is not None and mi.group(1) == pk

        first = self.site_head(j)
        saved = set()   # the rows whose write of Pk the save puts back
        restore = _P_RESTORE.match(head(k + 1)) if pk is not None and k + 1 < q else None
        if restore is not None and restore.group(1) == pk:
            rs, saves = restore.group(2), []
            for x in range(first, j):
                ms = _P_SAVE.match(head(x))
                if ms is not None and ms.group(1) == rs and int(ms.group(2), 16) == 1 << int(pk[1:]):
                    saves.append(x)
            if saves and not any(rs in self.writes(mine[x]) for x in range(saves[-1] + 1, k + 1)):
                # the branch reads the last completion test above it (``_hook_site`` checks that it is one)
                saved = {k + 1, *[x for x in range(j + 1, k) if completion_test(x)][-1:]}
        for x in range(first, q):
            for r in self.writes(mine[x]) - _CONSTANT_REGS:
                if _UNIFORM_REG.match(r):
                    reader = self.kept_reader(r)
                    if reader is not None:
                        y, read = reader
                        self.memo[("site_why", k)] = (
                            "its %s writes %s, one register for the whole warp, which %s" % (
                                _shape(mine, x), r, "%s reads" % _shape(mine, y) if read
                                else "the data cannot tell whether %s reads" % _shape(mine, y)))
                        return False
                elif not (r == pk and x in saved) and not self.dead_after(x, r):
                    self.memo[("site_why", k)] = "its %s writes %s, which a kept row may read after it" \
                        % (_shape(mine, x), r)
                    return False
        return True

    def _hook_site(self, k):
        P = self.program()
        mine = P.mine
        head = (mine[k] or "").split(";", 1)[0]
        m, mp = _HOOK_BRA.match(head), _HOOK_PBRA.match(head)
        if self.origins[k] != "new" or (m is None and mp is None):
            return None
        q = self.exit_after(k)
        lanes = self.exit_lanes(q)
        if lanes is None:
            return None
        literals, path = lanes[1], lanes[2]
        # the registers of the guards the lanes leave by, which every write check below names
        regs = {r for r, _ in literals}
        if any(r in self.writes(mine[x]) for x in list(range(k + 1, q)) + list(path) for r in regs):
            return None  # a guard rewritten between the hook's branch and the row that reads it
        # flag: the ULOP3's predicate output (UP site), or URm once the ISETP names it (P site)
        flag, pk = (m.group(1) if m else None), (None if m else mp.group(1))
        j, ulop = k - 1, None
        while j >= 0 and self.origins[j] == "new" and not self.is_control(mine[j]):
            t = (mine[j] or "").split(";", 1)[0]
            w = self.writes(mine[j])
            if any(r in w for r in regs):
                return None  # a guard rewritten after the vote
            if ulop is None:
                if flag is None:
                    if pk in w:
                        mi = _HOOK_ISETP.match(t)
                        if mi is None or mi.group(1) != pk:
                            return None
                        flag = mi.group(2)
                elif flag in w:
                    if m is not None:
                        mu = _HOOK_ULOP.match(t)
                        ulop = mu and (mu.group(1), mu.group(2), mu.group(3), mu.group(4))
                    else:
                        mu = _HOOK_ULOP_UR.match(t)
                        ulop = mu and (mu.group(1), mu.group(1), mu.group(2), mu.group(3))
                    # URm narrowed by a ballot in another register
                    if not ulop or ulop[0] != flag or ulop[1] != ulop[2] or ulop[3] == ulop[1]:
                        return None
                    # URm rewritten after this hook narrows it leaves this site's lanes right but hands
                    # the next hook another mask: no row from here to the EXIT may write it.
                    # Row k is the hook's own branch, matched above, which writes no UR.
                    urm, narrow = ulop[1], j
                    if any(urm in self.writes(mine[x]) for x in range(j + 1, q) if x != k):
                        return None
            else:
                if urm in w:
                    return None  # the live mask URm written between the vote and the ULOP3
                if ulop[3] in w:
                    mv = _HOOK_VOTE.match(t)
                    if mv is None or mv.group(1) != ulop[3] or not self.vote_names(j, literals):
                        return None
                    # a lane that entered past the vote would narrow URm by another group's ballot
                    if any(x in self.landed_rows() for x in range(j + 1, k + 1)):
                        return None
                    if not self.site_writes_dead(j, k, q, pk):
                        return None
                    return _HookSite(vote=j, narrow=narrow, urm=urm, urb=ulop[3],
                                     flag=m.group(1) if m else None)
            j -= 1
        return None

    def callee_entries(self):
        # the row each CALL enters
        if "callee_entries" not in self.memo:
            P = self.program()
            calls = [c for c, t in enumerate(P.mine) if self.root(t) in self.pw.CALL_ROOTS]
            self.memo["callee_entries"] = frozenset(self.target_of(P.absolute, c) for c in calls)
        return self.memo["callee_entries"]

    def landed_rows(self):
        # the rows a transfer may enter other than from the row above: the recorded landings and every CALL's
        # callee entry
        return frozenset(self.program().jumps) | self.callee_entries()

    def uniform_transfer(self, t):
        # a transfer every launched lane takes together while all of them are active:
        # an unpredicated BRA, a BRA.U on a uniform predicate (``_ENTRY_BRA``,
        # ``_ENTRY_UP_BRA``), and a `.ANY` vote branch guarded by any predicate, which every active lane takes
        # or none does (``_ENTRY_ANY_BRA``; rsi_core.sass_text.any_branch, the reported case;
        # sass-isa/schemas/sm_100a/modifier_names.json and sm_120a's give BRA the modifier ANY, and none
        # named ALL)
        return bool(_ENTRY_BRA.match(t or "") or _ENTRY_UP_BRA.match(t or "")) \
            or bool(_ENTRY_ANY_BRA.match(t or "") and self.st.any_branch(t))

    def entry_rows(self, urm):
        # (1) the entry path: from row 0 through rows that transfer nothing
        # and through ``uniform_transfer``s, each followed to every target, up to an entry ballot ``VOTEU.ANY
        # URm, UPT, PT``; any other control row ends a path. -> (the rows of the paths that lead to a ballot,
        # the ballots included; the ballots), or (None, why not). Every launched lane is active at row 0 and
        # none of these rows can split or end them, so each ballot names them all. A path that reaches no
        # ballot (the dual copy's branch to the original) holds no entry row, and ``_live_mask_refusal`` refuses a hook
        # such a path reaches. No row of these paths is entered from anywhere else a run reaches, nor from a
        # ballot, so they run once, before it.
        P = self.program()
        mine, absolute, n = P.mine, P.absolute, P.n
        nexts, ballots, ends, todo = {}, set(), set(), [0]
        while todo:
            q = todo.pop()
            if q in nexts or q in ends or not 0 <= q < n:
                continue
            t = mine[q]
            mb = _BALLOT_ALL.match(t or "")
            if mb is not None and mb.group(1) == urm:
                ballots.add(q)
                nexts[q] = ()
            elif not self.is_control(t):
                nexts[q] = (q + 1,)
            elif self.uniform_transfer(t):
                nexts[q] = (self.target_of(absolute, q),) + ((q + 1,) if self.falls(t) else ())
            else:
                ends.add(q)
                continue
            todo.extend(x for x in nexts[q] if x is not None)
        if not ballots:
            return None, "no `VOTEU.ANY %s, UPT, PT` sets it on the entry path from row 0, which ends at %s" \
                % (urm, _shape(mine, min(ends) if ends else n - 1))
        into: dict = {}
        for q, nx in nexts.items():
            for x in nx:
                into.setdefault(x, []).append(q)
        lead, todo = set(ballots), list(ballots)
        while todo:
            for q in into.get(todo.pop(), ()):
                if q not in lead:
                    lead.add(q)
                    todo.append(q)
        # A row above that no run from row 0 reaches enters nothing: ptxas pads a function after its trap with
        # NOPs, and in the dual copy they fall into the copy's head. The row after a CALL still counts, since a RET may
        # land there.
        live = self.reachable()
        live = range(n) if live is None else live
        for x in sorted(lead):
            above = mine[x - 1] if x > 0 else None
            falls_in = x > 0 and (self.falls(above) or self.root(above) not in _END_ROOTS) \
                and (x - 1 in live or self.root(above) in self.pw.CALL_ROOTS)
            sources = list(P.jumps.get(x, ())) + ([x - 1] if falls_in else [])
            if x in self.callee_entries() or any(s not in lead or s in ballots for s in sources):
                return None, "the entry path's %s is entered from outside it or from a ballot" \
                    % _shape(mine, x)
        return frozenset(lead), frozenset(ballots)

    def live_mask_why(self, urm):
        # None when the live mask URm holds every live lane wherever a counted exit hook reads it, else why
        # not. A write of URm is allowed only as (1) a row on the entry path (``entry_rows``) up to
        # and including the entry ballot ``VOTEU.ANY URm, UPT, PT``, which must be there and come before
        # every hook, (2) the narrowing ULOP3 of a hook ``hook_site`` matches, or (3) a row no run reaches
        # from row 0 without taking one of those hooks' branches: a hook branches only once URm is empty, when
        # every live lane is leaving, so no hook reads URm after. The hooks' ballot registers and UP flags are
        # held to the same three cases, their votes and ULOP3s in place of the narrowing. Anything else
        # refuses, and so does a row whose writes the data cannot read, unless ``uniform_writes`` admits it.
        # Once per URm.
        key = ("live_mask", urm)
        if key not in self.memo:
            mine = self.program().mine
            try:
                why = self._live_mask_refusal(urm)
            except self.pw.Unread as e:
                at = next((x for x, t in enumerate(mine) if t == e.text), None)
                why = "the data cannot read %s" % _shape(mine, at)
            self.memo[key] = why and "the live mask %s may not hold every live lane: %s" % (urm, why)
        return self.memo[key]

    def _live_mask_refusal(self, urm):
        P = self.program()
        mine, n = P.mine, P.n
        if P.opaque:
            return "%s, so no run from row 0 is known" % (P.why_opaque or "an unresolved transfer")
        # (1) the entry path and its ballots
        entry, ballots = self.entry_rows(urm)
        if entry is None:
            return ballots  # (why not)
        # (2) the hooks that keep URm to the live lanes, and (3) the rows a run reaches before one branched (a
        # branch to the row after it is its fall-through too). Only a hook whose branch goes to an exit block
        # counts for (3), since only there do the lanes it sends leave.
        hooks = {k: self.hook_site(k) for k in range(n)}
        hooks = {k: site for k, site in hooks.items() if site is not None and site.urm == urm
                 and self.exit_block(self.target_of(P.absolute, k))}
        # a hook a run reaches without passing a ballot would read a URm no ballot set
        before = self.reachable(stop=ballots)
        for site in hooks.values():
            if site.vote in before:
                return "%s, a counted exit hook's vote, runs on a path from row 0 that passes no entry " \
                    "ballot" % _shape(mine, site.vote)
        untaken = {k: self.target_of(P.absolute, k) for k in hooks}
        reached = self.reachable({k: t for k, t in untaken.items() if t != k + 1})
        # The warp-wide registers a hook reads, and the rows that may write them: URm the narrowing ULOP3s,
        # a ballot register URb the votes, and a flag UPy the ULOP3s that set it. A hook's own rows write and
        # read them in order (``hook_site``), but another group of the warp may run between its vote and its
        # branch, so a write anywhere else could hand it a forged ballot or flag. Another
        # hook's writes are safe: every ballot names only lanes that leave, so URm keeps every live lane.
        writers = {urm: set()}
        for site in hooks.values():
            writers[urm].add(site.narrow)
            writers.setdefault(site.urb, set()).add(site.vote)
            if site.flag is not None:
                writers.setdefault(site.flag, set()).add(site.narrow)
        for x in sorted(reached):
            if x in entry:
                continue
            w = self.uniform_writes(mine[x])
            for reg, allowed in writers.items():
                if reg in w and x not in allowed:
                    return "%s writes %s, and a run from row 0 reaches that row before any counted exit " \
                        "hook branched" % (_shape(mine, x), reg)
        return None

    def uniform_writes(self, t):
        # The uniform registers (UR, UP) row t writes, which is all the live-mask check reads. A row the data
        # cannot read writes none only on the allow-list (``allowed_unread``). Any other unread
        # row raises Unread again.
        try:
            w = self.writes(t)
        except self.pw.Unread:
            if self.allowed_unread(t) is None:
                raise
            return frozenset()
        return frozenset(r for r in w if _UNIFORM_REG.match(r))

    def uniform_only_in_addresses(self, t):
        # every uniform register row t's text names, its guard included, sits inside an address operand
        m = _ROW_HEAD.match((t or "").split(";", 1)[0].strip())
        if m is None:
            return False
        head, rest = m.group(1), m.group(2)
        outside = [head] + [op for op in (self.st.split_operands(rest) if rest else [])
                            if not _ADDRESS_OPERAND.match(op)]
        return not any(_UNIFORM_REG.search(x) for x in outside)

    def inner_branch(self, q):
        # deleting a run that ends in inline SASS's exact marker loop tail, entered only at its top,
        # falling through at its bottom and dead after (``run_dead``) adds and removes no path the
        # dispatch can tell
        P = self.program()
        base, kept = P.base, P.kept
        if self.root(base[q]) != "BRA":
            return False
        lo = hi = q
        while lo > 0 and 16 * (lo - 1) not in kept:
            lo -= 1
        while hi + 1 < len(base) and 16 * (hi + 1) not in kept:
            hi += 1
        key = ("inner", lo)
        if key in self.memo:
            return self.memo[key]
        self.memo[key] = False
        babsolute = self.base_absolute()
        if hi + 1 >= len(base) or not (self.falls(base[hi]) or self.root(base[hi]) not in _END_ROOTS):
            return False
        for b in range(lo, hi + 1):
            t = base[b]
            if self.root(t) in _RUN_BANNED:
                return False
            if self.is_control(t) and b != hi:
                return False  # the marker tail's BRA is its only control
        if not self.marker_tail(lo, hi):
            return False
        if not self._run_entered_at_top(lo, hi, babsolute):
            return False
        if not self.run_dead(lo, hi):
            return False
        self.memo[key] = True
        return True

    def _run_entered_at_top(self, lo, hi, babsolute) -> bool:
        base = self.program().base
        recorded = {int(b_) for b_ in (self.records or {})}
        for b, t in enumerate(babsolute):
            if self.root(base[b]) in ("BRX", "BRXU", "JMX", "JMXU") and 16 * b not in recorded:
                return False
            if lo <= b <= hi:
                continue
            tb = self.target_of(babsolute, b)
            if tb is not None and lo <= tb <= hi:
                return False
        for _b, ts in (self.records or {}).items():
            if any(int(t_) % 16 or lo <= int(t_) // 16 <= hi for t_ in ts):
                return False
        return True

    def marker_tail(self, lo, hi):
        # ptxas's ``} while (clock() & 3);``: no slice proves "waits on time", the repo's template can
        base = self.program().base

        def row(x):
            return (base[x] or "").split(";", 1)[0].strip()
        if hi - 2 < lo:
            return False
        bra, pred = _MARKER_TAIL[2].match(row(hi)), _MARKER_TAIL[1].match(row(hi - 1))
        c = hi - 2
        while c >= lo and row(c) == "NOP":  # sm_100a: S2UR, NOP, ULOP3
            c -= 1
        clock = _MARKER_TAIL[0].match(row(c)) if c >= lo else None
        if bra is None or pred is None or clock is None:
            return False
        if pred.group("ur") != clock.group("ur") or \
                (bra.group("up") or bra.group("gup")) != pred.group("up"):
            return False
        tb = self.target_of(self.base_absolute(), hi)
        return tb is not None and lo <= tb <= c

    def wide_ur_kills(self, t):
        # _pw._kills names UR4 alone for ``LDCU.64 UR4``: name the whole vector (k_both's row 87)
        if self.pw.guard_text(t) is not None:
            return frozenset()
        m = _WIDE_UR_LOAD.match((t or "").split(";", 1)[0])
        if m is None:
            return frozenset()
        mods = m.group(1).split(".")
        w = 4 if "128" in mods else 2 if "64" in mods else 1
        b = int(m.group(2))
        if b % w or b + w > 63:
            return frozenset()
        return frozenset("UR%d" % (b + i) for i in range(w)) & self.writes(t)

    def run_dead(self, lo, hi):
        P = self.program()
        wrote = set()
        for b in range(lo, hi + 1):
            wrote |= self.writes(P.base[b])
        if not wrote:
            return True
        start = 0 if lo == 0 else self.row_of.get(16 * (lo - 1))
        if start is None:
            return False
        start = start + (1 if lo else 0)
        # the walk's states are (row, the followed CALLs it entered): a callee it entered by a CALL
        # returns to that CALL's next row alone (pristine_waiver.call_context_step)
        callee_of = {c: e for e, cs in self.proven_calls()[2].items() for c in cs}
        live_at: dict[tuple, frozenset] = {}
        todo = [(start, (), frozenset(wrote))]
        while todo:
            k, st, live = todo.pop()
            if not 0 <= k < P.n:
                if live:
                    return False  # off the function: not dead
                continue
            seen = live_at.get((k, st), frozenset())
            if live <= seen:
                continue
            live = live | seen
            live_at[(k, st)] = live
            t = P.mine[k]
            if self.sources(t) & live:
                return False
            if k in P.ext:
                return False  # an external callee may read anything
            nxt_live = frozenset(live - self.pw._kills(self.reading, t) - self.wide_ur_kills(t))
            if not nxt_live:
                continue
            if self.root(t) == "RET":
                # a branch into the callee may carry another return pc
                after = self._followed_return(k)
                if after is None:
                    return False
                rets = [c + 1 for c in after]
                nxt = self.pw.call_context_step(
                    k, rets + ([k + 1] if self.falls(t) else []), st, returns=rets)  # a guarded RET falls
            else:
                nxt = self.pw.call_context_step(k, sorted(self.succ(k)), st, callee=callee_of.get(k))
            for x, st2 in nxt:
                todo.append((x, st2, nxt_live))
        return True

    def _followed_return(self, k):
        P = self.program()
        calls, _moved, _entries, inside = self.proven_calls()
        cs = [c for c in inside.get(k, ()) if k in calls[c][1]]
        if not cs:
            return None
        rows_c = set().union(*(calls[c][0] for c in cs))
        for q_ in rows_c:
            into = list(P.jumps.get(q_, ()))
            if q_ > 0 and (self.falls(P.mine[q_ - 1]) or self.root(P.mine[q_ - 1]) not in _END_ROOTS):
                into.append(q_ - 1)
            if any(x not in rows_c for x in into):
                return None
        return cs

    def control_refusal(self):
        # any control edit may open a path the walk does not read, so the walk needs the original's
        # control
        P = self.program()
        if P.refuse:
            return self._unpaired_why()
        return self._deleted_control_why() or self._edited_control_why() or self._unproven_ret_why()

    def _unpaired_why(self):
        # the added region names the row left unpaired
        P = self.program()
        try:
            self.closed_region()
        except self.pw.Unread:
            pass
        got = self.memo.get("region_why")
        if got and got != P.refuse:
            return "%s; the added region is not closed: %s" % (P.refuse, got)
        return P.refuse

    def _deleted_control_why(self):
        # a deleted bounds check runs the dispatch on indices the table excludes
        P = self.program()
        for q, t in enumerate(P.base):
            if 16 * q not in P.kept and self.is_control(t) and not self.inner_branch(q):
                return "base control %s deleted" % _shape(P.base, q)
        return None

    def _edited_control_why(self):
        P = self.program()
        mine, base = P.mine, P.base
        for k, o in enumerate(self.origins):
            t = mine[k]
            if o == "new":
                why = self._added_control_why(k, t)
                if why:
                    return why
                continue
            bo = int(o, 0)
            if bo % 16 or not 0 <= bo // 16 < len(base):
                if self.is_control(t):
                    return "control %s has no base row" % _shape(mine, k)
                continue
            if (self.is_control(t) or self.is_control(base[bo // 16])) \
                    and not self.same_control(k, bo // 16):
                return "control %s rewritten" % _shape(mine, k)
        return None

    def _added_control_why(self, k, t):
        P = self.program()
        root = self.root(t)
        if not self.is_control(t) or root == "EXIT":
            return None
        if root == "BAR" and _BAR_FIXED.match(_first(t)):
            # it cannot pick which lanes reach the dispatch
            return None
        if self.unreachable_trap(k):
            return None  # on no path
        reg = self.closed_region()
        if reg is not None and k in reg[0]:
            return None  # the closed added region's
        if root == "BRA" and self.exit_block(self.target_of(P.absolute, k)) and self.hook_keeps_lanes(k):
            return None
        if self.memo.get("region_why"):
            # ktime quotes the region's own refusal
            why = "control %s added; the added region is not closed: %s" \
                % (_shape(P.mine, k), self.memo["region_why"])
        else:
            why = "control %s added" % _shape(P.mine, k)
        hook = self.memo.get("hook_why")
        if hook is not None and hook[0] == k:
            why = "%s; %s" % (why, hook[1])  # the live mask its exit hook reads
        if self.memo.get(("site_why", k)):
            why = "%s; the counting site of this exit hook may change what the kernel reads: %s" \
                % (why, self.memo[("site_why", k)])
        # the structured fact: this reason is an added control row (landings.Dropped.added_row)
        self.memo["added_control"] = (why, k)
        return why

    def _unproven_ret_why(self):
        P = self.program()
        mine = P.mine
        calls = self.proven_calls()[0]
        followed = {q for v in calls.values() for q in v[1]}
        moved = any(o == "new" for o in self.origins) or len(P.kept) != len(P.base)
        for k, t in enumerate(mine):
            if self.root(t) != "RET" or k in followed:
                continue
            # with rows moved an unchanged literal return pc may name another row; in place, nothing
            # written may touch its slice
            m = _RET_REG.match(t or "")
            if m is None:
                return "RET %s unread" % _shape(mine, k)
            if moved:
                return "RET %s unproven and rows moved%s" % (
                    _shape(mine, k), " (%s)" % self.memo["calls_why"]
                    if self.memo.get("calls_why") else "")
            if not self.slice_untouched({m.group(1)}):
                return "RET %s: its return register's slice written by the edit" % _shape(mine, k)
        return None

    def external_calls_return_below(self):
        # an external CALL returns through registers no walk reads, so no landing is kept while
        # one exists after an edit
        P = self.program()
        edited = any(o_ == "new" for o_ in self.origins) or any(P.changed) or len(P.kept) != len(P.base)
        if not edited:
            return True
        for k, t in enumerate(P.mine):
            if self.root(t) in self.pw.CALL_ROOTS and k in P.ext:
                return "%s: an external CALL after an edit (its return pc is a " \
                    "register no walk reads)" % _shape(P.mine, k)
        return True
