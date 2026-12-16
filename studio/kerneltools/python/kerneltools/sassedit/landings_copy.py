"""The dual copy's derived jump tables, and the proof that a copy BRX runs only on paths that
mirror its original's."""
from __future__ import annotations

import heapq
import re

from kerneltools.sassedit.landings_base import (
    _END_ROOTS, _JUMP_REG, _RET_BAKE, _RET_REG, _clone_text, _shape, _table_load)

class _CopyClones:
    """A copy BRX's EIATTR record exists only on the final cubin, so its landings come from the original
    it copies: a verbatim copy shifted by D rows whose table loads read at +S (the doubled
    ``.nv.constant2``)."""

    def clone_kind(self, x, D, mine):
        # how copy row x clones x - D: "same" (but ``.reuse``), ("ldc", s), "bake" (a CALL's return pc
        # moved by 16*D), "ret" (a copied callee's RET), else None; only a table load that differs must
        # read at +s
        origins = self.origins
        xo = x - D
        if not 0 <= x < len(mine) or not 0 <= xo < len(mine) or origins[x] != "new" \
                or origins[xo] == "new":
            return None
        tc, to = _clone_text(mine[x]), _clone_text(mine[xo])
        if tc == to:
            return "same"
        lc, lo = _table_load(tc), _table_load(to)
        if (lc is None) != (lo is None):
            return None
        if lc is not None:
            return ("ldc", lc[1] - lo[1]) if lc[0] == lo[0] else None
        rc, ro = _RET_REG.match(tc), _RET_REG.match(to)
        if rc is not None and ro is not None:
            # the same register added to the function's first pc, each spelled from its own row
            ok_ = rc.group(1) == ro.group(1) and rc.group(2) is not None \
                and ro.group(2) is not None and 16 * x + int(rc.group(2), 0) == 0 \
                and 16 * xo + int(ro.group(2), 0) == 0 \
                and self.pw.guard_text(tc) == self.pw.guard_text(to) \
                and tc.split()[0] == to.split()[0]
            return "ret" if ok_ else None
        mc, mo = _RET_BAKE.match(tc), _RET_BAKE.match(to)
        if mc is None or mo is None or mc.group(1) != mo.group(1):
            return None
        vc, vo = int(mc.group(2), 16), int(mo.group(2), 16)
        r = vo // 16 - 1  # the original CALL it returns below
        if vo % 16 or vc - vo != 16 * D or not 0 <= r < len(mine) - D \
                or origins[r] == "new" or self.root(mine[r]) not in self.pw.CALL_ROOTS \
                or self.root(mine[r + D]) not in self.pw.CALL_ROOTS:
            return None
        return "bake"

    def derive_copy_landings(self, mine, absolute):
        # -> (land, why, src, S): the recorded original's targets shifted by D; ``copy_landings``, when
        # given, must equal it
        land, why, s_of, copy_src = {}, {}, {}, {}
        rec_rows = {self.row_of.get(int(b_)) for b_ in (self.records or {})}
        orig_brx = sorted(r for r in rec_rows if r is not None and self.root(mine[r]) in ("BRX", "BRXU"))
        for b, t in enumerate(mine):
            if self.root(t) not in ("BRX", "BRXU") or self.origins[b] != "new":
                continue
            if b in rec_rows:
                # stage 2: the BRX's own record is authoritative
                continue
            got = self._derive_copy(b, orig_brx, mine, absolute)
            if isinstance(got, str):
                why[b] = got
                continue
            ts, bo, D, S = got
            land[b] = tuple(ts)
            s_of[b] = S
            copy_src[b] = (bo, D)
        copy_s = next(iter(s_of.values()), None)
        if len(set(s_of.values())) > 1:
            # two S values: a copy load reads another run of the doubled table
            for b in land:
                why[b] = "%s: the copy's table loads disagree on the doubled-table " \
                    "offset S (%s)" % (_shape(mine, b), ", ".join(
                        "0x%x" % s for s in sorted(set(s_of.values()))))
            land = {}
        return land, why, copy_src, copy_s

    def _derive_copy(self, b, orig_brx, mine, absolute):
        got = self._copy_of(b, orig_brx, mine, absolute)
        if isinstance(got, str):
            return "%s: %s" % (_shape(mine, b), got)
        bo, D, S = got
        offset = self.copy_table_offset
        if offset is None or S != offset:
            # a consistently wrong offset agrees with itself but reads other words
            return "%s: its table loads read the doubled table at +0x%x, %s" % (
                _shape(mine, b), S, "but no copy offset is known (fail closed)"
                if offset is None else
                "not at cuda-edit's copy offset 0x%x" % offset)
        records, row_of = self.records, self.row_of
        ts = []
        for t_ in records[next(k for k in records if row_of.get(int(k)) == bo)]:
            to = row_of.get(int(t_))
            tc = (to + D) if to is not None else None
            if tc is None or not 0 <= tc < len(mine) or self.origins[tc] != "new":
                return "%s: a derived landing %s is no inserted row of the copy" \
                    % (_shape(mine, b), _shape(mine, tc))
            if _clone_text(mine[tc]) != _clone_text(mine[to]):
                return "%s: the copy's case head %s differs from the original's " \
                    "%s (not a faithful copy)" % (_shape(mine, b), _shape(mine, tc),
                                                  _shape(mine, to))
            ts.append(tc)
        if self.copy_landings is not None:
            want = self.copy_landings.get(16 * b)
            if want is None or tuple(sorted(int(x) // 16 for x in want)) != tuple(sorted(ts)):
                return "%s: the supplied copy_landings do not equal the " \
                    "derived landings (S=0x%x, D=%d)" % (_shape(mine, b), S, D)
        return ts, bo, D, S

    def _copy_of(self, b, orig_brx, mine, absolute):
        # the one recorded original whose dispatch tail matches; two refuse
        hits = []
        for bo in orig_brx:
            got = self._tail_matches(b, bo, mine)
            if isinstance(got, tuple):
                hits.append((bo,) + got)
        if not hits:
            return "no recorded original BRX has this dispatch (index slice)"
        if len(hits) > 1:
            return "its dispatch matches two recorded BRXs (ambiguous)"
        bo, D, S = hits[0]
        return bo, D, S

    def _tail_matches(self, b, bo, mine):
        # every copy row reads as the original at row - D (relative branches are shift-invariant): only a
        # cloned table load or a relocated return bake differs. Covers the whole copy prefix, so the
        # index and its bounds check compare too; memoised per D (a Llama copy prefix runs to 7,000 rows)
        D = b - bo
        if D <= 0:
            return None
        cache = self._clone_prefix.setdefault(D, {})
        path, x = [], b
        while True:
            if x in cache:
                res = cache[x]
                break
            if x < 0 or self.origins[x] != "new":
                res = (True, None)  # the copy block's top
                break
            kind = self.clone_kind(x, D, mine)
            if kind is None:
                res = (False, None)  # no faithful clone here
                cache[x] = res
                break
            path.append((x, kind))
            x -= 1
        for y, kind in reversed(path):
            ok, S = res
            if ok and isinstance(kind, tuple):
                s_ = kind[1]
                if s_ <= 0 or s_ % 16 or (S is not None and s_ != S):
                    ok, S = False, None
                else:
                    S = s_
            res = (ok, S) if ok else (False, None)
            cache[y] = res
        ok, S = res
        return (D, S) if ok and S is not None else None


class _CopyDispatchProof:
    """Whether the copy BRX at ``b`` runs only on paths that mirror its original's. A backward
    walk of its target's registers: every visited row is a faithful clone, every edge into one mirrors
    its source's, and nothing on a path into the copy's top writes what is still open there."""

    def __init__(self, call, b):
        self.call, self.b = call, b
        P = call.program()
        self.P = P
        self.mine, self.n = P.mine, P.n
        self.bo, self.D = P.copy_src[b]
        self.x0 = call.row_of.get(0)
        top = b
        while top - 1 >= 0 and call.origins[top - 1] == "new":
            top -= 1
        self.top = top
        self.bits = call.bits

    def why_not(self):
        call, mine, b = self.call, self.mine, self.b
        if self.top - self.D != self.x0:
            return "%s: the copy does not start with a clone of the original's " \
                "first row" % _shape(mine, b)
        self.callees = {call.target_of(self.P.absolute, k) for k in range(self.n)
                        if call.root(mine[k]) in call.pw.CALL_ROOTS}
        self.followed = call.proven_calls()[0]
        # a followed CALL runs its callee, whose rows must be clones too (dual2's divide helper returns
        # R12)
        self.ret_into, self.entered, self.own_rets = {}, {}, set()
        for c_, (_rows, rets_, _gone) in self.followed.items():
            self.ret_into.setdefault(c_ + 1, []).extend(rets_)
            self.entered.setdefault(call.rows_entry[c_], []).append(c_)
            self.own_rets.update(rets_)
        self.pmemo = call.memo.setdefault("copy_preds", {})
        self.kmemo = call.memo.setdefault(("clone_kind", self.D), {})
        self.jw = {}  # copy BRX row -> (pending-word bit, its register's bits)
        if self.jump_word(b) is None:
            return "%s: a jump table whose target register is unread" % _shape(mine, b)
        self.pend = {b: self.bits.reads(mine[b]) | self.jump_word(b)[0]}
        self.order = [-b]  # bottom-up, few revisits
        self.seen: dict = {}
        self.open_top = 0
        self.beside_done: set = set()
        while True:
            why = self._walk_dispatch_path()
            if why:
                return why
            uni = self._uniform_reads()
            if not uni:
                break
            why = self._walk_beside(uni)
            if why:
                return why
            if not self.pend:
                break
        return self._top_why()

    def kind_of(self, y):
        if y not in self.kmemo:
            self.kmemo[y] = self.call.clone_kind(y, self.D, self.mine)
        return self.kmemo[y]

    def preds(self, y):
        if y in self.pmemo:
            return self.pmemo[y]
        call, mine = self.call, self.mine
        ps = list(self.P.jumps.get(y, ()))
        if y > 0 and (call.root(mine[y - 1]) not in _END_ROOTS or call.falls(mine[y - 1])) \
                and not (y - 1 in self.followed and not call.falls(mine[y - 1])):
            ps.append(y - 1)
        ps.extend(self.ret_into.get(y, ()))
        ps.extend(self.entered.get(y, ()))
        self.pmemo[y] = ps
        return ps

    def clone(self, y) -> bool:
        kind = self.kind_of(y)
        if isinstance(kind, tuple):
            return kind[1] == self.P.copy_s
        return kind is not None

    def proven_bake(self, y) -> bool:
        # another MOV whose literal names such a row is no bake
        m_ = _RET_BAKE.match(self.mine[y] or "")
        c_ = int(m_.group(2), 16) // 16 - 1 if m_ is not None else None
        bakes, followed, D = self.call.bakes, self.followed, self.D
        return c_ is not None and c_ in followed and bakes.get(c_) == y \
            and c_ - D in followed and bakes.get(c_ - D) == y - D

    def jump_word(self, y):
        # a pseudo-register bit: this BRX's jump word is still to be found on this path
        if y not in self.jw:
            m_ = _JUMP_REG.match(self.mine[y] or "")
            self.jw[y] = None if m_ is None else (
                self.bits.of({"<the jump word of row %d>" % y}), self.bits.of({m_.group(1)}))
        return self.jw[y]

    def _walk_dispatch_path(self):
        # every row on a path into b is visited: the edges are a control proof, not only a data slice
        call, mine, b, D = self.call, self.mine, self.b, self.D
        root, sb = call.root, self.bits.reads
        while self.pend:
            y = -heapq.heappop(self.order)
            need = self.pend.pop(y)
            if y in self.seen and not need & ~self.seen[y]:
                continue
            need |= self.seen.get(y, 0)
            if call.is_control(mine[y]):
                # a control row decides which lanes reach b, so its reads must hold the original's values
                # too
                rr = _RET_REG.match(mine[y] or "") if root(mine[y]) == "RET" else None
                # a RET's register is its return pc (returns_below): only its guard is read
                need |= sb(mine[y]) & ~(self.bits.of({rr.group(1)}) if rr else 0)
                if y in self.P.copy_land:
                    if self.jump_word(y) is None:
                        return "%s: its dispatch path runs %s, a jump table whose " \
                            "target register is unread" % (_shape(mine, b), _shape(mine, y))
                    need |= self.jump_word(y)[0]
            self.seen[y] = need
            if self.kind_of(y) == "bake" and not self.proven_bake(y):
                return "%s: its dispatch path runs %s, a MOV relocated like a " \
                    "return-pc bake that is no proven CALL's bake" % (
                        _shape(mine, b), _shape(mine, y))
            if not self.clone(y) or (root(mine[y]) == "RET" and y not in self.own_rets) or (
                    y in self.callees and y not in self.entered) or (
                    root(mine[y]) in call.pw.CALL_ROOTS and y not in self.followed):
                # a CALL, its callee's entry and its RETs only when the CALL is followed
                return "%s: its dispatch path runs %s, which is no faithful clone " \
                    "of its source" % (_shape(mine, b), _shape(mine, y))
            src_preds = set(self.preds(y - D))
            for p in self.preds(y):
                why = self._follow_edge(p, y, need, src_preds)
                if why:
                    return why
        return None

    def _follow_edge(self, p, y, need, src_preds):
        call, mine, top = self.call, self.mine, self.top
        if top <= p and call.origins[p] == "new" and p - self.D in src_preds and self.clone(p):
            pass  # a mirrored edge inside the copy
        elif y == top and not (top <= p and call.origins[p] == "new"):
            self.open_top |= need  # the copy's entry, from R
            return None
        else:
            return "%s: %s enters its dispatch path at %s, an edge its " \
                "original does not have" % (_shape(mine, self.b), _shape(mine, p),
                                            _shape(mine, y))
        why = self._clone_write_why(p, need)
        if why:
            return why
        wb, sb, kb = self.bits.writes, self.bits.reads, self.bits.kills
        t = mine[p]
        hit = wb(t) & need
        after = (need & ~kb(t)) | sb(t) if hit and not call.guarded(t) else \
            (need | sb(t) if hit else need)
        if isinstance(self.kind_of(p), tuple) and not call.guarded(t):
            for v in self.jw.values():
                if v is not None and need & v[0] and wb(t) & v[1]:
                    after &= ~v[0]  # that dispatch's table load, found
        if p not in self.pend:
            heapq.heappush(self.order, -p)
        self.pend[p] = self.pend.get(p, 0) | after
        return None

    def _clone_write_why(self, p, need):
        mine, b = self.mine, self.b
        wb = self.bits.writes
        t = mine[p]
        if self.kind_of(p) == "bake" and wb(t) & need:
            # each body bakes its own return pc
            return "%s: the copy's return-pc bake %s reaches its " \
                "dispatch" % (_shape(mine, b), _shape(mine, p))
        pending = [v for v in self.jw.values() if v is not None and need & v[0]]
        words = 0
        for _tb, treg in pending:
            words |= treg
        if isinstance(self.kind_of(p), tuple):
            # a copy-run word elsewhere in the slice is not the original's value
            if wb(t) & need & ~words:
                return "%s: the copied table load %s feeds what its " \
                    "dispatch reads besides a table word" % (
                        _shape(mine, b), _shape(mine, p))
        elif wb(t) & words:
            return "%s: %s writes the word a jump table jumps by, not " \
                "its table load at +S" % (_shape(mine, b), _shape(mine, p))
        return None

    def _uniform_reads(self) -> int:
        read = 0
        for v in self.seen.values():
            read |= v
        names = self.bits.names
        uni, m_ = 0, read
        while m_:
            low = m_ & -m_
            if re.match(r"^U(?:R|P)\d+$", names[low.bit_length() - 1]):
                uni |= low
            m_ ^= low
        return uni

    def _walk_beside(self, uni):
        # a diverged warp runs every arm, so a uniform register an arm beside the path writes is the
        # warp's: walk each such row as the dispatch is
        mine, b = self.mine, self.b
        wb, sb = self.bits.writes, self.bits.reads
        for y in sorted(set(self._beside_reach()) | set(self.seen)):
            if y in self.beside_done:
                continue
            hit_ = wb(mine[y]) & uni
            if not hit_:
                continue
            if y in self.seen:
                self.beside_done.add(y)
                if sb(mine[y]) & ~self.seen[y]:
                    heapq.heappush(self.order, -y)
                    self.pend[y] = self.pend.get(y, 0) | sb(mine[y])
                continue
            if self.kind_of(y) != "same" and not (isinstance(self.kind_of(y), tuple) and self.clone(y)):
                return "%s: %s may run beside its dispatch path (another arm of " \
                    "the warp) and writes %s, warp-wide state the dispatch reads, " \
                    "unlike its source" % (_shape(mine, b), _shape(mine, y),
                                           self.bits.named(hit_))
            self.beside_done.add(y)
            heapq.heappush(self.order, -y)
            self.pend[y] = self.pend.get(y, 0) | sb(mine[y])
        return None

    def _beside_reach(self):
        # rows reached from the top without x0, rows of R the top cannot reach, and the prologue unless
        # its branches are warp-uniform
        call, top, n = self.call, self.top, self.n
        reach = call.memo.get(("beside_reach", top))
        if reach is not None:
            return reach
        # the original's rows past x0 run in another warp
        region_, x0_ = call.memo["region_try"]
        ret_to: dict = {}
        for c_, (_rows, rets_, _gone) in self.followed.items():
            for r_ in rets_:
                ret_to.setdefault(r_, set()).add(c_ + 1)
        todo, reach = [top], set()
        while todo:
            q = todo.pop()
            if q in reach or not 0 <= q < n or q == x0_:
                continue
            reach.add(q)
            todo.extend(call.succ(q) | ret_to.get(q, set()))
        rev: dict = {}
        for q in region_:
            for s_ in call.succ(q) | ret_to.get(q, set()):
                rev.setdefault(s_, set()).add(q)
        todo, to_top = [top], set()
        while todo:
            q = todo.pop()
            if q in to_top:
                continue
            to_top.add(q)
            todo.extend(rev.get(q, ()))
        pre = to_top & region_ - reach
        if any(call.lane_split(q) for q in pre):
            to_top = set()
        reach = call.memo[("beside_reach", top)] = sorted(reach | (region_ - to_top))
        return reach

    def _top_why(self):
        # what is open at the copy's top must be the launch's values, as at x0
        call, mine, b, top, n = self.call, self.mine, self.b, self.top, self.n
        if any(v is not None and self.open_top & v[0] for v in self.jw.values()):
            return "%s: the word it jumps by is no table load of the copy" % _shape(mine, b)
        if not self.open_top:
            return None
        # R may be entered from the copy too
        wb = self.bits.writes
        todo = [p for p in self.preds(top) if not (top <= p and call.origins[p] == "new")]
        vis = set()
        while todo:
            q = todo.pop()
            if q in vis or not 0 <= q < n:
                continue
            vis.add(q)
            if call.root(mine[q]) in call.pw.CALL_ROOTS or wb(mine[q]) & self.open_top:
                hit_ = wb(mine[q]) & self.open_top
                return "%s: %s writes what its dispatch reads at the copy's " \
                    "top%s" % (_shape(mine, b), _shape(mine, q),
                               " (%s)" % self.bits.named(hit_) if hit_ else "")
            todo.extend(self.preds(q))
        return None
