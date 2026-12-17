"""Per-read readiness of a placed walk, and NVIDIA's contract floors beside it (pipemodel.analyze)."""
from __future__ import annotations

import functools
import re
from typing import Dict, List, Optional, Sequence

from . import pipemodel as pm
from .pipemodel import (
    D_NONE, D_UNIFORM, F_BELOW_CONTRACT, F_BELOW_OBSERVED, F_EST, F_FIXED, F_INSN, F_UNREACHABLE,
    F_WAIT_UNKNOWN, OBSERVED_STATUSES, S_MEM, THIN, X_EST, X_LEAVES, X_LOWER, _FIXED4, _GUARD, _PAIR_TABLES,
    _WIDE, _best_form, _is_form, _pred_value, _val, _weaker, always_leaves)

_UP_READ = {"BRA": "bra", "UISETP": "chain", "UPLOP3": "chain"}
_WIDE_HI = frozenset({"WIDE", "HI"})
_RF_WIDE = 1
_RF_WIDE_HI = 2
_RF_ON_FIXED = 4
_RF_CLASS_B = 8
_RF_MMA = 16
_RF_G_READER = 32
_P_USE_RE: Dict[str, re.Pattern] = {
    f"P{k}": re.compile(rf"(?<![\w.])!?P{k}(?!\w)") for k in range(7)
}


@functools.lru_cache(maxsize=4096)
def _reg_meta(name: str) -> tuple:
    """``(kind, num, is_u, is_p, is_up)`` of one register name. A posted listing chooses the names,
    so the memo is bounded in count, and _parse_reg_meta keeps only names of at most _REG_MEMO_CHARS
    in it, so its bytes are bounded too."""
    kind = next((k for rx, k in _REG_KIND if rx.match(name)), None)
    m = _REG_NUM.match(name)
    num = int(m.group(2)) if m else None
    return kind, num, name.startswith("U"), name.startswith("P"), name.startswith("UP")


#: a register name is a few characters (R255, UP7, SRZ); a longer posted name is read, never kept
_REG_MEMO_CHARS = 16


def _parse_reg_meta(names: Sequence[str]) -> tuple:
    """Return parallel tuples ``(kind, num, is_u, is_p, is_up)`` indexed by register id."""
    kinds, nums, is_u, is_p, is_up = [], [], [], [], []
    for name in names:
        hit = _reg_meta(name) if len(name) <= _REG_MEMO_CHARS else _reg_meta.__wrapped__(name)
        kinds.append(hit[0])
        nums.append(hit[1])
        is_u.append(hit[2])
        is_p.append(hit[3])
        is_up.append(hit[4])
    return tuple(kinds), tuple(nums), tuple(is_u), tuple(is_p), tuple(is_up)


class _Readiness:
    def __init__(self, E: dict, arch: str, w, mnems: Sequence[str]):
        self.arch, self.w, self.mnems = arch, w, mnems
        self.pr = pr = E.get("predicate") or {}
        fw = E.get("forward") or {}
        self.class_b = frozenset((E.get("domains") or {}).get("class_b") or ())
        self.cb_bound = _pred_value(fw, "class_b_bound")[0]
        self.wide_bound = _pred_value(fw, "wide_bound")[0]
        self.T = T = pm.timing()
        self.mma = getattr(T, "MMA_ROOTS", frozenset())
        self.upr = E.get("upredicate") if isinstance(E.get("upredicate"), dict) else None
        # the same switch as resolve.pair_readiness: a pair table, or UMOV's uniform row alone
        self.pair_fn = getattr(T, "pair_readiness", None) if any(
            isinstance(fw.get(k), dict) for k in _PAIR_TABLES) or isinstance(
            ((E.get("units") or {}).get("uniform") or {}).get("to_umov"), dict) else None
        self.g_readers = frozenset(pr.get("guard_readers") or ())
        self._pmemo, self._umemo, self.pkeys, self._pkix, self.pprov = w.memos.pair, {}, [], {}, {}
        self._pfail: set = set()            # this call's failed pair lookups, never shared
        _rk, _rn, self._is_u, self._is_p, self._is_up = _parse_reg_meta(w.names)
        self._rflags = self._build_rflags(w)
        self._dpp_by_rj: Optional[Dict[str, tuple]] = None
        if getattr(T, "producer_pairs", None) is None and pr:
            by_rj: Dict[str, tuple] = {}
            for k, x in (pr.get("data_producer_pairs") or {}).items():
                rj_part, _, rest = k.partition("|")
                entry = by_rj.get(rj_part)
                if entry is None:
                    entry = by_rj[rj_part] = ({}, {})
                entry[0][rest] = x
                entry[1][rest] = k
            self._dpp_by_rj = by_rj

    def _build_rflags(self, w) -> List[int]:
        roots, mods_of, units_of = w.root_of, w.mods_of, w.units_of
        class_b, mma, g_readers = self.class_b, self.mma, self.g_readers
        mnems = self.mnems
        mn_flags: Dict[str, int] = {}
        out = [0] * w.n
        for r in range(w.n):
            mn = mnems[r] if r < len(mnems) else ""
            f = mn_flags.get(mn) if mn else None
            if f is None:
                f = 0
                mods = mods_of[r]
                if mods:
                    mset = set(mods)
                    if _WIDE & mset:
                        f |= _RF_WIDE
                    if _WIDE_HI & mset:
                        f |= _RF_WIDE_HI
                root = roots[r]
                if root in class_b:
                    f |= _RF_CLASS_B
                if root in mma:
                    f |= _RF_MMA
                if root in g_readers:
                    f |= _RF_G_READER
                if mn:
                    mn_flags[mn] = f
            units = units_of[r]
            if units and (_FIXED4 & set(units)):
                f |= _RF_ON_FIXED
            out[r] = f
        return out

    def run(self, n: int) -> tuple:
        w = self.w
        rd, rat, wr, wat, pg, names, tix = w.rd, w.rat, w.wr, w.wat, w.pg, w.names, w.tix
        rdy, rdw, rds, rdn, rdp = ([-1] * len(rd) for _ in range(5))
        grdy, gwr, gst, gdn = ([-1] * n for _ in range(4))
        last: Dict[int, int] = {}
        rflags, is_p = self._rflags, self._is_p
        for i in range(n):
            pg_i = pg[i]
            rf_i = rflags[i]
            for k in range(rat[i], rat[i + 1]):
                reg = rd[k]
                j = last.get(reg)
                if j is not None and j != i:
                    rdw[k] = j
                    as_guard = pg_i == reg and not (
                        (rf_i & _RF_G_READER) and is_p[reg] and self._operand_too(i, names[reg]))
                    rdy[k], rds[k], why, rdp[k] = self.edge(j, i, reg, as_guard)
                    rdn[k] = tix("reason", why) if why else -1
            if pg_i >= 0:
                j = last.get(pg_i)
                if j is not None and j != i:
                    gwr[i] = j
                    grdy[i], gst[i], why, _p = self.edge(j, i, pg_i, True)
                    gdn[i] = tix("reason", why) if why else -1
            for k in range(wat[i], wat[i + 1]):
                last[wr[k]] = i
        return rdy, rdw, rds, rdn, grdy, gwr, gst, gdn, rdp, self.pkeys, self.pprov

    def _operand_too(self, i: int, name: str) -> bool:
        w = self.w
        texts = w.texts
        if not (self._rflags[i] & _RF_G_READER) or not name.startswith("P") or i >= len(texts) \
                or not isinstance(texts[i], str):
            return False
        body = _GUARD.sub("", texts[i], count=1).split(None, 1)
        if len(body) < 2:
            return False
        rx = _P_USE_RE.get(name)
        if rx is None:
            rx = _P_USE_RE[name] = re.compile(r"(?<![\w.])!?%s(?!\w)" % re.escape(name))
        uses = len(rx.findall(body[1]))
        return uses > sum(1 for x in w.wr[w.wat[i]:w.wat[i + 1]] if w.names[x] == name)

    def edge(self, j: int, i: int, reg: int, guard: bool) -> tuple:
        w = self.w
        if w.t[j] < 0:
            return -1, -1, None, -1
        n_names = len(w.names)
        name = w.names[reg] if 0 <= reg < n_names else ""
        if not w.flags[j] & F_FIXED:
            if w.lat[j] < 0:
                return -1, w.tix("status", "unknown"), None, -1
            if w.flags[j] & F_EST and not (w.src and w.src[j] == S_MEM):
                return w.t[j] + w.lat[j], w.tix("status", "estimate"), "estimate", -1
            return w.t[j] + w.lat[j], w.lst[j], None, -1
        rf_j = self._rflags[j]
        wide = bool(rf_j & _RF_WIDE)
        is_up = self._is_up[reg] if 0 <= reg < n_names else False
        is_p = self._is_p[reg] if 0 <= reg < n_names else False
        is_u = self._is_u[reg] if 0 <= reg < n_names else False
        if is_up and self.upr is not None:
            return self._upred(j, i, guard) + (-1,)
        if is_p and self.pr:
            return self._predicate(j, i, guard, wide) + (-1,)
        if rf_j & _RF_MMA:
            mine = w.wr[w.wat[j]:w.wat[j + 1]]
            half = mine.index(reg) >= len(mine) // 2 if reg in mine and len(mine) > 1 else False
            v, s = (w.latx[j], w.xst[j]) if half else (w.lat[j], w.lst[j])
            return (-1, w.tix("status", "unknown"), None, -1) if v < 0 else (w.t[j] + v, s, None, -1)
        if not guard and not is_p and (hit := self._pair_edge(j, i, name)) is not None:
            return hit
        return self._fixed(j, i, is_u, guard, wide) + (-1,)

    def _upred(self, j: int, i: int, guard: bool) -> tuple:
        w, mnems = self.w, self.mnems
        q = self._umemo.get(mnems[j]) if j < len(mnems) else None
        if q is None and j < len(mnems):
            q = self._umemo[mnems[j]] = self.T.upred_result(self.arch, mnems[j])
        k = "guard" if guard else _UP_READ.get(w.root_of[i], "data")
        f = (q or {}).get(k) or {}
        v = _val(f)
        if v < 0:
            return -1, w.tix("status", "unknown"), None
        st, reason = f.get("status") or "unknown", None
        cons = (self.upr.get("consumers") or {}).get(k)
        if cons and not any(_is_form(c, w.root_of[i], w.mods_of[i]) for c in cons):
            st, reason = "inferred", "upred_consumer_unmeasured"
        elif st == "inferred":
            reason = "upred_producer_unmeasured"
        return w.t[j] + v, w.tix("status", st), reason

    def _predicate(self, j: int, i: int, guard: bool, wide: bool) -> tuple:
        w, pr = self.w, self.pr
        ist = pr.get("_item_status") or {}
        as_guard = guard or w.root_of[i] in (pr.get("guard_readers") or ())
        v, st = _pred_value(pr, ("guard" if as_guard else "data") + ("64" if wide else ""))
        reason = None
        if as_guard and not guard:
            g = self.T.guard_read(self.arch, ".".join([w.root_of[i], *w.mods_of[i]]),
                                  ".".join([w.root_of[j], *w.mods_of[j]]))
            gv = g.get("value") if g else None
            gv = gv if isinstance(gv, (int, float)) else -1
            return ((w.t[j] + gv if gv >= 0 else -1), w.tix("status", (g or {}).get("status") or "unknown"),
                    (g or {}).get("reason"))
        # the law names no value for this read, as resolve._ready_pred reads it: the section has none of
        # this width (sm_100a has no 64-bit predicate producer, so no data64), or the pair table's slot
        # is empty (data_pairs SEL [4, null])
        if v < 0:
            return -1, w.tix("status", "unknown"), None
        if not as_guard:
            v, st, reason = self._data_pair(j, i, wide, v, st, ist)
            if not isinstance(v, (int, float)) or v < 0:
                return -1, w.tix("status", "unknown"), None
        if st == "inferred" and reason in (None, "pair"):
            reason = "pred_data_pairs"
        ps = self.T.producer_status(pr, w.root_of[j], w.mods_of[j]) \
            if hasattr(self.T, "producer_status") and reason != "pair" else None
        if reason == "pair":
            reason = None
        if ps == "inferred" and v >= 0:
            st, reason = "inferred", "pred_producer_unmeasured"
        elif ps is not None and reason is None:
            st = _weaker(st, ps)
        return (w.t[j] + v if v >= 0 else -1), w.tix("status", st or "unknown"), reason

    def _data_pair(self, j: int, i: int, wide: bool, v, st, ist: dict) -> tuple:
        w, pr = self.w, self.pr
        rj, ri, mi = w.root_of[j], w.root_of[i], w.mods_of[i]
        pst = (pr.get("_pairs_prov") or {}).get("status") or st
        # the producer's rows by root or by its exact spelling, as resolve._ready_pred reads them
        by = getattr(self.T, "producer_pairs", None)
        if by is not None:
            mine, keys = by(pr, ".".join([rj, *w.mods_of[j]]))
        else:
            mine, keys = self._dpp_by_rj.get(rj, ({}, {})) if self._dpp_by_rj else ({}, {})
        mine = {} if wide else mine
        pk, pp = _best_form(mine, ri, mi)
        ck, cp = _best_form(pr.get("data_pairs") or {}, ri, mi)
        if pp is not None:
            return pp, _weaker(pst, (ist.get("data_producer_pairs") or {}).get(keys[pk])), "pair"
        if cp is not None:
            return cp[1 if wide else 0], _weaker(pst, (ist.get("data_pairs") or {}).get(ck)), None
        return v, "inferred", "pred_data_pairs"

    def _pair(self, j: int, i: int, name: str) -> Optional[dict]:
        w, texts = self.w, self.w.texts
        if self.pair_fn is None or j >= len(texts) or i >= len(texts) \
                or not isinstance(texts[j], str) or not isinstance(texts[i], str):
            return None
        key = (texts[j], texts[i], name, w.marks(j), w.marks(i))
        if key not in self._pmemo:
            if key in self._pfail:
                return None
            try:
                self._pmemo[key] = self.pair_fn(self.arch, texts[j], texts[i], name,
                                                prod_marks=key[3], cons_marks=key[4])
            except Exception:
                # this call's alone: the memo is shared by later calls, which may not fail
                self._pfail.add(key)
                return None
        return self._pmemo[key]

    def _pair_edge(self, j: int, i: int, name: str) -> Optional[tuple]:
        pv = self._pair(j, i, name)
        if pv is None or _val(pv) < 0:
            return None
        key = " + ".join(pv.get("keys") or [pv.get("table", "") + ":" + pv.get("key", "")])
        if pv.get("bound_why"):
            key += " (" + pv["bound_why"] + ")"
        if key not in self._pkix:
            self._pkix[key] = len(self.pkeys)
            self.pkeys.append(key)
            self.pprov[key] = {x: pv.get(x) for x in ("status", "source", "note", "roles")}
        else:
            prov = self.pprov[key]
            prov["roles"] = sorted(set(prov.get("roles") or ()) | set(pv.get("roles") or ()))
        st = pv.get("status") or "unknown"
        return (self.w.t[j] + pv["value"], self.w.tix("status", st),
                ("pair_inferred" if st == "inferred" else None), self._pkix[key])

    def _fixed(self, j: int, i: int, is_u: bool, guard: bool, wide: bool) -> tuple:
        w = self.w
        cu, far = w.units_of[i], w.far_of[j]
        on_fixed = bool(self._rflags[i] & _RF_ON_FIXED)
        far_unit = bool(far) and ((far.get("when") == "xu" and "xu" in cu) or
                                  (far.get("when") == "variable" and not on_fixed))
        if far_unit and w.lf[j] < 0:
            return -1, w.tix("status", "unknown"), None
        if far_unit and bool(cu or w.root_of[i] in (far.get("measured") or ())):
            return self._far(j, i, is_u, far, wide)
        same = w.dom[i] == D_UNIFORM if is_u else w.dom[i] == w.dom[j] and w.dom[i] != D_NONE
        v, s = (w.lat[j], w.lst[j]) if same else (w.latx[j], w.xst[j])
        if v < 0:
            return -1, w.tix("status", "unknown"), None
        reason = "consumer_unmeasured" if (not on_fixed or (guard and is_u)) else None
        if not is_u:
            v, reason = self._bounds(j, i, v, reason, wide)
        if reason:
            s = w.tix("status", "inferred")
        return w.t[j] + v, s, reason

    def _far(self, j: int, i: int, is_u: bool, far: dict, wide: bool) -> tuple:
        w = self.w
        prods = far.get("producers") or ()
        ok = w.root_of[i] in (far.get("measured") or ()) and (
            not prods or any(_is_form(f, w.root_of[j], w.mods_of[j]) for f in prods))
        v, reason = w.lf[j], (None if ok else "far_unmeasured")
        if not is_u:
            rf_j, rf_i = self._rflags[j], self._rflags[i]
            if rf_j & _RF_WIDE_HI:
                v, reason = max(v, w.lat[j], w.latx[j]), "wide_producer"
            if ((rf_j | rf_i) & _RF_CLASS_B) and self.cb_bound >= 0:
                v, reason = max(v, self.cb_bound), "class_b_bound"
            if (wide or (rf_i & _RF_WIDE)) and self.wide_bound >= 0:
                v, reason = max(v, self.wide_bound), "wide_bound"
        return w.t[j] + v, (w.fst[j] if reason is None else w.tix("status", "inferred")), reason

    def _bounds(self, j: int, i: int, v, reason: Optional[str], wide: bool) -> tuple:
        w = self.w
        rf_j, rf_i = self._rflags[j], self._rflags[i]
        if rf_i & _RF_WIDE_HI:
            reason = "wide_consumer"
        if rf_j & _RF_WIDE_HI:
            v, reason = max(v, w.lat[j], w.latx[j]), "wide_producer"
        if ((rf_j | rf_i) & _RF_CLASS_B) and self.cb_bound >= 0:
            v, reason = max(v, self.cb_bound), "class_b_bound"
        if (wide or (rf_i & _RF_WIDE)) and self.wide_bound >= 0:
            if reason is None or self.wide_bound >= v:
                reason = "wide_bound"
            v = max(v, self.wide_bound)
        return v, reason


def _readiness(E: dict, arch: str, w, n: int, mnems: Sequence[str]) -> tuple:
    return _Readiness(E, arch, w, mnems).run(n)


_GUARD_ROLE = "G-1h0"
_REG_NUM = re.compile(r"(UR|R)(\d+)$")
_REG_KIND = ((re.compile(r"UR\d+$"), "UR"), (re.compile(r"R\d+$"), "R"),
             (re.compile(r"UP[0-6]$"), "UP"), (re.compile(r"P[0-6]$"), "P"))
_UNPLACED_D, _UNPLACED_C = "d-1h0", "?-1h0"


class _ContractPass:
    def __init__(self, arch: str, w, n: int, mnems, rdy, rdw, rds, fl, unsettled: Sequence[bool]):
        self.arch, self.w, self.n, self.mnems, self.fl = arch, w, n, mnems, fl
        self.rdy, self.rdw, self.rds = rdy, rdw, rds
        self.statuses = w.tables.lists["status"]
        self._prefix_counts(unsettled)
        self.T, self.C = pm.timing(), pm.contract_module()
        self._ops_memo, self._ops_row, self._cmemo = w.memos.roles, {}, w.memos.contract
        self._reg_kind, self._reg_num, *_ = _parse_reg_meta(w.names)
        m = len(w.rd)
        self.rdc, self.rdcs, self.rdcn, self.rdcx, self.rdcp, self.rdcpn = ([-1] * m for _ in range(6))
        self.sources, self._six = [], {}

    def _prefix_counts(self, unsettled: Sequence[bool]) -> None:
        w, n = self.w, self.n
        flags, uus, est_ev, texts = w.flags, w.uus, w.est_ev, w.texts
        low, est, lv = [0] * (n + 1), [0] * (n + 1), [0] * (n + 1)
        for r in range(n):
            # a row's own unknown wait or unit bounds its t; uncharged bank reads bound the rows after it
            low[r + 1] = low[r] + bool(flags[r] & F_WAIT_UNKNOWN or (r < len(uus) and uus[r] >= 0)
                                       or (0 < r <= len(unsettled) and unsettled[r - 1]))
            est[r + 1] = est[r] + bool(r < len(est_ev) and est_ev[r])
            lv[r + 1] = lv[r] + bool(r < len(texts) and isinstance(texts[r], str) and flags[r] & F_INSN
                                     and always_leaves(texts[r]))
        self.low, self.est, self.lv = low, est, lv

    def _ops(self, r: int) -> tuple:
        hit = self._ops_row.get(r)
        if hit is None:
            w = self.w
            wn = tuple(w.names[x] for x in w.wr[w.wat[r]:w.wat[r + 1]])
            rn = tuple(w.names[x] for x in w.rd[w.rat[r]:w.rat[r + 1]])
            key = (w.texts[r], wn, rn)
            hit = self._ops_memo.get(key)
            if hit is None:
                try:
                    _m, d, s = self.T.operand_roles(w.texts[r], wn, rn)
                    hit = self._ops_memo[key] = (d, s, wn, rn)
                except Exception:
                    hit = ({}, {}, wn, rn)      # this row's alone: the memo is shared
            self._ops_row[r] = hit
        return hit

    def _pdest(self, j: int, reg: int, name: str) -> str:
        d, _s, wn, rn = self._ops(j)
        if name in d:
            return "d%dh%d" % d[name]
        kind, num = self._reg_kind[reg], self._reg_num[reg]
        try:
            off = self.T.dest_offset(self.w.texts[j], name, wn, rn) if num is not None else None
        except Exception:
            off = None
        base = d.get("%s%d" % (kind, num - off)) if num is not None and off else None
        return "d%dh%d" % (base[0], off) if base else _UNPLACED_D

    def _croles(self, i: int, name: str) -> List[str]:
        _d, s, wn, rn = self._ops(i)
        rl = s.get(name)
        if rl is None:
            try:
                rl = self.T.src_roles(self.w.texts[i], name, wn, rn)
            except Exception:
                rl = []
        return ["%s%dh%d" % r for r in rl if r[0] != "G"]

    def _pair(self, pm: str, cm: str, kind: str, pos) -> dict:
        key = (pm, cm, kind, pos)
        c = self._cmemo.get(key)
        if c is None:
            c = self._cmemo[key] = self.C.pair(self.arch, pm, cm, kind, fl=self.fl, pos=pos)
        return c

    def _reads(self, i: int, k: int, name: str, kind: str) -> List[tuple]:
        if kind in ("P", "UP"):
            reads = [(kind + ".G", _GUARD_ROLE)] if self.w.pg[i] == self.w.rd[k] else []
            reads += [(kind + ".D", r) for r in self._croles(i, name)]
            return reads or [(kind + ".D", _UNPLACED_C)]
        return [(kind, r) for r in self._croles(i, name)] or [(kind, _UNPLACED_C)]

    def _contract(self, j: int, i: int, reads: List[tuple], pd: str) -> tuple:
        pm, cm = self.mnems[j], self.mnems[i]
        if len(reads) == 1:
            kd, cr = reads[0]
            c = self._pair(pm, cm, kd, None)
            best = c if c.get("value") is not None else None
            c2 = self._pair(pm, cm, kd, (pd, cr))
            at = c2 if c2.get("value") is not None else None
            return best, at
        best, at = None, None
        for kd in dict.fromkeys(kd for kd, _cr in reads):
            c = self._pair(pm, cm, kd, None)
            if c.get("value") is not None and (best is None or (bool(c.get("strong")), c["value"])
                                               > (bool(best.get("strong")), best["value"])):
                best = c
        for kd, cr in reads:
            c = self._pair(pm, cm, kd, (pd, cr))
            if c.get("value") is not None and (at is None or c["value"] > at["value"]):
                at = c
        return best, at

    def _source(self, best: Optional[dict]) -> int:
        src = "none" if best is None else (best["source"] if best.get("strong") else
                                           THIN + (best.get("source") or "?"))
        if src not in self._six:
            self._six[src] = len(self.sources)
            self.sources.append(src)
        return self._six[src]

    def _read(self, i: int, k: int) -> None:
        w = self.w
        j = self.rdw[k]
        if j < 0 or w.t[j] < 0 or not w.flags[j] & F_FIXED or not isinstance(w.texts[j], str):
            return
        reg = w.rd[k]
        kind = self._reg_kind[reg]
        if kind is None:
            return
        name = w.names[reg]
        pd = self._pdest(j, reg, name)
        best, at = self._contract(j, i, self._reads(i, k, name, kind), pd)
        if at is not None:
            self.rdcp[k] = int(at["value"])
            self.rdcpn[k] = int(at["samples"]) if isinstance(at.get("samples"), int) else -1
        self.rdcs[k] = self._source(best)
        self.rdc[k] = int(best["value"]) if best is not None else -1
        self.rdcn[k] = (int(best["samples"]) if best is not None and isinstance(best.get("samples"), int)
                        else -1)
        x = (X_LOWER if self.low[i + 1] - self.low[j + 1] else 0) \
            | (X_EST if self.est[i + 1] - self.est[j + 1] else 0) \
            | (X_LEAVES if self.lv[i] - self.lv[j] else 0)
        self.rdcx[k] = x
        if x:
            return
        if best is not None and best.get("strong") and w.t[i] - w.t[j] < best["value"]:
            w.flags[i] |= F_BELOW_CONTRACT
        if self.rdy[k] >= 0 and w.t[i] < self.rdy[k] and 0 <= self.rds[k] < len(self.statuses) \
                and self.statuses[self.rds[k]] in OBSERVED_STATUSES:
            w.flags[i] |= F_BELOW_OBSERVED

    def run(self) -> tuple:
        w = self.w
        for i in range(self.n):
            if w.t[i] < 0 or w.flags[i] & F_UNREACHABLE or i >= len(w.texts) \
                    or not isinstance(w.texts[i], str):
                continue
            for k in range(w.rat[i], w.rat[i + 1]):
                self._read(i, k)
        return self.rdc, self.rdcs, self.rdcn, self.rdcx, self.rdcp, self.rdcpn, self.sources
