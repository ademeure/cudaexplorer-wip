"""The single-warp walk behind pipemodel.analyze: places each row and fills the reply's columns."""
from __future__ import annotations

import functools
import json
import math
from typing import Dict, List, Optional, Tuple

from rsi_core.sass_text import depbar_drains, depbar_form, depbar_named

from . import bank_timing, pipebank
from .operand_timing import Prefetch as _Prefetch
from .pipemodel import (
    B_BANK, B_BARRIER, B_CONTROL, B_GAP, B_START, B_UNIT, D_NONE, F_CLASSB, F_EST, F_FIXED, F_FIXED_CLASS,
    F_GUARD_OFF, F_INHERITED, F_INSN, F_LOWER, F_REL_UNKNOWN, F_RREL_BOUND, F_STALL0, F_SWITCH, F_T_EST,
    F_UNIT_CATALOG, F_UNKNOWN_UNIT, F_UNREACHABLE, F_WAIT_UNKNOWN, F_WAIT_UNSEEN, GLOBAL_LOADS, HALF_BUSY,
    HALF_UNITS, NO_BAR, S_LAW, S_MEM, S_NONE, S_TABLE, _BREAK_TIMED, _CONV_TIMED, _NO_RESULT,
    _PER_SMSP, _REG_OPERAND, _UNIT_IX, _best_form, _ctl_forms, _domain, _is_form, _pred_value,
    _prov_out, _reached_rows, _text_sensitive, _val, _weaker, always_leaves, catalog_pipe, ctrl_of,
    mnemonic_of, steer_order, steer_pick)


class _Tables:
    def __init__(self):
        self.lists: Dict[str, List[str]] = {k: [] for k in ("opcodes", "classes", "cstat", "sub",
                                                            "status", "reason")}
        self._index: Dict[str, Dict[str, int]] = {k: {} for k in self.lists}

    def ix(self, table: str, v: str) -> int:
        idx = self._index[table]
        k = idx.get(v)
        if k is None:
            k = idx[v] = len(self.lists[table])
            self.lists[table].append(v)
        return k

    def has(self, table: str, v: str) -> bool:
        return v in self._index[table]


class _Rules:
    def __init__(self, T, arch: str, pmap: Optional[dict]):
        self.T, self.arch = T, arch
        self.all: List[Tuple[dict, Optional[str], Optional[str]]] = [
            (x, None, (pmap or {}).get("status")) for x in ((pmap or {}).get("rules") or ())]
        self._donor: Dict[Tuple[str, int], int] = {}

    def index(self, r: dict) -> int:
        k, ra = r.get("rule_index"), r.get("rule_arch")
        if k is None:
            return -1
        if not ra or ra == self.arch:
            return k
        hit = self._donor.get((ra, k))
        if hit is None:
            dpm = (self.T.entry(ra) or {}).get("pipe_map") or {}
            dr = dpm.get("rules") or ()
            if not 0 <= k < len(dr):
                return -1
            hit = self._donor[(ra, k)] = len(self.all)
            self.all.append((dr[k], ra, dpm.get("status")))
        return hit


def _text_forms(entry: dict) -> list:
    """Every form string of ``entry`` whose resolve reads the text, as the law spells it (the
    sections pipemodel._text_sensitive reads, before it cuts each form to its root)."""
    units = entry.get("units") or {}
    out = [f for r in ((entry.get("pipe_map") or {}).get("rules") or ()) if r.get("bubble")
           for f in r.get("forms") or ()]
    out += list(((units.get("xu") or {}).get("ur_source") or {}).get("forms") or ())
    br = (units.get("fp64") or {}).get("bubble_release")
    if isinstance(br, dict):
        out += list(br.get("forms") or ())
        out += list(br.get("value") or ()) if isinstance(br.get("value"), dict) else []
    out += [k for k, v in (((entry.get("fixed_overrides") or {}).get("values")) or {}).items()
            if isinstance(v, dict) and v.get("dest")]
    for u in units.values():
        if isinstance(u, dict) and isinstance(u.get("guard_off"), dict) \
                and isinstance(u["guard_off"].get("value"), dict):
            out += list(u["guard_off"]["value"])
    return [f for f in out if isinstance(f, str)]


class _Law:
    def __init__(self, T, arch: str, E: dict):
        iss = E.get("issue") or {}
        self.gap_y0 = iss.get("gap_stall1_y0", 1)
        s0 = (iss.get("gap_stall0") or {}).get("value") if isinstance(iss.get("gap_stall0"), dict) else None
        self.s0_first = s0.get("first") if isinstance(s0, dict) and isinstance(s0.get("first"), int) else 1
        self.s0_next = s0.get("next") if isinstance(s0, dict) and isinstance(s0.get("next"), int) \
            else self.s0_first
        self.tsens, self.tprefix = self._text_sensitive(T, arch, E)
        self._control(E)
        self._fp64(E)
        self.wva = _pred_value(iss, "wait_visible_after")[0]
        self.wv_setters = (iss.get("wait_visible_after") or {}).get("setters") \
            if isinstance(iss.get("wait_visible_after"), dict) else None
        # Unreachable since the owner's ruling of 2026-10-19 (one bank law on every SM): no law entry
        # carries conflict_scope and no op sends bank_mode parity. The queue and parity mode are kept
        # because removing them reaches the walk every arch runs (tests/retired_queue.py tests them).
        bcs = (E.get("banks") or {}).get("conflict_scope")
        self.bscope = bool(bcs)
        k = bcs.get("collectors") if isinstance(bcs, dict) else None
        self.qk = k if isinstance(k, int) and not isinstance(k, bool) and k > 0 else 0

    @staticmethod
    def _text_sensitive(T, arch: str, E: dict) -> Tuple[frozenset, tuple]:
        """``(roots, prefixes)`` whose resolve reads the instruction's text, on this arch or on its
        donor: the law's own roots (pipemodel._text_sensitive) and fp64's bubble_release roots, for
        the arch and, whole, for the donor its resolve merges in (kscope-core-5: the donor's shared
        forms were cut to the forms named unchanged, which left F2F and FRND out on sm_100a); and
        the prefix of each wildcard form among them (``F*``), which resolve.py matches as a prefix
        of the root while pipemodel._text_sensitive keeps only ``F``."""
        def of(entry: dict) -> Tuple[set, set]:
            br = ((entry.get("units") or {}).get("fp64") or {}).get("bubble_release")
            value = br.get("value") if isinstance(br, dict) else None
            roots = _text_sensitive(entry) | (set(value) if isinstance(value, dict) else set())
            return roots, {f[:-1] for f in _text_forms(entry) if f.endswith("*")}
        roots, prefixes = of(E)
        try:
            idn = (getattr(T, "identical", None) or (lambda: {}))().get(arch) or {}
            if idn.get("donor") and idn["donor"] != arch:
                more, wild = of(T.entry(idn["donor"]) or {})
                roots |= more
                prefixes |= wild
        except Exception:  # noqa: BLE001 - an unreadable donor: every text is its own key
            return frozenset(("*",)), ()
        return frozenset(roots), tuple(sorted(prefixes))

    def text_key(self, mn: str, text: str) -> str:
        """What a resolve of ``mn`` reads from ``text``: the text for a root the law (or its donor)
        reads it for, else nothing, so rows that differ only in registers share one answer."""
        root = mn.split(".", 1)[0]
        if "*" in self.tsens or root in self.tsens:
            return text
        return text if self.tprefix and any(root.startswith(p) for p in self.tprefix) else ""

    def _control(self, E: dict) -> None:
        ctl = self.ctl = E.get("control") if isinstance(E.get("control"), dict) else {}
        self.cv = {k: _pred_value(ctl, k)[0] for k in ("bra_taken", "warpsync_all", "warpsync_reg",
                                                       "bssy_interval", "bsync", "call_rel", "ret_rel")}
        bssy = _ctl_forms(ctl, "bssy_interval", "BSSY")
        self.forms = {"bsync": _ctl_forms(ctl, "bsync", "BSYNC"), "bssy_interval": bssy,
                      "bssy_holds": _ctl_forms(ctl, "bssy_interval", "BSSY", "holds", bssy),
                      "break_hold": _ctl_forms(ctl, "break_hold", "BREAK")}
        cv = self.cv
        self.sw_cost = cv["bsync"] + cv["bra_taken"] if cv["bsync"] > 0 and cv["bra_taken"] > 0 else -1
        bh = ctl.get("break_hold") if isinstance(ctl.get("break_hold"), dict) else {}
        self.bh_vals = {int(k): v for k, v in (bh.get("value") or {}).items()
                        if str(k).isdigit() and isinstance(v, int) and not isinstance(v, bool) and v > 0} \
            if isinstance(bh.get("value"), dict) else {}

    def _fp64(self, E: dict) -> None:
        ar = ((E.get("units") or {}).get("fp64") or {}).get("after_release")
        self.ar_vals = ar.get("value") if isinstance(ar, dict) and isinstance(ar.get("value"), dict) else {}
        self.ar_prod = ar.get("producers") if self.ar_vals and isinstance(ar.get("producers"), dict) else {}
        self.ar_all = frozenset(f for fs in self.ar_prod.values() for f in fs or ())
        self.ar_st = (ar or {}).get("status") if self.ar_vals else None
        go = ((E.get("units") or {}).get("fp64") or {}).get("guard_off")
        self.go_ar = go.get("after_release") if isinstance(go, dict) and isinstance(
            go.get("after_release"), dict) else {}
        self.go_st = go.get("status") if isinstance(go, dict) else None


class _Barriers:
    def __init__(self):
        self.clear, self.est, self.unknown, self.setter = [0] * 6, [False] * 6, [False] * 6, [-1] * 6
        self.set_t: List[Optional[int]] = [None] * 6
        self.set_mn: List[Tuple[str, List[str]]] = [("", [])] * 6
        self.set_w = [False] * 6
        self.pre_clear, self.pre_est = [0] * 6, [False] * 6
        self.pre_unknown, self.pre_setter, self.last_unknown = [False] * 6, [-1] * 6, [False] * 6

    def release(self, x: int, when: int, est: bool) -> None:
        if when > self.clear[x]:
            self.clear[x], self.est[x] = when, est
        elif when == self.clear[x]:
            self.est[x] = self.est[x] and est

    def release_unknown(self, x: int, row: int) -> None:
        self.unknown[x], self.setter[x], self.last_unknown[x] = True, row, True

    def set_by(self, bi: int, ti: int, form: Tuple[str, List[str]], write: bool) -> None:
        self.set_t[bi], self.pre_clear[bi], self.set_mn[bi] = ti, self.clear[bi], form
        self.set_w[bi], self.pre_est[bi] = write, self.est[bi]
        self.pre_unknown[bi], self.pre_setter[bi], self.last_unknown[bi] = \
            self.unknown[bi], self.setter[bi], False

    def unseen(self, waited: Tuple[int, ...], wva: int, dep_bits: int, setters) -> int:
        if wva <= 0 or not waited:
            return 0
        mask = 0
        set_t, set_w, set_mn = self.set_t, self.set_w, self.set_mn
        for bi in waited:
            if set_t[bi] is not None and set_w[bi] and not (dep_bits >> bi & 1) and (
                    setters is None or any(_is_form(f, *set_mn[bi]) for f in setters)):
                mask |= 1 << bi
        return mask

    def drain(self, bi: int, unseen: bool) -> Optional[int]:
        if unseen:
            hit = self.pre_setter[bi] if self.pre_unknown[bi] else None
            self.pre_unknown[bi], self.pre_setter[bi] = False, -1
            self.unknown[bi] = self.last_unknown[bi]
            self.setter[bi] = self.setter[bi] if self.last_unknown[bi] else -1
            return hit
        hit = self.setter[bi] if self.unknown[bi] else None
        self.unknown[bi], self.setter[bi] = False, -1
        self.pre_unknown[bi], self.pre_setter[bi], self.last_unknown[bi] = False, -1, False
        return hit


_WAITED_BITS = tuple(tuple(bi for bi in range(6) if mask >> bi & 1) for mask in range(64))


@functools.lru_cache(maxsize=4096)
def _mn_parts(mn: str) -> Tuple[str, Tuple[str, ...]]:
    """A mnemonic's root and modifiers. A posted listing chooses the mnemonics, so the memo is
    bounded in count, and its callers keep only mnemonics of at most _MN_MEMO_CHARS in it, so its
    bytes are bounded too. It holds the modifiers as a tuple, so each row takes its own list."""
    root, *mods = mn.split(".")
    return root, tuple(mods)


#: the longest real mnemonic with its modifiers is about 40 characters; a longer one is read, never kept
_MN_MEMO_CHARS = 64


#: tries at a row's prefetch fit against its other waits (each moves it later; one is the rule)
_PF_ROUNDS = 8


class _Collectors:
    def __init__(self, k: int, bank_free: List[int]):
        self.k, self.bank_free = k, bank_free
        self.done, self.rows, self.hold, self.hold_row = [], [], 0, -1
        self.prev, self.gap = None, 0

    def gate(self, ti: int, hides: bool, reading: bool) -> Tuple[int, int, int]:
        tq = ti if hides else (0 if self.prev is None else self.prev + self.gap)
        base, gate_row = tq, -1
        if reading:
            if len(self.done) >= self.k and self.done[-self.k] > tq:
                tq, gate_row = self.done[-self.k], self.rows[-self.k]
            if self.hold > tq:
                tq, gate_row = self.hold, self.hold_row
            self.hold, self.hold_row = 0, -1
        return tq, base, gate_row

    def place(self, i: int, rr, tq: int, wide: bool) -> None:
        done, _at = pipebank.place(rr, tq, self.bank_free)
        self.done.append(done)
        self.rows.append(i)
        if wide:
            self.hold, self.hold_row = done, i


# Shared with the standalone bank timing walk.


class _Row:
    __slots__ = ("i", "ic", "text", "mn", "g", "neg", "off", "root", "mods", "st", "y", "wbar", "rbar", "wm",
                 "key", "r", "units", "tunits", "own_units", "mode", "b", "slots", "fixed", "off_w", "off_r",
                 "rr", "reading", "ti", "why", "t_nob", "gate_row", "qw", "tq", "conv_timed", "waits",
                 "dep_bits", "dep_vague", "waited", "chosen", "ub", "steer_ord", "unseen", "est_bind")


class Memos:
    """The model's lookups by form (resolve, catalog pipe, pair readiness, operand roles, contract
    pairs), which depend on the arch and the data alone: one per call by default, and pipe_ops shares
    one across the calls of one arch and data, so a new listing of the same kernel reuses them."""
    __slots__ = ("resolve", "catalog", "pair", "roles", "contract")

    def __init__(self):
        self.resolve, self.catalog, self.pair, self.roles, self.contract = {}, {}, {}, {}, {}

    def size(self) -> int:
        """Entries, a resolve result (several KiB) counted as eight of the others."""
        return 8 * len(self.resolve) + sum(len(getattr(self, k)) for k in self.__slots__[1:])


class _Walk:
    file_free = prev_gap = prev_gap_raw = 0
    prev_ctl = prev_s0 = tail = lower = bank_unk_prev = est_t = False
    prev_t = last_bssy = fp64_last = None

    def __init__(self, T, arch: str, E: dict, texts, ics, rw, regs, blocks, edges, bank, bank_mode: str,
                 classes, mem_cycles: int, hides: bool, switch, guard_off, guard_on, memos: Optional[Memos],
                 gap_y0: Optional[int] = None, width_deltas=None):
        self.T, self.arch, self.E = T, arch, E
        self.width_deltas = width_deltas
        self.texts, self.ics, self.rw, self.regs, self.blocks, self.edges = texts, ics, rw, regs, blocks, edges
        self.bank, self.bank_mode, self.classes, self.mem_cycles = bank, bank_mode, classes, mem_cycles
        self.hides = hides
        self.switch, self.guard_off, self.guard_on = switch, guard_off, guard_on
        self.n = n = len(ics)
        self.reached = _reached_rows(edges, blocks)
        self.rules = _Rules(T, arch, E.get("pipe_map"))
        self._reg_ids = {name: k for k, name in enumerate(regs)}
        self.names: List[str] = list(regs)
        self._columns(n)
        self.tables = _Tables()
        self.tix = self.tables.ix
        self.class_prov, self.pipes, self._pipe_ix = {}, [], {}
        self.memos = memos = memos if memos is not None else Memos()
        self.memo: Dict[Tuple[str, str], dict] = memos.resolve
        self.cpmemo: Dict[str, Optional[dict]] = memos.catalog
        self._ppmemo: Dict[Tuple[str, str], int] = {}
        isbank = isinstance(bank, dict)
        self.bank_stall = bank.get("stall") if isbank else None
        self.bank_conf = bank.get("conf") if isbank else None
        self.bank_reads = bank.get("reads") if isbank else None
        bank_free = [0] * (bank.get("banks", 2) if isbank else 2)
        self.bars = _Barriers()
        self.law = law = _Law(T, arch, E)
        if isbank and "gap_stall1_y0" not in (E.get("issue") or {}) and bank.get("floor"):
            # no timing law measured the stall-1 gap at bit 109 = 0: the bank law's floor gives it
            law.gap_y0 = max(law.gap_y0, math.ceil(bank["floor"][0]))
        if gap_y0 is not None:
            # the walk without banks that conf is charged against: the bank walk's gap
            law.gap_y0 = max(law.gap_y0, gap_y0)
        self.unit_free, self.unit_row, self.unit_unknown = {}, {}, {}
        self.sw_rows = frozenset(switch or ())
        self.go_rows, self.gon_rows = frozenset(guard_off or ()), frozenset(guard_on or ())
        self.parity = bank_mode == "parity"
        # no timing law names any form fixed: the class table's fixed-latency rows read the banks
        self.class_banks = not E.get("pipe_map")  # A release-only law has no fixed-pipe rules.
        queued = bool(law.bscope and law.qk and self.parity)
        self.queue = _Collectors(law.qk, bank_free) if queued else None
        pf = bank.get("prefetch") if isbank else None
        self.prefetch = _Prefetch(pf, len(bank_free)) if (
            pf and hides and bank_mode == "marginal") else None
        # by default (several warps) the same prefetch1 reads run on the warp's own issue slots:
        # a stall, a yield or a wait is other warps' time and drains nothing, while rows issued
        # back to back keep the early read (the raw conflict cycles charged tb2_fadd_alt's
        # alternating pairs 33 where the hardware reads 17 at 1 to 10 warps per SMSP)
        self.slot_pf = _Prefetch(pf, len(bank_free), slot_clock=True) if (
            pf and not hides and bank_mode == "marginal") else None
        self.slot_prev: Optional[int] = None
        self.slot_gap = 0
        self.qt: Optional[List[int]] = [-1] * n if queued else None
        # with prefetch: the row whose reads held each row (pipemodel._charge_queue turns these
        # into conf against the walk without banks)
        self.pf_hold: Optional[List[int]] = [-1] * n if self.prefetch is not None else None
        self.walk_n = n

    def _columns(self, n: int) -> None:
        def col(v):
            return [v] * n
        self.t, self.u, self.u2, self.busy = col(-1), col(-1), col(-1), col(0)
        self.bst, self.half, self.occ = col(-1), col(0), col(0)
        self.bst_s: List[Optional[str]] = col(None)
        self.lat, self.latx, self.rrel = col(-1), col(-1), col(-1)
        self.dom, self.src, self.pg, self.pgn = col(D_NONE), col(S_NONE), col(-1), col(0)
        self.stall, self.yld, self.wb, self.rb = col(0), col(0), col(NO_BAR), col(NO_BAR)
        self.wait, self.reuse, self.bind, self.flags, self.conf = col(0), col(0), col(B_START), col(0), col(0)
        self.bhold, self.bwait = col(-1), col(0)
        self.se_add = col(0)                    # the law's stall_extra hold on a row that has one
        self.own, self.share, self.wall = col(0), col(0.0), col(0)
        self.rule_ix, self.cls_ix, self.cstat_ix, self.sub_ix, self.opc = (col(-1) for _ in range(5))
        self.lst, self.ust, self.xst, self.lf, self.fst = (col(-1) for _ in range(5))
        self.pdat, self.pgrd, self.pst = col(-1), col(-1), col(-1)
        self.bw, self.br, self.wus, self.uus, self.pp, self.ctk, self.csw = (col(-1) for _ in range(7))
        self.uh, self.ar_row, self.rrs, self.far_of = col(None), col(None), col(None), col(None)
        self.ufx, self.est_ev, self.fixed_of = col(False), col(False), col(False)
        self.units_of: List[List[str]] = [[] for _ in range(n)]
        self.mods_of: List[List[str]] = [[] for _ in range(n)]
        self.root_of: List[str] = col("")
        self.wr: List[int] = []
        self.rd: List[int] = []
        self.wat, self.rat = [0] * (n + 1), [0] * (n + 1)

    def _rid(self, name: str) -> int:
        k = self._reg_ids.get(name)
        if k is None:
            k = self._reg_ids[name] = len(self.names)
            self.names.append(name)
        return k

    def _writes(self, i: int) -> List[int]:
        return self.wr[self.wat[i]:self.wat[i + 1]]

    def marks(self, r: int) -> tuple:
        return (tuple(self.names[x] for x in self.wr[self.wat[r]:self.wat[r + 1]]),
                tuple(self.names[x] for x in self.rd[self.rat[r]:self.rat[r + 1]]))

    def mnems(self, m: int) -> List[str]:
        opcodes = self.tables.lists["opcodes"]
        return [opcodes[o] if o >= 0 else "" for o in self.opc[:m]]

    def bank_walk(self) -> dict:
        return {"bind": self.bind, "uh": self.uh, "ufx": self.ufx, "uus": self.uus, "wus": self.wus,
                "hides": self.hides, "prefetch": self.prefetch is not None,
                "operand_trace": (self.prefetch or self.slot_pf).trace
                if (self.prefetch or self.slot_pf) is not None else {},
                "F_WAIT": F_WAIT_UNKNOWN | F_WAIT_UNSEEN, "F_SWITCH": F_SWITCH,
                "B_GAP": B_GAP, "B_BANK": B_BANK}

    def run(self, walk_n: int) -> None:
        self.walk_n = walk_n
        for i in range(walk_n):
            if (row := self._marks(i)) is not None:
                self._place(row)

    def _place(self, row: _Row) -> None:
        self._parse(row)
        self._resolve(row)
        self._pipe_entry(row)
        self._occupancy(row)
        self._result(row)
        self._global_load(row)
        self._guard_off(row)
        self._bank_reads(row)
        self._issue_base(row)
        self._candidate(row)
        self._issue(row)
        self._depbar_vague(row)
        self._drain_waits(row)
        self._claim_unit(row)
        self._record(row)
        self._fp64_after(row)
        self._release_barriers(row)
        gap = self._issue_gap(row)
        gap, ctl_bound = self._control_cost(row, gap)
        g_raw = gap
        gap = self._bank_cost(row, gap)
        self._queue_place(row)
        if self.prefetch is not None and row.i in self.prefetch.of:
            self.prefetch.after(row.ti, gap)
        if self.slot_pf is not None and row.i in self.slot_pf.of:
            self.slot_gap = self._slot_gap(row)
            self.slot_pf.after(self.slot_prev, self.slot_gap)
        self.prev_t, self.prev_gap, self.prev_gap_raw, self.prev_ctl = row.ti, gap, g_raw, ctl_bound

    def _marks(self, i: int) -> Optional[_Row]:
        ic = self.ics[i]
        text = self.texts[i] if i < len(self.texts) else None
        marks = self.rw[i] if i < len(self.rw) else None
        valid = ic is not None and isinstance(text, str) and text.strip()
        mo = mnemonic_of(text) if valid else None
        g, neg = mo[1:] if mo else (None, False)
        off = bool(g) and ((g in ("PT", "UPT") and neg) or i in self.go_rows)
        for m in marks or ():
            if isinstance(m, (list, tuple)) and len(m) == 2 \
                    and isinstance(m[0], int) and 0 <= m[0] < len(self.regs):
                if m[1] in (0, 2) and not off:
                    self.wr.append(m[0])
                if m[1] in (1, 2):
                    self.rd.append(m[0])
        self.wat[i + 1], self.rat[i + 1] = len(self.wr), len(self.rd)
        if not valid:
            return None
        row = _Row()
        row.i, row.ic, row.text, row.mn, row.g, row.neg, row.off = i, ic, text, mo[0], g, neg, off
        return row

    def _parse(self, row: _Row) -> None:
        i = row.i
        self.flags[i] |= F_INSN
        st, y, wbar, rbar, wm, ru = ctrl_of(row.ic)
        self.stall[i], self.yld[i], self.wb[i], self.rb[i], self.wait[i], self.reuse[i] = st, y, wbar, rbar, wm, ru
        row.st, row.y, row.wbar, row.rbar, row.wm = st, y, wbar, rbar, wm
        mn = row.mn
        root, mods = _mn_parts(mn) if len(mn) <= _MN_MEMO_CHARS else _mn_parts.__wrapped__(mn)
        row.root, row.mods = self.root_of[i], self.mods_of[i] = root, list(mods)
        self.opc[i] = self.tix("opcodes", row.mn)
        if row.g:
            self.pg[i], self.pgn[i] = self._rid(row.g), int(row.neg)

    def _resolve(self, row: _Row) -> None:
        i, mn = row.i, row.mn
        # what resolve.py reads from the text, its donor's forms included (kscope-core-5)
        row.key = key = (mn, self.law.text_key(mn, row.text))
        r = self.memo.get(key)
        if r is None:
            r = self.memo[key] = self.T.resolve(self.arch, mn, row.text)
        row.r = r
        uf = r.get("units") or {}
        row.units = units = list(uf.get("value") or ()) if isinstance(uf, dict) else []
        row.own_units = not isinstance(r.get("timing_units"), list)
        row.tunits = units if row.own_units else r["timing_units"]
        row.mode = (r.get("mode") or {}).get("value") or "one"
        row.b = max(0, _val(r.get("busy")))
        row.slots = max(1, _val(r.get("slots")))
        if r.get("rule_index") is not None:
            self.rule_ix[i] = self.rules.index(r)
        if isinstance(uf, dict) and uf.get("status"):
            self.ust[i] = self.tix("status", uf["status"])
        if isinstance(uf, dict) and uf.get("status") == "inherited":
            self.flags[i] |= F_INHERITED
            self.cstat_ix[i] = self.tix("cstat", (uf.get("note") or "inherited").replace("the pipe catalog: ", ""))
        if not units:
            self.flags[i] |= F_UNKNOWN_UNIT
        elif r.get("rule_index") is None:
            self.flags[i] |= F_UNIT_CATALOG
        self.units_of[i] = units

    def _pipe_entry(self, row: _Row) -> None:
        pk = self._ppmemo.get(row.key)
        if pk is None:
            pk = -1
            mn, r, units = row.mn, row.r, row.units
            if mn in self.cpmemo:
                cp = self.cpmemo[mn]
            else:
                try:
                    cp = self.cpmemo[mn] = catalog_pipe(self.arch, mn)
                except Exception:
                    cp = None            # not kept: the memo is shared, and the next call may not fail
            rpv = next((f["pipe_provenance"] for f in (r.get("pipe"), r.get("units"))
                        if isinstance(f, dict) and isinstance(f.get("pipe_provenance"), dict)), None)
            if cp is not None or (rpv and units):
                ent = dict(cp) if cp is not None else {"pipe": units[0], "label": units[0], "subpipe": None}
                if rpv and cp is None:
                    ent["provenance"] = _prov_out(rpv)
                pk = self._pipe_index(ent)
            self._ppmemo[row.key] = pk
        self.pp[row.i] = pk

    def _pipe_index(self, ent: dict) -> int:
        k = json.dumps(ent, sort_keys=True)
        if k not in self._pipe_ix:
            self._pipe_ix[k] = len(self.pipes)
            self.pipes.append(ent)
        return self._pipe_ix[k]

    def _occupancy(self, row: _Row) -> None:
        i, r, b, units = row.i, row.r, row.b, row.units
        self.busy[i] = b
        bf = r.get("busy") if isinstance(r.get("busy"), dict) else {}
        if b > 0 and bf.get("status"):
            self.bst_s[i] = bf["status"]
        if b >= HALF_BUSY and r.get("rule_index") is not None and bf.get("unit") == _PER_SMSP \
                and units and all(x in HALF_UNITS for x in units):
            self.occ[i], self.half[i] = b, int(b == HALF_BUSY)
        if r.get("steered_class_b") or row.root in ((self.E.get("domains") or {}).get("class_b") or ()):
            self.flags[i] |= F_CLASSB

    def _result(self, row: _Row) -> None:
        i, r = row.i, row.r
        row.fixed = fixed = bool(r.get("fixed"))
        if fixed:
            self._fixed_result(row)
        elif _val(r.get("release")) >= 0 or _val(r.get("read_release")) >= 0:
            self.lat[i], self.rrel[i], self.src[i] = _val(r.get("release")), _val(r.get("read_release")), S_LAW
            rel = r.get("release") if _val(r.get("release")) >= 0 else r.get("read_release") or {}
            self.lst[i] = self.tix("status", rel.get("status") or "unknown")
        elif (r.get("release") or {}).get("known") or (r.get("raw_d0") or {}).get("known") \
                or row.root in _NO_RESULT:
            pass
        else:
            self._class_estimate(row)
        self.dom[i] = _domain(self.E, row.root, row.tunits[0] if row.tunits else None)
        if fixed:
            self.flags[i] |= F_FIXED
        self.fixed_of[i] = fixed

    def _fixed_result(self, row: _Row) -> None:
        i, r, tix = row.i, row.r, self.tix
        fs, fx = r.get("raw_same"), r.get("raw_cross")
        if _val(r.get("raw_d0")) >= 0:
            fs, fx = r.get("raw_d0"), r.get("raw_d1")
        elif _val(r.get("pred_data")) >= 0 or _val(r.get("pred_guard")) >= 0:
            fs = fx = r.get("pred_data")
            self.pdat[i], self.pgrd[i] = _val(r.get("pred_data")), _val(r.get("pred_guard"))
            self.pst[i] = tix("status", (r.get("pred_data") or {}).get("status") or "unknown")
        self.lat[i], self.latx[i], self.src[i] = _val(fs), _val(fx), S_LAW
        self.lst[i] = tix("status", (fs or {}).get("status") or "unknown")
        self.xst[i] = tix("status", (fx or {}).get("status") or "unknown")
        names = self.names
        if self.pdat[i] < 0 and any(names[x].startswith("P") for x in self._writes(i)):
            pq = self.T.pred_result(self.arch, row.mn)
            self.pdat[i], self.pgrd[i] = _val(pq.get("pred_data")), _val(pq.get("pred_guard"))
            self.pst[i] = tix("status", (pq.get("pred_data") or {}).get("status") or "unknown")
        if self.pdat[i] < 0 and isinstance(self.E.get("upredicate"), dict) and hasattr(self.T, "upred_result") \
                and any(names[x].startswith("UP") for x in self._writes(i)):
            uq = self.T.upred_result(self.arch, row.mn)
            self.pdat[i], self.pgrd[i] = _val(uq.get("data")), _val(uq.get("guard"))
            self.pst[i] = tix("status", (uq.get("data") or {}).get("status") or "unknown")
        if _val(r.get("raw_far")) >= 0 and r.get("far"):
            self.lf[i] = _val(r["raw_far"])
            self.fst[i] = tix("status", r["raw_far"].get("status") or "unknown")
            self.far_of[i] = r["far"]
        elif r.get("far") and (r.get("raw_far") or {}).get("known"):
            self.far_of[i] = r["far"]

    def _class_estimate(self, row: _Row) -> None:
        i, classes = row.i, self.classes
        try:
            from . import latency as _lat
            c = classes.get(_lat.classify(row.text, self.arch)) if classes else None
        except Exception:
            c = None
        if c is None or c.name == "unknown" or _lat.is_unmeasured(c):
            return
        self.lat[i], self.src[i] = int(c.completion), S_TABLE
        if (rr := getattr(c, "read_release", None)) is not None:
            self.rrel[i] = int(rr)
        self.cls_ix[i] = self.tix("classes", c.name)
        self.class_prov[c.name] = getattr(c, "provenance", "") or ""
        self.flags[i] |= F_EST
        if c.name in getattr(_lat, "FIXED_CLASSES", ()):
            self.flags[i] |= F_FIXED_CLASS

    def _global_load(self, row: _Row) -> None:
        if row.root not in GLOBAL_LOADS or row.fixed or row.off:
            return
        i = row.i
        if self.src[i] == S_TABLE and self.rrel[i] < 0:
            self.flags[i] &= ~F_EST
            self.cls_ix[i] = -1
        # only LDG has measured width rows (timing/resolve.py load_width_delta); a generic LD keeps the baseline
        delta = 0 if row.root != "LDG" else (
            int(self.width_deltas.get(self.T.load_width(row.mn), 0) or 0)
            if self.width_deltas is not None else self.T.load_width_delta(self.arch, row.mn))
        self.lat[i], self.src[i], self.lst[i] = (self.mem_cycles + delta, S_MEM, -1)
        self.tix("reason", "mem_cycles")

    def _guard_off(self, row: _Row) -> None:
        row.off_w = row.off_r = False
        if not row.off:
            return
        i, r, fixed = row.i, row.r, row.fixed
        self.flags[i] |= F_GUARD_OFF
        self.tix("reason", "guard_off")
        ow, orr = _val(r.get("off_release")), _val(r.get("off_read_release"))
        if not fixed and ow >= 0:
            row.off_w = True
            self.lat[i], self.src[i] = ow, S_LAW
            self.lst[i] = self.tix("status", (r.get("off_release") or {}).get("status") or "unknown")
        if not fixed and orr >= 0:
            row.off_r = True
            self.rrel[i] = orr
        if not row.off_w:
            self.lat[i] = self.latx[i] = self.lf[i] = self.pdat[i] = self.pgrd[i] = -1
            self.lst[i] = self.xst[i] = self.tix("status", "unknown")
        if not row.off_r:
            self.rrel[i] = -1

    def _bank_reads(self, row: _Row) -> None:
        i, rr = row.i, None
        if not row.fixed and self.class_banks and self.flags[i] & F_FIXED_CLASS:
            self.fixed_of[i] = True             # the bank column's fixed rows (pipebank.columns)
        if self.fixed_of[i] and isinstance(self.bank, dict):
            names = self.names
            rd_set = {int(names[x][1:]) for x in self.rd[self.rat[i]:self.rat[i + 1]]
                      if names[x][:1] == "R" and names[x][1:].isdigit()}
            rr = self.rrs[i] = pipebank.row_reads(self.bank, i, rd_set, self.parity,
                                                  row.root == "IMAD" and "WIDE" in row.mods)
        row.rr = rr
        row.reading = rr is not None and rr.unknown is None and rr.reads_file()
        if self.bank_unk_prev:
            self.lower = True
        self.bank_unk_prev = self.bank_unk_prev or (rr is not None and rr.unknown is not None)

    def _issue_base(self, row: _Row) -> None:
        if self.prev_t is None:
            ti, why = 0, B_START
        else:
            ti, why = self.prev_t + self.prev_gap, B_GAP
            if self.prev_gap > self.prev_gap_raw:
                why = B_BANK
            elif self.prev_ctl:
                why = B_CONTROL
        row.t_nob, row.gate_row, row.qw, row.tq = ti, -1, 0, ti
        if self.queue is not None:
            tq, base, row.gate_row = self.queue.gate(ti, self.hides, row.reading)
            row.tq = tq
            if not self.hides:
                row.qw = tq - base
            elif tq > ti:
                ti, why = tq, B_BANK
        elif self.law.bscope and self.file_free > ti and row.reading:
            ti, why = self.file_free, B_BANK
        row.conv_timed = row.root in ("BSSY", "BSYNC") and bool(_CONV_TIMED.match(row.text))
        hold = self.law.cv["bssy_interval"]
        if row.mn in self.law.forms["bssy_holds"] and row.conv_timed and self.last_bssy is not None \
                and hold > 0 and self.last_bssy + hold > ti:
            ti, why = self.last_bssy + hold, B_CONTROL
            row.t_nob = max(row.t_nob, ti)
        row.ti, row.why = ti, why
        if self.lower:
            self.flags[row.i] |= F_LOWER
        if self.est_t:
            self.flags[row.i] |= F_T_EST
        self._depbar(row)

    def _depbar(self, row: _Row) -> None:
        # A DEPBAR's own operands wait too. The indices it drains wait like wait-mask bits; any
        # other index it names (a nonzero or register count, a list beside a .LE count, a guard
        # that may skip it), and every index of a spelling the parser does not read, waits for
        # some unknown time, so this row and every later one is a lower bound. A row whose guard
        # is off for every lane never runs and waits for nothing, and one whose guard is on for
        # every lane runs like an unguarded DEPBAR. Which of the other indices stay unknown waits
        # only _depbar_vague can say, once issue knows which of the row's wait bits see a barrier.
        row.waits, row.dep_bits, row.dep_vague = row.wm, 0, frozenset()
        form = depbar_form(row.text) if row.root == "DEPBAR" and not row.off else None
        if form is None:
            return
        drains = depbar_drains(form, guard_on=row.i in self.gon_rows)
        for k in drains:
            row.waits |= 1 << k
            row.dep_bits |= 1 << k
        row.dep_vague = depbar_named(form) - drains

    def _depbar_vague(self, row: _Row) -> None:
        # A wait bit that sees its barrier drains that index fully, so the DEPBAR's own count on it
        # waits for nothing more. A wait bit issued too early to see the barrier drains nothing
        # (the row waits only for the release before the last setter), so the count still waits
        # for some unknown time. This runs before the row's waits drain the setters it reads.
        if not row.dep_vague:
            return
        if vague := {k for k in row.dep_vague if not (row.wm >> k & 1 and not (row.unseen >> k & 1))}:
            self.flags[row.i] |= F_WAIT_UNKNOWN | F_LOWER
            self.lower = True
            self.wus[row.i] = max(self.bars.setter[k] for k in vague)

    def _candidate(self, row: _Row) -> None:
        i, units, b = row.i, row.units, row.b
        row.chosen, row.ub, row.steer_ord = [], 0, None
        if units and b:
            if row.mode == "both":
                row.ub, row.chosen = max(self.unit_free.get(x, 0) for x in units), list(units)
            else:
                row.steer_ord = steer_order(row.r) if len(units) > 1 else None
                x = units[0] if len(units) == 1 else steer_pick(units, self.unit_free, None)
                row.ub, row.chosen = self.unit_free.get(x, 0), [x]
        row.waited = _WAITED_BITS[row.waits & 63]
        self.own[i] = row.ti + row.qw - self.prev_t if self.prev_t is not None else 0
        self.wall[i] = row.waits
        pk = _val(row.r.get("peak")) if isinstance(row.r.get("peak"), dict) else -1
        ri, rules = self.rule_ix[i], self.rules.all
        if 0 <= ri < len(rules) and pk > 0 and rules[ri][0].get("scope") == "SM":
            # the law keeps the peak to 4 places, so 1/peak is the integer cadence unless that is fractional
            sh = 1.0 / pk
            self.share[i] = float(round(sh)) if abs(sh - round(sh)) <= 0.01 * sh else round(sh, 4)

    def _settle(self, row: _Row, t: int, why: int, unseen: int, ub: int, extra: int) -> Tuple[int, int, bool]:
        # An unseen wait still waits for the release before its last setter.
        bars, est = self.bars, False
        if row.waited:
            pre_clear, pre_est, clear, bars_est = bars.pre_clear, bars.pre_est, bars.clear, bars.est
            for bi in row.waited:
                if unseen >> bi & 1:
                    c, e = pre_clear[bi], pre_est[bi]
                else:
                    c, e = clear[bi], bars_est[bi]
                if c > t:
                    t, why, est = c, B_BARRIER, e
                elif c == t and why == B_BARRIER:
                    est = est and e
        if ub > t:
            t, why, est = ub, B_UNIT, False
        if extra > 0:
            t, why = t + extra, B_BANK
        return t, why, est

    def _wait_fixpoint(self, row: _Row, t0: int, why0: int, unseen: int, extra: int, steered: bool) -> tuple:
        # A wait becomes visible once issue moves far enough past its setter, which can move issue
        # again (and re-steer the unit), so iterate to a fixpoint.
        if not unseen and not steered:
            t, why, est = self._settle(row, t0, why0, 0, row.ub, extra)
            return t, why, est, 0, None
        ub, x = row.ub, None
        wva, set_t = self.law.wva, self.bars.set_t
        for _ in range(8):
            if steered:
                t = self._settle(row, t0, why0, unseen, 0, extra)[0]
                x = steer_pick(row.units, self.unit_free, t, row.steer_ord)
                free = self.unit_free.get(x, 0)
                ub = 0 if free <= t else free
            t, why, est = self._settle(row, t0, why0, unseen, ub, extra)
            if not unseen:
                break
            still = 0
            for bi in _WAITED_BITS[unseen]:
                if t < set_t[bi] + wva:
                    still |= 1 << bi
            if still == unseen:
                break
            unseen = still
        return t, why, est, unseen, x

    def _slot_hold(self, row: _Row) -> None:
        """By default: row i's reads placed on the warp's issue-slot clock, one slot after the
        previous row the bank model times. The cycles row i waits there add to its issue from the
        previous row, and so to its ``own`` (the multi-warp walk's per-row input, as the gap's
        conflict cycles were), before its barrier and unit waits, which can absorb them. They go
        to the conf of the row whose reads held it, except that a wait for an IMAD.WIDE's
        second pass belongs to the waiting row. The one-warp walk uses the same rule."""
        sp = self.slot_pf
        sp.begin(row.i)
        tq = 0 if self.slot_prev is None else self.slot_prev + self.slot_gap
        t, held = sp.fit(row.i, tq)
        sp.place(row.i, t)
        self.slot_prev = t
        hold = max(0, t - tq)
        second = sp.trace.get(row.i, {}).get("blocked_by_second")
        self.conf[row.i if second or held < 0 else held] += hold
        if hold:
            self.own[row.i] += hold
            row.ti += hold
            row.why = B_BANK

    def _slot_gap(self, row: _Row) -> int:
        """The slots row i takes of the warp's own issue: its issue slots, and through an
        IMAD.WIDE's stall_extra hold, in which its second half-row reads (a GB202 tb2_wide_lea);
        the stall past 1 and the yield-0 cycle are other warps' time (BANK_MODEL.md: the
        2-cycle stall-1 gap at raw yield 0 is one warp's timing, b4 / b10)."""
        g = max(1, row.slots)
        if (se := self.se_add[row.i]) > 0:
            g = max(g, 1 + se)
        return g

    def _issue(self, row: _Row) -> None:
        law = self.law
        if self.slot_pf is not None and row.i in self.slot_pf.of:
            self._slot_hold(row)
        unseen = self.bars.unseen(row.waited, law.wva, row.dep_bits, law.wv_setters)
        steered = bool(row.units and row.b and row.mode != "both" and len(row.units) > 1 and row.steer_ord)
        ti, why, est, still, x = self._wait_fixpoint(row, row.ti, row.why, unseen, row.qw, steered)
        if steered:
            row.chosen = [x]
        if still:
            self.flags[row.i] |= F_WAIT_UNSEEN
        if row.gate_row >= 0:
            # the issue cycle without the collector queue's hold: the hold is the difference
            alt = self._wait_fixpoint(row, row.t_nob, B_GAP, unseen, 0, steered)[0]
            if ti - alt > 0:
                self.bhold[row.i], self.bwait[row.i] = row.gate_row, ti - alt
        pf = self.prefetch
        if pf is not None and row.i in pf.of:
            pf.begin(row.i)
            t0, held = ti, -1
            for _ in range(_PF_ROUNDS):
                t2, h = pf.fit(row.i, ti)
                if t2 <= ti:
                    break
                held = h if held < 0 else held
                ti, why, est, still, x = self._wait_fixpoint(row, t2, B_BANK, unseen, 0, steered)
                if steered:
                    row.chosen = [x]
            else:
                # a later wait kept moving the reads onto other rows' late reads: the reads win
                t2 = pf.fit(row.i, ti)[0]
                if t2 > ti:
                    ti, why = t2, B_BANK
            if ti > t0:
                self.pf_hold[row.i] = row.i if pf.blocked_by_second.get(row.i) else held
            pf.place(row.i, ti)
        row.ti, row.why, row.est_bind, row.unseen = ti, why, est, still

    def _drain_waits(self, row: _Row) -> None:
        i = row.i
        for bi in row.waited:
            if (setter := self.bars.drain(bi, bool(row.unseen >> bi & 1))) is not None:
                self.flags[i] |= F_WAIT_UNKNOWN | F_LOWER
                self.lower = True
                if self.wus[i] < 0:
                    self.wus[i] = setter
        if row.est_bind:
            self.flags[i] |= F_T_EST
            self.est_t = self.est_ev[i] = True

    def _claim_unit(self, row: _Row) -> None:
        i, units, tunits, b = row.i, row.units, row.tunits, row.b
        if held := [self.unit_unknown[x] for x in tunits if x in self.unit_unknown]:
            self.flags[i] |= F_LOWER
            self.lower = True
            self.uus[i] = max(held)
        if units and b:
            self.uh[i] = [(self.unit_row[x], self.unit_free[x]) for x in
                          (units if row.mode == "both" else row.chosen) if x in self.unit_row]
            self.ufx[i] = row.mode == "both" or len(units) == 1
            for x in (row.chosen if row.own_units else tunits[:1]):
                self.unit_free[x], self.unit_row[x] = row.ti + b, i
                self.unit_unknown.pop(x, None)
        elif units:
            row.chosen = units[:1]
            if row.r.get("timing_holds", row.r.get("holds_unit", True)):
                for x in tunits:
                    self.unit_unknown[x] = i
        if row.chosen:
            self.u[i] = _UNIT_IX.get(row.chosen[0], -1)
            if len(row.chosen) > 1:
                self.u2[i] = _UNIT_IX.get(row.chosen[1], -1)
            sp = row.r.get("subpipe")
            if isinstance(sp, dict) and sp.get(row.chosen[0]):
                self.sub_ix[i] = self.tix("sub", sp[row.chosen[0]])

    def _record(self, row: _Row) -> None:
        i, ti = row.i, row.ti
        self.t[i], self.bind[i] = ti, row.why
        if row.root == "BSSY" and row.mn in self.law.forms["bssy_interval"] and row.conv_timed:
            self.last_bssy = ti
        wb, rb = row.wbar, row.rbar
        if wb != NO_BAR and wb < 6:
            self.bars.set_by(wb, ti, (row.root, row.mods), True)
        if rb != NO_BAR and rb < 6 and rb != wb:
            self.bars.set_by(rb, ti, (row.root, row.mods), False)

    def _fp64_after(self, row: _Row) -> None:
        law, i = self.law, row.i
        if not law.ar_vals or row.fixed:
            return
        statuses = self.tables.lists["status"]
        fk, fg = _best_form(law.ar_vals, row.root, row.mods)
        fg = fg if isinstance(fg, (int, float)) else _val(fg)
        last = self.fp64_last
        if fk is not None and fg >= 0 and self.lat[i] >= 0 and last is not None and any(
                _is_form(f, *last[3]) for f in law.ar_prod.get(fk) or ()):
            fg, rst = self._after_gap(row, fg, last)
            if fg >= 0:
                self.ar_row[i] = [last[0], fg, self.lat[i]]
                if last[1] + fg - row.ti > self.lat[i]:
                    self.lat[i] = last[1] + fg - row.ti
                    own = statuses[self.lst[i]] if self.lst[i] >= 0 else None
                    self.lst[i] = self.tix("status", _weaker(_weaker(own, rst), last[2]) or "unknown")
        if any(_is_form(f, row.root, row.mods) for f in law.ar_all):
            known = self.lat[i] >= 0 and (row.off_w or not row.off)
            self.fp64_last = (i, row.ti + self.lat[i] if known else None,
                              statuses[self.lst[i]] if self.lst[i] >= 0 else None,
                              (row.root, row.mods), row.off) if (known or row.off) else None

    def _after_gap(self, row: _Row, fg, last: tuple) -> tuple:
        law, rst = self.law, self.law.ar_st
        if not (row.off or last[4]):
            return fg, rst
        kind = None if (row.off and last[4]) else "off_convert" if row.off else "off_producer"
        ent = law.go_ar.get(kind) if kind and isinstance(law.go_ar.get(kind), dict) else {}
        gk, gv = _best_form(ent.get("value") or {}, row.root, row.mods)
        gv = gv if isinstance(gv, (int, float)) else _val(gv)
        if gk is not None and gv >= 0 and last[1] is not None and (not row.off or row.off_w) and any(
                _is_form(f, *last[3]) for f in (ent.get("producers") or {}).get(gk) or ()):
            return gv, law.go_st
        self.lower = True
        self.tix("reason", "guard_off_unmeasured")
        return -1, rst

    def _release_barriers(self, row: _Row) -> None:
        r = row.r
        fbar = -1 if (r.get("bar_release") or {}).get("known") else max(1, _val(r.get("bar_release")))
        if row.wbar != NO_BAR and row.wbar < 6:
            self._write_release(row, fbar)
        if row.rbar != NO_BAR and row.rbar < 6:
            self._read_release(row, fbar)

    def _unknown_release(self, row: _Row, bar: int, guard_off: bool) -> None:
        self.bars.release_unknown(bar, row.i)
        self.flags[row.i] |= F_REL_UNKNOWN
        if guard_off:
            self.tix("reason", "guard_off_unmeasured")

    def _write_release(self, row: _Row, fbar: int) -> None:
        i, bar = row.i, row.wbar
        if row.off:
            if row.off_w:
                self.bw[i] = self.lat[i]
            else:
                self._unknown_release(row, bar, True)
        elif row.fixed and fbar > 0:
            self.bw[i] = fbar
        elif not row.fixed and self.lat[i] >= 0:
            self.bw[i] = self.lat[i]
        else:
            self._unknown_release(row, bar, False)
        if self.bw[i] >= 0:
            self.bars.release(bar, row.ti + self.bw[i], bool(self.flags[i] & F_EST) and self.src[i] != S_MEM)

    def _read_release(self, row: _Row, fbar: int) -> None:
        i, bar = row.i, row.rbar
        # a read barrier without its own release falls back to the write release as a bound
        if row.off:
            if row.off_r:
                self.br[i] = self.rrel[i]
            else:
                self._unknown_release(row, bar, True)
        elif row.fixed and fbar > 0:
            self.br[i] = fbar
        elif row.fixed:
            self._unknown_release(row, bar, False)
        elif self.rrel[i] >= 0:
            self.br[i] = self.rrel[i]
        elif self.lat[i] >= 0:
            self.br[i] = self.lat[i]
            self.flags[i] |= F_RREL_BOUND
        else:
            self._unknown_release(row, bar, False)
        if self.br[i] >= 0:
            self.bars.release(bar, row.ti + self.br[i], bool(self.flags[i] & F_EST))

    def _issue_gap(self, row: _Row) -> int:
        i, st, law = row.i, row.st, self.law
        if st == 0:
            self.flags[i] |= F_STALL0
        if row.root not in ("NOP", "BRA") or i in self.reached:
            self.tail = False
        if self.tail:
            self.flags[i] |= F_UNREACHABLE
        ends = always_leaves(row.text)
        gap = max(st, 1) if st or self.tail or ends else max(1, law.s0_next if self.prev_s0 else law.s0_first)
        self.prev_s0 = st == 0 and not self.tail and not ends
        if ends and i not in self.sw_rows:
            self.tail = True
        if st == 1 and row.y == 0:
            gap = max(gap, law.gap_y0)
        gap = max(gap, row.slots)
        # IMAD.WIDE.U32.X holds like IMAD.WIDE.U32, as measured
        if (se := _val(row.r.get("stall_extra"))) > 0 and st >= 1 and not row.off:
            self.se_add[i] = se
            gap = max(gap, st + se)
        return gap

    def _control_cost(self, row: _Row, gap: int) -> Tuple[int, bool]:
        i, root, mods, law = row.i, row.root, row.mods, self.law
        cv, cf = law.cv, -1
        if root == "WARPSYNC" and mods == ["ALL"]:
            cf = cv["warpsync_all"]
        elif root == "WARPSYNC" and not mods and _REG_OPERAND.search(row.text.split(None, 1)[-1]):
            cf = cv["warpsync_reg"]
        elif root == "BSYNC" and row.mn in law.forms["bsync"] and row.conv_timed:
            cf = cv["bsync"]
        if i in self.sw_rows:
            self.flags[i] |= F_SWITCH
            if root == "BSYNC" and cf == cv["bsync"] and cf > 0 and law.sw_cost > 0:
                self.csw[i] = cf = law.sw_cost
            else:
                self.lower = True
                self.tix("reason", "switch_unmeasured")
        cf = self._taken_cost(row, gap, cf)
        return (cf, True) if cf > gap else (gap, False)

    def _taken_cost(self, row: _Row, gap: int, cf: int) -> int:
        i, root, mods, law, cv = row.i, row.root, row.mods, self.law, self.law.cv
        if root == "BRA" and cv["bra_taken"] > 0 and set(mods) <= {"U"}:
            self.ctk[i] = max(gap, cv["bra_taken"])
        elif root == "CALL" and cv["call_rel"] > 0 and "REL" in mods:
            self.ctk[i] = max(gap, cv["call_rel"])
        elif root == "RET" and cv["ret_rel"] > 0 and "REL" in mods:
            self.ctk[i] = max(gap, cv["ret_rel"])
        elif root == "BREAK" and row.mn in law.forms["break_hold"] and _BREAK_TIMED.match(row.text) \
                and law.bh_vals:
            hold = law.bh_vals.get(row.st)
            if hold is not None:
                self.ctk[i] = max(gap, hold)
            if not row.off and (not row.g or i in self.gon_rows):
                if hold is not None:
                    cf = max(cf, hold)
                    self.tix("reason", "break_taken")
                else:
                    self.lower = True
                    self.tix("reason", "break_unmeasured")
        return cf

    def _bank_cost(self, row: _Row, gap: int) -> int:
        i, law = row.i, self.law
        # a class-fixed row that reads the banks (an arch with no timing law) is a fixed row here
        bank_cost = self.bank_stall if (self.hides or not (row.fixed or self.fixed_of[i])) else self.bank_conf
        if self.bank_mode == "marginal" and self.prefetch is None and self.slot_pf is None \
                and bank_cost is not None and 2 * i < len(bank_cost):
            c = bank_cost[2 * i]
            if isinstance(c, (int, float)) and c > 0:
                # an IMAD.WIDE's first 2 conflict cycles (each half-row reads three registers over
                # two banks) are the law's hold on silicon (q5_wide_f, conflict free, reads 4 a
                # row at stall 2): the row pays max(its gap, stall + 2) and the cycles beyond 2
                self.conf[i] = max(0, int(round(c)) - self.se_add[i])
                gap += self.conf[i]
        elif self.bank_mode == "parity" and row.reading:
            # k reads of one bank take k cycles; with collectors the queue charges them instead
            kmax = max(row.rr.counts()[2])
            if law.qk and law.bscope:
                pass
            elif self.hides and kmax > gap:
                self.conf[i] = kmax - gap
                if law.bscope:
                    self.file_free = max(self.file_free, row.ti + kmax)
                else:
                    gap = kmax
            elif not self.hides and kmax > 1:
                self.conf[i] = kmax - 1
                if law.bscope:
                    self.file_free = max(self.file_free, row.ti + gap + self.conf[i])
                else:
                    gap += self.conf[i]
        return gap

    def _queue_place(self, row: _Row) -> None:
        if self.queue is None:
            return
        tq = row.ti if self.hides else row.tq
        self.qt[row.i] = tq
        if row.reading:
            self.queue.place(row.i, row.rr, tq, row.root == "IMAD" and "WIDE" in row.mods)
        if not self.hides:
            self.queue.prev, self.queue.gap = tq, row.slots
