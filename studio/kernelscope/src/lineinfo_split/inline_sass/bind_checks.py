"""The bind stage's static checks on a block's allocated rows: ownership, definite assignment, releases,
scratch probes and the EXIT/barrier order (docs/INLINE_SASS_CONTRACT.md §7)."""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Set, Tuple

from rsi_core.sass_text import any_branch, never_runs

from . import arrays as _arrays, force, syntax
from .bind_core import (_BANK_MOVERS, _DESC_AUTO, _GROUP_TOKEN_RE, _NO_DEST_ROOTS, _SCRATCH_R, _SCRATCH_RE,
                        _SCRATCH_UR, _UNIT_RE, _apply_vreg_mapping, _classify_row, _refuse, _render_row,
                        _touched_idx, _unit_class, _v1_scratch_hint)
from .errors import InlineSassError
from .syntax import ParsedRow, _source_row
from .. import vsass as _vsass_tab


# Probe run bases, highest first, 8 apart so every run is quad-aligned.
_PROBE_BASES = {"R": range(240, 0, -8), "UR": range(56, -1, -8)}
# Probes this far apart are independent: no operand spans more than 8 registers.
_PROBE_SEPARATION = 16


def _probe_runs(n: int, avoid: Set[int],
                kind: str = "R") -> List[Tuple[str, ...]]:
    out: List[Tuple[str, ...]] = []
    for base in _PROBE_BASES[kind]:
        if not any(i in avoid for i in range(base, base + n)):
            out.append(tuple("%s%d" % (kind, base + i) for i in range(n)))
    return out


def _probe_units(n: int, avoid: Set[int]) -> Tuple[str, ...]:
    """The first free probe run of n register names."""
    for base in _PROBE_BASES["R"]:
        if not any(i in avoid for i in range(base, base + n)):
            return tuple("R%d" % (base + i) for i in range(n))
    raise _refuse("vsass", "no probe register range free for the RZ-binder "
                           "write check (pathological row)")


def _probe_pair(runs: List[Tuple[str, ...]]
                ) -> Optional[Tuple[Tuple[str, ...], Tuple[str, ...]]]:
    """The highest and lowest runs when no operand span can reach both, else None."""
    if len(runs) < 2:
        return None
    hi, lo = runs[0], runs[-1]
    m_hi, m_lo = _UNIT_RE.match(hi[0]), _UNIT_RE.match(lo[0])
    if m_hi is None or m_lo is None:
        return None
    if int(m_hi.group(2)) - int(m_lo.group(2)) < _PROBE_SEPARATION:
        return None
    return hi, lo


def _scratch_probe_unit(name: str, text: str, rw_cls
                        ) -> Optional[Tuple[str, Set[str]]]:
    """A fresh unit for scratch ``name`` on this row and the window its widest operand can reach, or None.

    The probe avoids every unit the row touches, implicit wide halves included: a raw pair source at
    R239 also occupies R240, and a probe there would credit that read to the scratch."""
    m = _SCRATCH_RE.match(name)
    if m is None:
        return None
    kind = m.group(1)
    if kind in _SCRATCH_R:
        avoid = _touched_idx(text, rw_cls, "R")
        try:
            names = _probe_units(8, avoid)
        except InlineSassError:
            return None
        return names[0], set(names)
    if kind in _SCRATCH_UR:
        used = _touched_idx(text, rw_cls, "UR")
        base = next((b for b in range(56, -1, -8) if not any(i in used for i in range(b, b + 8))), None)
        if base is None:
            return None
        names = tuple("UR%d" % (base + i) for i in range(8))
        return names[0], set(names)
    pfx = "UP" if kind == "UVP" else "P"
    used = _touched_idx(text, rw_cls, pfx)
    idx = next((i for i in range(7) if i not in used), None)
    if idx is None:
        return None
    return f"{pfx}{idx}", {f"{pfx}{idx}"}


def _must_write_in(nrows: int, cfg: "syntax.BlockCfg",
                   writes_at: Set[int]) -> List[bool]:
    """IN[j]: every entry-to-row-j path passes a row in ``writes_at`` (D21).

    Ordinal ``nrows`` is the block exit. A path an EXIT ends owes nothing there."""
    if not cfg.has_branch and not getattr(cfg, "exits", ()):
        first = min(writes_at, default=nrows)
        return [j > first for j in range(nrows + 1)]
    # Walk the complement: writes stop propagation, visited bits end back edges.
    initialized = [True] * (nrows + 1)
    initialized[0] = False
    work = [0]
    while work:
        j = work.pop()
        if j == nrows or j in writes_at:
            continue
        for nxt in cfg.succ[j]:
            if initialized[nxt]:
                initialized[nxt] = False
                work.append(nxt)
    return initialized


def _root_of_text(text: str) -> str:
    t = text.strip()
    if t.startswith("@"):
        t = t.split(None, 1)[1] if " " in t else ""
    return t.split(None, 1)[0].split(".")[0] if t else ""


def _dest_owner(first: str, arrays) -> Optional[str]:
    """The binder a destination operand names, or None when it names none: an array reference's unit binder
    (``$v[2]`` of an _x128 array is ``v.q0``, docs/INLINE_SASS.md §26), else the name before any part."""
    if first[:1] not in ("$", "!"):
        return None
    m = syntax._REF_RE.match(first)
    if m is None or not arrays or m.group("name") not in arrays:
        return first.lstrip("$!").split(".")[0]
    idx = m.group("idx")
    group = _arrays.group_part(syntax.normal_part(m.group("sub"))) if idx is None else None
    return _arrays.resolve(arrays[m.group("name")], None if idx is None else int(idx, 0), group,
                           m.group(0), None)[0]


def _guarded_write_in(nrows: int, cfg: "syntax.BlockCfg",
                      writes_at: Set[int], kills: Set[int]) -> List[bool]:
    """Definite assignment under one guard: a row under the same predicate runs on the same lanes, so a
    write under it covers a later read under it, unless a ``kills`` row touches the predicate between
    (field note 2.11)."""
    reach = [False] * (nrows + 1)
    reach[0] = True
    work = [0]
    while work:
        j = work.pop()
        if j == nrows:
            continue
        for nxt in cfg.succ[j]:
            if not reach[nxt]:
                reach[nxt] = True
                work.append(nxt)
    seeds = [0] + [nxt for k in kills if k < nrows and reach[k] for nxt in cfg.succ[k]]
    uninit = [False] * (nrows + 1)
    for sd in seeds:
        uninit[sd] = True
    work = list(dict.fromkeys(seeds))
    while work:
        j = work.pop()
        if j == nrows or j in writes_at:
            continue
        for nxt in cfg.succ[j]:
            if not uninit[nxt]:
                uninit[nxt] = True
                work.append(nxt)
    return [not u for u in uninit]


def _exit_before_barrier(cfg: "syntax.BlockCfg") -> Optional[Tuple[int, int]]:
    """``(exit, barrier)`` when a thread may EXIT while others still reach an in-block BAR.SYNC (D25)."""
    if not cfg.exits:
        return None
    bars = [j for j, r in enumerate(cfg.insns) if r.opcode in syntax.SYNC_BARRIER_OPCODES]
    n = len(cfg.insns)
    for b in bars:
        seen: Set[int] = set()
        work = [0] if b != 0 else []
        while work:
            v = work.pop()
            if v in seen or v >= n or v == b:
                continue
            seen.add(v)
            work.extend(cfg.succ[v])
        hit = sorted((seen & cfg.exits) | {e for e in cfg.exits if b in cfg.reach_after[e]})
        if hit:
            return hit[0], b
    return None


def _cfg_report(cfg: "syntax.BlockCfg") -> Optional[Dict[str, Any]]:
    """None for a straight-line block. Patch reads ``to_end``: the row after the region becomes a target.
    ``held`` is there only when registers are held over rows that ``loops`` does not show: where a step placed
    out of line branches back, or where loops cross."""
    if not cfg.has_branch and not cfg.exits:
        return None
    out: Dict[str, Any] = {"branches": len(cfg.branch_ord), "loops": [list(sp) for sp in cfg.loop_spans]}
    if any(sp not in cfg.loop_spans for sp in cfg.hold_spans):
        out["held"] = [list(sp) for sp in cfg.hold_spans]
    if cfg.exits:
        out["exits"] = sorted(cfg.exits)
    if cfg.to_end:
        out["to_end"] = sorted(cfg.to_end)
    return out


# Opcodes whose destination is a token or an old value that ptxas itself discards into RZ or URZ, so an RZ or
# URZ there is the row's own form rather than a mistyped binder. The schema marks no operand as discardable, so
# each entry cites ptxas listings in the corpus (~/corpus_build/SM*/ptx_sass_map/*.json):
# - SYNCS.ARRIVE: the mbarrier arrive's state token, `SYNCS.ARRIVE.TRANS64.A1T0 RZ, [UR4], RZ` and the .ART0,
#   .RED and .OPTOUT forms from sm_90a to sm_120a (the bar, mbarrier.ext and chain.mbar maps).
# - SYNCS.EXCH: the old barrier word an mbarrier init swaps out, `SYNCS.EXCH.64 URZ, [UR6], UR4` from sm_90a to
#   sm_120a (the st_async, ptx94 and chain.mbar maps).
# - UTCATOMSWS: the old allocation bitmap, `UTCATOMSWS.AND URZ, UR4` for tcgen05.dealloc.
# A row whose write is its whole point, such as an IADD3 or a SYNCS.LD, keeps the write_to_rz refusal.
_DISCARD_DEST_OPCODES = ("SYNCS.ARRIVE", "USYNCS.ARRIVE", "SYNCS.EXCH", "USYNCS.EXCH", "UTCATOMSWS")


def _discards_dest(opcode: str) -> bool:
    return any(opcode == p or opcode.startswith(p + ".") for p in _DISCARD_DEST_OPCODES)


def _concrete_dest(text: str) -> Optional[str]:
    code = text.strip()
    if code.startswith("@"):
        parts = code.split(None, 1)
        code = parts[1] if len(parts) > 1 else ""
    parts = code.split(None, 1)
    if len(parts) < 2:
        return None
    return parts[1].split(",", 1)[0].strip().split(".", 1)[0]


def _unpredicated(row: ParsedRow) -> bool:
    return row.guard in (None, "@PT", "@UPT")


def _scratch_tokens(text: str) -> Set[str]:
    """The scratch tokens a pre-placement row names; a group token adds every member (an implicit group write
    defines members the text omits)."""
    code = text.split("//")[0]
    tokens = {_vsass_tab.canonical_token(t) for t in syntax._VREG_RE.findall(code)} | set(syntax._VPRED_RE.findall(code))
    for token in tuple(tokens):
        m = _GROUP_TOKEN_RE.fullmatch(token)
        if m:
            width = _vsass_tab.CLASS_SIZE[m[1]]
            base = int(m[2]) // width * width
            tokens.update(f"{m[1]}{base + k}" for k in range(width))
    return tokens


def _static_checks(body_rows: List[ParsedRow], concrete: List[str],
                   inst, unit_map: Dict[str, Tuple[str, ...]],
                   releases: Dict[str, int], vreg_map: Dict[str, str],
                   facts, desc_pair: Set[str], grow_admitted: Set[str],
                   who: str, *, cfg: "syntax.BlockCfg",
                   body_pre: List[str],
                   bind_scratch: Set[str] = frozenset()) -> Optional[int]:
    """Ownership and definite-assignment checks on the placed rows. Returns the regcount a
    wide write above the ceiling demands, else None.

    ``body_pre`` is the body before vsass placement, branch labels already displacements: the scratch
    probes re-render it, and classify cannot read a label. ``bind_scratch`` is bind's own scratch (the
    materialized descriptor pair, written by the prefix load)."""
    c = _BlockChecks(body_rows, concrete, inst, unit_map, releases, vreg_map,
                     facts, desc_pair, grow_admitted, who, cfg, body_pre)
    c.check_rz_writes()
    c.check_releases()
    c.check_in_binders()
    c.check_shared_inouts()
    c.check_shared_outs()
    c.check_proxy_fence()
    c.check_writes()
    c.check_uniform_binder_writes()
    c.check_reads()
    c.check_scratch(bind_scratch)
    c.check_out_binders()
    return c.spill_grow


def unreadable_r(facts, unit_map: Dict[str, Tuple[str, ...]], raw_admitted: Set[str], growing: bool) -> Set[int]:
    """The R units a read that reaches past a name may not land on: those ``check_reads`` refuses wherever bind places
    the block's names, with two differences on purpose. Without growth every unit from R(N-2) up that the block does
    not own is kept out, though ``check_reads`` lets such a read raise the count (``_grows``), because only a growing
    allocation may raise it and say so. A ``growing`` allocation may reach R(N-2) to R252, where another name may sit
    or the read raises the count, even where a function that names registers past its count (USETMAXREG) holds a
    value there, which ``check_reads`` then refuses (the limit in the reported case). Force ships such a read, so there are none."""
    if force.on_here():
        return set()
    readable = facts.free_names() | raw_admitted | {u for units in unit_map.values() for u in units}
    grown = range(max(facts.regcount - 2, 2), _vsass_tab.MAX_USABLE_R if growing else 0)
    return {n for n in range(_vsass_tab.MAX_R) if n not in grown and f"R{n}" not in readable}


class _BlockChecks:
    """One instance's placed rows and what every check shares: per-row classes, binder references and the
    owner of each unit."""

    def __init__(self, body_rows, concrete, inst, unit_map, releases, vreg_map,
                 facts, desc_pair, grow_admitted, who, cfg, body_pre):
        self.rows: List[ParsedRow] = body_rows
        self.concrete = concrete
        self.inst = inst
        self.unit_map = unit_map
        self.releases = releases
        self.vreg_map = vreg_map
        self.facts = facts
        self.desc_pair = desc_pair
        self.grow_admitted = grow_admitted
        self.who = who
        self.cfg = cfg
        self.body_pre = body_pre
        self.spill_grow: Optional[int] = None
        self._classes: Dict[str, Any] = {}       # classifications are cached; refusals never are
        self.cls_rows = [self.classify(t, r.line) for r, t in zip(body_rows, concrete)]
        self.row_binders: List[Set[str]] = []
        self.row_units: List[Set[str]] = []
        self.row_refs: List[Dict[str, Set[str]]] = []      # per row: name -> the units its references touch
        for row in body_rows:
            names: Set[str] = set()
            units: Set[str] = set()
            refs: Dict[str, Set[str]] = {}

            def see(kind, name, touched):
                names.add(name)
                units.update(touched)
                refs.setdefault(name, set()).update(touched)
            _render_row(row, unit_map, who, on_ref=see, arrays=getattr(inst, "arrays", None))
            self.row_binders.append(names)
            self.row_units.append(units)
            self.row_refs.append(refs)
        self.owners: Dict[str, List[str]] = {}
        for name, units in unit_map.items():
            for u in units:
                if u != "RZ":
                    self.owners.setdefault(u, []).append(name)
        self._probe_memo: Dict[Tuple[int, str], Optional[Set[str]]] = {}
        self._scratch_memo: Dict[Tuple[str, str], Tuple[bool, bool]] = {}

    def classify(self, text: str, line):
        if text not in self._classes:
            self._classes[text] = _classify_row(text, self.who, line)
        return self._classes[text]

    def released_at(self, u: str) -> int:
        return self.releases.get(u, 1 << 30)    # body-row index of the ! row

    # A binder reference does not prove the row writes it: `DADD R5, $x, $x` names x as a source, yet its pair
    # write R5:R6 may clobber x. The proof is a probe: move the binder to fresh units, classify again.
    def _moved_class(self, j: int, name: str, probes: Tuple[str, ...]):
        row = self.rows[j]
        ptxt = _apply_vreg_mapping(_render_row(row, {**self.unit_map, name: probes}, self.who,
                                               arrays=getattr(self.inst, "arrays", None)), self.vreg_map)
        if row.has_desc_auto and self.desc_pair:
            dmin = min(int(x[2:]) for x in self.desc_pair)
            ptxt = ptxt.replace(_DESC_AUTO, f"desc[UR{dmin}]")
        return self.classify(ptxt, row.line)

    def _moved_writes(self, j: int, name: str, probes: Tuple[str, ...]) -> Set[str]:
        return set(self._moved_class(j, name, probes).writes)

    def _probe_placements(self, j: int, name: str) -> Optional[Tuple[Tuple[str, ...], Tuple[str, ...]]]:
        """Two placements of ``name`` off its units that no operand span of row j can join, or None."""
        units = self.unit_map[name]
        classes = {_unit_class(u) for u in units}
        for kind in ("R", "UR"):
            if classes <= {kind}:
                avoid = _touched_idx(self.concrete[j], self.cls_rows[j], kind)
                return _probe_pair(_probe_runs(len(units), avoid, kind))
        return None

    def _reads_binder(self, j: int, name: str, u: str) -> Optional[bool]:
        """Whether row j reads ``name``'s unit ``u`` itself, shown by moving the binder off its units and asking
        whether the probe that stands for ``u`` is read; None = unprobeable. A row that only writes that unit
        and reads another binder on the same register answers False."""
        pair = self._probe_placements(j, name)
        if pair is None:
            return None
        i = list(self.unit_map[name]).index(u)
        return any(p[i] in self._moved_class(j, name, p).reads for p in pair)

    def _writes_with_moved(self, j: int, name: str) -> Optional[Set[str]]:
        """Writes row j still makes with ``name`` moved off its units; None = unprobeable (attribute nothing).

        Classified at two placements no operand span can join, then intersected: a 32-bit `$x` under DADD
        writes a pair, so a single probe can spill back onto the binder and refuse a legal row."""
        key = (j, name)
        if key in self._probe_memo:
            return self._probe_memo[key]
        pair = self._probe_placements(j, name)
        out: Optional[Set[str]] = None
        if pair is not None:
            out = self._moved_writes(j, name, pair[0]) & self._moved_writes(j, name, pair[1])
        self._probe_memo[key] = out
        return out

    def check_rz_writes(self) -> None:
        """A concrete RZ/URZ destination discards the value; an in binder folded to RZ gets the read-only
        refusal instead."""
        for j, row in enumerate(self.rows):
            if not row.operands or row.base_opcode.startswith(_NO_DEST_ROOTS):
                continue
            if row.guard in ("@!PT", "@!UPT"):
                continue                    # never runs (the LDGSTS guard's rows, §21)
            dest = _concrete_dest(self.concrete[j])
            if dest not in ("RZ", "URZ"):
                continue
            first = row.operands[0]
            ref = _dest_owner(first, getattr(self.inst, "arrays", None))
            if ref is None and _discards_dest(row.opcode):
                continue                    # an RZ the author wrote; a binder folded to RZ still refuses below
            binders = self.inst.binders
            if ref is not None and ref in binders and binders[ref].role == "in":
                continue
            fold = (f" (binder '{ref}' folded to the zero register in this "
                    "instance)" if ref is not None and ref in binders
                    else "")
            raise _refuse(
                "write_to_rz",
                f"{self.who}: row {j} ({_source_row(row)!r}) writes {dest}{fold}; the "
                "value is discarded. The fix: write a binder or a scratch V*",
                line=row.line, row=j, shown=True)

    def _unsafe_after(self, k: int) -> Set[int]:
        """Rows a '!' after row k may not reach. Release points are widened to their hold span's last row (D21,
        ``BlockCfg.widen_release``): a '!' inside a loop, or between a join and the out-of-line step that branches
        back to it, frees its unit only when the span is left, so the unsafe rows are those reachable on an edge
        leaving the span."""
        cfg = self.cfg
        span = cfg.hold_span(k)
        if span is None:
            return cfg.reach_after[k]
        lo, hi = span
        work = [v for i in range(lo, hi + 1) for v in cfg.succ[i] if not (lo <= v <= hi)]
        acc: Set[int] = set()
        n = len(self.rows)
        while work:
            v = work.pop()
            if v in acc:
                continue
            acc.add(v)
            if v < n:
                work.extend(cfg.succ[v])
        return acc

    def check_releases(self) -> None:
        for j, row in enumerate(self.rows):
            for u in self.row_units[j]:
                k = self.released_at(u)
                if k < len(self.rows) and j in self._unsafe_after(k):
                    raise _refuse(
                        "use_after_release",
                        f"{self.who}: row {j} ({_source_row(row)!r}) uses {u}, which '!' released "
                        f"after row {k} ({_source_row(self.rows[k])!r}); the register may already "
                        "hold a scratch value. The fix: move the last use up, or drop the '!'",
                        line=row.line, unit=u, row=j, released_after=k, shown=True)

    def check_in_binders(self) -> None:
        """An in binder is read-only. One folded to RZ is probed with fresh registers: classify cannot see RZ
        writes."""
        who = self.who
        for name, bv in self.inst.binders.items():
            if bv.role != "in":
                continue
            units = self.unit_map[name]
            if all(u == "RZ" for u in units):
                for j, row in enumerate(self.rows):
                    if name not in self.row_binders[j] or row.branch_target is not None:
                        # a branch writes nothing, and classify cannot read its label
                        continue
                    avoid = _touched_idx(self.concrete[j], self.cls_rows[j], "R")
                    probes = _probe_units(len(units), avoid)
                    ptxt = _apply_vreg_mapping(
                        _render_row(row, {**self.unit_map, name: probes}, who,
                                    arrays=getattr(self.inst, "arrays", None)), self.vreg_map)
                    if set(probes) & self.classify(ptxt, row.line).writes:
                        force.check(_refuse(
                            "write_to_in",
                            f"{who}: row {j} ({_source_row(row)!r}) writes the in binder "
                            f"'{name}' (folded to RZ in this instance); the write would "
                            "vanish. The fix: bind it inout, or write a scratch register",
                            line=row.line, binder=name, row=j, shown=True))
                continue
            for j, row in enumerate(self.rows):
                for u in units:
                    if u in self.cls_rows[j].writes and j <= self.released_at(u) \
                            and (self.owners.get(u, []) and
                                 set(self.owners[u]) & self.row_binders[j]):
                        sharer, reader, victim, rival = self._shared_write(j, name, u)
                        if sharer is not None and reader is None and rival is None:
                            continue
                        if sharer is not None:
                            force.check(self._shared_refusal("write_to_in", "in", j, name, u, sharer,
                                                             reader, victim, rival))
                            continue
                        force.check(_refuse(
                            "write_to_in",
                            f"{who}: row {j} ({_source_row(row)!r}) writes {u}, the register of in binder '{name}'; "
                            "an in binder is read-only. The fix: bind it inout, or write a scratch register",
                            line=row.line, binder=name, unit=u, row=j, shown=True))

    def check_shared_inouts(self) -> None:
        """An inout binder may be written, but a write of its register by another binder that shares it loses
        its value: legal only when nothing that can run after that write still reads it (``_shared_write``)."""
        for name, bv in self.inst.binders.items():
            if bv.role != "inout":
                continue
            for u in self.unit_map[name]:
                if len(self.owners.get(u, [])) < 2:
                    continue
                for j in range(len(self.rows)):
                    if u not in self.cls_rows[j].writes or j > self.released_at(u):
                        continue
                    sharer, reader, victim, _rival = self._shared_write(j, name, u)
                    if sharer is not None and reader is not None:
                        force.check(self._shared_refusal("write_illegal", "inout", j, name, u, sharer,
                                                         reader, victim, None))

    def check_shared_outs(self) -> None:
        """Two out or inout binders on one register, no in binder among them. ptxas shares a register only
        when the marker loop's earlier load is dead after the loop, so if the register is live after the block the
        code there reads the binder loaded last, and only that binder may write it. If it is dead after the block,
        see ``_check_dead_shared``."""
        binders = self.inst.binders
        for u, owners in self.owners.items():
            outs = list(dict.fromkeys(o for o in owners if binders[o].role in ("out", "inout")))
            twice = next((o for o in outs if list(self.unit_map[o]).count(u) > 1), None)
            if twice is not None:
                force.check(_refuse(
                    "write_illegal",
                    f"{self.who}: two parts of '{twice}' sit on {u}, so the block cannot keep them apart. The fix: "
                    "use each part after the block so ptxas keeps them in registers of their own",
                    line=next((r.line for j, r in enumerate(self.rows) if twice in self.row_binders[j]), None),
                    binder=twice, unit=u, shown=True))
                continue
            if len(outs) < 2 or any(binders[o].role == "in" for o in owners):
                continue
            if self.facts is not None and u not in self.facts.live_in_after:
                self._check_dead_shared(u, outs)    # none of them leaves the block, so only its own reads matter
                continue
            leaves = self._loaded_last(u, outs)
            for j, row in enumerate(self.rows):
                if u not in self.cls_rows[j].writes or j > self.released_at(u):
                    continue
                for o in outs:
                    if o == leaves or o not in self.row_binders[j]:
                        continue
                    moved = self._writes_with_moved(j, o)
                    if moved is None or u not in moved:
                        kept = (f"only '{leaves}' can leave the block in it, so this write is overwritten or leaves the "
                                "wrong value" if leaves else
                                "the marker rows do not show which of them the code after the block reads")
                        force.check(_refuse(
                            "write_illegal",
                            f"{self.who}: row {j} ({_source_row(row)!r}) writes {u} for '{o}', and ptxas gave "
                            f"{u} to {' and '.join(repr(x) for x in outs)}; {kept}. The fix: use '{o}' after the "
                            "block so ptxas keeps it in a register of its own, or drop the binder if nothing reads it",
                            line=row.line, binder=o, unit=u, row=j, leaves=leaves, sharing=outs, shown=True))
                        break

    def _check_dead_shared(self, u: str, outs: List[str]) -> None:
        """``u`` is dead after the block, so a write through any of ``outs`` is legal while no row that can run
        after it reads ``u`` through another binder, which would read the wrong value."""
        for j in range(len(self.rows)):
            if u not in self.cls_rows[j].writes or j > self.released_at(u):
                continue
            for o in outs:
                moved = self._writes_with_moved(j, o) if o in self.row_binders[j] else {u}
                if moved is not None and u in moved:
                    continue
                for k in sorted(v for v in self.cfg.reach_after[j] if v < len(self.rows)):
                    if u in self.cls_rows[k].reads and not self._reads_only_through(k, o, u):
                        victim = next((x for x in outs if x != o and u in self.row_refs[k].get(x, ())), None)
                        other = victim or next(x for x in outs if x != o)
                        force.check(self._shared_refusal("write_illegal", self.inst.binders[other].role, j, other, u,
                                                         o, k, victim, None))
                        return

    def _loaded_last(self, u: str, outs: List[str]) -> Optional[str]:
        """The binder of ``outs`` whose marker load or in-loop copy is the last write of ``u``, or None when a
        binder has no such row or two tie."""
        last: Dict[str, int] = {}
        for o in outs:
            bv = self.inst.binders[o]
            loads = list(bv.marker_rows.get("load", ()))
            parts = [k for k, v in enumerate(bv.regs) if v == u]
            if not parts or not loads:
                return None
            copies = [r for k in parts for v, r in (bv.chain[k] if bv.chain else ()) if v == u]
            last[o] = max(copies or [loads[k * len(loads) // len(bv.regs)] for k in parts])
        rows = sorted(last.values())
        return None if rows[-1] == rows[-2] else max(last, key=last.__getitem__)

    def check_proxy_fence(self) -> None:
        """``fence.proxy.async`` compiles to ``MEMBAR.ALL.CTA`` then ``FENCE.VIEW.ASYNC``, and a block cannot write
        the MEMBAR, so the block's own row is at most half of that fence. ``.T`` is another operation,
        tcgen05.wait::st (docs/LATENCY_MODEL.md)."""
        for j, row in enumerate(self.rows):
            if row.opcode.startswith("FENCE.VIEW.ASYNC") and not row.opcode.startswith("FENCE.VIEW.ASYNC.T"):
                force.check(_refuse(
                    "proxy_fence_half",
                    f"{self.who}: row {j} ({_source_row(row)!r}) is the second half of fence.proxy.async, and its "
                    "first half, MEMBAR.ALL.CTA, cannot be written in a __sass__ block, so this fence is weaker than "
                    "the CUDA it replaces and no check would show that. The fix: write the fence in CUDA after the "
                    "block, with the block's fence option on, or use force if this half alone is what you mean",
                    line=row.line, opcode=row.opcode, row=j, shown=True))

    def _shared_write(self, j: int, name: str, u: str
                      ) -> Tuple[Optional[str], Optional[int], Optional[str], Optional[str]]:
        """``(sharer, reader, victim, rival)`` for row j's write of ``u``, a unit of the in or inout binder
        ``name``. ``sharer`` is another out or inout binder on ``u`` whose own write it is (the probe shows it),
        or None. ``reader`` is a row that can run after row j (row j itself inside a loop) and reads ``u``
        through any binder but the sharer (``victim``), or through no binder at all (``victim`` None); else
        None. A read is the sharer's own only when, with the sharer moved to adjacent probes (its parts in
        order), the read of ``u`` vanishes and the probe that stands for ``u``'s part is read instead. So an
        implicit wide read of another binder (`$g.0` under IMAD.WIDE also reads $g's other half) is never
        credited to the sharer, and neither is a wide read of a sharer whose parts a copy chain scattered:
        `$p.0` there reads whichever register sits next to p.0, not p.1. ``rival`` is a third out or inout binder on ``u``, or the sharer itself when two
        of its parts sit on ``u``, else None: two values cannot both leave the block in one register. A sharer's
        write with no reader and no rival is legal: ptxas gives two binders one register only once the loop has
        stored the other value and it is dead (the sharer's marker load writes the register next), so nothing in
        the block still needs it and the register carries the sharer's value out."""
        owners = self.owners.get(u, [])
        sharer = next((o for o in owners if o != name and self.inst.binders[o].role in ("out", "inout")
                       and o in self.row_binders[j]
                       and (pw := self._writes_with_moved(j, o)) is not None and u not in pw), None)
        if sharer is None:
            return None, None, None, None
        rival = next((o for o in owners if o not in (name, sharer)
                      and self.inst.binders[o].role in ("out", "inout")), None)
        if rival is None and list(self.unit_map[sharer]).count(u) > 1:
            rival = sharer
        others = [o for o in dict.fromkeys(owners) if o != sharer]
        n = len(self.rows)
        for k in sorted(v for v in self.cfg.reach_after[j] if v < n):
            if u not in self.cls_rows[k].reads or self._reads_only_through(k, sharer, u):
                continue
            refs = self.row_refs[k]
            victim = (next((o for o in others if u in refs.get(o, ())), None)
                      or next((o for o in others if o in refs), None))
            return sharer, k, victim, rival
        return sharer, None, None, rival

    def _reads_only_through(self, k: int, name: str, u: str) -> bool:
        """Row k reads ``u`` only as binder ``name``'s part there: with the binder moved to adjacent probes, at
        both placements, the row no longer reads ``u``, it reads the probe that stands for that part, and every
        part whose probe it reads is read in place too. Only a binder whose parts sit in adjacent registers in
        order qualifies: the probes stand in for it exactly, so every wide span maps onto its next parts. For a
        binder a copy chain scattered, register sets cannot tell which operand read what
        (`IMAD.WIDE $o, $p.2, $p.1, $p.0` over R4, R12, R5, R7 reads all three parts in place, yet the wide
        `$p.0` takes R4:R5, p.2 as its high half), so it answers False. An unprobeable row, or one
        that does not name the binder, answers False too."""
        if name not in self.row_binders[k]:
            return False
        pair = self._probe_placements(k, name)
        if pair is None:
            return False
        units = list(self.unit_map[name])
        i = units.index(u)
        real = self.cls_rows[k].reads
        for p in pair:
            reads = self._moved_class(k, name, p).reads
            if u in reads or p[i] not in reads:
                return False
            if any(p[m] in reads and units[m] != "RZ" and units[m] not in real for m in range(len(units))):
                return False
        return True

    def _shared_refusal(self, code: str, role: str, j: int, name: str, u: str, sharer: str,
                        reader: Optional[int], victim: Optional[str], rival: Optional[str]) -> Exception:
        lead = (f"{self.who}: row {j} ({_source_row(self.rows[j])!r}) writes {u} for '{sharer}', which ptxas gave the "
                f"same register as {role} binder '{name}'")
        if reader is None:
            two = (f"two parts of '{sharer}' sit on it too, so the block would have to leave both in {u}"
                   if rival == sharer else
                   f"so does binder '{rival}', so the block would have to leave both '{sharer}' and '{rival}' "
                   f"in {u}")
            return _refuse(
                code,
                f"{lead}, and {two}, which one register cannot hold. The fix: use '{name}' after the block, "
                "so ptxas keeps it in a register of its own",
                line=self.rows[j].line, binder=name, unit=u, row=j, sharer=sharer, rival=rival, shown=True)
        if victim:
            read = f"reads '{victim}'"
        elif sharer in self.row_binders[reader]:
            read = f"reads {u} through '{sharer}' and something else, or not as its part there"
        else:
            read = f"reads {u} through no binder"
        return _refuse(
            code,
            f"{lead}, and row {reader} ({_source_row(self.rows[reader])!r}) can run after it and {read} there, when "
            f"{u} holds '{sharer}' instead. The fix: read {('$' + victim) if victim else u} only before the "
            f"write to ${sharer}, outside any loop around it",
            line=self.rows[j].line, binder=name, unit=u, row=j, sharer=sharer, reader=reader, victim=victim,
            **({"rival": rival} if rival else {}), shown=True)

    def _kernel_owned(self, u: str) -> Optional[str]:
        """Why the kernel around the block still owns ``u``, or None."""
        if u in self.facts.live_in_after:
            return "it is live after the region (the kernel still reads it)"
        if u in self.facts.live_in_lo:
            return "it is live into the region"
        if u == "R1":
            return "R1 is the stack pointer"
        return None

    def _grows(self, um) -> bool:
        """An R unit above the ceiling where growth is allowed: the budget law covers it."""
        idx = int(um.group(2))
        if um.group(1) == "R" and idx > self.facts.grow_floor and self.facts.grow_allowed:
            self.spill_grow = max(self.spill_grow or 0, idx + 3)
            return True
        return False

    def _outside_reason(self, u: str, um) -> str:
        facts = self.facts
        if um.group(1) == "R" and int(um.group(2)) > facts.grow_floor:
            return ("it is above the budget ceiling, and register growth is measured only on sm_120*; "
                    f"on {facts.arch} it is refused")
        if um.group(1) == "R" and u in self.reserve_names:
            return f"it is in the budget-law reserve {{R{facts.regcount - 2}, R{facts.regcount - 1}}}"
        from . import regflow_edge as _rf
        return _rf.diverged_reason(facts, u) or "it is not in the region's free set"

    def check_writes(self) -> None:
        """Every write lands on a unit the block owns; this catches a wide opcode spilling past a narrow
        operand."""
        facts = self.facts
        self.vsass_units = set(self.vreg_map.values())
        self.free = facts.free_names()
        self.reserve_names = {f"R{i}" for i in facts.reserve}
        for j, (row, cls) in enumerate(zip(self.rows, self.cls_rows)):
            for u in sorted(cls.writes):
                um = _UNIT_RE.match(u)
                if um is None:
                    continue                     # RZ/URZ/PT/... sentinels
                if j > self.released_at(u):
                    continue                     # released: scratch owns it now
                if self.owners.get(u):
                    self._check_owned_write(j, row, u)
                    continue
                if u in self.desc_pair:
                    reason = "it holds the global descriptor that desc[AUTO] resolved to"
                elif u in self.vsass_units or u in self.grow_admitted:
                    continue                     # vetted by vsass / raw growth
                else:
                    reason = self._kernel_owned(u)
                    if reason is None:
                        if u in self.free or self._grows(um):
                            continue
                        reason = self._outside_reason(u, um)
                force.check(_refuse(
                    "write_illegal",
                    f"{self.who}: row {j} ({_source_row(row)!r}) writes {u}, but {reason}; the write would "
                    "corrupt the surrounding kernel. The fix: write a binder or a scratch V* instead",
                    line=row.line, unit=u, row=j, shown=True))

    def check_uniform_binder_writes(self) -> None:  # noqa: C901 - one rule, read top to bottom
        """Refuse a write to a uniform unit a binder holds where another group of the warp's lanes may read it
       . A uniform register is the whole warp's, so one group's write replaces what another group reads.
        Three cases refuse:
        - a write after a row of the block that may split the warp, when the code after the block reads the unit
          (it reads whichever group wrote last), or when a row the split's other group may run reads it (that
          row may read this group's value instead of its own); a read in the writing arm alone is that group's;
        - a write anywhere in a block that two groups may run in different passes of its loop at once
          (``regflow_edge.loop_reason`` without the block's own split, whose groups bind's BSYNC rejoins each
          pass): the other pass writes the unit too;
        - a write to a unit that a group on another way of a split before the block may use beside it
          (``regflow_edge.other_way_reason``), such as the group that left a loop by its per-lane exit while
          another still loops. What only the block's own way uses is its group's own, so it holds nothing.
        The R/W model gives each row's units, so a wide write counts its every member, and a row that never runs
        (``@!PT``) neither writes nor reads. A binder that is only read stays the block's (_check_in_loop).
        Force admits the write, as it admits any raw name (every group may write the same value)."""
        from . import regflow_edge as _rf
        uniform = {u for u in self.owners if re.fullmatch(r"U[RP]\d+", u)}
        if not uniform:
            return
        n = len(self.rows)
        # per row of the block that may split the warp, the rows each of its ways reaches (a way's own row
        # included): rows two ways reach may run in different groups, and a row past the ways' join in both
        splits: List[Tuple[int, List[Set[int]]]] = []
        for s, row in enumerate(self.rows):
            if _rf.may_split_lanes(row.text) and not never_runs(row.text) and not any_branch(row.text):
                splits.append((s, [{x} | set(self.cfg.reach_after[x]) for x in self.cfg.succ[s] if x < n] or [set()]))
        live = set(getattr(self.facts, "live_in_after", None) or ())

        def shown(k: int) -> str:
            return f"row {k} ({_source_row(self.rows[k])!r})"

        def split_before(j: int) -> Optional[int]:
            """A row of the block that may split the warp and leads to row ``j``, or None."""
            return next((s for s, ways in splits if any(j in way for way in ways)), None)

        def other_group_read(j: int, u: str) -> Optional[Tuple[int, int]]:
            """(split row, reading row) for a row that reads ``u`` and that a group other than row ``j``'s may run,
            or None (a read in the writing arm alone is that group's own)."""
            for s, ways in splits:
                for a, way in enumerate(ways):
                    if j not in way:
                        continue
                    for b, other in enumerate(ways):
                        for k in sorted(other):
                            if b != a and k < n and u in self.cls_rows[k].reads and not never_runs(self.rows[k].text):
                                return s, k
            return None
        compiled_loop = _rf.loop_reason(self.facts, False)
        seen: Set[str] = set()
        for j, (row, cls) in enumerate(zip(self.rows, self.cls_rows)):
            if never_runs(row.text):
                continue                         # @!PT never runs, so it writes nothing
            for u in sorted((set(cls.writes) & uniform) - seen):
                split, read = split_before(j), other_group_read(j, u)
                if split is not None and u in live:
                    why = (f"{shown(split)} may split the warp before it and the code after the block reads {u}, so "
                           "that code reads whichever group wrote last")
                elif read is not None:
                    why = (f"{shown(read[0])} may split the warp before it and {shown(read[1])}, which the split's "
                           f"other group may run, reads {u}, so it may read this group's value instead of its own")
                elif compiled_loop:
                    why = f"{compiled_loop}, so the other pass writes {u} too"
                elif (other_way := _rf.other_way_reason(self.facts, u)) is not None:
                    why = other_way
                else:
                    continue
                seen.add(u)
                force.check(_refuse(
                    "raw_register_not_free",
                    f"{self.who}: row {j} ({_source_row(row)!r}) writes {u}, which binder "
                    f"'{self.owners[u][0]}' holds, but {why}. The fix: keep the value in a per-lane register (a V "
                    "name, or a binder ptxas places in R), or a branch whose lanes all go one way",
                    line=row.line, register=u))

    def _check_owned_write(self, j: int, row: ParsedRow, u: str) -> None:
        """A write to a binder's unit is legal only when it is that binder's own write, proven by the probe."""
        who = self.who
        owner_names = self.owners[u]
        ref_owners = sorted(set(owner_names) & self.row_binders[j])
        probed: List[str] = []       # owners the probe could move
        for name in ref_owners:
            pw = self._writes_with_moved(j, name)
            if pw is None:
                continue             # unprobeable: attribute nothing
            probed.append(name)
            if u not in pw:
                return               # the write IS the binder write
        in_owner = sorted(o for o in owner_names if self.inst.binders[o].role == "in")
        if in_owner:
            force.check(_refuse(
                "write_to_in",
                f"{who}: row {j} ({_source_row(row)!r}) writes {u}, the register of in "
                f"binder '{in_owner[0]}' (a wide write spills into it); an in "
                "binder is read-only. The fix: bind it inout, or narrow the write",
                line=row.line, binder=in_owner[0], unit=u, row=j, shown=True))
        elif probed:
            # only a source here: the raw destination's wide write spills into the binder
            force.check(_refuse(
                "write_illegal",
                f"{who}: row {j} ({_source_row(row)!r}) writes {u}, the register of binder '{probed[0]}', "
                f"but '{probed[0]}' is only a source on this row: the raw destination's wide "
                "write spills into the binder, and its value would be lost. The fix: make the "
                f"binder the destination, or pick a destination whose wide write misses {u}",
                line=row.line, unit=u, row=j, binder=probed[0], shown=True))
        elif ref_owners:
            # the probe could not move the binder, so nothing proves the write is its own
            force.check(_refuse(
                "write_illegal",
                f"{who}: row {j} ({_source_row(row)!r}) writes {u}, the register of binder '{ref_owners[0]}', "
                "and the check cannot prove the write is that binder's own (no free probe registers "
                "of its class on this row). The fix: split the row, or free a register of that class",
                line=row.line, unit=u, row=j, binder=ref_owners[0], shown=True))
        else:
            force.check(_refuse(
                "write_illegal",
                f"{who}: row {j} ({_source_row(row)!r}) writes {u}, the register of binder "
                f"'{owner_names[0]}', which this row does not reference; the binder's "
                "value would be lost. The fix: reference the binder, or narrow the write",
                line=row.line, unit=u, row=j, binder=owner_names[0], shown=True))

    def check_reads(self) -> None:
        """Every read lands on an owned unit, judged on the classifier's read set. Not exhaustive by decision
        (D23): sass_rw omits the bank movers' mask-selected predicates, so this catches wide-operand spills,
        not every silicon read; analyze_deps.bank_move_rw has the exact bank footprint."""
        for j, (row, cls) in enumerate(zip(self.rows, self.cls_rows)):
            for u in sorted(cls.reads):
                um = _UNIT_RE.match(u)
                if um is None:
                    continue                     # RZ/URZ/PT/UPT sentinels
                if u in self.owners or u in self.vsass_units or u in self.grow_admitted \
                        or u in self.desc_pair or u in self.free or self._grows(um):
                    continue
                reason = self._kernel_owned(u) or self._outside_reason(u, um)
                named = re.search(r"(?<![\w$])%s\b" % u, self.concrete[j]) is not None
                how = ("" if named else
                       " through a wide operand (the row names a narrower "
                       "register, and the operand reads past it)")
                force.check(_refuse(
                    "read_illegal",
                    f"{self.who}: row {j} ({_source_row(row)!r}) reads {u}{how}, but {reason}; the block does "
                    "not own that register, so the row reads a value the block did not put there. The "
                    f"fix: read a binder or a scratch V*, or pick a source whose wide read misses {u}",
                    line=row.line, unit=u, row=j, implicit=not named, shown=True))

    def _scratch_rw(self, j: int, s: str) -> Tuple[bool, bool]:
        """(may-read, may-write) for scratch ``s`` on body row ``j``: this one scratch moved to a fresh unit on
        ``body_pre`` and re-classified, so a unit recycled from a released binder is never mistaken for it."""
        pre = self.body_pre[j]
        key = (pre, s)
        hit = self._scratch_memo.get(key)
        if hit is not None:
            return hit
        if s not in self.scratch_tokens[j]:
            self._scratch_memo[key] = out = (False, False)
            return out
        row = self.rows[j]
        got = _scratch_probe_unit(s, self.concrete[j], self.cls_rows[j])
        if got is None:
            sn = self.authored_scratch(row, s)
            raise _refuse(
                "scratch_read_before_write",
                f"{self.who}: row {j} ({_source_row(row)!r}) uses scratch '{sn}', but the check "
                f"cannot prove where '{sn}' is written (no free probe unit of its class on this row), so "
                "the block is refused. The fix: split the row, or free a register of that class",
                line=row.line, scratch=sn, row=j, shown=True)
        probe, window = got
        group = _GROUP_TOKEN_RE.fullmatch(s)
        if group:
            width = _vsass_tab.CLASS_SIZE[group[1]]
            base = int(group[2]) // width * width
            # Move the whole group with its offsets; credit each member only its own unit.
            pm = _UNIT_RE.match(probe)
            mapped = {f"{group[1]}{base + k}": f"{pm.group(1)}{int(pm.group(2)) + k}" for k in range(width)}
            pcls = self.classify(_apply_vreg_mapping(pre, {**self.vreg_map, **mapped}), row.line)
            for token, unit in mapped.items():
                self._scratch_memo[(pre, token)] = (unit in pcls.reads, unit in pcls.writes)
            return self._scratch_memo[key]
        pcls = self.classify(_apply_vreg_mapping(pre, {**self.vreg_map, s: probe}), row.line)
        out = (bool(window & set(pcls.reads)), bool(window & set(pcls.writes)))
        self._scratch_memo[key] = out
        return out

    def authored_scratch(self, row: ParsedRow, token: str) -> str:
        """Match the allocator's key to the token written on this row, including old aliases."""
        if row.source_text:
            pattern = _vsass_tab.TOKEN_START + r"(?:%s)(?:\d+\b|%s)(?:\.[xyzw0-7]\b)?" % (
                _vsass_tab.VREG_ALT, _vsass_tab.REG_NAME)
            for match in re.finditer(pattern, row.source_text):
                written = match.group(0)
                try:
                    flat = _vsass_tab.scratch_to_flat(written)
                except ValueError:
                    continue        # no scratch on its own, as a binder's last use `!Vec.y` read without its `!`
                if _vsass_tab.canonical_token(flat) == token:
                    return written
        return _vsass_tab.show(token)

    def check_scratch(self, bind_scratch: Set[str]) -> None:
        """Scratch definite assignment (D21): a scratch is a borrowed register, so on a path that skips its
        write it holds the kernel's value."""
        rows, vreg_map = self.rows, self.vreg_map
        self.scratch_tokens = [_scratch_tokens(text) for text in self.body_pre]
        scratch_rows: Dict[str, List[int]] = {}
        for j, tokens in enumerate(self.scratch_tokens):
            for token in tokens:
                scratch_rows.setdefault(token, []).append(j)
        nrows = len(rows)
        for s in sorted(n for n in vreg_map if _SCRATCH_RE.match(n) and n not in bind_scratch):
            read_rows: List[int] = []
            writes_at: Set[int] = set()
            guarded_write = False
            for j in scratch_rows.get(s, ()):
                rd, wr = self._scratch_rw(j, s)
                if wr and not _unpredicated(rows[j]):
                    guarded_write = True
                if wr and _unpredicated(rows[j]):
                    # A guarded row is a may-write, never a definite one (@!PT included).
                    writes_at.add(j)
                if rd:
                    read_rows.append(j)
            if not read_rows:
                continue                     # write-only scratch reads nothing
            IN = _must_write_in(nrows, self.cfg, writes_at)
            same_guard_in: Dict[str, List[bool]] = {}
            for j in read_rows:
                if IN[j]:
                    continue                 # every path writes it first
                row = rows[j]
                g = row.guard
                if g not in (None, "@PT", "@UPT"):
                    # a read under the guard of a preceding write, predicate untouched between
                    if g not in same_guard_in:
                        pt = g.lstrip("@!")
                        phys = vreg_map.get(pt, pt)        # VP0 -> its P unit
                        w_g = {w for w in scratch_rows.get(s, ())
                               if rows[w].guard == g and self._scratch_rw(w, s)[1]}
                        # A kill may write the predicate: its write set, a bank mover, or an unknown footprint.
                        kills = {k for k in range(nrows)
                                 if phys in self.cls_rows[k].writes
                                 or getattr(self.cls_rows[k], "unknown", False)
                                 or _root_of_text(rows[k].text) in _BANK_MOVERS}
                        same_guard_in[g] = _guarded_write_in(nrows, self.cfg, w_g, kills)
                    if same_guard_in[g][j]:
                        continue
                if writes_at:
                    why = "is not written on every path that reaches this row"
                elif guarded_write:
                    why = ("is only written by a predicated row, and a "
                           "guarded write is not a definite one")
                else:
                    why = "is never written in this block"
                sn = self.authored_scratch(row, s)
                raise _refuse(
                    "scratch_read_before_write",
                    f"{self.who}: row {j} ({_source_row(row)!r}) reads scratch "
                    f"'{sn}' ({vreg_map[s]}), but '{sn}' {why}; on such a path "
                    f"{vreg_map[s]} still holds the surrounding kernel's value, so the row "
                    "reads garbage and the block computes the wrong answer. The fix: write "
                    f"'{sn}' before the branch splits the paths, or write it on every path"
                    + _v1_scratch_hint(s, why),
                    line=row.line, scratch=sn, unit=vreg_map[s], row=j,
                    shown=True)

    def _check_out_unit(self, name: str, u: str) -> None:
        """One unit of an out binder: written on every path before any read, and at the block's end."""
        who, rows = self.who, self.rows
        if u == "RZ":
            raise _refuse(
                "missing_out_write",
                f"{who}: out binder '{name}' folded to RZ in this instance; a "
                "write to RZ vanishes, so the block can never produce the value. "
                "The fix: rebuild; if it persists, report the kernel shape",
                binder=name)
        nrows = len(rows)

        def writes(j: int) -> bool:
            return (name in self.row_binders[j] and u in self.cls_rows[j].writes and j <= self.released_at(u))
        writes_at = {j for j in range(nrows) if writes(j) and _unpredicated(rows[j])}
        pred_seen = any(writes(j) and not _unpredicated(rows[j]) for j in range(nrows))
        IN = _must_write_in(nrows, self.cfg, writes_at)
        for j, row in enumerate(rows):
            if IN[j] or u not in self.cls_rows[j].reads or j > self.released_at(u):
                continue
            if name not in self.row_binders[j]:
                # A raw wide source reads the unit without naming the binder: legal only when an aliased
                # in/inout binder holds a defined value there. A row naming another out binder on the unit
                # reads that binder, whose own check covers the read.
                if any(o != name and (self.inst.binders[o].role != "out" or o in self.row_binders[j])
                       for o in self.owners.get(u, [])):
                    continue
                raise _refuse(
                    "read_before_write",
                    f"{who}: row {j} ({_source_row(row)!r}) reads {u}, the register of out binder "
                    f"'{name}', through a raw wide source; the unit is undefined until the "
                    "binder's first write, so the row reads garbage. The fix: read it after "
                    f"the binder is written, or pick a source whose wide read misses {u}",
                    line=row.line, binder=name, unit=u, row=j, shown=True)
            if self._reads_binder(j, name, u) is False and any(
                    o != name and self.inst.binders[o].role == "in" and self._reads_only_through(j, o, u)
                    for o in self.owners.get(u, [])):
                # the row only writes this unit of the out binder and reads the register as an aliased in
                # binder's part there, by the same probe the shared-write check uses (`IADD3 $clk, $g.0, ...`
                # where ptxas gave clk g's register, or `IMAD.WIDE $p, RZ, RZ, $g.0` over g's pair), and that
                # binder holds its value
                # until a write of the register; check_in_binders refuses any read of it after such a write.
                # An inout gets no such pass: its own writes are not checked against its sharers
                continue
            raise _refuse(
                "read_before_write",
                f"{who}: row {j} ({_source_row(row)!r}) reads out binder '{name}' ({u}) "
                "before an unpredicated write on every path; an out binder starts "
                "undefined. The fix: write it first (on every path), or bind it inout",
                line=row.line, binder=name, unit=u, row=j, shown=True)
        if not IN[nrows]:
            extra = (" its only writes are predicated or skippable, "
                     "and definite assignment needs an unpredicated "
                     "write on EVERY path;" if pred_seen else "")
            raise _refuse(
                "missing_out_write",
                f"{who}: out binder '{name}' unit {u} is not written on every path through the "
                f"block;{extra} every unit of an out binder needs an unpredicated write on every "
                "path. The fix: write it before any branch splits the paths, or drop the binder",
                binder=name, unit=u)

    def check_out_binders(self) -> None:
        """Out binders; every read_before_write offender is reported in one refusal."""
        rbw_errors: List[InlineSassError] = []
        for name, bv in self.inst.binders.items():
            if bv.role != "out":
                continue
            try:
                for u in self.unit_map[name]:
                    self._check_out_unit(name, u)
            except InlineSassError as e:
                if e.code != "read_before_write":
                    raise
                rbw_errors.append(e)
        if not rbw_errors:
            return
        first = rbw_errors[0]
        if len(rbw_errors) > 1:
            others = "; ".join(
                f"'{x.detail.get('binder')}' ({x.detail.get('unit')}) at row "
                f"{x.detail.get('row')}" for x in rbw_errors[1:])
            raise _refuse(
                "read_before_write",
                first.message + f" {len(rbw_errors) - 1} more out binder(s) "
                f"have the same shape: {others}. Fix them together",
                line=first.line, shown=True,
                **{k: v for k, v in first.detail.items()},
                also=[dict(x.detail) for x in rbw_errors[1:]])
        raise first
