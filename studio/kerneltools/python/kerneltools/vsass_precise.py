"""vsass v2 "precise" allocation (studio/kernelscope/docs/VSASS.md): vregs placed by real liveness through the
regflow rename engine. ``PreciseFallback`` tells the caller to use the v1 pool
(``vsass.allocate``) when the engine cannot model the input."""
from __future__ import annotations

import re
from typing import Dict, List, Optional, Set, Tuple

from rsi_core import sass_text as _sass_text

from .vsass import (CLASS_FILE, MAX_R, MAX_USABLE_R, N_BANKS, PHYS_R_RE, PHYS_UR_RE,
    RESERVED_R, VPRED_RE, VREG_RE, Allocation, Footprint, VsassError, alloc_predicates,
    author_spelled, bank_counts, count_after, fitting_class, map_tokens, parse_predicates, parse_registers,
    rank_bases, resolve_aliases, source_tokens, unit_rank, ur_limit, user_name, validate_pressure,
    vreg_groups)


class PreciseFallback(Exception):
    """Precise allocation is unavailable for this input; the caller falls back to v1.
    Never a user error; ``reason`` is report evidence."""

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


_ROW_RE = re.compile(r"^\s*\[(0x[0-9A-Fa-f]+|NEW|new|\d+)\]\s*(.*?)\s*$")
_LABEL_RE = re.compile(r"\bL_([0-9A-Fa-f]+)\b")
# a row's leading control spans, and the opcodes whose last operand may be a PC-relative target (the set
# rsi_core.sass_text.PCREL_RE parses), behind any guard. This analysis places a last operand that is a
# number, or a register ending a CALL.REL or WARPSYNC (a register-relative call, or a WARPSYNC with no
# target, names no edge); a BRA or BSSY always ends in its target, so a register there is a label's name
_CTRL_SPANS_RE = re.compile(r"^(?:\{[^}]*\}\s*)+")
_PCREL_OP_RE = re.compile(
    r"^(?:@\s*\S+\s+)?(?:(?P<direct>BRA|BSSY)|CALL\.REL|WARPSYNC(?:\.[A-Z0-9]+)*\.COLLECTIVE)\b", re.I)
_NUMBER_RE = re.compile(r"^-?(?:0x[0-9A-Fa-f]+|\d+)$")
_REGISTER_RE = re.compile(r"^[!~-]?(?:U?R(?:Z|\d+)|U?P(?:T|\d+)|B\d+)$")
_SYNTH_BASE = 1 << 40   # NEW-row addresses: disjoint from any real offset
#: a label line of the text, read after its // comment is cut (sassedit.common.LABEL_RE reads no comment)
_LABEL_LINE_RE = re.compile(r"^\s*([A-Za-z_.$][A-Za-z0-9_.$]*):\s*$")
# rename mode: a cap on engine-verified single-web evictions per allocation
_RENAME_MAX_EVICTIONS = 6


def _land_on_label(text: str, labels: Dict[str, int]) -> str:
    """A [NEW] row's branch to a label of the text's own, aimed at the address of the row that label line
    stands before: where the text edit lands it (sassedit.text._label_branch). A dump label (L_<pc>) is the
    substitution's below, and a name spelled like a register is no label to either."""
    spans = _CTRL_SPANS_RE.match(text)
    head = spans.group(0) if spans else ""
    m = _sass_text.PCREL_RE.match(text[len(head):])
    name = m.group("target") if m is not None else None
    if name is None or name not in labels or _LABEL_RE.search(name) or _REGISTER_RE.match(name) \
            or VREG_RE.fullmatch(name) or VPRED_RE.fullmatch(name):
        return text
    return head + m.group("head") + "0x%x" % labels[name] + m.group("tail")


def _precise_rows(lines: List[str]):
    """hsass lines -> (row line-indices, texts, addrs) for the analyzer. A branch label
    naming no preserved row's address cannot be modeled."""
    idxs: List[int] = []
    texts: List[str] = []
    addrs: List[int] = []
    real: Set[int] = set()
    new: List[bool] = []
    labels: Dict[str, int] = {}            # a label line's name -> the address of the row after it
    pending: List[str] = []
    for i, ln in enumerate(lines):
        lm = _LABEL_LINE_RE.match(ln.split("//")[0])
        if lm is not None:
            pending.append(lm.group(1))
            continue
        m = _ROW_RE.match(ln.split("//")[0])
        if not m:
            continue
        code = m.group(2).strip().rstrip(";").strip()
        if not code:
            continue
        idxs.append(i)
        texts.append(code)
        tok = m.group(1)
        if tok in ("NEW", "new"):
            addrs.append(_SYNTH_BASE + i)
        else:
            a = int(tok, 16) if tok.startswith("0x") else int(tok)
            addrs.append(a)
            real.add(a)
        new.append(tok in ("NEW", "new"))
        labels.update(dict.fromkeys(pending, addrs[-1]))
        pending = []
    # a new branch to a label of the text's own lands on the row after its line, as the text edit lands it
    # (a chain of new branches); an existing row keeps its dump target, and the text edit refuses a changed one
    texts = [_land_on_label(t, labels) if is_new else t for t, is_new in zip(texts, new)]
    for t in texts:
        for lm in _LABEL_RE.finditer(t):
            if int(lm.group(1), 16) not in real:
                raise PreciseFallback(f"branch label L_{lm.group(1)} does not name a preserved "
                                      "row (target rows must already exist for liveness analysis)")
    out = [_LABEL_RE.sub(lambda mm: "0x" + mm.group(1), t) for t in texts]
    for t, written in zip(out, texts):
        # any other label (a text edit's own, `c1`, one that only looks like an address, `.0x00e0`, or one
        # that reads as no target once its L_<pc> parts are numbers, `L_00e0.L_00c0`) lands where its line
        # stands, which this analysis cannot see, so its edges would be guesses
        code = _CTRL_SPANS_RE.sub("", t)
        op, last = _PCREL_OP_RE.match(code), code.rsplit(None, 1)[-1]
        if op and not (_NUMBER_RE.match(last) or (op.group("direct") is None and _REGISTER_RE.match(last))):
            raise PreciseFallback(f"branch to {written.rsplit(None, 1)[-1]!r}: the precise search places only "
                                  "the dump's L_<pc> labels and numeric targets")
    return idxs, out, addrs


@author_spelled
def allocate_precise(lines: List[str], *,
                     regcount: Optional[int] = None,
                     arch: Optional[str] = None,
                     function: str = "kernel",
                     on_pressure: str = "strict",
                     reserve_r: Optional[Set[int]] = None,
                     parse_preds: Footprint = parse_predicates,
                     aliases: Optional[Dict[str, str]] = None,
                     stall_path: Optional[str] = None) -> Allocation:
    """Assign vregs by real liveness: each vreg web goes into a register whose live ranges
    never intersect it, even one used elsewhere (regflow F1 rename engine, studio/kernelscope/docs/VSASS.md
    "v2"). Outside rename mode existing instructions are never rewritten.

    Each group is parked at a high placeholder, ``regflow.rename.KernelAnalysis`` gives its
    legal targets, the class filter narrows them, and the choice is committed by whole-token
    substitution and a rebuild, so later groups see it as occupied. Raises
    ``PreciseFallback`` when the engine cannot model the input, ``VsassError`` when no
    register fits.

    * ``Allocation.evidence``: per placed vreg, the register, occurrence rows and how many
      engine targets it was drawn from.
    * VP/UVP are placed first by the v1 pool rule, so the analyzer sees only real P/UP; when
      that pool is dry, by liveness (``_alloc_predicates_live``), which may refuse.
    * ``on_pressure="rename"``: with no in-ceiling base, evict a blocking web through an
      engine-verified rename (reported in ``Allocation.renamed_rows``; fewest renames
      first, bounded by ``_RENAME_MAX_EVICTIONS``); the regcount never grows.
    * the bank preference orders the engine's own legal targets before one is committed."""
    validate_pressure(on_pressure, regcount)
    from kerneltools.sassedit import sched as _sched
    # regflow comes from the stall dir the scheduler of record loads from (SystemExit without one),
    # so ``stall_path`` is ignored and kept only for the declared signature (catalogue 12.14)
    _sched.stall_on_path(required=True)
    try:
        import regflow as rf
    except Exception as e:                                # pragma: no cover
        raise PreciseFallback(f"regflow not importable: {e}")
    codes = [ln.split("//")[0] for ln in lines]
    vregs = {(m.group(1), int(m.group(2))) for c in codes for m in VREG_RE.finditer(c)}
    vpregs = {(m.group(1), int(m.group(2))) for c in codes for m in VPRED_RE.finditer(c)}
    if not vregs and not vpregs:
        return Allocation(list(lines), {}, regcount, regcount,
                          on_pressure, set(), set(),
                          aliases=resolve_aliases(aliases, {}))
    # virtual predicates first: a literal 'VP0' would poison classify
    pred_map = {}
    if vpregs:
        try:
            pred_map = alloc_predicates(lines, vpregs, parse_preds)
        except VsassError as dry:
            if "needs" not in dry.detail:
                raise                                     # not a dry pool (a row the parser cannot read)
            # every predicate of the file is named somewhere (a large kernel): place each by liveness
            pred_map = _alloc_predicates_live(lines, vpregs, parse_preds, rf,
                                              function, arch, dry)
    work_lines = map_tokens(VPRED_RE, pred_map, lines)
    if not vregs:
        return Allocation(work_lines, dict(pred_map), regcount, regcount,
                          "precise", set(), set(),
                          aliases=resolve_aliases(aliases, pred_map))
    run = _PreciseRun(work_lines, vregs, pred_map, regcount, reserve_r, rf,
                      function, arch, on_pressure == "grow")
    for gi, key in enumerate(run.keys):
        run.place(_Group(run, key, on_pressure), last=gi + 1 == len(run.keys))
    return run.allocation(regcount, aliases)


def _stand_ins(work: List[str], name: str, pfx: str, parse_preds: Footprint, others: bool):
    """The ``(stand-in, others' stand-in)`` pairs for placing ``name`` by liveness: predicates its first row
    does not name, so that row reads as it will once placed, and the others' (when other VPs of its file are
    still unplaced) a different one, so this VP's liveness is its own. A pair's predicates are no candidates,
    so the pairs are chosen for every free predicate to be a candidate in one of them: two disjoint pairs
    when four are free, else each free one in turn with the next."""
    first = next((ln.split("//")[0] for ln in work
                  if _ROW_RE.match(ln.split("//")[0]) and re.search(rf"\b{name}\b", ln.split("//")[0])), None)
    named = set(parse_preds(_ROW_RE.match(first).group(2))[0 if pfx == "P" else 1]) if first else set()
    free = [k for k in range(7) if k not in named]
    if not others:
        return [(k, k) for k in free[:2]]
    if len(free) >= 4:
        return [(free[0], free[1]), (free[2], free[3])]
    return [(k, free[(i + 1) % len(free)]) for i, k in enumerate(free)] if len(free) >= 2 else []


def _alloc_predicates_live(lines: List[str], vpregs, parse_preds: Footprint, rf,
                           function: str, arch: Optional[str], dry: VsassError) -> Dict[str, str]:
    """Virtual predicates by liveness, when the pool rule finds none the kernel names nowhere (``dry``). Each
    VP or UVP whose rows lie in one block of regflow's CFG, the first of them surely writing it, takes a
    predicate that no row of that span names, reads or writes (by its text and by regflow's own rules, which
    see a whole-bank P2R / R2P that names none), and that regflow's liveness holds dead after its last row:
    written at the first row, the old value is then never read, and nothing between touches it. Its
    liveness is read with the VP spelled as a stand-in its first row does not name, and the others not yet
    placed as a second one, so each candidate's own is exact; a second pair of stand-ins tries the
    candidates the first pair holds. A VP that spans blocks, or none fits, refuses."""
    mapping: Dict[str, str] = {}
    work = list(lines)
    # a vreg names a register file the predicates do not share: its file's zero register in its place (URZ
    # for a uniform one, so a UP2UR or UR2UP stays a bank move regflow reads) keeps the rows' predicates
    probe_regs = lambda ls: [VREG_RE.sub(lambda v: "URZ" if CLASS_FILE[v.group(1)] == "UR" else "RZ", ln)
                             for ln in ls]
    for cls, n in sorted(vpregs):
        name, pfx = f"{cls}{n}", ("UP" if cls == "UVP" else "P")
        why = "its rows are in no row the analysis reads"
        got = None
        pairs = _stand_ins(work, name, pfx, parse_preds,
                           any(f"{c}{k}" not in mapping and f"{c}{k}" != name and c == cls for c, k in vpregs))
        if not pairs:
            why = "its first row names every predicate a stand-in for it could take"
        for stand_in, others_in in pairs:
            left = {f"{c}{k}": f"{'UP' if c == 'UVP' else 'P'}{others_in}" for c, k in vpregs
                    if f"{c}{k}" not in mapping}
            left[name] = f"{pfx}{stand_in}"
            try:
                idxs, texts, addrs = _precise_rows(probe_regs(map_tokens(VPRED_RE, left, work)))
                prog = rf.Program(texts, addrs, name=function, arch=arch)
                liv = rf.Liveness(prog)
            except PreciseFallback as e:
                why = e.reason
                break
            except Exception as e:                        # noqa: BLE001
                why = f"the analysis is unavailable ({e})"
                break
            if liv.unresolved:
                why = "regflow's CFG of the edit is unresolved"
                break
            rows = [j for j, i in enumerate(idxs) if re.search(rf"\b{name}\b", work[i].split("//")[0])]
            if not rows:
                break
            first, last = rows[0], rows[-1]
            cfg = liv.cfg
            base = rf.CLASS_BASE[pfx]
            stand_bit = 1 << (base + stand_in)
            first_inst = prog.insts[first]
            # a row regflow reads as surely writing it (unguarded, or under @PT / @UPT, and not a write that
            # may keep the old value) and reading nothing of it, as an EXIT or BRA.U naming it first does; it
            # may be any destination (an ISETP's second)
            if not first_inst.kill & stand_bit or first_inst.gen & stand_bit:
                why = (f"its first row {work[idxs[first]].strip()!r} is no row regflow reads as surely writing "
                       "it before any read (a guarded write, one that may keep the old value, a read of it, or a "
                       "fence)")
                break
            if cfg.block_of[first] != cfg.block_of[last]:
                why = "its rows span more than one block of the CFG, so its value may come another way"
                break
            for k in (k for k in range(7) if k not in (stand_in, others_in)):
                bit = 1 << (base + k)
                # gen holds a row's reads, and everything at a fence (a CALL, a RET, a row regflow cannot read)
                if any(k in parse_preds(texts[j])[0 if pfx == "P" else 1]
                       or (prog.insts[j].reads | prog.insts[j].writes | prog.insts[j].gen) & bit
                       for j in range(first, last + 1)):
                    continue                               # a row of its span names, reads or writes it
                if liv.live_out[last] & bit:
                    continue                               # its value is read after the span
                got = k
                break
            if got is not None:
                break
            why = f"every one of {pfx}0..{pfx}6 is named in its span or live after it"
        if got is None:
            err = VsassError(f"no free {'uniform ' if cls == 'UVP' else ''}predicate for {name}: every one of "
                             f"{pfx}0..{pfx}6 is named in the kernel ({pfx}T is architectural; the predicate "
                             f"file cannot grow), and by liveness none fits either: {why}. Free one by hand",
                             dry.line, dry.code, row=dry.row, detail=dict(dry.detail, liveness=why))
            raise err
        mapping[name] = f"{pfx}{got}"
        work = map_tokens(VPRED_RE, {name: mapping[name]}, work)
    return mapping


def _placeholders(units, keys, texts: List[str], ur_top: int):
    """Park every group high, aligned, with 3-register gaps, so a wide operand on a group's
    last member lands in the gap (detected when the group is measured) -> (placeholder of
    each vreg token, placeholders of each group, the kernel's max R and UR)."""
    ph_of: Dict[str, str] = {}          # "E2" -> "R240"
    group_ph: Dict[Tuple[str, int], List[str]] = {}
    # per register file: the next placeholder top, and the highest register the kernel names
    cur = {"R": MAX_R - 1, "UR": ur_top - 1}
    top = {"R": max((int(m.group(1)) for t in texts for m in PHYS_R_RE.finditer(t)), default=-1),
           "UR": max((int(m.group(1)) for t in texts for m in PHYS_UR_RE.finditer(t)), default=-1)}
    for key in keys:
        kind, members = units[key]
        n = len(members)
        pfx = CLASS_FILE[kind]
        align = n if n > 1 else (2 if kind == "E" else 1)
        base = ((cur[pfx] - n + 1) // align) * align
        if kind == "O" and base % 2 == 0:
            base -= 1
        # a placeholder on a register the kernel names would rewrite the kernel's own
        if base <= top[pfx] + 2 or base < 0:
            raise PreciseFallback(f"placeholder space exhausted (UR: next UR{base}, kernel max "
                                  f"UR{top[pfx]})" if pfx == "UR" else
                                  "placeholder space exhausted (too many vreg groups for this "
                                  f"kernel: next base R{base}, kernel max R{top[pfx]})")
        group_ph[key] = [f"{pfx}{base + k}" for k in range(n)]
        ph_of.update((f"{cls}{vn}", ph) for (cls, vn), ph in zip(members, group_ph[key]))
        cur[pfx] = base - 4                   # 3-register guard gap between groups
    return ph_of, group_ph, top["R"]


class _PreciseRun:
    """One precise allocation: the user lines (rename mode rewrites rows in them), the
    analyzer's row texts with the not-yet-placed groups at their placeholders, the current
    engine analysis, and what has been placed. Groups are placed one at a time; each commit
    and each eviction rebuilds the analysis."""

    def __init__(self, work_lines: List[str], vregs, pred_map: Dict[str, str],
                 regcount: Optional[int], reserve_r: Optional[Set[int]], rf,
                 function: str, arch: Optional[str], growing: bool):
        self.work_lines = work_lines
        # regflow, imported at the call (the stall dir is a caller's path)
        self.rf = rf
        self.function, self.arch = function, arch
        self.row_idx, texts, self.addrs = _precise_rows(work_lines)
        # rows carrying vreg tokens: rename mode never evicts a web welded into these
        self.vreg_rows: Set[int] = {j for j, t in enumerate(texts) if VREG_RE.search(t)}
        self.units = vreg_groups(vregs)
        self.keys = sorted(self.units, key=lambda k: (unit_rank(self.units[k][0]), k))
        # the highest R any row touches, widened by its operand widths (the regcount to
        # declare when none was read)
        self.max_seen_wide = max((r for t in texts for r in parse_registers(t)[0] if r < MAX_R),
                                 default=-1)
        self.ph_of, self.group_ph, self.max_seen = _placeholders(self.units, self.keys, texts, ur_limit(arch))
        self.texts = map_tokens(VREG_RE, self.ph_of, texts)
        self.ph_names = {p for phs_ in self.group_ph.values() for p in phs_}
        self.rebuild("(indirect/unmapped branch)")
        # the R pool and every eviction target exclude R1; reserve_r applies to UV bases too
        # (overclaiming only shrinks the pool)
        self.reserve = set(reserve_r or ())
        self.reserve_rr = self.reserve | RESERVED_R
        self.regcount = regcount
        self.growing = growing
        # growth costs a register from R(N-2) up: the budget law backs R0 to R(N-3)
        self.ceiling = (self.max_seen + 1 if regcount is None else regcount - 2 if growing else regcount)
        self.mapping: Dict[str, str] = dict(pred_map)
        self.evidence: Dict[str, dict] = {}
        self.renamed_rows: List[Tuple[int, str, str]] = []
        self.bank_rows: Dict[str, int] = {}
        self.highest = -1

    def rebuild(self, after: str) -> None:
        """A fresh analysis of the current texts; an unresolved CFG falls back to v1."""
        from regflow import Unusable
        try:
            prog = self.rf.Program(self.texts, self.addrs, name=self.function,
                                   arch=self.arch)
            self.ka = self.rf.KernelAnalysis(prog, mode="full", max_reg=MAX_R - 1)
        except (Unusable, AssertionError):
            raise          # a regflow library that cannot run and shadow-strict are loud, never the v1 pool
        except Exception as ex:
            raise PreciseFallback(f"analysis unavailable: {ex}")
        if self.ka.liveness.unresolved:
            raise PreciseFallback(f"cfg unresolved {after}")

    def targets_for(self, ph: str):
        """Union-coverage rename queries for every occurrence of ``ph``: (ok target ids,
        welded unit names, occ_rows); None ids when the placeholder is in no row."""
        want = re.compile(r"\b%s\b" % ph)
        covered: Set[int] = set()
        ids: Optional[Set[int]] = None
        welded: Set[str] = set()
        num = re.compile(r"^%s(\d+)$" % ("UR" if ph.startswith("UR") else "R"))
        for j, t in enumerate(self.texts):
            if j in covered or not want.search(t):
                continue
            q = self.ka.rename_query(j, ph)
            if q["refused"]:
                raise PreciseFallback(f"engine refuses {ph} at row {j}: " + ",".join(q["reasons"]))
            covered |= {jj for jj, _r in q["web"]["occs"]}
            welded |= set(q["web"]["units"])
            got = {int(m.group(1)) for m in map(num.match, q["targets"]) if m}
            ids = got if ids is None else (ids & got)
        return ids, welded, covered

    def place(self, g: "_Group", last: bool) -> None:
        """Choose the group's base (in the ceiling, by eviction under rename, else above it
        under grow), commit it into the texts and, unless it is the last, rebuild."""
        base_ok, stats = g.measure()
        ok_in = g.pick(base_ok)
        if ok_in:
            chosen = ok_in[0]
        elif g.on_pressure == "rename":
            chosen, stats = _Evictor(self, g).evict_until_fits()
        elif g.is_ur or g.on_pressure in ("strict", "fail"):
            raise VsassError(
                f"no liveness hole fits {g.names} under ceiling {g.lim} "
                f"(mode {g.on_pressure}, precise)"
                + ("" if g.is_ur else " — try on_pressure='grow'"),
                code="uniform_pressure" if g.is_ur else None)
        else:
            # above the ceiling the cost rises with the base, so the smallest growth
            # comes first; grown targets still miss R1 and the reserve
            grown = rank_bases([b for b in base_ok if 0 <= b and b + g.n - 1 < MAX_USABLE_R
                                and not any((b + k) in g.resv for k in range(g.n))],
                               g.bcounts, g.n, g.lim)
            if not grown:
                raise PreciseFallback(f"no target at any index for group {user_name(*g.key)}")
            chosen = grown[0]
        self._commit(g, chosen, stats)
        if not last:
            self.rebuild("after commit")

    def _commit(self, g: "_Group", chosen: int, stats) -> None:
        mapping = self.mapping
        for k, (cls, vn) in enumerate(g.members):
            mapping[f"{cls}{vn}"] = (f"UR{chosen + k}" if g.is_ur else f"R{chosen + k}")
            if not g.is_ur:
                self.bank_rows[f"{cls}{vn}"] = g.bcounts[k][(chosen + k) % N_BANKS]
        for (cls, vn), ids, occ in stats:
            self.evidence[f"{cls}{vn}"] = {
                "reg": mapping[f"{cls}{vn}"],
                "occ_rows": sorted(self.row_idx[j] for j in occ),
                "targets_considered": len(ids) if ids is not None else 0,
            }
        if not g.is_ur:
            self.highest = max(self.highest, chosen + g.n - 1)
        token_of = {self.ph_of[f"{c}{vn}"]: f"{c}{vn}" for c, vn in g.members}
        sub = re.compile(r"\b(?:%s)\b" % "|".join(g.phs))
        self.texts = [sub.sub(lambda m: mapping[token_of[m.group(0)]], t) for t in self.texts]

    def allocation(self, regcount: Optional[int], aliases) -> Allocation:
        # one entry per user row: its text before the first rename and after the last
        first_old: Dict[int, str] = {}
        last_new: Dict[int, str] = {}
        for ri, old, new in self.renamed_rows:
            first_old.setdefault(ri, old)
            last_new[ri] = new
        renamed_rows = [(ri, first_old[ri], last_new[ri]) for ri in sorted(first_old)]
        mapping = self.mapping
        out = map_tokens(VREG_RE, mapping, self.work_lines)
        after = count_after(regcount, self.highest, max(self.max_seen_wide, self.max_seen, *(RESERVED_R - {MAX_R})),
                            self.growing)
        mode = ("precise+rename" if renamed_rows else "precise" if regcount in (None, after) else "precise+grow")
        return Allocation(out, mapping, regcount, after, mode, set(), set(),
                          aliases=resolve_aliases(aliases, mapping),
                          evidence=self.evidence, renamed_rows=renamed_rows,
                          bank_conflict_rows=self.bank_rows)


class _Group:
    """One allocation unit as the precise run places it: its members, placeholders, register
    file, the limit and reserve its base must respect, and the bank preference's counts
    (scored at group start; they only order the engine's own legal targets and never score
    uniform registers)."""

    def __init__(self, run: _PreciseRun, key, on_pressure: str):
        self.run = run
        self.key = key
        self.kind, self.members = run.units[key]
        self.on_pressure = on_pressure
        self.phs = run.group_ph[key]
        self.is_ur = CLASS_FILE[self.kind] == "UR"
        self.n = len(self.phs)
        self.lim = ur_limit(run.arch) if self.is_ur else min(run.ceiling, MAX_USABLE_R)
        self.resv = run.reserve if self.is_ur else run.reserve_rr
        self.names = "/".join(f"{c}{vn}" for c, vn in self.members)
        self.bcounts = ([[0] * N_BANKS for _ in range(self.n)] if self.is_ur
                        else bank_counts(self.members,
                                         [source_tokens(ln) for ln in run.work_lines],
                                         run.mapping))

    def measure(self):
        """Fresh per-member engine targets on the current analysis -> (aligned legal
        bases, per-member stats). The engine is the authority on legality."""
        base_ok: Optional[Set[int]] = None
        stats = []
        for i, ph in enumerate(self.phs):
            ids, welded, occ = self.run.targets_for(ph)
            foreign = welded - set(self.phs)
            if foreign:
                self._refuse_escape(i, ph, foreign)
            stats.append((self.members[i], ids, occ))
            if ids is not None:         # None: the member is named in no row
                shifted = {t - i for t in ids}
                base_ok = (shifted if base_ok is None else (base_ok & shifted))
        if base_ok is None:
            raise VsassError(f"vreg group {self.names} appears in no instruction row")
        return {b for b in base_ok if self.aligned(b)}, stats

    def aligned(self, b: int) -> bool:
        if self.kind in ("E", "O"):
            return b % 2 == (self.kind == "O")
        return b % self.n == 0

    def fits(self, b: int) -> bool:
        """``b`` takes the whole group under the limit and off the reserve."""
        return 0 <= b and b + self.n - 1 < self.lim \
            and not any((b + k) in self.resv for k in range(self.n))

    def _refuse_escape(self, i: int, ph: str, foreign: Set[str]) -> None:
        """A web closure reaching past the group: a wide operand claimed into the gap is the
        author's error; anything else, the engine's model of the input."""
        pfx = "UR" if self.is_ur else "R"
        last = int(self.phs[-1][len(pfx):])
        gap = {f"{pfx}{last + k}" for k in range(1, 4)}
        if foreign <= gap:
            n, kind = self.n, self.kind
            fit = fitting_class(CLASS_FILE[kind], n + len(foreign))
            holds = (f"a {n}-register group" if n > 1 else
                     "a single uniform register" if self.is_ur
                     else "a single register")
            raise VsassError(f"a wide (.64/.128) operand on {self.members[i][0]}{self.members[i][1]} "
                             f"spans past its {kind} group ({kind} models {holds}) — widen the "
                             "group instead" + (f" ({fit})" if fit else ""), code="group_too_narrow")
        raise PreciseFallback(f"closure of {ph} escaped its group: {sorted(foreign)}")

    def pick(self, base_ok) -> List[int]:
        # legality first, the bank preference only orders what survives
        return rank_bases([b for b in base_ok if self.fits(b)], self.bcounts, self.n,
                          self.run.regcount)


class _Evictor:
    """``.pressure rename`` for one group: pool and holes are dry, so move an existing web.
    Per round, take the base needing the fewest movable blockers, evict one blocker through
    an engine-verified rename, rebuild and re-measure. The regcount never grows; bounded by
    ``_RENAME_MAX_EVICTIONS``."""

    def __init__(self, run: _PreciseRun, g: _Group):
        self.run = run
        self.g = g
        self.cls = "UR" if g.is_ur else "R"
        self.num_re = re.compile(r"^%s(\d+)$" % self.cls)
        self.ph_local = {int(m.group(1)) for m in map(self.num_re.match, run.ph_names) if m}

    def evict_until_fits(self):
        """-> (chosen base, the group's stats on the final analysis)."""
        g, cls = self.g, self.cls
        evictions = 0
        last_report = None
        while True:
            base_ok, stats = g.measure()
            ok_in = g.pick(base_ok)
            if ok_in:
                return ok_in[0], stats
            if evictions >= _RENAME_MAX_EVICTIONS:
                raise VsassError(f"rename mode: eviction budget ({_RENAME_MAX_EVICTIONS}) exhausted "
                                 f"and no {cls} run of {g.n} under ceiling {g.lim} fits {g.names}"
                                 + (f" — {last_report}" if last_report else ""))
            step, last_report = self._one_eviction(stats, last_report)
            if step is None:
                raise VsassError("rename mode: the engine offers no closed-loop-verified eviction "
                                 f"that frees a {cls} run of {g.n} under ceiling {g.lim} for "
                                 f"{g.names}" + (f" — {last_report}" if last_report else "")
                                 + " (every candidate base keeps an unmovable or untargetable "
                                 "blocking web)")
            self._apply_rename(*step)
            evictions += 1

    def _one_eviction(self, stats, last_report):
        """The first eviction of the best plans -> ((query, target) or None, the report of
        the last plan that could not move)."""
        qcache: Dict[int, Optional[dict]] = {}
        for nb, b, missing, blockers in self._plans(stats)[:8]:
            span = set(range(b, b + self.g.n))
            steps = []
            for k, w, _us in sorted(blockers,
                                    key=lambda t: len(t[1].defs) + len(t[1].uses)):
                q = self._movable(k, w, qcache)
                tgt = None if q is None else self._choose_target(q, span)
                if tgt is None:
                    break
                steps.append((q, tgt))
            else:
                # one eviction per round: later steps re-derive on the rebuilt analysis
                return steps[0], last_report
            last_report = (
                f"best base {self.cls}{b} blocked at {sorted(missing)} "
                f"by {nb} web(s), not all movable")
        return None, last_report

    def _plans(self, stats):
        """(blocker count, base, missing units, blocking webs) per candidate base, fewest
        blockers first; a base with a missing unit no web carries is hopeless."""
        run = self.run
        base = run.rf.CLASS_BASE[self.cls]
        # (web index, web, its units in this class's numbering): webs wholly of this class
        web_units = [(k, w, {u - base for u in w.units}) for k, w in enumerate(run.ka.webs.webs)
                     if w.units and all(run.rf.class_of(u) == self.cls for u in w.units)]
        member_ids = [ids for (_m, ids, _o) in stats]
        plans = []
        for b in range(self.g.lim):
            missing = {b + i for i, ids in enumerate(member_ids)
                       if ids is not None and (b + i) not in ids}
            if not (self.g.aligned(b) and self.g.fits(b)) or not missing:
                continue     # an illegal base, or one pick() would already have taken
            blockers = [(k, w, us) for (k, w, us) in web_units if us & missing]
            if missing - set().union(*(us for _k, _w, us in blockers)):
                continue
            plans.append((len(blockers), b, missing, blockers))
        return sorted(plans, key=lambda p: (p[0], p[1]))

    def _movable(self, k: int, w, qcache: Dict[int, Optional[dict]]):
        """Engine-vetted rename query for web k, or None (welded into vreg rows, touching a
        placeholder, entry-live, or refused)."""
        if k in qcache:
            return qcache[k]
        run = self.run
        q = None
        if not w.has_entry and w.defs:
            d, u = min(w.defs)
            rn = run.ka.program.insts[d].owner_of(u, "w")
            if rn is not None:
                qq = run.ka.rename_query(d, rn, use_batch=True)
                if not qq["refused"]:
                    occ_js = {j for j, _r in qq["web"]["occs"]}
                    if not (occ_js & run.vreg_rows) and not any(
                            nm in run.ph_names for nm in qq["web"]["units"]):
                        q = qq
        qcache[k] = q
        return q

    def _choose_target(self, q: dict, span: Set[int]) -> Optional[int]:
        """The first engine target whose shifted closure stays inside the ceiling, off the
        reserve, the placeholders and the span being freed."""
        num_re, g = self.num_re, self.g
        qbase = int(num_re.match(q["reg"]).group(1))
        us = sorted(int(num_re.match(nm).group(1)) for nm in q["web"]["units"])
        avoid = g.resv | span | self.ph_local
        for name in q["targets"]:
            m = num_re.match(name)
            if not m:
                continue
            delta = int(m.group(1)) - qbase
            sh = {u + delta for u in us}
            if all(0 <= x < g.lim for x in sh) and not (sh & avoid):
                return int(m.group(1))
        return None

    def _apply_rename(self, q: dict, tgt: int) -> None:
        """Commit one engine-verified eviction: every rewritten row must be reproduced 1:1 by
        the web's whole-token map and take effect on the user line, or it is refused."""
        run, cls, num_re = self.run, self.cls, self.num_re
        q2 = run.ka.rename_query(q["inst"], q["reg"], to=f"{cls}{tgt}", use_batch=True)
        if q2["refused"] or not q2["closed_loop_verified"]:
            raise VsassError(f"rename mode: engine retracted {q['reg']} -> {cls}{tgt} "
                             f"({','.join(q2['reasons']) or 'unverified'})")
        delta = tgt - int(num_re.match(q["reg"]).group(1))
        mp: Dict[str, str] = {}
        for rn in q2["web"]["units"]:
            um = num_re.match(rn)
            if um is None:
                raise VsassError(f"rename mode: engine web unit {rn!r} is not a {cls} register "
                                 "— cannot mirror the rewrite")
            mp[rn] = f"{cls}{int(um.group(1)) + delta}"
        if not mp:
            raise VsassError("rename mode: engine returned an empty web — cannot mirror the rewrite")
        pat = re.compile(r"\b(?:%s)\b" % "|".join(sorted(mp, key=len, reverse=True)))
        rewrites = q2["rewrites"]
        if {j for j, _o, _n in rewrites} - {j for j, _rn in q2["web"]["occs"]}:
            raise VsassError("rename mode: engine rewrote rows outside its own web occurrences "
                             "— cannot mirror the rewrite")
        texts = run.texts
        for j, old, new in rewrites:
            if texts[j] != old or pat.sub(lambda m: mp[m.group(0)], old) != new:
                raise VsassError(f"rename mode: engine rewrite of row {j} is not the web's "
                                 "whole-token rename of the current text — refusing to mirror it "
                                 "onto user lines")
        for j, old, new in rewrites:
            texts[j] = new
            if new == old:
                continue
            old_line = run.work_lines[run.row_idx[j]]
            code, sep, comment = old_line.partition("//")
            new_line = pat.sub(lambda m: mp[m.group(0)], code) + sep + comment
            if new_line == old_line:
                raise VsassError(f"rename mode: engine rewrite of row {j} has no effect on the "
                                 "user line — user text and analysis text diverged")
            run.work_lines[run.row_idx[j]] = new_line
            run.renamed_rows.append((run.row_idx[j], old_line, new_line))
        run.rebuild("after rename")
