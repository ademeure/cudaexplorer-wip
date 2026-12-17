"""Engine-free pair synthesis for pair_stall: normalize the first instruction
and build each scenario's follower, renumbered disjoint or with one injected
dependency."""
import re
from dataclasses import dataclass
from typing import Optional, Sequence

import sass_rw


SCENARIO_IDS = ("same_indep", "same_dep", "fma_indep",
                "fma_dep", "lop3_indep", "lop3_dep")

LABELS = {
    "same_indep": "same op, independent",
    "same_dep":   "same op, dependent",
    "fma_indep":  "FFMA, independent",
    "fma_dep":    "FFMA, dependent",
    "lop3_indep": "LOP3, independent",
    "lop3_dep":   "LOP3, dependent",
    "custom":     "custom follower",
}

FOLLOWERS = {
    "fma":     "FFMA R20, R24, R28, R32",
    "fma_ur":  "FFMA R20, R24, UR4, R32",           # used when first's dest is UR
    "lop3":    "LOP3.LUT R20, R24, R28, R32, 0xc0, !PT",
    "lop3_ur": "LOP3.LUT R20, R24, UR4, R32, 0xc0, !PT",
}

# na_reason and note strings are API: tests and clients match them exactly.
NA_UNCLASSIFIED = "operand roles not classified"
NA_CONTROL = ("control/synchronization instruction — dependency synthesis "
              "not meaningful")
NA_NO_DEST = "no register destination"
NA_NO_SLOT = "follower has no compatible register source operand"
NA_POOL = "register pool exhausted"
NA_IMPLICIT_OVERLAP = ("implicit operand overlap survives renumbering — "
                       "independent synthesis impossible")

NOTE_CONTROL = ("control-flow/synchronization first instruction — independent "
                "pairing shown for issue spacing only")
NOTE_RAW_WAW = "consumer operand also overwrites the destination (RAW+WAW)"
NOTE_RAW_WAW_WAR = ("consumer operand also overwrites the destination, which "
                    "the first instruction also reads (RAW+WAW+WAR)")
NOTE_VERBATIM = "follower used as written"


class PairStallError(Exception):
    """unavailable=True: an engine/arch problem; False: a caller input problem."""

    def __init__(self, msg: str, *, unavailable: bool = False):
        super().__init__(msg)
        self.unavailable = unavailable


@dataclass
class PairScenario:
    id: str
    label: str
    first_text: str  # normalized first insn
    second_text: Optional[str]  # None iff na_reason
    dep: Optional[bool]  # None = custom-verbatim
    dep_kind: Optional[str]  # "reg" | "guard" | None
    dep_reg: Optional[str]  # e.g. "R1" | "P1" | None
    shared_regs: list  # sorted names shared between the two texts
    note: Optional[str]
    na_reason: Optional[str]
    # Hazard kinds of the final texts in RAW, WAW, WAR order; [] provably
    # none, None unprovable (an unknown-class side) or N/A.
    dep_kinds: Optional[list] = None


def normalize_text(text: str, *, keep_guard: bool = False) -> str:
    """Normalize one SASS instruction: strip whitespace, one trailing ';', the
    guard (a hidden predicate read) and every '.reuse'; reject empty,
    multi-line or >512-char text. ``keep_guard`` keeps a custom follower's
    guard, which is the user's own predicate RAW."""
    if not isinstance(text, str):
        raise PairStallError("SASS text must be a string")
    text = text.strip()
    if not text:
        raise PairStallError("empty SASS text")
    if "\n" in text:
        raise PairStallError("SASS text must be a single line")
    if len(text) > 512:
        raise PairStallError(
            f"SASS text too long ({len(text)} > 512 chars)")
    if text.endswith(";"):
        text = text[:-1].rstrip()
    if not keep_guard:
        m = sass_rw.GUARD_RE.match(text)
        if m:
            text = text[m.end():]
    text = text.replace(".reuse", "")
    return text.strip()


_NAME_RE = re.compile(r"^(UR|UP|R|P)(\d+)$")


def _footprint(rw) -> set:
    """{(kind, num)} from rw.reads | rw.writes, already width-expanded."""
    out = set()
    for name in rw.reads | rw.writes:
        m = _NAME_RE.match(name)
        if m:
            out.add((m.group(1), int(m.group(2))))
    return out


@dataclass
class _Group:
    kind: str
    base: int
    width: int
    role: str      # "R" | "W" | "RW" | "none"


class ParsedInst:
    """Parse and classify one normalized text, with per-(kind, base) register
    groups in first-token order."""
    __slots__ = ("text", "root", "ops", "rw", "tokens", "groups")

    def __init__(self, text: str):
        self.text = text
        _guard, _opc, root, _mods, ops = sass_rw.parse_inst(text)
        self.root = root
        self.ops = ops
        self.rw = sass_rw.classify(text)
        self.tokens = sass_rw.operand_reg_tokens(ops)
        active = self.rw.reads | self.rw.writes
        bases = {(k, b) for (_i, _j, k, b, _c) in self.tokens}
        groups = {}
        for (_i, _j, kind, base, _ctx) in self.tokens:
            if (kind, base) in groups:
                continue                    # same base everywhere = one group
            name = f"{kind}{base}"
            read = name in self.rw.reads
            wrote = name in self.rw.writes
            role = ("RW" if read and wrote else
                    "R" if read else "W" if wrote else "none")
            if kind in ("P", "UP"):
                width = 1                   # preds are never pairs
            else:
                # the same width walk as the rw annotation build
                width = 1
                while (f"{kind}{base + width}" in active
                       and (kind, base + width) not in bases):
                    width += 1
            groups[(kind, base)] = _Group(kind, base, width, role)
        self.groups = groups                # insertion order = token order


def _rewrite(text: str, mapping: dict) -> str:
    """Rebuild text with register groups remapped per (kind, base); a '.64'
    suffix survives and right-to-left substitution avoids R1/R10 aliasing."""
    spans = []
    for m in sass_rw.REG_RE.finditer(text):
        kind, num = m.group(1), m.group(2)
        if num in ("Z", "T"):
            continue
        new = mapping.get((kind, int(num)))
        if new is None:
            continue
        spans.append((m.start(1), m.end(2), f"{kind}{new}"))
    for start, end, rep in reversed(spans):
        text = text[:start] + rep + text[end:]
    return text


def _shared(first_text: str, second_text: str) -> list:
    """Sorted register names shared between the two texts (classify sets)."""
    rw1 = sass_rw.classify(first_text)
    rw2 = sass_rw.classify(second_text)
    return sorted((rw2.reads | rw2.writes) & (rw1.reads | rw1.writes))


def _dep_kinds(first_text: str, second_text: str) -> Optional[list]:
    """Hazard kinds between the final texts in RAW, WAW, WAR order, from
    classify rather than intent; None when either side is unknown-class."""
    rw1 = sass_rw.classify(first_text)
    rw2 = sass_rw.classify(second_text)
    if rw1.unknown or rw2.unknown:
        return None
    kinds = []
    if rw2.reads & rw1.writes:
        kinds.append("RAW")
    if rw2.writes & rw1.writes:
        kinds.append("WAW")
    if rw2.writes & rw1.reads:
        kinds.append("WAR")
    return kinds


_CURSOR_START = {"R": 64, "UR": 32, "P": 3, "UP": 3}
_CAPS = {"R": 240, "UR": 56, "P": 6, "UP": 6}


def _round4(n: int) -> int:
    return (n + 3) & ~3


def renumber_disjoint(second_text: str, avoid: set) -> tuple:
    """(rewritten_text, mapping): every register group of ``second``, the
    guard predicate included, gets a fresh base per kind, disjoint from
    ``avoid`` and earlier picks, so no RAW/WAR/WAW survives. Deterministic;
    R/UR bases are aligned to 4 for pairs and quads."""
    pi = ParsedInst(second_text)
    groups = dict(pi.groups)
    gm = sass_rw.GUARD_RE.match(second_text)
    if gm and gm.group(3) != "T":       # @PT/@!PT: sentinel, never rewritten
        gkey = (gm.group(2), int(gm.group(3)))
        groups.setdefault(gkey, _Group(gm.group(2), int(gm.group(3)), 1, "R"))
    cursors = dict(_CURSOR_START)
    taken = set(avoid)
    mapping = {}
    for (kind, base), g in groups.items():
        w = g.width
        if kind in ("R", "UR"):
            cur, step = _round4(cursors[kind]), 4
        else:
            cur, step = cursors[kind], 1
        while True:
            if cur > _CAPS[kind]:
                raise PairStallError(NA_POOL)
            if all((kind, cur + i) not in taken for i in range(w)):
                break
            cur += step
        mapping[(kind, base)] = cur
        for i in range(w):
            taken.add((kind, cur + i))
        cursors[kind] = _round4(cur + w) if kind in ("R", "UR") else cur + 1
    return _rewrite(second_text, mapping), mapping


def first_dest(pi: ParsedInst) -> Optional[tuple]:
    """First R/UR written token, else first P/UP, else None (LOP3_P writes both:
    the register is the latency question; an RZ dest falls to the P dest)."""
    for (_i, _j, kind, base, _ctx) in pi.tokens:
        if kind in ("R", "UR") and f"{kind}{base}" in pi.rw.writes:
            return (kind, base)
    for (_i, _j, kind, base, _ctx) in pi.tokens:
        if kind in ("P", "UP") and f"{kind}{base}" in pi.rw.writes:
            return (kind, base)
    return None


def inject_dep(second_text: str, second_pi: ParsedInst, dest: tuple,
               avoid: set, *, allow_template_swap: Optional[str] = None
               ) -> tuple:
    """(dep_text, dep_kind, dep_reg, note): renumber the follower disjoint,
    then point one pure-read source group of the dest's kind at the dest (else
    a read-write group, note RAW+WAW). A P/UP dest with no slot becomes a guard
    dependency; a UR dest may retry with the template's UR form."""
    kind_d, base_d = dest
    destname = f"{kind_d}{base_d}"

    def _reg_route(text, pi):
        chosen = note = None
        for (k, b), g in pi.groups.items():
            if k == kind_d and g.role == "R":
                chosen = (k, b)
                break
        if chosen is None:
            for (k, b), g in pi.groups.items():
                if k == kind_d and g.role == "RW":
                    chosen, note = (k, b), NOTE_RAW_WAW
                    break
        if chosen is None:
            return None
        _txt, mapping = renumber_disjoint(text, avoid)
        mapping[chosen] = base_d
        return _rewrite(text, mapping), note

    hit = _reg_route(second_text, second_pi)
    if hit is not None:
        return hit[0], "reg", destname, hit[1]
    if kind_d in ("P", "UP"):
        indep_text, _ = renumber_disjoint(second_text, avoid)
        gm = sass_rw.GUARD_RE.match(indep_text)
        if gm:
            # Retarget the follower's own guard (polarity kept): SASS has no
            # second, stacked guard.
            return (f"@{gm.group(1)}{destname} {indep_text[gm.end():]}",
                    "guard", destname, None)
        return f"@{destname} {indep_text}", "guard", destname, None
    if kind_d == "UR" and allow_template_swap in ("fma", "lop3"):
        alt = FOLLOWERS[f"{allow_template_swap}_ur"]
        hit = _reg_route(alt, ParsedInst(alt))
        if hit is not None:
            return hit[0], "reg", destname, hit[1]
    raise PairStallError(NA_NO_SLOT)


def build_scenarios(first_text: str,
                    ids: Sequence[str] = SCENARIO_IDS) -> list:
    """One PairScenario per requested id (request order preserved)."""
    f = normalize_text(first_text)
    pi1 = ParsedInst(f)
    avoid = _footprint(pi1.rw)
    deny = bool(sass_rw.SCHED_NEUTRAL_DENY_RE.match(pi1.root)) \
        or pi1.rw.barrier
    out = []
    for sid in ids:
        if sid not in SCENARIO_IDS:
            raise PairStallError(f"unknown scenario id {sid!r}")
        wants_dep = sid.endswith("_dep")

        def na(reason, _sid=sid, _dep=wants_dep, note=None):
            return PairScenario(
                id=_sid, label=LABELS[_sid], first_text=f, second_text=None,
                dep=_dep, dep_kind=None, dep_reg=None, shared_regs=[],
                note=note, na_reason=reason)

        if pi1.rw.unknown:
            out.append(na(NA_UNCLASSIFIED))
            continue
        if deny and wants_dep:
            out.append(na(NA_CONTROL))
            continue
        base = sid.split("_")[0]            # same | fma | lop3
        follower = f if base == "same" else FOLLOWERS[base]
        note = NOTE_CONTROL if deny else None
        dep_kind = dep_reg = None
        try:
            if wants_dep:
                dest = first_dest(pi1)
                if dest is None:
                    out.append(na(NA_NO_DEST))
                    continue
                swap = base if base in ("fma", "lop3") else None
                second, dep_kind, dep_reg, inote = inject_dep(
                    follower, ParsedInst(follower), dest, avoid,
                    allow_template_swap=swap)
                kinds = _dep_kinds(f, second)
                if inote == NOTE_RAW_WAW and kinds and "WAR" in kinds:
                    inote = NOTE_RAW_WAW_WAR  # alias-heavy dest: full truth
                if inote:
                    note = f"{note}; {inote}" if note else inote
            else:
                second, _ = renumber_disjoint(follower, avoid)
                if _shared(f, second):
                    # implicit units (P2R/R2P's PR bank) can survive renumbering
                    out.append(na(NA_IMPLICIT_OVERLAP))
                    continue
                kinds = []
        except PairStallError as e:
            out.append(na(str(e)))
            continue
        out.append(PairScenario(
            id=sid, label=LABELS[sid], first_text=f, second_text=second,
            dep=wants_dep, dep_kind=dep_kind, dep_reg=dep_reg,
            shared_regs=_shared(f, second), note=note, na_reason=None,
            dep_kinds=kinds))
    return out


def build_custom(first_text: str, second_text: str,
                 dep: Optional[bool]) -> PairScenario:
    """Custom follower. dep=None is verbatim (guard kept, no claim, unknown
    classes allowed); dep=False renumbers disjoint, guard predicate included;
    dep=True renumbers and injects, patching the follower's own guard for a
    guard-route dependency. Forced modes need both sides classified, else
    the "operand roles not classified" N/A."""
    f = normalize_text(first_text)
    s = normalize_text(second_text, keep_guard=True)
    if dep is None:
        return PairScenario(
            id="custom", label=LABELS["custom"], first_text=f,
            second_text=s, dep=None, dep_kind=None, dep_reg=None,
            shared_regs=_shared(f, s), note=NOTE_VERBATIM, na_reason=None,
            dep_kinds=_dep_kinds(f, s))

    def na(reason, note=None):
        return PairScenario(
            id="custom", label=LABELS["custom"], first_text=f,
            second_text=None, dep=dep, dep_kind=None, dep_reg=None,
            shared_regs=[], note=note, na_reason=reason)

    pi1 = ParsedInst(f)
    pi2 = ParsedInst(s)
    if pi1.rw.unknown or pi2.rw.unknown:
        return na(NA_UNCLASSIFIED)
    deny = bool(sass_rw.SCHED_NEUTRAL_DENY_RE.match(pi1.root)) \
        or pi1.rw.barrier
    if deny and dep:
        return na(NA_CONTROL)
    avoid = _footprint(pi1.rw)
    note = NOTE_CONTROL if deny else None
    dep_kind = dep_reg = None
    try:
        if dep:
            dest = first_dest(pi1)
            if dest is None:
                return na(NA_NO_DEST)
            second, dep_kind, dep_reg, inote = inject_dep(
                s, pi2, dest, avoid, allow_template_swap=None)
            kinds = _dep_kinds(f, second)
            if inote == NOTE_RAW_WAW and kinds and "WAR" in kinds:
                inote = NOTE_RAW_WAW_WAR
            if inote:
                note = f"{note}; {inote}" if note else inote
        else:
            second, _ = renumber_disjoint(s, avoid)
            if _shared(f, second):
                return na(NA_IMPLICIT_OVERLAP)
            kinds = []
    except PairStallError as e:
        return na(str(e))
    return PairScenario(
        id="custom", label=LABELS["custom"], first_text=f,
        second_text=second, dep=dep, dep_kind=dep_kind, dep_reg=dep_reg,
        shared_regs=_shared(f, second), note=note, na_reason=None,
        dep_kinds=kinds)
