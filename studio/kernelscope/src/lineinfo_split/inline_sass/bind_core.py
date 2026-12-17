"""Vocabulary shared by the bind stages: refusal codes, row and result types, register-name patterns and the
sass_rw footprint helpers."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from .errors import InlineSassError
from . import arrays as _arrays, force, syntax
from .syntax import ParsedRow
from .. import vsass as _vsass_tab

#: a virtual predicate after the '!' that negates it, numbered or named
_NEG_VPRED_RE = re.compile(r"(?:%s)(?:\d+\b|%s)" % (_vsass_tab.VPRED_ALT, _vsass_tab.REG_NAME))
#: where a binder's name ends after its `!`, as kerneltools.vsass._BINDER_END_RE ends it for syntax.parse_body
_BINDER_END_RE = re.compile(r"(?!\w|-(?![0-9]))")


BIND_CODES = (
    "write_to_in", "write_to_rz", "missing_out_write", "read_before_write",
    "use_after_release", "release_aliased", "release_live_out",
    "raw_register_not_free", "width_mismatch", "no_descriptor",
    "descriptor_ambiguous", "scratch_pool_dry", "vsass", "prefix_copy_cycle",
    "binder_unbound", "arch_mismatch", "sched_mode", "assemble",
    "write_illegal", "read_illegal", "prefix_copy_clobbers",
    "prefix_copy_class", "release_class", "scratch_read_before_write",
    "register_file_mismatch", "group_too_narrow", "group_misaligned",
    "unknown_operand_width", "uniform_pressure", "ldgsts_guard_removed",
    "scratch_unit_access", "hidden_desc_global_op", "hidden_desc_ur",
    "hidden_desc_encoding", "descriptor_policy", "descriptor_not_dominating", "hidden_desc_unread",
    "computed_descriptor", "driver_locality_table", "proxy_fence_half", "reconverge",
    "array_index",
)
_MODES = syntax.BLOCK_SCHED_MODES
_UNIT_RE = re.compile(r"^(UR|UP|R|P)(\d+)$")
# `!P3` as an operand: syntax's raw scan skips it (the `!` lookbehind), but it still reads P3.
_NEG_PRED_RE = re.compile(r"(?<![\w$!])!(U?P[0-6])\b")
_R_IDX_RE = re.compile(r"\bR(\d+)\b")
_UR_IDX_RE = re.compile(r"\bUR(\d+)\b")
# No word boundary between U and P, so `UP1` never matches.
_P_IDX_RE = re.compile(r"\bP(\d+)\b")
_UP_IDX_RE = re.compile(r"\bUP(\d+)\b")
# Longest class first: `UVP0` must not read as `UV` + `P0`, nor `VP0` as `V` + `P0`.
_SCRATCH_RE = re.compile(r"^(%s|%s)(\d+)$" % (_vsass_tab.VPRED_ALT,
                                              _vsass_tab.VREG_ALT))
_SCRATCH_R = _vsass_tab.R_CLASSES
_SCRATCH_UR = _vsass_tab.UR_CLASSES
_GROUP_TOKEN_RE = re.compile(r"(%s)(\d+)" % "|".join(
    sorted((n for n, s in _vsass_tab.CLASS_SIZE.items() if s > 1),
           key=lambda n: (-len(n), n))))
# Roots whose first operand is an address, not a destination, or an old value an atomic may discard into RZ.
_NO_DEST_ROOTS = ("ST", "RED", "ATOM", "CCTL")
_DESC_AUTO = "desc[AUTO]"
# Tokens a canonical spelling may insert (elided null operands); nothing else may differ.
_NULL_TERMS = frozenset({"PT", "UPT", "RZ", "URZ"})
_TOKEN_SPLIT_RE = re.compile(r"[\s,]+")


def _canonical_text(sass: Any) -> Optional[str]:
    if not isinstance(sass, str):
        return None
    t = sass.strip()
    while t.endswith(";"):
        t = t[:-1].rstrip()
    return t or None


def canonical_adoptable(request: str, canonical: str) -> bool:
    """True when ``canonical`` only inserts null operands (PT/UPT/RZ/URZ) into ``request``, in order."""
    req = [t for t in _TOKEN_SPLIT_RE.split(request.strip()) if t]
    can = [t for t in _TOKEN_SPLIT_RE.split(canonical.strip()) if t]
    if req == can:
        return False                      # nothing to adopt
    if not req or not can:
        return False
    j = 0
    inserted = 0
    for tok in can:
        if j < len(req) and tok == req[j]:
            j += 1
        elif tok in _NULL_TERMS:
            inserted += 1
        else:
            return False
    return j == len(req) and inserted > 0


def _unit_class(u: str) -> Optional[str]:
    if u == "RZ":
        return "R"
    if u == "URZ":
        return "UR"
    m = _UNIT_RE.match(u)
    return m.group(1) if m else None


@dataclass
class BlockRow:
    text: str                        # concrete SASS, physical registers only, no span, no ';'
    control: Optional[Dict[str, int]]  # pinned control (stall/yield/wr/rd/wait) or None = SCHED
    source_line: Optional[int]       # user line (None for synthesized prefix rows)
    note: Optional[str] = None       # "prefix copy", "desc materialize", ...
    source_text: Optional[str] = None  # the user's spelling when text is the assembler's canonical one
    # A raw word row (docs/INLINE_SASS_RAW.md): the word ships; ``text`` is its decode.
    word: Optional[int] = None
    stall_only: bool = False         # the span pins the stall and yield; the scheduler fills W, R and B
    sb_only: bool = False            # the span (S-) pins W, R and B; the scheduler fills the stall and yield


@dataclass
class BindResult:
    rows: List[BlockRow]
    mapping: Dict[str, str]          # $binder -> "R4" / "R4,R5"; vreg -> physical
    released: Dict[str, int]         # unit -> first row index (into rows) it is free from
    regcount_after: Optional[int]    # only when growth actually happened
    desc_ur: Optional[int]
    desc_materialized: bool
    pool_source: Dict[str, str]      # vreg -> "entry" | "released@<row>" | "grown"
    report: Dict[str, Any] = field(default_factory=dict)
    # binder -> the compiled-file line of its own marker rows (matcher.BoundVar.home_line), which tags
    # its replayed rows (patch._rows_of)
    binder_lines: Dict[str, int] = field(default_factory=dict)


def _v1_scratch_hint(token: str, why: str) -> str:
    m = _GROUP_TOKEN_RE.fullmatch(token)
    if not m or not why.endswith("never written in this block"):
        return ""
    cls, flat = m.group(1), int(m.group(2))
    size = _vsass_tab.CLASS_SIZE[cls]
    g = flat // size                       # the index the author wrote
    if flat % size or g == 0 or g >= _vsass_tab.NAMED_BASE:
        return ""                          # a member, QV0 or a name: no v1 habit
    return (f". Scratch syntax changed in this release: `{cls}{g}` is its "
            f"own {cls} group now; in the old numbering it was `{_vsass_tab.user_name(cls, g)}` "
            f"(member {g % size} of {cls}{g // size}). If this block was written for the old "
            f"numbering, write `{_vsass_tab.user_name(cls, g)}`; see help "
            "{topic: \"inline_sass\"}")


# the prefix a bind refusal starts with (bind.py:bind_instance's ``who``): it names the function, which is
# no scratch token even when its name reads like one (QV1)
_WHO_RE = re.compile(r"\S+ block \d+ instance \d+: ")


def _refuse(code: str, message: str, *, line: Optional[int] = None,
            shown: bool = False, **detail: Any) -> InlineSassError:
    """``shown=True``: the message is already in the author's spelling; showing it twice misreads it. Else the
    text after the ``who`` prefix is shown in the author's spelling."""
    if not shown:
        who = _WHO_RE.match(message)
        cut = who.end() if who else 0
        message = message[:cut] + _vsass_tab.show(message[cut:])
    return InlineSassError(code, message, line=line, detail=detail or None)


def _redge():
    from . import regflow_edge
    return regflow_edge


def _sass_rw():
    return _redge().stall_mods()["sass_rw"]


def _split_live(names: Sequence[str]) -> Tuple[Set[int], Set[int], Set[int], Set[int]]:
    r: Set[int] = set()
    ur: Set[int] = set()
    p: Set[int] = set()
    up: Set[int] = set()
    for n in names:
        m = _UNIT_RE.match(n)
        if m is None:
            continue
        {"R": r, "UR": ur, "P": p, "UP": up}[m.group(1)].add(int(m.group(2)))
    return r, ur, p, up


_GUESS_WHY = " (no rule: its R/W footprint would be a guess)"


def _classify_guarded(rw, code: str):
    """``rw.classify`` through widths.classify_fixed (INLINE_SASS_GROUPS.md §4 rule 5: an indexed-constant
    UR reads one register), or None for a ruleless root. GuessedRWError is matched by name because sass_rw
    loads through the _extern isolation."""
    from .widths import classify_fixed
    try:
        return classify_fixed(rw, code)
    except RuntimeError as e:
        if type(e).__name__ != "GuessedRWError":
            raise
        return None


def _pool_parsers(live_r: Set[int], live_ur: Set[int],
                  live_p: Set[int], live_up: Set[int]):
    """sass_rw footprints unioned with the region's live sets. An unknown opcode fails the whole allocation
    closed: a pool built on a guess could hand out a live register."""
    rw = _sass_rw()
    from .. import vsass as _vs
    memo: Dict[str, Tuple[Set[int], Set[int], Set[int], Set[int]]] = {}

    def foot(line: str):
        hit = memo.get(line)
        if hit is not None:
            return hit
        code = line.split("//")[0].strip()
        if not code:
            memo[line] = empty = (set(), set(), set(), set())
            return empty
        def used(ur: str, r: str):
            """(classification, the units it names): each scratch register probed as ``ur`` or ``r``."""
            # Predicates first: PT/UPT carry no digits, so the register pattern cannot re-match them.
            def probe(pred):
                return _vs.VREG_RE.sub(lambda m: ur if _vs.CLASS_FILE[m.group(1)] == "UR" else r,
                                       _vs.VPRED_RE.sub(pred, code))
            cls = _classify_guarded(rw, probe(lambda m: "UPT" if m.group(1) == "UVP" else "PT"))
            spare: Set[str] = set()
            if (cls is None or cls.unknown) and _vs.VPRED_RE.search(code):
                # a rule that takes only a real predicate (ELECT's Pd) refuses the PT sentinel: a spare
                # one answers it, and leaves the footprint, since no row of the block names that register yet
                cls = _classify_guarded(rw, probe(lambda m: "UP6" if m.group(1) == "UVP" else "P6"))
                spare = {"P6", "UP6"} - set(re.findall(r"\bU?P6\b", code))
            return cls, None if cls is None or cls.unknown else (cls.reads | cls.writes) - spare

        cls, units = used("URZ", "RZ")
        if units is None and _vs.VREG_RE.search(code) and re.match(r"(?:@\S+\s+)?UTC", code):
            # a UTC rule that takes only a numbered register (UTCHMMA's mask, UTCSHIFT's address) refuses
            # the zero register: probes 32 registers apart answer it, and a unit both name is the row's own,
            # since a scratch register's footprint (8 wide at most) moves with its probe. Other roots keep the
            # zero-register proof until their rows are tested.
            a, b = used("UR0", "R0")[1], used("UR32", "R128")[1]
            units = None if a is None or b is None else a & b
        if units is None:
            opc = code.split()[0] if code.split() else code
            raise _vs.VsassError(
                "cannot prove the free pool: sass_rw does not know "
                f"{opc!r}{_GUESS_WHY if cls is None else ''} — allocation refused (fail-closed)")
        memo[line] = out = _split_live(units)
        return out

    def parse(line: str):
        rs, urs, _ps, _ups = foot(line)
        return set(rs) | live_r, set(urs) | live_ur

    def parse_preds(line: str):
        _rs, _urs, ps, ups = foot(line)
        return set(ps) | live_p, set(ups) | live_up

    return parse, parse_preds, foot


def _sub_units(units: Tuple[str, ...], sub, ref_text: str, line: int,
               who: str) -> Tuple[str, Tuple[str, ...]]:
    """(rendered register, units the reference touches). Width-checked."""
    n = len(units)
    span = _vsass_tab.part_span(n, sub)
    if span is None:
        base = ref_text.lstrip("!").split(".")[0]
        base = base if base.startswith("$") else f"${base}"
        raise _refuse("width_mismatch",
                      _vsass_tab.no_part_message(ref_text, base, n, sub)[:-1] + f" (in {who.split(' block ')[0]}).",
                      line=line, shown=True, ref=ref_text, width=n * 32, sub=sub)
    return units[span[0]], units[span[0]:span[0] + span[1]]


def _ref_value(m: "re.Match", unit_map: Dict[str, Tuple[str, ...]], arrays, line: Optional[int]):
    """(owning binder, the value's units, its member suffix in normal_part form) of one ``_REF_RE`` match; an
    array reference names an element or a group (arrays.ref_units, docs/INLINE_SASS.md §26)."""
    idx = m.group("idx")
    return _arrays.ref_units(unit_map, arrays, m.group("name"), None if idx is None else int(idx, 0),
                             _vsass_tab.normal_part(m.group("sub")), m.group(0), line)


def _ref_base(m: "re.Match", arrays) -> str:
    """How a message names the value a reference reads: ``$x``, ``$v[3]``, or an array's group ``$v.q1``."""
    name = m.group("name")
    if not arrays or name not in arrays:
        return f"${name}"
    shown = m.group(0).lstrip("!")
    shown = shown if shown.startswith("$") else f"${shown}"
    return shown if m.group("idx") is None else shown.split(".")[0]


def _probe_row(row: ParsedRow, unit_map: Dict[str, Tuple[str, ...]], desc_text: Optional[str],
               arrays=None) -> Tuple[str, list]:
    """The row as authored with each binder reference and scratch token on its own virtual token, the shape
    the width model sizes, and one (probe, as written, base, registers, part, units, in address, file) per
    token, in row order. A predicate-file binder has one unit and no width to judge."""
    from .widths import PROBE_FIRST, scratch_probes, starts_address
    binders: list = []
    source = row.source_text if row.source_text is not None else row.text
    guard = re.match(r"\s*@\S*", source)
    guard_end = guard.end() if guard else 0

    def repl(m: "re.Match") -> str:
        kind, name = m.group("kind"), m.group("name")
        # `!VP0`, `!VPdone` and `!VP-tmp` negate a predicate (_REF_RE stops a name at its '-', so read the text).
        # As in syntax.parse_body, `!$VPtr` and an operand's `!VPtr` are the last use of a binder VPtr, an array's
        # included, where the name ends (`!VPtr[0]`, `!VPtr-0x10`); a guard's `@!VPtr` and an operand's `!VPtr-x`
        # stay predicates, and so does `!VP0` or `!$VP0`, as on main
        binder_end = kind == "!" and (m.group(0).startswith("!$") or (
            m.start() >= guard_end and syntax._PRED_LIKE_NAME_RE.fullmatch(name)
            and (name in unit_map or name in (arrays or {})) and _BINDER_END_RE.match(m.string, m.end("name"))))
        if kind == "!" and (syntax._RAW_PRED_RE.match(name) or syntax._VPRED_RE.fullmatch(name)
                            or (not binder_end and _NEG_VPRED_RE.match(m.string, m.start("name")))):
            return m.group(0)
        _owner, units, sub = _ref_value(m, unit_map, arrays, row.line)
        if not units[0].startswith(("R", "UR")):
            return units[0]
        tok = f"{'UV' if units[0].startswith('UR') else 'V'}{PROBE_FIRST + len(binders)}"
        binders.append((tok, m.group(0), _ref_base(m, arrays), len(units), sub, units,
                        starts_address(m), None))
        # a stand-in until the scratch tokens have their probes, because authored scratch numbers can be any
        return f"\0{len(binders) - 1}\0"

    text = syntax._REF_RE.sub(repl, source)
    text, scratch = scratch_probes(text)
    text = re.sub("\0(\\d+)\0", lambda m: binders[int(m.group(1))][0], text)
    probes = binders + [(tok, written, written.split(".")[0], _vsass_tab.CLASS_SIZE[cls], part, None, in_address,
                         _vsass_tab.CLASS_FILE[cls]) for tok, written, cls, part, in_address in scratch]
    if row.has_desc_auto and desc_text:
        text = text.replace(_DESC_AUTO, desc_text)
    if row.branch_target is not None and text.rstrip().endswith(row.branch_target):
        text = text.rstrip()[:-len(row.branch_target)] + "0x10"
    return text, sorted(probes, key=lambda p: text.find(p[0]))


def _check_operand_widths(body_rows: List[ParsedRow], unit_map: Dict[str, Tuple[str, ...]], widths,
                          desc_text: Optional[str], arch: str, who: str, arrays=None) -> None:
    """Every binder reference and scratch register is exactly as wide as the operand it sits in
    (docs/INLINE_SASS.md §3): a wider operand would read the next register, whatever it holds, and a narrower
    one half the value. Force lets a mismatch through, with a note per use, while the operand stays inside
    the value. Every bad reference is reported at once."""
    from .widths import (judge_part, kind_index, operand_want, scattered_message, scratch_taken,
                         unknown_width_message)
    schema_roots = kind_index(arch) or {}
    problems: List[Dict[str, Any]] = []
    for row in body_rows:
        if row.word is not None or row.opaque:
            continue
        text, probes = _probe_row(row, unit_map, desc_text, arrays)
        if not probes:
            continue
        try:
            model = widths(text)
        except _vsass_tab.VsassError as e:
            if getattr(e, "code", None) != "unknown_operand_width":
                raise
            model = {}
        taken = scratch_taken(p[1] for p in probes if p[5] is None)
        for tok, shown, base, n, part, units, in_address, scratch in probes:
            ow = model.get(tok)
            if ow is None:
                # no corpus row of sm_89, sm_100a or sm_120a gets here: an opcode the R/W model does not
                # know is refused before, by the free-register proof
                msg = unknown_width_message(shown, row.opcode, forceable=units is not None)
                if units is not None and force.allow("unknown_operand_width", f"line {row.line}: "
                                                     f"{msg[:msg.index(': use')]}, so force kept {base}'s registers "
                                                     "as written.", line=row.line):
                    continue
                raise _refuse("unknown_operand_width", msg, line=row.line, shown=True, ref=shown)
            span = _vsass_tab.part_span(n, part)
            want = operand_want(row.opcode, ow)
            got = units[span[0]:span[0] + want] if units is not None else ()
            whole = want > 1 and len(got) == want
            # the part a refusal would offer sits here, and force may still take a run that starts elsewhere
            align = 1 << (want - 1).bit_length()
            start = span[0] // align * align if units is not None else 0
            offer = units[start:start + want] if units is not None else ()
            # an in binder's pair or quad is aligned (its shared-memory store names it); an out's parts follow
            # ptxas's copies (region._follow_chain) and may sit apart, as may a 256-bit binder's two quads
            if (want > 1 and len(offer) == want and not _is_aligned_run(offer)
                    and (start == span[0] or not force.on_here())):
                problems.append({"line": row.line, "ref": shown, "opcode": row.opcode, "bits": span[1] * 32,
                                 "operand_bits": want * 32,
                                 "message": scattered_message(shown if start == span[0] else base, offer, row.opcode,
                                                              ow.access, "UR" if offer[0].startswith("UR") else "R",
                                                              taken)})
                continue
            msg = judge_part(shown, base, n, part, row.opcode, ow, scratch=scratch, in_address=in_address,
                             schema_roots=schema_roots, forcing=force.on_here(), taken=taken,
                             aligned=_is_aligned_run(got) if whole else None,
                             allow=lambda note: force.allow("width_mismatch", f"line {row.line}: {note}", line=row.line))
            if msg:
                problems.append({"line": row.line, "ref": shown, "opcode": row.opcode, "bits": span[1] * 32,
                                 "operand_bits": want * 32, "message": msg})
    if problems:
        # one row naming a register twice is one thing to fix
        seen: Dict[Any, Dict[str, Any]] = {}
        for p in problems:
            seen.setdefault((p["line"], p["ref"]), p)
        problems = list(seen.values())
        first = problems[0]
        text = " ".join((p["message"] if p["line"] == first["line"] else f"Line {p['line']}: {p['message']}")
                        for p in problems)
        raise _refuse("width_mismatch", text, line=first["line"], shown=True, ref=first["ref"], opcode=first["opcode"],
                      width=first["bits"], operand_width=first["operand_bits"], problems=problems)


def _is_aligned_run(units: Tuple[str, ...]) -> bool:
    """A register group the hardware can name by its first: all a zero register, or consecutive registers of
    one file from a base their count's power of two divides."""
    if all(u in ("RZ", "URZ") for u in units):
        return True
    parsed = [_UNIT_RE.match(u) for u in units]
    if not all(parsed) or len({m.group(1) for m in parsed}) != 1:
        return False
    nums = [int(m.group(2)) for m in parsed]
    return nums == list(range(nums[0], nums[0] + len(nums))) and nums[0] % (1 << (len(nums) - 1).bit_length()) == 0


def _render_row(row: ParsedRow, unit_map: Dict[str, Tuple[str, ...]],
                who: str,
                on_ref=None, arrays=None) -> str:
    """Substitute every ``$``/``!`` reference; ``on_ref(kind, name, units_touched)`` observes each, ``name``
    being the binder that owns them (an array's element or group, ``v[3]``, ``v.q1``). ``arrays``: the
    instance's array shapes (matcher.Instance.arrays)."""
    def repl(m: "re.Match") -> str:
        kind, name = m.group("kind"), m.group("name")
        if kind == "!" and (syntax._RAW_PRED_RE.match(name)
                            or syntax._VPRED_RE.fullmatch(name)):
            return m.group(0)          # predicate negation, not a binder
        owner, units, sub_v = _ref_value(m, unit_map, arrays, row.line)
        reg, touched = _sub_units(units, sub_v, m.group(0), row.line, who)
        if on_ref is not None:
            on_ref(kind, owner, touched)
        return reg
    return syntax._REF_RE.sub(repl, row.text)


def _signed_hex(v: int) -> str:
    return f"-0x{-v:x}" if v < 0 else f"0x{v:x}"


def _apply_vreg_mapping(text: str, mapping: Dict[str, str]) -> str:
    from .. import vsass as _vs
    text = _vs.VPRED_RE.sub(lambda m: mapping.get(m.group(0), m.group(0)), text)
    return _vs.VREG_RE.sub(lambda m: mapping.get(_vs.canonical_token(m.group(0)), m.group(0)), text)


# Predicate-bank movers whose mask-selected predicates sass_rw omits (D23): a raw one must clobber the bank.
_BANK_MOVERS = {"P2R": "P", "R2P": "P", "UP2UR": "UP", "UR2UP": "UP"}


def _classify_row(text: str, who: str, line: Optional[int]):
    cls = _classify_guarded(_sass_rw(), text)
    if cls is None or cls.unknown:
        raise _refuse(
            "vsass",
            f"{who}: sass_rw does not know "
            f"{text.split()[0]!r}{_GUESS_WHY if cls is None else ''} on the concrete row; the "
            "static checks cannot run (fail-closed). The fix: use an opcode the R/W model knows",
            line=line, text=text)
    return cls


_IDX_RE = {"R": _R_IDX_RE, "UR": _UR_IDX_RE, "P": _P_IDX_RE, "UP": _UP_IDX_RE}


def _touched_idx(text: str, cls, kind: str) -> Set[int]:
    """Indices of class ``kind`` the row names or sass_rw says it touches; a wide operand reaches past the
    name (``DADD R4, R0, R0`` touches R0:R1 and R4:R5)."""
    out = {int(x) for x in _IDX_RE[kind].findall(text)}
    for n in set(cls.reads) | set(cls.writes):
        m = _UNIT_RE.match(n)
        if m is not None and m.group(1) == kind:
            out.add(int(m.group(2)))
    return out
