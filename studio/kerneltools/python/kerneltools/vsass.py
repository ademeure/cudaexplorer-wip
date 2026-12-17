"""vsass: virtual registers and dynamic register variables for SASS text (studio/kernelscope/docs/VSASS.md).

A pure text->text preprocessor. This module owns the syntax (register classes, the
directive and token patterns, comment masking, the scratch spelling), operand widths and
``allocate``, which maps virtual registers and predicates to physical ones, one physical
register per vreg name for the whole kernel. vsass_expand.py runs the directives, {expr}
interpolation, .repeat, update blocks and .vreg aliases first; vsass_precise.py places vregs
by real liveness instead. The concrete text feeds the oracle-gated textedit/patch path
unchanged. Errors carry the 1-based input line because the main consumer is an agent
editing a file."""
from __future__ import annotations

import functools
import itertools
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Callable, Collection, Dict, Iterable, Iterator, List, Optional, Sequence, Set, Tuple

from rsi_core.arches import ur_max_index


__all__ = [
    "VsassError", "allocate", "parse_registers", "parse_predicates",
    "VREG_RE", "VPRED_RE", "has_vsass_syntax", "named_spans", "BANK_MODEL",
    "ScratchPool", "VREG_ALIASES", "VREG_CLASSES", "VPRED_CLASSES", "CLASS_FILE",
    "CLASS_SIZE", "R_CLASSES", "UR_CLASSES", "OperandWidth",
    "WIDTH_CODES", "VREG_ALT", "VPRED_ALT", "TOKEN_START", "SCRATCH_SYNTAX",
    "canonical_token", "scratch_to_flat", "show", "user_name", "operand_widths", "reserved_r",
    "lowest_count", "count_after", "NAMED_BASE", "REG_NAME", "name_number", "number_name",
]


class VsassError(ValueError):
    """A vsass input error. ``line`` is the 1-based line in the original edited text;
    ``code`` names the rule for refusals a caller routes by name, else None. A dry pool's
    ``detail`` holds its counts (``_Placer._dry``)."""

    def __init__(self, msg: str, line: Optional[int] = None, code: Optional[str] = None,
                 *, row: Optional[int] = None, detail: Optional[Dict[str, object]] = None):
        self.line = line
        self.code = code
        self.row = row  # The zero-based instruction row, before a caller maps it to source.
        self.detail = dict(detail or {})
        super().__init__(msg if line is None else f"line {line}: {msg}")


# The virtual register classes (studio/kernelscope/docs/INLINE_SASS_GROUPS.md §3): one table of (name, file,
# group size) every Python class list derives from; tests/test_vsass_classes.py holds the
# JavaScript copies to it. A group class names an aligned run of ``size`` registers.
VREG_CLASSES: Tuple[Tuple[str, str, int], ...] = (
    ("V", "R", 1), ("E", "R", 1), ("O", "R", 1),
    ("D", "R", 2), ("Q", "R", 4), ("X", "R", 8),
    ("UV", "UR", 1), ("UD", "UR", 2), ("UQ", "UR", 4), ("UX", "UR", 8),
)
TOKEN_START = r"(?<![\w$.])"
VPRED_CLASSES: Tuple[str, ...] = ("VP", "UVP")
VREG_ALIASES = {"EV": "E", "OV": "O", "DV": "D", "QV": "Q", "XV": "X",
                "UDV": "UD", "UQV": "UQ", "UXV": "UX"}
CLASS_FILE: Dict[str, str] = {n: f for n, f, _s in VREG_CLASSES}
CLASS_SIZE: Dict[str, int] = {n: s for n, _f, s in VREG_CLASSES}
CLASS_FILE.update({old: CLASS_FILE[new] for old, new in VREG_ALIASES.items()})
CLASS_SIZE.update({old: CLASS_SIZE[new] for old, new in VREG_ALIASES.items()})
R_CLASSES: Tuple[str, ...] = tuple(n for n, f, _s in VREG_CLASSES if f == "R")
UR_CLASSES: Tuple[str, ...] = tuple(n for n, f, _s in VREG_CLASSES if f == "UR")
_PARITY: Dict[str, int] = {"E": 0, "O": 1}
WIDTH_CODES = ("register_file_mismatch", "group_too_narrow",
               "group_misaligned", "unknown_operand_width")


def _alt(names) -> str:
    """A regex alternation, longest name first, so a backtracking match keeps the whole
    name (UVP before UV)."""
    return "|".join(re.escape(n) for n in sorted(names, key=lambda n: (-len(n), n)))


def fitting_class(file: str, width: int) -> Optional[str]:
    """The smallest non-parity class of ``file`` whose group holds ``width``, or None."""
    fits = [(s, n) for n, f, s in VREG_CLASSES
            if f == file and s >= width and n not in _PARITY]
    return min(fits)[1] if fits else None


# Named registers (studio/kernelscope/docs/VSASS.md "Names"): a class, then a name whose first character is a lowercase letter, '_'
# or '-' and whose others are letters, digits, '_' or '-': `D_address`, `V-tmp`, `Qe4m3`. A first character that is an
# uppercase letter or a digit makes no name, so `VP0` stays a predicate and `QNAN` an immediate, and a '-' before a digit
# ends a name, so `[D_addr-0x10]` keeps its offset. scratch_to_flat gives each name the number NAMED_BASE + the name
# read as a bijective base-64 numeral, so all that follows it, the allocator included, works on numbers as before, and
# user_name and show spell the name back. A written number is refused from NAMED_BASE up, so a name never meets a
# numbered register.
NAME_CHARS = "-0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ_abcdefghijklmnopqrstuvwxyz"
NAMED_BASE = 1 << 63
_NAME_DIGIT = {ch: i + 1 for i, ch in enumerate(NAME_CHARS)}
_NAME_CHAR = r"(?:[A-Za-z0-9_]|-(?![0-9]))"
REG_NAME = r"(?:[a-z_]|-(?![0-9]))%s*(?!%s)" % (_NAME_CHAR, _NAME_CHAR)
#: a name never follows these: '#' starts a plan define, '`' and '(' a label or a symbol; '!' before a register class
#: (not a predicate's) is a binder's last use
_NOT_BEFORE_NAME = "#`("


def name_number(name: str) -> int:
    """The number that stands for register name ``name``."""
    n = 0
    for ch in name:
        n = n * 64 + _NAME_DIGIT[ch]
    return NAMED_BASE + n


def number_name(n: int) -> str:
    """The register name that number ``n`` (at least NAMED_BASE) stands for."""
    n -= NAMED_BASE
    out = []
    while n:
        digit = n % 64 or 64
        out.append(NAME_CHARS[digit - 1])
        n = (n - digit) // 64
    return "".join(reversed(out))


def written_number(n: int, tok: str, line: Optional[int] = None) -> int:
    """``n``, the number ``tok`` gives its register (a group's, not a member's), refused from NAMED_BASE up, where the
    numbers of named registers lie."""
    if n >= NAMED_BASE:
        raise VsassError(f"{tok}: a virtual register's number must be below {NAMED_BASE} (2**63). "
                         "Write a smaller number, or a name such as V_tmp.", line)
    return n


SET_RE =re.compile(r"^\s*\.set\s+([A-Za-z_]\w*)\s*=\s*(.+?)\s*$")
# in-file allocator options: the file is the state; explicit API opts still win
PRESSURE_RE = re.compile(r"^\s*\.pressure\s+(strict|grow|fail|rename)\s*$", re.M)
PRECISE_RE = re.compile(r"^\s*\.precise\s+(on|off)\s*$", re.M)
REPEAT_RE = re.compile(r"^\s*\.repeat\s+(.+?)(?:\s+as\s+([A-Za-z_]\w*))?\s*$")
ENDREPEAT_RE = re.compile(r"^\s*\.endrepeat\s*$")
# named vregs: '.vreg acc V' auto-numbers, '.vreg lo, hi = D4' binds explicit ids. Names
# are lowercase-initial, so they never collide with SASS tokens or the R{a} sugar.
VREG_DECL_HEAD = re.compile(r"^\s*\.vreg\b")
_DIRECTIVE_LINE_RE = re.compile(r"^\s*\.(?:set|repeat|endrepeat|pressure|precise)\b")
_DECL_CLASSES = _alt(list(CLASS_FILE) + list(VPRED_CLASSES))
VREG_DECL_RE = re.compile(
    r"^\s*\.vreg\s+([a-z_]\w*(?:\s*,\s*[a-z_]\w*)*)\s+"
    r"(?:(%s)(?!\w)|=\s*(%s)(\d+|%s)(?:\.([xyzw0-9]))?)\s*$"
    % (_DECL_CLASSES, _DECL_CLASSES, REG_NAME))
# {expr} interpolation on any class prefix, longest first so 'VP{i}' never reads V + P{i}
INTERP_RE = re.compile(
    TOKEN_START + r"(%s)\{([^{}]+)\}"
    % _alt(list(CLASS_FILE) + list(VPRED_CLASSES) + ["UR", "UP", "R", "P"]))
# bare single-lowercase-letter sugar: Ra == R{a} (nvdisasm only emits digits or Z after R)
BARE_RE = re.compile(r"\bR([a-z])\b")
# trailing post-instruction update block: `… ; { a = (a+1)%4; b++ }`
UPDATE_RE = re.compile(r";\s*\{(?P<body>[^{}]*)\}\s*$")
# segments alias substitution never touches: block comments and quoted strings
PROTECTED_RE = re.compile(r"/\*.*?\*/|/\*.*$|\"[^\"\n]*\"|\"[^\"\n]*$")


def mask_block_comments(src: List[str]):
    """Per source line, the ``/* … */`` spans and a copy with them blanked to spaces (same
    offsets). Block comments carry across lines; a ``/*`` inside ``//`` or a string opens
    nothing. Returns ``(masked_lines, spans_per_line)``."""
    masked, spans = [], []
    in_block = False
    # outside a block, strings and line comments consume markers; inside, only */ counts
    opener = re.compile(r'//|"[^"]*(?:"|$)|/\*')
    for ln in src:
        if not in_block and "/*" not in ln:
            masked.append(ln)
            spans.append([])
            continue
        here = [(0, 0)] if in_block and not ln else []
        pos = 0
        while pos < len(ln):
            if in_block:
                start = pos
            else:
                match = opener.search(ln, pos)
                if match is None or match.group() == "//":
                    break
                if match.group() != "/*":
                    pos = match.end()
                    continue
                start = match.start()
                pos = match.end()
            close = ln.find("*/", pos)
            in_block = close < 0
            pos = len(ln) if in_block else close + 2
            here.append((start, pos))
        code = list(ln)
        for start, end in here:
            code[start:end] = " " * (end - start)
        masked.append("".join(code))
        spans.append(here)
    return masked, spans


# the class-name alternations every token pattern is built from
VREG_ALT = _alt(CLASS_FILE)
VPRED_ALT = _alt(VPRED_CLASSES)
VREG_RE = re.compile(TOKEN_START + r"(%s)(\d+)\b" % VREG_ALT)
# virtual predicates share none of the register machinery and mask to PT/UPT, not RZ/URZ
VPRED_RE = re.compile(TOKEN_START + r"(%s)(\d+)\b" % VPRED_ALT)


def canonical_token(token: str) -> str:
    """The shared namespace key for either spelling of a register token."""
    return VREG_RE.sub(lambda m: VREG_ALIASES.get(m.group(1), m.group(1)) + m.group(2), token)


# Scratch syntax v2: `Q1` is the second quad, `Q1.y` its second register. Everything below
# works on flat v1 member tokens (`Q5` is member 5); ``scratch_to_flat`` translates once where
# text enters (never on its own output) and ``show`` turns tokens back for messages.
SCRATCH_SYNTAX = 2
#: member letters, by member index (units 0-3 only; an octet's 4-7 are digits)
MEMBER_LETTERS = "xyzw"


def _token_patterns(name: str) -> Tuple[str, str]:
    """The pattern of a scratch token, numbered, interpolated or named, with an optional member suffix (`.x`-like or
    one digit: `.64` is a width, never a member), and of a virtual predicate, where ``name`` is a name's pattern."""
    vreg = (TOKEN_START + r"(%s)(?:(\d+)\b|\{(?P<expr>[^{}]+)\}|(?P<name>%s))"
            r"(?:\.(?P<sfx>[xyzw]\w*|[dq]\w*|lo\w*|hi\w*|[DQ][0-9xyzw]\b|LO\b|HI\b|\d(?!\w)))?" % (VREG_ALT, name))
    return vreg, TOKEN_START + r"(?P<pcls>%s)(?:(?P<pnum>\d+)\b|(?P<pname>%s))" % (VPRED_ALT, name)


USER_VREG_RE = re.compile(_token_patterns(REG_NAME)[0])
# what scratch_to_flat reads: a scratch token, or a virtual predicate, numbered or named
_SCRATCH_RE = re.compile("|".join(_token_patterns(REG_NAME)))
# main's reading, numbers only: the same tokens, with a name pattern that never matches
_NUMBERED_RE = re.compile("|".join(_token_patterns("(?!)")))
# rows where a name means something else: a `.`-directive or a label of a SASS listing, a text edit's `#` comment
# line (`# qrc-source-kernel Dot`), and a vsass {expr} or update block
_NO_NAME_LINE_RE = re.compile(r"^\s*(?:\.|#|[^\s:]+:)")
_EXPR_SPAN_RE = re.compile(INTERP_RE.pattern + "|" + UPDATE_RE.pattern)
#: a line break other than \n or \r\n (a form feed, a vertical tab, \x1c to \x1e, \x85, U+2028, U+2029 or a lone \r):
#: sassedit's reader (str.splitlines) ends a line there and scratch_to_flat and check_scratch_text do not, so in a text
#: that holds one no row reads a name as a register, and its numbered tokens read as on main (a `.vreg` line may still
#: bind an alias to a named register, a line main refuses)
_ODD_BREAK_RE = re.compile(r"[\x0b\x0c\x1c-\x1e\x85\u2028\u2029]|\r(?!\n)")


#: a cheap test before a line-by-line search for names: a class that starts a token, then what starts a name (a
#: mangled name such as _Z6kernelPfS_ has no token start before its P)
_NAME_HINT_RE = re.compile(TOKEN_START + r"(?:%s|%s)(?:[a-z_]|-(?![0-9]))" % (VREG_ALT, VPRED_ALT))
#: cheaper per line, and wider: the last letter of a class, then what starts a name. Every name holds one, so a line
#: without one holds no name and takes the numbers-only path it took before names (a program without names must not
#: pay for them)
_NAME_PAIR_RE = re.compile(r"[%s](?:[a-z_]|-(?![0-9]))"
                           % "".join(sorted({c[-1] for c in (*CLASS_FILE, *VPRED_CLASSES)})))


def name_blocked(m: "re.Match") -> bool:
    """Whether the name that ``m`` matched stands where a name means something else (``_NOT_BEFORE_NAME``)."""
    before = m.string[m.start() - 1:m.start()]
    return before != "" and (before in _NOT_BEFORE_NAME or (before == "!" and m.groupdict().get("pcls") is None))


#: a label as a text edit writes one (sassedit's LABEL_RE), and a line that defines one, maybe after an origin tag
_LABEL_WORD_RE = re.compile(r"[A-Za-z_.$][\w.$]*")
_LABEL_LINE_RE = re.compile(r"^\s*(?:\[[^\]]*\]\s*)?(%s):" % _LABEL_WORD_RE.pattern)


def text_labels(codes: Iterable[str]) -> Set[str]:
    """The labels that these lines of code define. A label's name stays a label wherever the text writes it, so
    `BRA Done` keeps branching to `Done:`. The readers pass the lines as written too: a `/*` in a text edit's `#`
    line (`# copied from kernels/*/dot.hsass`) blanks every later line in the code copy, while sassedit still reads
    the label lines there."""
    return {m.group(1) for code in codes if (m := _LABEL_LINE_RE.match(code))}


#: where an Inline SASS binder's name ends after its `!` (lineinfo_split.inline_sass.bind_core ends it the same way):
#: `!VPtr` and `!VPtr-0x10` are binder VPtr's last use, while `!VPtr-x` negates the named predicate VPtr-x
_BINDER_END_RE = re.compile(r"(?!\w|-(?![0-9]))")


def _register_names(code: str, labels: Collection[str] = (), binders: Collection[str] = (), *,
                    row_part: bool = False, line: str = "") -> Callable[["re.Match"], bool]:
    """For one line's code, whether a name that ``_SCRATCH_RE`` matched there is a register. It is not on a
    `.`-directive or label line of a SASS listing or a text edit's `#` comment line, inside a vsass {expr} or update
    block (a variable there), the start of one of the text's ``labels`` (`Done` in `BRA Done.next`), after `!` the
    whole name of one of ``binders`` (an Inline SASS binder named like a predicate: `!VPtr` is its last use), or
    where ``name_blocked`` says. ``row_part``: ``code`` is an Inline SASS row's guard or operands, not a line, so a
    leading `#` there is a plan define (`FADD #K, V_cnt, R1`), not a comment. ``line``: the line as written, whose
    `#` the block-comment mask may have blanked in ``code`` (`# /*` and then `# */ Dot`)."""
    if (_NO_NAME_LINE_RE.match(code) or line.lstrip().startswith("#")) \
            and not (row_part and code.lstrip().startswith("#")):
        return lambda m: False
    spans = [s.span() for s in _EXPR_SPAN_RE.finditer(code)] if "{" in code else []

    def is_register(m: "re.Match") -> bool:
        if name_blocked(m) or any(lo <= m.start() < hi for lo, hi in spans):
            return False
        if binders and code[m.start() - 1:m.start()] == "!" and any(
                code.startswith(b, m.start()) and _BINDER_END_RE.match(code, m.start() + len(b)) for b in binders):
            return False
        word = _LABEL_WORD_RE.match(code, m.start()).group(0) if labels else ""
        return not (word in labels and len(word) >= len(m.group(0)))
    return is_register


PART_RE = re.compile(r"[xyzw0-7]|d[0-3xyzw]|q[01]|lo|hi")


def normal_part(sub: Optional[str]):
    """A written part modifier in its one form: a 32-bit part's number, "d0".."d3", "q0", "q1", "lo", "hi"."""
    if sub is None:
        return None
    if sub.isdigit():
        return int(sub)
    if sub in MEMBER_LETTERS:
        return MEMBER_LETTERS.index(sub)
    if sub[0] == "d" and sub[1] in MEMBER_LETTERS:
        return f"d{MEMBER_LETTERS.index(sub[1])}"
    return sub


def part_span(n: int, part) -> Optional[Tuple[int, int]]:
    """(first register, register count) of a normal_part of an ``n``-register value, or None when it has no
    such part. A .d or .q part is smaller than its value, because the whole is written bare."""
    if part is None:
        return 0, n
    if isinstance(part, int):
        return (part, 1) if part < n else None
    if part in ("lo", "hi"):
        if n < 2 or n % 2:
            return None
        return (0 if part == "lo" else n // 2), n // 2
    size = 2 if part[0] == "d" else 4
    first = int(part[1]) * size
    return (first, size) if n > size and first + size <= n else None


def _part_name(base: str, n: int, size: int, k: int) -> str:
    """Part ``k`` (``size`` registers each) of ``base``, an ``n``-register value: a 32-bit part of a value of up to
    four parts by its letter (``.x``), of a wider one by its digit; a 64- or 128-bit part as ``.d<k>``, ``.q<k>``."""
    if size == 1:
        return f"{base}.{MEMBER_LETTERS[k]}" if n <= 4 else f"{base}.{k}"
    return f"{base}.{'d' if size == 2 else 'q'}{k}"


def part_names(base: str, n: int, size: int, ks: List[int], *, choice: bool = True) -> str:
    """How a message names parts ``ks`` of ``base``: a 32-bit part of a value of up to four parts by
    its letter with its digit beside it (``D0.x or D0.0``), of a wider value by its digit (``$w.0 to $w.7``).
    ``choice`` words them as things to write ("one of .. to .."), else as a list ("and", "to"). The two parts
    of a two-part value are its halves."""
    lettered = size == 1 and n <= 4
    name = lambda k: _part_name(base, n, size, k)
    if len(ks) == 1:
        return f"{name(ks[0])} or {base}.{ks[0]}" if lettered else name(ks[0])
    if len(ks) == 2 and n == 2 * size:
        if not choice:
            return f"{name(0)} and {name(1)}" + (", also written .0 and .1" if lettered else "")
        if lettered:
            return f"{name(0)} or {base}.0 (low half), or {name(1)} or {base}.1 (high half)"
        return f"{name(0)} (low half) or {name(1)} (high half)"
    span = f"{name(ks[0])} to {name(ks[-1])}"
    if not lettered:
        return f"one of {span}" if choice else span
    return f"one of {span} (.{ks[0]} to .{ks[-1]})" if choice else f"{span}, also written .{ks[0]} to .{ks[-1]}"


def no_part_message(shown: str, base: str, n: int, part) -> str:
    """Why ``shown`` names no part of ``base`` (``n`` registers), and what to write. A value is 1, 2, 4 or 8
    registers: a binder is 4, 8, 16 or 32 bytes, and so is a scratch class."""
    bits = n * 32
    if isinstance(part, int):
        if n == 1:
            return f"{shown}: {base} is only 32 bits: write {base}."
        return f"{shown}: {base} is only {bits} bits, so its 32-bit parts are " \
               f"{part_names(base, n, 1, list(range(n)), choice=False)}."
    if part in ("lo", "hi"):
        return f"{shown}: {base} is only {bits} bits, so it has no halves: write {base}."
    size = 2 if part[0] == "d" else 4
    if n <= size:
        return f"{shown}: {base} is only {bits} bits: write {base}."
    return f"{shown}: {base} is only {bits} bits, so its {size * 32}-bit parts are " \
           f"{part_names(base, n, size, list(range(n // size)), choice=False)}."


def member_index(cls: str, sfx: str, tok: str) -> int:
    """The member index a suffix names on a group class, or the refusal."""
    size = CLASS_SIZE[cls]
    base = tok.split(".")[0]
    if size == 1:
        low = sfx.lower()
        part = normal_part(low) if PART_RE.fullmatch(low) else 0
        raise VsassError(no_part_message(tok, base, 1, part), code="scratch_unit_access")
    if not PART_RE.fullmatch(sfx):
        low = sfx.lower()
        if not PART_RE.fullmatch(low):
            raise VsassError(f"{tok}: {base} has no part .{sfx}, and its 32-bit parts are "
                             f"{part_names(base, size, 1, list(range(size)), choice=False)}.",
                             code="scratch_unit_access")
        if part_span(size, normal_part(low)) is None:
            raise VsassError(no_part_message(tok, base, size, normal_part(low)), code="scratch_unit_access")
        raise VsassError(f"{tok}: part modifiers are lowercase: write {base}.{low}.", code="scratch_unit_access")
    part = normal_part(sfx)
    span = part_span(size, part)
    if span is None:
        raise VsassError(no_part_message(tok, base, size, part), code="scratch_unit_access")
    return span[0]


def user_name(cls: str, flat: int) -> str:
    """The v2 spelling of flat member ``flat`` of ``cls``, by its name for a named register."""
    g, k = divmod(flat, CLASS_SIZE[cls])
    base = f"{cls}{number_name(g)}" if g >= NAMED_BASE else f"{cls}{g}"
    if k == 0:
        return base
    return f"{base}.{MEMBER_LETTERS[k] if k < 4 else k}"


def _shown_pred(m: "re.Match") -> str:
    n = int(m.group(2))
    return f"{m.group(1)}{number_name(n)}" if n >= NAMED_BASE else m.group(0)


def show(text: str) -> str:
    """Flat tokens in ``text`` as the author spells them, names included."""
    return VPRED_RE.sub(_shown_pred, VREG_RE.sub(lambda m: user_name(m.group(1), int(m.group(2))), text))


_FLAT_TOKEN_RE = re.compile(VREG_RE.pattern + "|" + VPRED_RE.pattern)


def show_code(line: str, masked: Optional[str] = None) -> str:
    """``show`` of one flat line's code only: its comments and strings were never flattened, so they keep their
    text (`// D1` stays D1). ``masked``: the line with its text's block comments blanked (mask_block_comments),
    for a line that a comment opened on an earlier line covers."""
    if masked is None:
        masked = mask_block_comments([line])[0][0]
    return splice(line, code_only(masked), _FLAT_TOKEN_RE, lambda m: show(m.group(0)))


def _flat_token(m: "re.Match") -> str:
    if m.group("pcls") is not None:         # a virtual predicate has no parts: only a name changes
        name = m.group("pname")
        if name is None:
            written_number(int(m.group("pnum")), m.group(0))
            return m.group(0)
        return f"{m.group('pcls')}{name_number(name)}"
    written, sfx, expr, name = m.group(1), m.group("sfx"), m.group("expr"), m.group("name")
    cls = VREG_ALIASES.get(written, written)
    size = CLASS_SIZE[cls]
    k = 0 if sfx is None else member_index(cls, sfx, m.group(0))
    if expr is not None:                    # Q{i}.y -> Q{(i)*4+1}
        return f"{written}{{({expr})*{size}+{k}}}" if size > 1 else f"{written}{{{expr}}}"
    group = name_number(name) if name is not None else written_number(int(m.group(2)), m.group(0))
    return f"{written}{group * size + k}"


def _scratch_tokens(code: str, is_register: Callable[["re.Match"], bool]) -> List["re.Match"]:
    """A line's scratch tokens, left to right: each name that is a register there (``is_register``), and each token
    main reads (``_NUMBERED_RE``) outside those names. Two rules keep a text main builds as main reads it: a word that
    is a label in the text is never a register, and inside a comment main's reading of numbered tokens stands. So a
    name-shaped word that is no register stays as written, and the numbered tokens in it still read (`D1` in a `#`
    line's `/runs/Opt-D1`)."""
    names = [m for m in _SCRATCH_RE.finditer(code) if (m.group("name") or m.group("pname")) and is_register(m)]
    numbered = list(_NUMBERED_RE.finditer(code))
    if not names:
        return numbered
    numbered = [m for m in numbered if not any(n.start() < m.end() and m.start() < n.end() for n in names)]
    return sorted(names + numbered, key=lambda m: m.start())


def _scratch_line(ln: str, code: str, labels: Collection[str], binders: Collection[str] = (),
                  row_part: bool = False) -> str:
    """One line from v2 spelling to flat member tokens: main's reading, where a name that is a register becomes its
    number (``_scratch_tokens``)."""
    is_register = _register_names(code, labels, binders, row_part=row_part, line=ln)
    return _stitch(ln, _scratch_tokens(code, is_register), _flat_token)


def scratch_to_flat(text: str, first_line: int = 1, *, binders: Collection[str] = (),
                    row_part: bool = False) -> str:
    """v2 spelling -> flat member tokens in the code of every line (comments, strings and
    directive lines untouched); a name becomes its number. ``Q{i}.y`` becomes ``Q{(i)*4+1}``.
    An out-of-range or misplaced member suffix is refused (``scratch_unit_access``) with its line.
    ``binders``: Inline SASS binders named like a predicate, whose `!VPtr` stays their last use. ``row_part``:
    ``text`` is an Inline SASS row's guard or operands, where a leading `#NAME` is a define, not a comment line.
    A text that holds a line break other than a newline or CRLF reads no names (``_ODD_BREAK_RE``)."""
    lines = text.split("\n")
    codes = [code_only(mln) for mln in mask_block_comments(lines)[0]]
    names = _ODD_BREAK_RE.search(text) is None
    labels = None           # the text's labels, read once a line may hold a name
    out = []
    for no, (ln, code) in enumerate(zip(lines, codes), first_line):
        if VREG_DECL_HEAD.match(code) or _DIRECTIVE_LINE_RE.match(code):
            out.append(ln)          # a variable named Q1 is not a register
            continue
        try:
            if not names or _NAME_PAIR_RE.search(code) is None:
                out.append(splice(ln, code, _NUMBERED_RE, _flat_token))     # no name is read here: main's reading
                continue
            if labels is None:
                labels = text_labels(codes + lines)
            out.append(_scratch_line(ln, code, labels, binders, row_part))
        except VsassError as e:
            raise VsassError(e.args[0], no, e.code) from None
    return "\n".join(out)


def code_only(masked: str) -> str:
    """A block-comment-masked line's code: strings blanked to spaces (same offsets), the
    ``//`` comment cut."""
    return PROTECTED_RE.sub(lambda pm: " " * len(pm.group(0)), masked.partition("//")[0])


def splice(line: str, code: str, pattern: "re.Pattern", repl: Callable) -> str:
    """``line`` with each match of ``pattern`` in ``code`` (its same-offset code copy, see
    :func:`code_only`) replaced by ``repl(match)``."""
    return _stitch(line, pattern.finditer(code), repl)


def _stitch(line: str, matches: Iterable["re.Match"], repl: Callable) -> str:
    """``line`` with each of ``matches``, left to right in its same-offset code copy, replaced by ``repl(match)``."""
    parts, last = [], 0
    for m in matches:
        parts += [line[last:m.start()], repl(m)]
        last = m.end()
    return "".join(parts) + line[last:]


PHYS_R_RE = re.compile(r"\bR(\d+)\b")
PHYS_UR_RE = re.compile(r"\bUR(\d+)\b")
_PHYS_P_RE = re.compile(r"\bP(\d+)\b")
_PHYS_UP_RE = re.compile(r"\bUP(\d+)\b")


# Widths are per operand role (studio/kernelscope/docs/VSASS.md "Widths"), because ``LDG.E.128 Q0, [D2]``
# writes a quad through a pair. ``.256`` lists two quad tokens.
_WIDTH_BY_NUM = {8: 1, 16: 1, 32: 1, 64: 2, 96: 3, 128: 4, 256: 4}
# a bare-number modifier (".U8", ".64", ".16816"); an unknown one fails the row closed
_NUM_MOD_RE = re.compile(r"^[USF]?(\d+)$")
_PACKED_MOD_W = {"F32x2": 2, "F16x8": 4, "BF16x8": 4}
# roots whose data operands are 64-bit with no suffix to say so; an odd CLMAD register
# faults 715 on sm_120a
_W64_ROOT_RE = re.compile(
    r"\bIMAD\.WIDE\b|\b(?:DADD|DMUL|DFMA|DSETP|MUFU\.RCP64H|F2F\.F64|"
    r"I2F\.F64|CLMAD)\b")
# origin token ([0x40] / [NEW]) plus an optional control span: neither is SASS
_ORIGIN_RE = re.compile(r"^\s*\[(?:NEW|new|0x[0-9A-Fa-f]+|\d+)\]\s*(?:\{[^{}]*\}\s*)?")
# a control span standing alone (no origin token in front of it)
_CTRL_RE = re.compile(r"^\{[^{}]*\}\s*")
# a guard predicate reads the predicate file, never a GPR
_GUARD_RE = re.compile(r"^@!?(?:U?P\d+|U?PT)\b\s*")


def _uncomment(line: str) -> str:
    return re.sub(r"/\*.*?\*/", "", line.split("//")[0])


def _row_parts(line: str) -> Tuple[str, List[str]]:
    """``(opcode token, operand tokens)`` of one row, stripped of comments, origin token,
    control span, guard and ``;``."""
    code = _ORIGIN_RE.sub("", _uncomment(line)).strip().rstrip(";").strip()
    code = _CTRL_RE.sub("", code).strip()      # a bare control span too
    code = _GUARD_RE.sub("", code).strip()
    parts = re.split(r"\s+", code, maxsplit=1)
    ops = [o.strip() for o in parts[1].split(",")] if len(parts) > 1 else []
    return parts[0], ops


def _data_width(opcode: str) -> Optional[int]:
    """Registers one data operand of ``opcode`` claims, or None for an unknown numeric
    modifier: a refusal, never 1 (a width guessed low clobbers neighbours)."""
    w = 1
    for md in opcode.split(".")[1:]:
        if md in _PACKED_MOD_W:
            w = max(w, _PACKED_MOD_W[md])
        elif m := _NUM_MOD_RE.match(md):
            n = int(m.group(1))
            if n not in _WIDTH_BY_NUM:
                return None
            w = max(w, _WIDTH_BY_NUM[n])
    return max(w, 2) if _W64_ROOT_RE.search(opcode) else w


def _addr_width(opcode: str, operand: str) -> int:
    """Registers an address operand claims: a pair under ``.E`` or an explicit ``.64``, else
    one."""
    return 2 if ("E" in opcode.split(".")[1:] or ".64" in operand) else 1


def operand_widths(line: str) -> Tuple[Optional[int], Dict[str, int]]:
    """``(data_width, {vreg token: registers claimed})``; an unknown width suffix gives
    ``None`` and an empty map, which the caller refuses. An unattributed token falls back to
    ``data_width``, which only overclaims."""
    width, claims = _operand_width_items(line)
    return width, dict(claims)


@functools.lru_cache(maxsize=16384)
def _operand_width_items(line: str):
    opcode, ops = _row_parts(line)
    dw = _data_width(opcode) if opcode else 1
    claims: Dict[str, int] = {}
    if dw is None:
        return None, ()
    # IMAD.WIDE widens the destination and the addend, IMAD.HI only the addend (sass_rw)
    imad = opcode.split(".")[0] in ("IMAD", "UIMAD")
    mods = opcode.split(".")[1:]
    pred = re.compile(r"^!?(?:U?P|UVP|VP)(?:\d+|T)$")
    data_positions = [i for i, op in enumerate(ops) if not pred.fullmatch(op)]
    for i, op in enumerate(ops):
        w = _addr_width(opcode, op) if "[" in op else dw
        if imad and ("WIDE" in mods or "HI" in mods) and "[" not in op:
            w = 2 if ((i == 0 and "WIDE" in mods) or
                      (data_positions and i == data_positions[-1] and i != 0)) else 1
        for m in VREG_RE.finditer(op):
            claims[m.group(0)] = max(claims.get(m.group(0), 1), w)
    return dw, tuple(claims.items())


# every directive and the update block, as one multiline pattern for has_vsass_syntax
_DIRECTIVE_M = re.compile("|".join((
    r"^\s*\.set\s", r"^\s*\.(?:repeat|endrepeat)\b", r";\s*\{[^{}]*\}\s*$", r"^\s*\.vreg\s",
    PRESSURE_RE.pattern, PRECISE_RE.pattern)), re.M)


def _syntax_lines(text: str, bare: bool) -> Iterator[Tuple[int, Optional["re.Match"]]]:
    """The vsass syntax that the lines of ``text`` read of their own, in order, as (0-based line index, match): the
    bare ``Ra`` sugar when ``bare``, with no match, and each named register, with its match in the line's code, whose
    offsets are the written line's. Both are probed on code only, so a comment saying "Rb" or "Done" yields nothing,
    and neither does a listing's `.global Dot_kernel`. A text that holds a line break other than a newline or CRLF
    reads no names (``_ODD_BREAK_RE``). The labels are read once a line may hold a name, so a caller that stops at
    the first item reads no further."""
    names = _ODD_BREAK_RE.search(text) is None
    if not (names or bare):
        return
    lines = text.splitlines()
    masked = mask_block_comments(lines)[0]
    labels = None           # the text's labels, read once a line may hold a name
    for i, (written, ln) in enumerate(zip(lines, masked)):
        head = ln.split("//")[0]
        if bare and BARE_RE.search(head):
            yield i, None
        elif names and _NAME_PAIR_RE.search(head):
            code = code_only(ln)
            if labels is None:
                labels = text_labels([*(code_only(x) for x in masked), *lines])
            is_register = _register_names(code, labels, line=written)
            for m in _SCRATCH_RE.finditer(code):
                if (m.group("name") or m.group("pname")) and is_register(m):
                    yield i, m


def has_vsass_syntax(text: str) -> bool:
    """Cheap gate: does ``text`` use any vsass feature? The bare ``Ra`` sugar and a named
    register are probed on code only (``_syntax_lines``)."""
    if VREG_RE.search(text) or VPRED_RE.search(text) or INTERP_RE.search(text) \
            or _DIRECTIVE_M.search(text):
        return True
    return next(_syntax_lines(text, bare=True), None) is not None


def named_spans(text: str) -> List[Tuple[int, int, int]]:
    """Each named register that ``text`` writes, read by has_vsass_syntax's rules, as its 1-based line and the 0-based
    start and end columns of the whole token as written, its class, name and member included (`DVacc.y`), counted in
    code points. A text that may hold a name breaks lines only at a newline or CRLF, so these are the lines an editor
    shows. The SASS editor page keeps those lines out of its per-row lint and paints each name's ghost at its end,
    after counting the columns again in UTF-16 units (the serve's dry run sends them)."""
    return [(i + 1, m.start(), m.end()) for i, m in _syntax_lines(text, bare=False)]


#: a row's physical footprint: (R or P ids, UR or UP ids)
Footprint = Callable[[str], Tuple[Set[int], Set[int]]]


def parse_registers(line: str) -> Tuple[Set[int], Set[int]]:
    """Conservative physical-register footprint of one line: ``(r_ids, ur_ids)``, widened
    by the widest operand claim. Only builds the free pool, where overclaiming is safe."""
    code = _uncomment(line)
    opcode, ops = _row_parts(line)
    width = _data_width(opcode) or 4         # an unknown modifier: overclaim a quad
    for op in ops:
        if "[" in op:
            width = max(width, _addr_width(opcode, op))
    return ({int(m.group(1)) + k for m in PHYS_R_RE.finditer(code) for k in range(width)},
            {int(m.group(1)) + k for m in PHYS_UR_RE.finditer(code) for k in range(width)})


def parse_predicates(line: str) -> Tuple[Set[int], Set[int]]:
    """Textual predicate footprint of one line: ``(p_ids, up_ids)``. Every predicate a row
    touches is in its text, so a whole-word scan is the reference; a ``parse_preds`` hook
    may only overclaim."""
    code = _uncomment(line)
    return ({int(m.group(1)) for m in _PHYS_P_RE.finditer(code)},
            {int(m.group(1)) for m in _PHYS_UP_RE.finditer(code)})


# Two source operands in one bank cost an extra issue cycle unless .reuse covers it (bank =
# register parity, wiki E0084/E0085/E0521). The scheduler never regenerates .reuse, so this
# only orders already-legal candidates.
BANK_MODEL = "2-way parity (measured sm_89/sm_100a/sm_120a; assumed elsewhere)"
N_BANKS = 2
# the first operand is the destination only when it is a bare register token
_BARE_DEST_RE = re.compile(r"^(?:R\d+|(?:%s)\d+)(?:\.\w+)*$" % _alt(R_CLASSES))


def source_tokens(line: str) -> Set[str]:
    """R-class source operand tokens of one row, by text: the classify hook sees vreg tokens
    masked to RZ, and a miss only costs a worse tie-break. An operand with ``.reuse`` reads
    no register this cycle."""
    return set(_source_token_set(line))


@functools.lru_cache(maxsize=16384)
def _source_token_set(line: str):
    _opcode, ops = _row_parts(line)
    if ops and _BARE_DEST_RE.match(ops[0]):
        ops = ops[1:]
    ops = [o for o in ops if ".reuse" not in o]
    return frozenset([f"R{m.group(1)}" for o in ops for m in PHYS_R_RE.finditer(o)]
                     + [m.group(0) for o in ops for m in VREG_RE.finditer(o)
                        if CLASS_FILE[m.group(1)] == "R"])


def _bank_conflict_counts(src_rows: List[Set[str]], tok: str,
                          mapping: Dict[str, str]) -> List[int]:
    """``[rows_if_bank0, rows_if_bank1]`` for one vreg: rows that would read it beside
    another source GPR of that bank (unknown registers count nothing)."""
    counts = [0] * N_BANKS
    for srcs in src_rows:
        if tok not in srcs:
            continue
        banks: Set[int] = set()
        for other in srcs:
            if other == tok:
                continue          # one operand read twice is still one read
            phys = mapping.get(other, other)        # a vreg reads its placed register
            # RZ reads no bank (it is spelled RZ, but stay closed against a literal R255)
            if phys[:1] == "R" and phys[1:].isdigit() and int(phys[1:]) < MAX_R:
                banks.add(int(phys[1:]) % N_BANKS)
        for b in banks:
            counts[b] += 1
    return counts


def bank_counts(members, src_rows: List[Set[str]],
                 mapping: Dict[str, str]) -> List[List[int]]:
    """Per-member bank counts of one allocation unit, in member order."""
    return [_bank_conflict_counts(src_rows, f"{cls}{n}", mapping) for cls, n in members]


def rank_bases(cands, counts: List[List[int]], n: int, first_costly: Optional[int],
               distance: Optional[Callable[[int], int]] = None) -> List[int]:
    """Total order over bases already proven legal: (registers from ``first_costly`` up, the
    farthest from another name's use by ``distance``, bank score, lowest index). The cost comes
    first, so no preference ever buys distance or a bank with occupancy."""
    def key(b: int):
        over = 0 if first_costly is None else max(0, b + n - first_costly)
        # the group's bank score at b (an aligned group spans both banks: constant)
        return (over, -distance(b) if distance else 0, sum(c[(b + k) % N_BANKS] for k, c in enumerate(counts)), b)
    return sorted(cands, key=key)


@dataclass
class Allocation:
    """Result of :func:`allocate` / ``vsass_precise.allocate_precise``."""
    lines: List[str]
    mapping: Dict[str, str]                 # "V105" -> "R21", "VP0" -> "P2"
    regcount_before: Optional[int]
    regcount_after: Optional[int]
    mode: str
    used_r: Set[int] = field(default_factory=set)
    used_ur: Set[int] = field(default_factory=set)
    aliases: Dict[str, Dict[str, str]] = field(default_factory=dict)
    # precise mode: vreg -> {"reg", "occ_rows", "targets_considered"}
    evidence: Dict[str, dict] = field(default_factory=dict)
    # rename mode: (index into .lines, old line, new line) of the user's rows it rewrote
    renamed_rows: List[Tuple[int, str, str]] = field(default_factory=list)
    # per placed R vreg, rows reading its register beside a same-bank source: evidence that
    # the preference is no silent heuristic, never a legality claim
    bank_conflict_rows: Dict[str, int] = field(default_factory=dict)
    bank_model: str = BANK_MODEL
    # ScratchPool only: vreg -> "entry" | "released@<row>" | "grown"
    pool_source: Dict[str, str] = field(default_factory=dict)


# R1 is the ABI stack pointer; RZ/URZ (255) are architectural
RESERVED_R = {1, 255}
_RESERVED_UR = {255}
MAX_R = 255            # hardware register file bound (RZ excluded)
# the highest allocatable R: the budget law needs declared >= R+3 and caps at 255
MAX_USABLE_R = 253
_MAX_P = 7              # P0..P6 / UP0..UP6; PT/UPT are architectural


def reserved_r(regcount: Optional[int], *, grown: bool = False, highest_named: int = -1) -> Set[int]:
    """The top two registers of a declared count N, which no row may use (the budget law in VSASS.md: rows use R0 to
    R(N-3)). A ``grown`` count moves them up with it, so of the old two only those at or below ``highest_named``, the
    highest register the function names, stay reserved."""
    two = {regcount - 1, regcount - 2} if regcount and regcount >= 2 else set()
    return {n for n in two if n <= highest_named} if grown else two


def lowest_count(allocate_under, reserve: Set[int], grown: Set[int], *, refusals=VsassError,
                 allocation=lambda found: found):
    """``allocate_under(reserve)``, and where that raises the declared count, ``allocate_under(grown)`` too: the lower
    count wins, the first on a tie, and the first stands where the second refuses (``refusals``). Neither run always
    wins, because a smaller reserve alone can cost registers: one more free register may move the names after it off
    the aligned run a wide group needs. ``allocation(found)`` is what ``allocate_under`` gave, as an `Allocation`."""
    found = allocate_under(reserve)
    if allocation(found).regcount_after == allocation(found).regcount_before or grown == reserve:
        return found
    try:
        return min(found, allocate_under(grown), key=lambda f: allocation(f).regcount_after)
    except refusals:
        return found


def ur_limit(arch) -> int:
    """One past the highest allocatable uniform register of ``arch`` (rsi_core.arches):
    UR0..UR79 on sm_100a and sm_103a, UR0..UR62 elsewhere and for an unknown arch."""
    return ur_max_index(arch) + 1


def vreg_groups(vregs: Set[Tuple[str, int]]):
    """Group vreg names into allocation units: ``{unit_key: (cls, members)}``. A group
    class is one unit, its aligned run; a referenced member implies the whole group."""
    units = {}
    for cls, n in vregs:
        size = CLASS_SIZE[cls]
        base = n - n % size
        units.setdefault((cls, base), (cls, [(cls, base + k) for k in range(size)]))
    return units


def unit_rank(cls: str) -> Tuple[int, int, int]:
    """Placement order, tightest first: R before UR, wider groups first, parity singles
    before free ones."""
    return (0 if CLASS_FILE[cls] == "R" else 1, -CLASS_SIZE[cls], 0 if cls in _PARITY else 1)


@dataclass(frozen=True)
class OperandWidth:
    """What an arch-bound operand model says about one virtual token on one row: the
    ``width`` its widest operand claims, the register ``file`` every schema variant takes
    there, or None, and ``access`` "w" when the row only writes it, else "r". ``reach`` is how many
    registers, counted from the token, the R/W model says the row touches: more than the width where the model
    is wider than the operand (a ``.U32`` address index counts as a pair), and 0 where no model gave one, so
    the width stands."""
    width: int
    file: Optional[str] = None
    access: str = "r"
    reach: int = 0


_FILE_WORD = {"R": "an R", "UR": "a uniform (UR)"}


def _check_width(tok: str, cls: str, vn: int, width: int,
                 want_file: Optional[str], li: int) -> None:
    """Rules 1-3 of studio/kernelscope/docs/INLINE_SASS_GROUPS.md §4 for one token."""
    file, size = CLASS_FILE[cls], CLASS_SIZE[cls]
    where = f" (line {li + 1} of the expanded text)"
    if want_file is not None and want_file != file:
        fit = fitting_class(want_file, max(width, 1)) or f"a {want_file} class"
        raise VsassError(f"{tok} is {_FILE_WORD[file]} register, but every form of this "
                         f"instruction takes {_FILE_WORD[want_file]} register in that operand: "
                         f"write {fit} there instead{where}", code="register_file_mismatch")
    head = f"{width * 32}-bit operand on {tok}: the operand touches"
    if width > size:
        fit = fitting_class(file, width)
        holds = f"a {cls} group holds {size}" if size > 1 else f"{cls} holds one"
        raise VsassError(f"{head} {width} registers and {holds}, so it must start at a {fit} "
                         f"group ({fit}0, {fit}{CLASS_SIZE[fit]}, ...){where}" if fit else
                         f"{head} {width} registers and {holds}; no class holds more than 8 "
                         "(groups of 16 to 256 registers are not built), so it must start at a "
                         f"register the block does not allocate — copy it with raw registers{where}",
                         code="group_too_narrow")
    align = 1 << max(width - 1, 0).bit_length()     # next power of two
    if (vn % size) % align:
        base = vn - vn % size
        raise VsassError(f"{head} the following register(s) too, so it must start at a member "
                         f"of its {cls} group, aligned to {align} "
                         f"({', '.join(f'{cls}{base + k}' for k in range(0, size, align))}){where}",
                         code="group_misaligned")


def _fmt_ur_runs(units) -> str:
    """UR2, UR3, UR9-UR14: runs of three or more as a range."""
    out = []
    # consecutive units share one value of (unit - its position)
    for _d, grp in itertools.groupby(enumerate(sorted(units)), lambda p: p[1] - p[0]):
        run = [u for _i, u in grp]
        out += [f"UR{run[0]}-UR{run[-1]}"] if len(run) >= 3 else [f"UR{u}" for u in run]
    return ", ".join(out)


@dataclass
class ScratchPool:
    """Caller-proven register availability for a region edit (studio/kernelscope/docs/INLINE_SASS_CONTRACT.md
    §5), replacing ``allocate()``'s "every unnamed register is free".

    * ``r`` / ``ur`` / ``p`` / ``up``: units free at region entry, from row 0.
    * ``release_r`` / ``release_ur``: unit -> the row index from which it is free; legal
      for a vreg first used at or after it, unless a later row still names the unit. The
      caller verifies releases; vsass never re-derives them.
    * ``grow_above``: the first R unit the declared count does not back. Under
      ``on_pressure="grow"`` it and every unit above are allocatable too. UR never grows.
    * ``unreadable_r``: R units the caller refuses a read of, wherever the names go. A name whose rows
      reach past its group (``OperandWidth.reach``) never goes where that reach holds one.

    The rows' own registers, ``R1``, ``RZ``/``URZ`` and ``reserve_r`` are never handed out."""
    r: Set[int]
    ur: Set[int] = field(default_factory=set)
    p: Set[int] = field(default_factory=set)
    up: Set[int] = field(default_factory=set)
    release_r: Dict[int, int] = field(default_factory=dict)
    release_ur: Dict[int, int] = field(default_factory=dict)
    grow_above: Optional[int] = None
    unreadable_r: Set[int] = field(default_factory=set)

    def describe(self, cls: str, limit: int) -> str:
        """One actionable line for one class (``"R"`` or ``"UR"``): entry set, releases,
        growth."""
        entry = self.r if cls == "R" else self.ur
        rel = self.release_r if cls == "R" else self.release_ur
        above = sorted(u for u in entry if u >= limit) if cls == "UR" else []
        parts = ["entry %s: %s" % (cls, _fmt_units(cls, set(entry) - set(above)) or "none"),
                 "released: " + (", ".join("%s%d from row %d" % (cls, u, k)
                                           for u, k in sorted(rel.items())) or "none")]
        if cls == "R":
            parts.append("grow above: %s" % (
                "none" if self.grow_above is None else "R%d" % self.grow_above))
        elif above:
            parts.append("%s are free but the allocator stops at UR%d (use them as named physical registers)"
                         % (_fmt_ur_runs(above), limit - 1))
        return "; ".join(parts)


def _fmt_units(cls: str, units) -> str:
    return ", ".join("%s%d" % (cls, u) for u in sorted(units))


def alloc_predicates(lines: List[str], vpregs: Set[Tuple[str, int]],
                      parse_preds: Footprint,
                      pool_p: Optional[Set[int]] = None,
                      pool_up: Optional[Set[int]] = None,
                      rows: Optional[Dict[str, int]] = None,
                      near: Optional[Dict[str, List[int]]] = None
                      ) -> Dict[str, str]:
    """v1 pool rule for predicates: one referenced nowhere is free for the whole kernel.
    Seven per file and no grow; a dry pool is a named refusal (studio/kernelscope/docs/VSASS.md).
    ``pool_p`` / ``pool_up`` restrict candidates to a caller's proven-free set. ``rows`` gives a virtual
    predicate the rows it is busy on, as a bit mask: two whose rows never meet share a register, lowest
    first, and the names are placed in the order of their first rows. A name without rows takes a register
    of its own, as every name does without ``rows``. ``near`` gives a name the rows close to its own
    (``_near_rows``): among the free registers it takes the one whose other names are farthest from it."""
    used = {"P": set() if pool_p is None else set(range(_MAX_P)) - set(pool_p),
            "UP": set() if pool_up is None else set(range(_MAX_P)) - set(pool_up)}
    for ln in lines:
        ps, ups = parse_preds(ln)
        used["P"] |= ps
        used["UP"] |= ups
    rows, near = rows or {}, near or {}
    placed: List[Tuple[str, int, Optional[int]]] = []       # (file, register, busy rows) of each name so far
    mapping: Dict[str, str] = {}
    for cls, n in sorted(vpregs, key=lambda v: (_first_row(rows.get(f"{v[0]}{v[1]}", 0)), v)):
        pfx, seed = ("UP", pool_up) if cls == "UVP" else ("P", pool_p)
        mine = rows.get(f"{cls}{n}") or None
        held = {b for f, b, theirs in placed if f == pfx and (mine is None or theirs is None or theirs & mine)}
        rings = near.get(f"{cls}{n}", ())
        # the register farthest from every other name's rows, and the lowest of those
        got = min((b for b in range(_MAX_P) if b not in used[pfx] and b not in held), default=None,
                  key=lambda b: (-_reuse_distance(rings, [t for f, r, t in placed if f == pfx and r == b and t]), b))
        if got is None:
            row = next((i for i, ln in enumerate(lines)
                        if re.search(rf"\b{cls}{n}\b", ln.split("//")[0])), None)
            raise VsassError(
                f"no free {'uniform ' if cls == 'UVP' else ''}predicate for {show(f'{cls}{n}')}: " + (
                    f"all of {pfx}0..{pfx}6 are referenced in the kernel ({pfx}T is "
                    "architectural; the predicate file cannot grow, and this pool rule takes only "
                    "one the kernel names nowhere; the precise search then tries liveness — free one "
                    "by hand)" if seed is None else
                    f"the scratch pool offers {_fmt_units(pfx, seed) or 'none'} and every one "
                    "of those is already referenced by the rows or taken by another virtual "
                    f"predicate that is live on the same rows ({pfx}T is architectural; the predicate file "
                    "cannot grow) — free "
                    "one by hand or keep fewer virtual predicates live at once"), row=row,
                # the free ones went to the names that are busy on this one's rows (every earlier name, where the
                # caller gives no rows), or a row names them raw
                detail={"class": pfx, "name": show(f"{cls}{n}"), "needs": 1, "asked": sum(c == cls for c, _k in vpregs),
                        "free_units": (free := sorted({r for r in mapping.values() if r.rstrip("0123456789") == pfx})),
                        "free": len(free), "raw": [f"{pfx}{b}" for b in sorted(set(seed or ()) & used[pfx])
                                                   if f"{pfx}{b}" not in free]})
        placed.append((pfx, got, mine))
        mapping[f"{cls}{n}"] = f"{pfx}{got}"
    return mapping


def _first_row(rows: int) -> int:
    """The lowest row of a bit mask of rows, or -1 for none."""
    return (rows & -rows).bit_length() - 1


#: How many rows a name stays clear of another name's use of a register, while a register that far from every
#: other name is free. The scheduler issues a write no sooner than a set number of cycles after the last write
#: of the same register, or after its last read that no scoreboard covers (sass-isa/tools/stall/
#: kernel_floors.py, the WAW and WAR offsets: median 6 and 2 cycles in tables_v10.json), and a row issues at
#: least one cycle after the row before it, 2.5 on average in the shipped kernels. Four rows is that spacing
#: for a full-rate pipe (two FFMAs that write one register issue 4 cycles apart). One value serves R, UR, P
#: and UP: the scheduler's offsets are per instruction pair, not per register class. The measurement behind
#: it is in studio/kernelscope/docs/VSASS.md, "Inline scratch by liveness".
REUSE_GAP = 4


def _near_rows(rows: int, ways: Sequence[Sequence[int]], gap: int) -> List[int]:
    """One bit mask per distance 1..``gap``: ``rows`` and every row that runs within that many rows before or
    after one of them. ``ways`` holds the control flow forwards and backwards: in each, entry i is the bit mask
    of the rows one step from row i. The two ways of a branch are not near each other, because no lane runs
    both."""
    rows &= (1 << len(ways[0])) - 1          # a hold may run past the last row
    seen = edge = [rows, rows]
    out = []
    for _ in range(gap):
        grown = []
        for steps, front in zip(ways, edge):
            reached = 0
            while front:
                low = front & -front
                reached |= steps[low.bit_length() - 1]
                front ^= low
            grown.append(reached)
        edge = [g & ~s for g, s in zip(grown, seen)]
        seen = [s | e for s, e in zip(seen, edge)]
        out.append(seen[0] | seen[1])
    return out


def _reuse_distance(rings: Sequence[int], theirs: Iterable[int]) -> int:
    """How many rows lie from a name to the nearest other name on a register: the number of the first of the
    name's ``rings`` (``_near_rows``) that meets one of ``theirs``, the busy rows of the names already on that
    register, and one more than the last ring when none does."""
    theirs = list(theirs)
    return next((k for k, ring in enumerate(rings, 1) if any(t & ring for t in theirs)), len(rings) + 1)


def _row_ways(n: int, row_next: Optional[Sequence[int]]) -> Tuple[List[int], List[int]]:
    """(the rows that may run next, the rows that may have run last) for each of ``n`` rows, as bit masks.
    ``row_next`` is the first of the two, and without it each row runs into the row below."""
    if row_next is not None and len(row_next) != n:
        raise VsassError(f"row_next has {len(row_next)} entries for {n} rows")
    after = [(2 << i if row_next is None else row_next[i]) & ((1 << n) - 1) for i in range(n)]
    before = [0] * n
    for i, m in enumerate(after):
        while m:
            low = m & -m
            before[low.bit_length() - 1] |= 1 << i
            m ^= low
    return after, before


def _held_rows(rows: int, until: int) -> int:
    """``rows`` with every row from its first up to, not including, row ``until`` (a ``hold_until`` row)."""
    low = rows & -rows
    return rows | ((1 << until) - low) if low and (1 << until) > low else rows


def resolve_aliases(aliases: Optional[Dict[str, str]],
                     mapping: Dict[str, str]) -> Dict[str, Dict[str, str]]:
    """alias -> {"vreg", "reg"}; an alias whose vreg was never allocated fails closed."""
    out: Dict[str, Dict[str, str]] = {}
    for name in sorted(aliases or {}):
        tok = aliases[name]
        if tok not in mapping:
            raise VsassError(
                f"alias {name!r} names {tok}, which appears in no "
                "instruction row of the expanded text")
        out[name] = {"vreg": tok, "reg": mapping[tok]}
    return out


def map_tokens(pattern: "re.Pattern", mapping: Dict[str, str], lines: List[str]) -> List[str]:
    """``lines`` with each ``pattern`` token that ``mapping`` names replaced by its value."""
    return [pattern.sub(lambda m: mapping.get(m.group(0), m.group(0)), ln) for ln in lines]


def author_spelled(fn):
    """A refusal built from flat member tokens, in the author's spelling (``Q5`` reads
    ``Q1.y``)."""
    @functools.wraps(fn)
    def wrapper(*a, **kw):
        # Every entry point may receive either spelling, including already-flat rows.
        # Canonicalize code only; comments and the caller's own text remain theirs.
        original = a[0] if a else kw.get("lines")
        if isinstance(original, list):
            lines = []
            written_tokens = {}
            for raw, masked in zip(original, mask_block_comments(original)[0]):
                def canonical(m):
                    token = VREG_ALIASES.get(m.group(1), m.group(1)) + m.group(2)
                    written_tokens.setdefault(token, m.group(0))
                    return token
                lines.append(splice(raw, code_only(masked), VREG_RE, canonical))
            if a:
                a = (lines, *a[1:])
            else:
                kw["lines"] = lines
            for key in ("aliases", "hold_until", "live_rows"):
                if kw.get(key):
                    kw[key] = {VREG_RE.sub(lambda m: VREG_ALIASES.get(m.group(1), m.group(1)) + m.group(2), k):
                               VREG_RE.sub(lambda m: VREG_ALIASES.get(m.group(1), m.group(1)) + m.group(2), v) if isinstance(v, str) else v
                               for k, v in kw[key].items()}
        try:
            return fn(*a, **kw)
        except VsassError as e:
            message = str(e)
            if isinstance(original, list):
                # The first token identifies the bad operand. Suggestions use canonical
                # names even when another row happens to use their legacy spelling.
                message = VREG_RE.sub(lambda m: written_tokens.get(m.group(0), m.group(0)), message, count=1)
            message = show(message)
            if isinstance(original, list):
                for raw, normalized in zip(original, lines):
                    if raw != normalized:
                        message = message.replace(show(normalized).strip(), show(raw).strip())
            e.args = (message,)
            raise
    return wrapper


class _PoolFile:
    """One register file's allocation state, with whole-run bitset queries.

    Static exclusions, pool admission and closed virtual lifetimes are
    independent constraints. A release never grants fresh growth before its
    row; a lifetime that shares a row with another's excludes the entire bound
    run. A lifetime is a bit mask of rows."""

    def __init__(self, limit, used, entry, release, grow_above, reuse, unreadable=()):
        self.limit = max(0, limit)
        self.used = used
        self.entry = entry
        self.release = release
        self.grow_above = grow_above
        self.reuse = reuse
        self.bindings = []
        self.blocked = self.mask(used)
        self.unreadable = sum(1 << u for u in unreadable)
        self.admitted = (1 << self.limit) - 1 if entry is None else self.mask(entry)
        if entry is not None and grow_above is not None:
            self.admitted |= self.mask(u for u in range(self.limit)
                                      if u >= grow_above and u not in release)

    def mask(self, units):
        # Distinct positions are disjoint powers of two.
        return sum(1 << int(u) for u in set(units) if 0 <= u < self.limit)

    def offered(self, first):
        """The units free to the block at row ``first`` before any virtual lifetime takes one."""
        return (self.admitted | self.mask(u for u, row in self.release.items() if row <= first)) & ~self.blocked

    def free(self, first, rows):
        """The units free on every row of the bit mask ``rows``, whose lowest row is ``first``."""
        free = self.offered(first)
        for bits, theirs in self.bindings:
            if theirs & rows:
                free &= ~bits
        return free

    def busy(self, base, size):
        """The busy rows of each unit bound to one of the ``size`` units from ``base``."""
        bits = ((1 << size) - 1) << base
        return [rows for theirs, rows in self.bindings if theirs & bits]

    def bases(self, free, size, parity=None, reach=0):
        runs = free
        for shift in range(1, size):
            runs &= free >> shift
        for shift in range(size, reach):
            runs &= ~(self.unreadable >> shift)
        positions = (range(parity, self.limit, 2) if parity is not None
                     else range(0, self.limit - size + 1, size))
        return [base for base in positions if runs & (1 << base)]

    def bind(self, base, size, rows):
        bits = ((1 << size) - 1) << base
        self.used.update(range(base, base + size))
        if self.reuse:
            self.bindings.append((bits, rows))
        else:
            self.blocked |= bits
        return bits

    def source(self, unit):
        if unit in self.entry:
            return "entry"
        if unit in self.release:
            return "released@%d" % self.release[unit]
        return "grown"


def validate_pressure(on_pressure: str, regcount: Optional[int]) -> None:
    if on_pressure not in ("strict", "grow", "fail", "rename"):
        raise VsassError(f"on_pressure {on_pressure!r} not in strict/grow/fail/rename")
    if on_pressure == "grow" and regcount is None:
        raise VsassError("on_pressure='grow' needs a known declared regcount (neither "
                         "sh_info nor cuobjdump could read one from this cubin)")


@author_spelled
def allocate(lines: List[str], *,
             regcount: Optional[int] = None,
             on_pressure: str = "strict",
             max_regs: int = MAX_R,
             reserve_r: Optional[Set[int]] = None,
             parse: Footprint = parse_registers,
             parse_preds: Footprint = parse_predicates,
             aliases: Optional[Dict[str, str]] = None,
             pool: Optional["ScratchPool"] = None,
             reuse_vregs: bool = False,
             loop_spans: Sequence[Tuple[int, int]] = (),
             hold_until: Optional[Dict[str, int]] = None,
             live_rows: Optional[Dict[str, int]] = None,
             row_next: Optional[Sequence[int]] = None,
             reuse_gap: int = REUSE_GAP,
             parse_refs: Footprint = parse_registers,
             widths: Optional[Callable[[str], Dict[str, "OperandWidth"]]] = None,
             arch: Optional[str] = None,
             caller_tokens: Collection[str] = (),
             widen_lifetime: Optional[Callable[[int, int], Tuple[int, int]]] = None,
             free_in_loops: Collection[str] = (),
             hidden_ur_reads: Optional[Dict[int, Tuple[int, ...]]] = None,
             ) -> Allocation:
    """Assign physical registers to every virtual register in ``lines``.

    v1 free-pool rule (studio/kernelscope/docs/VSASS.md): a register referenced nowhere in the final text is
    dead everywhere (kernels have no live-in registers). ``on_pressure``: "strict" stays
    below ``regcount``, "grow" may raise it up to ``max_regs``, "fail" is strict, and
    "rename" refuses like strict here so the serve's ladder escalates to the precise stage.
    VP/UVP allocate from P0..P6 / UP0..UP6 by the same rule via ``parse_preds``.
    ``aliases`` come back resolved in ``Allocation.aliases``. Among already-legal candidates
    the bank preference orders the choice (reported, never changing legality).

    ``pool`` (:class:`ScratchPool`) replaces the never-referenced rule for a region edit:
    free at entry, released at or before the vreg's first row, or fresh above
    ``pool.grow_above`` under grow; ``Allocation.pool_source`` says which.

    ``reuse_vregs`` lets virtual groups with disjoint first/last-reference intervals share
    a register. The caller gives every backward-edge span of its validated CFG in
    ``loop_spans`` and proves scratch values cannot escape; an interval touching a loop
    reserves the whole (enclosing) loop. ``widen_lifetime(first row, last row)`` is the caller's
    own widening of a group's interval after that, for control flow that is no loop yet lets a
    later row run before an earlier one (a step placed out of line that branches back): it
    returns the rows the group must stay reserved over. Same-row references interfere. ``hold_until``
    extends a group's reservation to a retirement row (a placement constraint, never a
    licence to drop a scheduler wait). ``live_rows`` replaces the intervals with the caller's
    own liveness: for each virtual register and predicate, the rows it is live on as a bit mask
    (bit i is row i), which the caller proves holds every row where its value may still be
    read. A group is busy on those rows and on every merged ``loop_spans`` span it touches,
    whole, and on the rows ``widen_lifetime`` adds, so inside a loop or across a step placed out of
    line nothing is freed earlier than without ``live_rows``. Two groups
    share a register when no row has both busy, so the names of two branches that never rejoin
    share, and so do two virtual predicates; ``hold_until`` then holds a name from its first
    row to the retirement row. Under ``live_rows`` a name also takes, among the registers that
    cost the same, the one farthest from every other name's rows, up to ``reuse_gap`` rows
    (``REUSE_GAP``): the scheduler makes a write wait for the last use of its register, and the
    count never rises for this. ``row_next`` gives for each row the bit mask of the rows that
    may run next (the row below it when absent), so the distance is counted along the control
    flow. ``free_in_loops`` names the virtual registers (never predicates) whose ``live_rows`` the
    caller vouches for inside loops too: a group whose named members are all in it is busy on its
    own rows and on ``widen_lifetime``'s only, without the whole loop spans, so a temporary of one
    iteration frees its register for another name of the same loop. Its first row still counts
    from the loop's top, so it takes no register that a row of the loop releases. Inline SASS
    passes it only for a block that has no fit otherwise. ``parse_refs`` gives the physical footprint for
    stale-release checks, without ``parse``'s region-wide live set. ``caller_tokens`` name the
    groups the caller wrote into ``lines`` itself (bind's desc[AUTO] pair): a dry refusal's
    ``detail`` counts what they hold apart (``_Placer._dry``).

    ``widths`` (studio/kernelscope/docs/INLINE_SASS_GROUPS.md §4) is the caller's arch-bound operand model:
    ``widths(line) -> {vreg token: OperandWidth}``, raising
    ``VsassError(code="unknown_operand_width")``; a token's width is the larger of the
    suffix's and the model's, and the model's register file is checked. Width refusals
    carry their ``code``.

    Placement (§5): a group goes whole at a base divisible by its size; in UR wider groups
    go first and a narrower unit avoids a fully free octet. A UR unit with no aligned block
    refuses ``code="uniform_pressure"``. UR never grows."""
    _check_allocate_args(len(lines), regcount, on_pressure, pool, reuse_vregs, loop_spans)
    if live_rows is not None and not reuse_vregs:
        raise VsassError("live_rows requires reuse_vregs")
    # no pool: every unit is admitted (entry None), none is released, nothing grows
    p = pool if pool is not None else ScratchPool(r=None, ur=None, p=None, up=None)
    scan = _scan_rows(lines, regcount, reserve_r, parse, parse_refs, widths,
                      scan_release=bool(p.release_r or p.release_ur),
                      hidden_ur_reads=hidden_ur_reads)
    if not scan.vregs and not scan.vpregs:
        return Allocation(list(lines), {}, regcount, regcount,
                          on_pressure, scan.used_r, scan.used_ur,
                          aliases=resolve_aliases(aliases, {}))
    # predicates first: an independent file with no grow
    ways = _row_ways(len(lines), row_next)
    loops = _merged_spans(loop_spans)
    pred_rows = None if live_rows is None else {
        f"{c}{n}": _span_rows(_held_rows(live_rows.get(f"{c}{n}", 0), (hold_until or {}).get(f"{c}{n}", 0)), loops,
                              widen_lifetime)
        for c, n in scan.vpregs}
    pred_near = pred_rows and {name: _near_rows(rows, ways, reuse_gap) for name, rows in pred_rows.items()}
    pred_map = (alloc_predicates(lines, scan.vpregs, parse_preds, p.p, p.up, pred_rows, pred_near)
                if scan.vpregs else {})
    ceiling = _ceiling(regcount, on_pressure, scan.used_r, max_regs)
    used_r, used_ur = (_pool_blocked(pool, scan, reserve_r) if pool is not None
                       else (scan.used_r, scan.used_ur))
    growing = on_pressure == "grow"
    grow_above = None if not growing else regcount - 2 if pool is None else p.grow_above
    files = {"R": _PoolFile(min(ceiling, MAX_USABLE_R), used_r, p.r, p.release_r,
                            grow_above, reuse_vregs, p.unreadable_r),
             "UR": _PoolFile(ur_limit(arch), used_ur, p.ur, p.release_ur, None, reuse_vregs)}
    units = vreg_groups(scan.vregs)
    unit_first, unit_last, looped = _lifetimes(units, scan, loop_spans, hold_until, widen_lifetime)
    unit_rows = {k: (2 << unit_last[k]) - (1 << unit_first[k]) for k in units}      # every row, first to last
    if live_rows is not None:
        looped = set(looped)
        lifetimes = _live_lifetimes(units, scan, hold_until, live_rows, loops, widen_lifetime, free_in_loops)
        for key, (first, rows, widened) in lifetimes.items():
            unit_first[key], unit_rows[key] = first, rows
            (looped.add if widened else looped.discard)(key)
    # the highest R placement may hand out: below the file's limit, and never R1 or the caller's reserve
    top_r = max(set(range(files["R"].limit)) - RESERVED_R - set(reserve_r or ()), default=None)
    top = "none" if top_r is None else f"R{top_r}"
    placer = _Placer(files, [source_tokens(ln) for ln in lines], regcount, pool,
                     f"(mode {on_pressure}, top register {top})"
                     + ("" if growing else " — try on_pressure='grow'"),
                     Counter((CLASS_FILE[c], CLASS_SIZE[c]) for c, _m in units.values()), looped,
                     {k for k, (_c, m) in units.items() if any(f"{c}{n}" in caller_tokens for c, n in m)},
                     growing)

    def placement_order(k):
        """Tightest constraints first. Under reuse the R file keeps first-use order, but
        UR places wider groups first: the small file fragments fast (§5)."""
        cls = units[k][0]
        rank = unit_rank(cls)
        if reuse_vregs and CLASS_FILE[cls] == "R":
            return (0, unit_first[k], rank, k)
        if reuse_vregs:
            return (1, rank, unit_first[k], k)
        return (rank, k)
    for key in sorted(units, key=placement_order):
        cls, members = units[key]
        near = [] if live_rows is None else _near_rows(unit_rows[key], ways, reuse_gap)
        placer.place(key, cls, members, unit_first[key], unit_rows[key], near, scan.reach[key])
    mapping = placer.mapping
    mapping.update(pred_map)
    if pool is not None:
        placer.pool_source.update(dict.fromkeys(pred_map, "entry"))  # predicates: no timeline

    out = map_tokens(VREG_RE, mapping, lines)
    if pred_map:
        out = map_tokens(VPRED_RE, mapping, out)
    return Allocation(out, mapping, regcount,
                      count_after(regcount, placer.highest, scan.text_max, growing), on_pressure,
                      used_r, used_ur,
                      aliases=resolve_aliases(aliases, mapping),
                      bank_conflict_rows=placer.bank_rows,
                      pool_source=placer.pool_source)


def _check_allocate_args(n_lines: int, regcount: Optional[int], on_pressure: str,
                         pool: Optional["ScratchPool"], reuse_vregs: bool,
                         loop_spans: Sequence[Tuple[int, int]]) -> None:
    for lo, hi in loop_spans:
        if not 0 <= lo <= hi < n_lines:
            raise VsassError(f"invalid loop span {lo}..{hi} for {n_lines} rows")
    if reuse_vregs and pool is None:
        raise VsassError("reuse_vregs requires a region ScratchPool")
    validate_pressure(on_pressure, regcount)
    if pool is None:
        return
    if regcount is None:
        # a pool is a free set under one declared count: never invent a ceiling
        raise VsassError("a ScratchPool needs a known declared regcount: the pool is the "
                         "region's free set under that count, so with no readable count "
                         "(neither sh_info nor cuobjdump) nothing backs the placement — read "
                         "the count first")
    if on_pressure == "grow" and pool.grow_above is None:
        raise VsassError("on_pressure='grow' with a ScratchPool needs pool.grow_above (the "
                         "first R index that is fresh above the declared count); it is None, "
                         "so the pool cannot grow — pass grow_above=regcount-2 or allocate "
                         "strict")


@dataclass
class _RowScan:
    """What one pass over the rows found: the virtual tokens with their first and last rows,
    the physical registers the rows block, and for a pool's stale-release check the last row
    naming each physical register (by ``parse_refs``, never ``parse``, which unions
    region-live facts)."""
    used_r: Set[int]
    used_ur: Set[int]
    #: the highest register the text itself touches (the regcount floor when none was read)
    text_max: int
    vregs: Set[Tuple[str, int]] = field(default_factory=set)
    vpregs: Set[Tuple[str, int]] = field(default_factory=set)
    first_row: Dict[Tuple[str, int], int] = field(default_factory=dict)
    last_row: Dict[Tuple[str, int], int] = field(default_factory=dict)
    #: per group, the registers from its first that some row touches by the operand model
    reach: Dict[Tuple[str, int], int] = field(default_factory=dict)
    last_phys_r: Dict[int, int] = field(default_factory=dict)
    last_phys_ur: Dict[int, int] = field(default_factory=dict)


def _scan_rows(lines: List[str], regcount: Optional[int], reserve_r: Optional[Set[int]],
               parse, parse_refs, widths, scan_release: bool,
               hidden_ur_reads: Optional[Dict[int, Tuple[int, ...]]] = None) -> _RowScan:
    # R1 is the ABI stack pointer, so it floors the fallback count
    scan = _RowScan(set(RESERVED_R) | set(reserve_r or ()), set(_RESERVED_UR),
                    max(RESERVED_R - {MAX_R}))
    for li, ln in enumerate(lines):
        code = ln.split("//")[0]
        hits = list(VREG_RE.finditer(code))
        if hits:
            for cls, vn, reach in _checked_tokens(ln, code, hits, widths, li):
                scan.vregs.add((cls, vn))
                member = vn % CLASS_SIZE[cls]
                unit = (cls, vn - member)
                scan.reach[unit] = max(scan.reach.get(unit, 0), member + reach)
                scan.first_row.setdefault((cls, vn), li)
                scan.last_row[(cls, vn)] = li
        scan.vpregs.update((m.group(1), int(m.group(2))) for m in VPRED_RE.finditer(code))
        rs, urs = parse(ln)
        h_urs = hidden_ur_reads.get(li) if hidden_ur_reads else None
        if h_urs:
            urs = urs | set(h_urs)
        scan.used_r |= rs
        scan.used_ur |= urs
        if scan_release:
            own_r, own_ur = parse_refs(ln)
            scan.last_phys_r.update(dict.fromkeys(own_r, li))
            scan.last_phys_ur.update(dict.fromkeys(own_ur, li))
            if h_urs:
                scan.last_phys_ur.update(dict.fromkeys(h_urs, li))
        if regcount is None:
            scan.text_max = max([scan.text_max, *(r for r in rs if r < MAX_R)])
    return scan


def _checked_tokens(ln: str, code: str, hits, widths, li: int):
    """The (class, number, reach) of each virtual token on one row, once its operand width is known
    and fits its group. The width must fit the token's group (LDG.E.128 V0 would clobber
    three unallocated registers) and start on an aligned member; the caller's operand model
    decides over the suffix (CS2R V0, SR_CLOCKLO writes a pair)."""
    dwidth, claims = operand_widths(ln)
    model = widths(ln) if widths is not None else None
    # a token inside a comment is no operand
    uncommented = re.sub(r"/\*.*?\*/", lambda c: " " * len(c.group(0)), code)
    for m in hits:
        tok, cls, vn = m.group(0), m.group(1), int(m.group(2))
        if uncommented[m.start():m.end()] != tok:
            continue
        ow = None if model is None else model.get(tok)
        if dwidth is None and model is None or model is not None and ow is None:
            why = ("this row carries a numeric modifier vsass has no register width for (MMA "
                   "shapes and unmodelled vector counts land here)" if model is None else
                   "the operand model gave no width for it on this row")
            raise VsassError(f"unknown operand width on {tok}: {why} — allocation refused "
                             f"(fail-closed) at line {li + 1} of the expanded text",
                             code="unknown_operand_width")
        # the model reads the row's forms (F2F.F32.F64 writes one register); a suffix alone over-claims there
        width = ow.width if ow is not None else claims.get(tok, dwidth)
        _check_width(tok, cls, vn, width, None if ow is None else ow.file, li)
        yield cls, vn, max(width, ow.reach if ow is not None else 0)


def _ceiling(regcount: Optional[int], on_pressure: str, used_r: Set[int],
             max_regs: int) -> int:
    """The register count placement stays under."""
    if on_pressure == "grow":
        return max_regs
    if regcount is not None:
        return regcount
    # declared count unknown: allocate only below the highest touched register, which the
    # budget law (declared >= max_seen + 3) proves is inside the count
    return max((r for r in used_r if r < MAX_R), default=15) + 1


def _pool_blocked(pool: "ScratchPool", scan: _RowScan, reserve_r: Optional[Set[int]]):
    """-> (blocked R, blocked UR) under a pool. A released unit is named by its own `!x`
    row, so the parse union must not block it; a row at or after the release that still
    names it makes the release stale. R1/RZ and the reserve stay blocked."""
    stale_r = {u for u, k in pool.release_r.items() if scan.last_phys_r.get(u, -1) >= k}
    stale_ur = {u for u, k in pool.release_ur.items() if scan.last_phys_ur.get(u, -1) >= k}
    used_r = ((scan.used_r - set(pool.release_r)) | stale_r
              | set(RESERVED_R) | set(reserve_r or ()))
    used_ur = ((scan.used_ur - set(pool.release_ur)) | stale_ur | set(_RESERVED_UR))
    return used_r, used_ur


def _lifetimes(units, scan: _RowScan, loop_spans: Sequence[Tuple[int, int]],
               hold_until: Optional[Dict[str, int]],
               widen_lifetime: Optional[Callable[[int, int], Tuple[int, int]]] = None):
    """-> (first row, last row) per unit: a group from the earliest row any member appears
    on to the latest, held to ``hold_until``, widened to every loop it touches and then by
    the caller's ``widen_lifetime``."""
    loops = _merged_spans(loop_spans)        # the closure each lifetime must reserve
    unit_first, unit_last, looped = {}, {}, set()
    for key, (_kind, members) in units.items():
        start = min(scan.first_row[m] for m in members if m in scan.first_row)
        end = max(scan.last_row[m] for m in members if m in scan.last_row)
        if hold_until:
            end = max(end, *(hold_until.get(f"{c}{n}", 0) - 1 for c, n in members))
        own = (start, end)
        for lo, hi in loops:
            if start <= hi and lo <= end:
                start, end = min(start, lo), max(end, hi)
        if widen_lifetime is not None:
            start, end = widen_lifetime(start, end)
        if (start, end) != own:  # a loop widened it, not merely one it spans
            looped.add(key)
        unit_first[key], unit_last[key] = start, end
    return unit_first, unit_last, looped


def _merged_spans(spans: Sequence[Tuple[int, int]]) -> List[Tuple[int, int]]:
    """``spans`` in row order, with every two that intersect merged into one."""
    out: List[Tuple[int, int]] = []
    for lo, hi in sorted(spans):
        if out and lo <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], hi))
        else:
            out.append((lo, hi))
    return out


def _span_rows(rows: int, loops: Sequence[Tuple[int, int]],
               widen_lifetime: Optional[Callable[[int, int], Tuple[int, int]]] = None) -> int:
    """``rows`` with every row of each loop span (``_merged_spans``) that holds one of them, and then with the
    rows ``widen_lifetime`` adds to the range from the first of them to the last. So liveness never holds a
    name over fewer rows of a loop, or of a step placed out of line that it is live across, than
    ``_lifetimes`` does."""
    for lo, hi in loops:
        span = (2 << hi) - (1 << lo)
        if rows & span:
            rows |= span
    if rows and widen_lifetime is not None:
        own = (_first_row(rows), rows.bit_length() - 1)
        lo, hi = widen_lifetime(*own)
        if (lo, hi) != own:
            rows |= (2 << hi) - (1 << lo)
    return rows


def _live_lifetimes(units, scan: _RowScan, hold_until: Optional[Dict[str, int]], live_rows: Dict[str, int],
                    loops: Sequence[Tuple[int, int]], widen_lifetime=None, free_in_loops: Collection[str] = ()):
    """The lifetime of each unit under the caller's own liveness -> {unit: (first row, busy rows as a bit mask,
    whether a loop span or a step placed out of line added rows to it, as ``_lifetimes``' third answer says)}.
    A group is busy on every row where a member is live or named, ``hold_until`` holds it from its first row to
    the retirement row, and ``_span_rows`` then holds it over every loop span it touches and every step placed
    out of line that it is live across, as it is without ``live_rows``. A unit with a named member that
    ``live_rows`` leaves out is not in the answer: it keeps ``_lifetimes``' rows, first to last.

    A unit whose named members are all in ``free_in_loops`` is not held over the loop spans it touches. Its first
    row is still the first row of those spans, because a release counts from a unit's first row (``_PoolFile``)
    and a register that a row of a loop releases is not free on the loop's rows above that row."""
    out = {}
    for key, (_kind, members) in units.items():
        named = [m for m in members if m in scan.first_row]
        if any("%s%d" % m not in live_rows for m in named):
            continue
        rows = 0
        for m in named:
            rows |= 1 << scan.first_row[m] | 1 << scan.last_row[m]
        for m in members:               # a member no row names may still be live: a wide operand reads it
            rows |= live_rows.get("%s%d" % m, 0)
        until = max(hold_until.get("%s%d" % m, 0) for m in members) if hold_until else 0
        if hold_until:
            rows = _held_rows(rows, until)
        held = _span_rows(rows, loops, widen_lifetime)
        # a hold counts rows from the unit's first row, which says nothing about the loop's rows above it
        free = named and not until and all("%s%d" % m in free_in_loops for m in named)
        busy = _span_rows(rows, (), widen_lifetime) if free else held
        out[key] = (_first_row(held), busy, busy != rows)
    return out


_RUN_WORD = {2: "pair", 4: "quad", 8: "octet"}


class _Placer:
    """Places allocation units one at a time into their register file and keeps the answer:
    ``mapping`` (token -> register), ``bank_rows`` (the bank preference's evidence),
    ``pool_source`` and the highest R placed."""

    def __init__(self, files: Dict[str, _PoolFile], src_rows: List[Set[str]],
                 regcount: Optional[int], pool: Optional["ScratchPool"], r_dry_note: str,
                 demand: Counter, looped: Set, caller: Set, growing: bool):
        self.files = files
        self.src_rows = src_rows
        self.regcount = regcount
        self.pool = pool
        self.r_dry_note = r_dry_note
        self.growing = growing
        # (file, group size) -> how many groups of that size the block asks; the units a loop widened and the
        # caller's own, with the (file, bits, first, last) of each caller unit placed
        self.demand, self.looped, self.caller, self.caller_placed = demand, looped, caller, []
        self.mapping: Dict[str, str] = {}
        self.pool_source: Dict[str, str] = {}
        self.bank_rows: Dict[str, int] = {}
        self.highest = -1

    def place(self, key, cls: str, members, at: int, rows: int, near: Sequence[int], reach: int) -> None:
        """Place one unit whose lifetime is the bit mask ``rows``, from row ``at`` on. ``near`` is the rows close
        to them by distance (``_near_rows``): among the bases that cost the same, the unit takes the one farthest
        from every other unit's rows, so it reuses a register close behind another name only when no other is free."""
        size = CLASS_SIZE[cls]
        first = f"{cls}{key[1]}"
        file = CLASS_FILE[cls]
        state = self.files[file]
        free = state.free(at, rows)
        par = _PARITY.get(cls)
        bases = state.bases(free, size, par, reach)
        # how far each base lies from the other names on it, where the caller asked for the distance at all
        far = {b: _reuse_distance(near, state.busy(b, size)) for b in bases} if near else dict.fromkeys(bases, 0)
        counts = None
        if file == "UR":
            # The farthest from another name, then preserve whole free aligned octets for later wider groups.
            bases.sort(key=lambda b: (-far[b], size < 8 and ((free >> (b - b % 8)) & 255) == 255, b))
            if not bases:
                raise self._dry(self._ur_dry(first, size, free, at), file, key, first, size, reach, free, at, rows)
        else:
            # distance and bank preference: they only reorder candidates already proven legal
            counts = bank_counts(members, self.src_rows, self.mapping)
            first_costly = self.regcount if state.grow_above is None else state.grow_above
            bases = rank_bases(bases, counts, size, first_costly, far.get)
        if not bases:
            raise self._dry(self._r_dry(first, size, par, at), file, key, first, size, reach, free, at, rows)
        base = bases[0]
        for k, (c, n) in enumerate(members):
            token = f"{c}{n}"
            self.mapping[token] = f"{file}{base + k}"
            if counts is not None:
                self.bank_rows[token] = counts[k][(base + k) % N_BANKS]
            if self.pool is not None:
                self.pool_source[token] = state.source(base + k)
        bits = state.bind(base, size, rows)
        if key in self.caller:
            self.caller_placed.append((file, bits, rows))
        if file == "R":
            self.highest = max(self.highest, base + size - 1)

    def _dry(self, e: VsassError, file: str, key, first: str, size: int, reach: int, free: int, at: int,
             rows: int) -> VsassError:
        """``e`` with its counts (studio/kernelscope/docs/INLINE_SASS.md, "A dry pool's reply") at row ``at``, where
        the reservation starts: of the units ``free_units`` offered there, those other names hold (``held``, the
        caller's share in ``caller_held``), and whether the name would place with only the caller's names held."""
        state, parity = self.files[file], _PARITY.get(key[0])
        places = state.bases(free, size, parity) if reach > size else []
        past = bool(places)
        if past:
            e.args = (f"{e.args[0]}. A row reads past {first} by the operand model, and each free place for it is "
                      "followed by a register the block may not read",)
        offered = state.offered(at)
        mine = 0
        for f, bits, theirs in self.caller_placed:
            if f == file and theirs & rows:
                mine |= bits & offered
        e.detail = {"class": file, "name": show(first), "needs": size,
                    "asked": sum(s * n for (f, s), n in self.demand.items() if f == file),
                    "free": bin(offered).count("1"), "held": bin(offered & ~free).count("1"),
                    "caller_held": bin(mine).count("1"),
                    "alone": bool(state.bases(offered & ~mine, size, parity, reach)),
                    "free_units": [f"{file}{u}" for u in range(offered.bit_length()) if offered >> u & 1],
                    "loop": key in self.looped}
        if past:
            e.detail["reads_past"] = reach - size
        if len(places) == 1:  # the one place left, and the registers past the name its rows read but may not
            e.detail.update(place=f"{file}{places[0]}", read_past=[
                f"{file}{u}" for u in range(places[0] + size, places[0] + reach) if state.unreadable >> u & 1])
        return e

    def _pool_note(self, cls: str, name: str, at: int) -> str:
        """Appended to a dry refusal: why the pool is dry."""
        if self.pool is None:
            return ""
        return (" — scratch pool (%s); %s first used at row %d"
                % (self.pool.describe(cls, self.files["UR"].limit), name, at))

    def _ur_budget(self) -> str:
        """The block's UR demand against the pool, as a sentence and a trailing space, or nothing with no
        pool. Under reuse names whose lifetimes do not overlap share a register, so the sum is an upper bound."""
        state = self.files["UR"]
        ur_demand = {s: n for (f, s), n in self.demand.items() if f == "UR"}
        if self.pool is None or not ur_demand:
            return ""
        names = {1: "single", 2: "aligned pair", 4: "aligned quad", 8: "aligned octet"}

        def count(n: int, size: int) -> str:
            return f"{n} {names[size]}{'' if n == 1 else 's'}"
        asked = [count(n, s) for s, n in sorted(ur_demand.items(), reverse=True)]
        total = sum(s * n for s, n in ur_demand.items())
        supply = bin(state.admitted | state.mask(state.release)).count("1")
        holds = ", ".join(count(len(state.bases(state.admitted, s)), s)
                          for s in sorted(ur_demand, reverse=True) if s > 1)
        over = f", so the block is {total - supply} units over" if total > supply and not state.reuse else ""
        most = " at most, as names whose lifetimes do not overlap share a register" if state.reuse else ""
        return (f"The block asks {' and '.join(asked)} = {total} units{most}; the pool holds {supply} units"
                f"{f' ({holds})' if holds else ''}{over}. ")

    def _ur_dry(self, first: str, size: int, free: int, at: int) -> VsassError:
        available = [u for u in range(self.files["UR"].limit) if free & (1 << u)]
        need = (f"{first} needs {size} aligned uniform registers (a base divisible by {size})"
                if size > 1 else f"no free uniform register for {first}: {first} needs 1 aligned "
                "uniform register")
        return VsassError(
            f"{need}; free under this placement at row {at}: {_fmt_ur_runs(available) or 'none'}. "
            f"{self._ur_budget()}The UR file does not grow and never spills; the allocator places "
            "larger groups first and does not search every placement, so this names what its "
            "placement left, not that no placement exists" + self._pool_note("UR", first, at),
            code="uniform_pressure", row=at)

    def _r_dry(self, first: str, size: int, par: Optional[int], at: int) -> VsassError:
        what = (f"no {_RUN_WORD[size]}-aligned run of {size} free registers" if size > 1 else
                "no free register" if par is None else f"no free {('even', 'odd')[par]} register")
        return VsassError(f"{what} for {first} {self.r_dry_note}"
                          + (self._grown_dry_cause(at) if self.growing else "")
                          + self._pool_note("R", first, at), row=at)

    def _grown_dry_cause(self, at: int) -> str:
        """Why a grown R file has no room at row ``at``. With a pool that admits registers there but offers
        none, what holds them: the reserve, the rows' own registers, what the caller holds live across the rows, or
        (without reuse) the block's other names. Else the register limit."""
        state = self.files["R"]
        admitted = state.admitted | state.mask(u for u, row in state.release.items() if row <= at)
        if self.pool is not None and admitted and not state.offered(at):
            return (" — every register the pool admits is reserved, named by a row, live across the rows or held by "
                    "another name of the block")
        return " — no legal placement within the register limit"


def count_after(regcount: Optional[int], highest: int, text_max: int, growing: bool) -> Optional[int]:
    """The declared count the allocation needs (the budget law: declared >= R + 3)."""
    if regcount is None and highest >= 0:
        # unknown declared count: name the count the budget law needs for the fallback
        # ceiling, never None (an empty function's true count can be 0)
        return min(max(text_max, highest) + 3, 255)
    if growing and highest >= 0:
        return max(regcount, min(highest + 3, 255))  # the smallest count that backs R{highest}
    return regcount
