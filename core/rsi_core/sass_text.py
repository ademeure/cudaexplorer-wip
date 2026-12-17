"""The SASS text comparison forms (norm_sass, twin of the Rust audit norm; squash_ws), the one
operand splitter (split_operands), PC-relative
target spelling (PCREL_RE, absolute_targets, resolve_labels), the one set of guard and
fall-through rules every verifier, CFG and flow graph calls, and the one DEPBAR operand parser
(depbar_form) every scoreboard reader shares."""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional, Sequence

__all__ = ["norm_sass", "squash_ws", "split_operands", "PCREL_RE", "absolute_targets", "scheduler_targets",
           "LABEL_REF_RE", "resolve_labels", "never_runs", "any_branch", "guard_may_skip",
           "may_skip", "may_take", "never_transfers", "may_fall_through", "has_lane_predicate_operand",
           "write_mask", "definite_writes", "DepbarForm", "depbar_form", "depbar_drains",
           "depbar_named"]

# PC-relative rows: the trailing literal is a displacement in our decoder's and assembler's text
# and an absolute pc in nvdisasm's. Leading predicate and register operands (`BRA.DIV UR4, 0x15f0`,
# `BSSY !P1, B2, 0x40`) are kept verbatim in <head>; both WARPSYNC.COLLECTIVE forms carry a target
# (missing .ALL was D150). Register-relative literals (CALL.REL R8, BRX, JMX, RET.REL) and LEPC name
# no CFG edge. The one copy: kernelbox's sassedit.common.PCREL_RE is this object (D152).
PCREL_RE = re.compile(
    r"^(?P<head>\s*(?:(?:@\S+\s+)?(?:BRA(?:\.[A-Z0-9]+)*|CALL\.REL(?:\.[A-Z0-9]+)*)\s+"
    r"(?:(?:!?U?P\d+|!?UPT|!?PT|~?URZ|~?UR\d+),\s*)*"
    r"|(?:@\S+\s+)?BSSY(?:\.[A-Z0-9]+)*\s+(?:!?P\d+,\s*|!?PT,\s*)?B\d+,\s*"
    r"|(?:@\S+\s+)?WARPSYNC(?:\.[A-Z0-9]+)*\.COLLECTIVE(?:\.[A-Z0-9]+)*\s+"
    r"(?:(?:!?P\d+|!?PT|R\d+|RZ),\s*)*(?!!?(?:P\d+|PT|R\d+|RZ)\s*;?\s*$)))"
    r"(?P<target>-?0x[0-9a-fA-F]+|-?\d+|[A-Za-z_.$][A-Za-z0-9_.$]*)"
    r"(?P<tail>\s*;?\s*)$"
)


# The @-guard: any leading `@` token.  `@P0`, `@!UP3`, `@PT`, `@!UPT` are
# read; any other spelling (`@VP0`) is a guard that may be false (fail
# closed).  A space after `@` or `@!` is tolerated.
_GUARD_RE = re.compile(r"^\s*@\s*(!?)\s*([^\s;]*)")
# A predicate operand: `P0`, `!UP2`, `PT`, `!UPT`, not inside a name
# (`P2R`, `UPRMT`, a label `(.L_P0)`) or after a `.` (a modifier).
_PRED_OPND_RE = re.compile(r"(?<![\w.$])(!?)\s*(U?P)(\d+|T)(?![\w$])")
_BRANCH_ROOTS = ("BRA", "JMP", "BRX", "JMX")


def _body(text: Optional[str]):
    """Opcode and operands, without the guard or the trailing comment."""
    t = (text or "").split(";", 1)[0]
    g = _GUARD_RE.match(t)
    rest = (t[g.end():] if g else t).split(None, 1)
    return (rest[0] if rest else ""), (rest[1] if len(rest) > 1 else "")


def _constant(tok: str) -> bool:
    return tok.upper() in ("PT", "UPT")


def never_runs(text: Optional[str]) -> bool:
    """True for a row under a constant-false guard (@!PT / @!UPT): it reads, writes and transfers
    nothing."""
    g = _GUARD_RE.match(text or "")
    return g is not None and g[1] == "!" and _constant(g[2])


def any_branch(text: Optional[str]) -> bool:
    """True for a BRA whose ``.ANY`` widens its guard over the warp: every active lane takes it, or none does,
    so it never splits them."""
    op, _o = _body(text)
    return bool(op) and op.split(".")[0] == "BRA" and "ANY" in op.split(".")[1:]


def guard_may_skip(text: Optional[str]) -> bool:
    """True when the row's guard may be false: any guard but @PT / @UPT (an unknown spelling may be
    false)."""
    g = _GUARD_RE.match(text or "")
    return g is not None and (g[1] == "!" or not _constant(g[2]))


def _false_operand(opnds: str) -> bool:
    return any(m.group(1) == "!" and m.group(3) == "T"
               for m in _PRED_OPND_RE.finditer(opnds))


def has_lane_predicate_operand(text: Optional[str]) -> bool:
    """Whether an operand other than the guard can select individual lanes, as in BRA !P2, label."""
    _op, opnds = _body(text)
    return any(m.group(2) == "P" and m.group(3) != "T" for m in _PRED_OPND_RE.finditer(opnds))


def may_skip(text: Optional[str]) -> bool:
    """True when the row may not take effect: guard_may_skip, a predicate operand, or a constant-
    false operand."""
    if guard_may_skip(text):
        return True
    _op, opnds = _body(text)
    return any(m.group(3) != "T" or m.group(1) == "!"
               for m in _PRED_OPND_RE.finditer(opnds))


def may_take(text: Optional[str]) -> bool:
    """False when the control transfer can never transfer (a constant-false guard or operand)."""
    if never_runs(text):
        return False
    _op, opnds = _body(text)
    return not _false_operand(opnds)


#: the roots whose predicate operand is their condition (``BRA P0``,
#: ``CALL.REL !PT``, ``RET.REL P0``): may_take reads it there
_COND_ROOTS = ("BRA", "JMP", "BRX", "JMX", "CALL", "RET")


def never_transfers(text: Optional[str], root: Optional[str] = None) -> bool:
    """True when the control row can never transfer, so a walk reads it as straight-line."""
    if root is None:
        op, _o = _body(text)
        root = op.split("?", 1)[0].split(".", 1)[0]
    if root.startswith(_COND_ROOTS):
        return not may_take(text)
    return never_runs(text)


def may_fall_through(text: Optional[str], root: Optional[str] = None) -> bool:
    """True when the transfer may not transfer, so its next row is live: may_skip, or a .DIV/.CONV
    branch (D128)."""
    if may_skip(text):
        return True
    op, _o = _body(text)
    parts = op.split("?", 1)[0].split(".")
    root = root or parts[0]
    return root.startswith(_BRANCH_ROOTS) and (
        "DIV" in parts[1:] or "CONV" in parts[1:])


@dataclass(frozen=True)
class DepbarForm:
    """One DEPBAR row's scoreboard wait as written. ``DEPBAR.LE SBn, k`` waits until at most k
    events are pending on index n; ``DEPBAR {..}`` waits until every listed index is empty; the
    combined ``DEPBAR.LE SBn, k, {..}`` is a .LE wait whose list drains nothing."""
    sb: Optional[int]          # the .LE scoreboard index, None for a bare set form
    count: Optional[int]       # the .LE immediate count, None for a register count or a bare set
    count_reg: Optional[str]   # "UR6" when the count is a register
    listed: frozenset          # the indices in {..}, empty when there is no list
    guarded: bool              # may_skip(text): a guard that may be false
    known: bool                # False for any DEPBAR spelling the grammar does not recognise


_SCOREBOARDS = 6               # SB0..SB5; a higher index is no scoreboard
_DEPBAR_SB_RE = re.compile(r"SB(\d+)$")
_UNSIGNED_LITERAL = re.compile(r"0[xX][0-9a-fA-F]+|\d+")
_DEPBAR_COUNT_REG_RE = re.compile(r"UR(?:\d+|Z)$")
_DEPBAR_SET_RE = re.compile(r"\{\s*(\d+(?:\s*,\s*\d+)*)\s*\}$")


def split_operands(text: Optional[str]) -> list:
    """An operand list split at the commas outside ``[]``, ``{}`` and ``()``, each operand stripped.

    DEPBAR's ``{4,3}``, an address ``[R1+0x10]``, ``c[0x0][0x160]`` and a relocation ``32@lo((s))``
    each stay one operand. Depth is clamped at 0, so a stray closer in typed text does not hide the
    commas after it. Empty operands are kept, and so is an empty tail after a trailing comma
    (``"A, "`` is ``["A", ""]``), so a reader that must refuse a malformed list can see it; an empty
    text has no operands. A caller that reads only real operands drops the empty ones itself."""
    out, depth, cur = [], 0, []
    for ch in text or "":
        if ch in "[{(":
            depth += 1
        elif ch in "]})":
            depth = max(0, depth - 1)
        if ch == "," and depth == 0:
            out.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
    tail = "".join(cur).strip()
    if tail or out:
        out.append(tail)
    return out


_GPR = re.compile(r"(U?R)(\d+|Z)")
_SUBREG_DEST = re.compile(r"U?R\d+\.\w")


def _unsigned(token: str) -> Optional[int]:
    """The assembler reads 017 as decimal 17, not octal."""
    if not _UNSIGNED_LITERAL.fullmatch(token):
        return None
    return int(token, 16 if token[:2].lower() == "0x" else 10)


def _mask_writes(dests, mask):
    """Each destination of a .256 load gets one nibble, the high one first."""
    if len(dests) != 2 or mask is None or mask > 255:
        return frozenset()
    named = set()
    for dest, nibble in zip(dests, (mask >> 4, mask & 15)):
        match = _GPR.fullmatch(dest)
        if match is None:
            return frozenset()
        kind, number = match.groups()
        if number != "Z":
            # Even an empty nibble names its base in nvdisasm's life ranges.
            base = int(number)
            named.update(f"{kind}{base + k}" for k in range(max(1, nibble.bit_count())))
    return frozenset(named)


def write_mask(text: str) -> Optional[frozenset[str]]:
    """Whole registers a mask permits a row to replace, or None for an ordinary write.

    An empty set means the row might leave every old value live. This is
    independent of the leading guard, which a caller may know to be true.
    """
    op, args = _body(text)
    if _SUBREG_DEST.match(args) or op.startswith("UTCATOMSWS"):
        return frozenset()
    if op.partition(".")[0] in ("MOV", "UMOV") and args.count(",") >= 2:
        ops = split_operands(args)
        if len(ops) > 2 and (len(ops) != 3 or _unsigned(ops[2]) != 15):
            return frozenset()
    if "[" not in args or ("256" not in op and "P" not in args):
        return None
    ops = split_operands(args.replace(".reuse", ""))
    for i, addr in enumerate(ops):
        if "[" not in addr:
            continue
        # A predicate after the address can suppress the load.
        # One before it can be a destination.
        tail = ops[i + 1:]
        if addr.startswith(("[", "desc[", "gdesc[")) and any(
                _PRED_OPND_RE.fullmatch(t) and t not in ("PT", "UPT") for t in tail):
            return frozenset()
        if "256" in op.split("."):
            masks = [t for t in tail if t not in ("PT", "UPT")]
            if len(masks) > 1:
                return frozenset()
            return _mask_writes(ops[:i], _unsigned(masks[0]) if masks else 255)
        break
    return None


def definite_writes(text: str, writes):
    """The subset of classified writes that fully replace their register if the guard holds."""
    if not writes:
        return writes
    mask = write_mask(text)
    return writes if mask is None else writes & mask


def depbar_form(text: Optional[str]) -> Optional[DepbarForm]:
    """The scoreboard wait of a DEPBAR row, or None when the row is not a DEPBAR (its opcode
    token, modifiers aside, is not DEPBAR: LDGDEPBAR and WARPGROUP.DEPBAR are not). A spelling
    outside the grammar, or one naming an index above SB5, comes back with known=False and every
    other field empty, so no reader drains or counts anything from it."""
    op, opnds = _body(text)
    if op.split("?", 1)[0].split(".", 1)[0] != "DEPBAR":
        return None
    guarded = may_skip(text)
    unknown = DepbarForm(None, None, None, frozenset(), guarded, False)
    ops = split_operands(opnds)
    listed = frozenset()
    if ops and ops[-1].startswith("{"):
        m = _DEPBAR_SET_RE.match(ops.pop())
        if m is None:
            return unknown
        listed = frozenset(int(x) for x in m.group(1).split(","))
    # the opcode token exactly as written: a `?` annotation or any other modifier is unknown
    if op == "DEPBAR" and not ops and listed:
        sb, count, count_reg = None, None, None
    elif op == "DEPBAR.LE" and len(ops) == 2 and (m := _DEPBAR_SB_RE.match(ops[0])):
        sb = int(m.group(1))
        if (count := _unsigned(ops[1])) is not None:
            count_reg = None
        elif _DEPBAR_COUNT_REG_RE.match(ops[1]):
            count, count_reg = None, ops[1]
        else:
            return unknown
    else:
        return unknown
    if any(b >= _SCOREBOARDS for b in listed | ({sb} if sb is not None else set())):
        return unknown
    return DepbarForm(sb, count, count_reg, listed, guarded, True)


def depbar_drains(form: Optional[DepbarForm], *, guard_on: bool = False) -> frozenset:
    """The indices the DEPBAR drains outright, like a wait bit: every index of a bare
    ``DEPBAR {..}``, or n for ``DEPBAR.LE SBn, 0x0`` (a combined form's list drains nothing).
    Empty for a counted wait, a guarded DEPBAR (it may not run) and an unknown spelling.
    ``guard_on`` says the caller knows the row's guard is true on every lane (a traced path),
    so a guarded DEPBAR runs and drains like an unguarded one."""
    if form is None or not form.known or (form.guarded and not guard_on):
        return frozenset()
    if form.sb is None:
        return form.listed
    return frozenset((form.sb,)) if form.count == 0 else frozenset()


def depbar_named(form: Optional[DepbarForm]) -> frozenset:
    """Every index the DEPBAR may wait on: the .LE index and the listed ones, or all six for a
    spelling the parser does not read. Empty when the row is not a DEPBAR."""
    if form is None:
        return frozenset()
    if not form.known:
        return frozenset(range(_SCOREBOARDS))
    return form.listed | ({form.sb} if form.sb is not None else frozenset())


def squash_ws(text: Optional[str], *, commas: bool = True) -> str:
    """Strip, drop trailing ``;``, collapse whitespace runs to one space and, with ``commas``,
    tighten `` ,`` to ``,``."""
    s = " ".join((text or "").strip().rstrip(";").split())
    return s.replace(" ,", ",") if commas else s


def norm_sass(s: str) -> str:
    """The audit comparison form of one disassembled SASS row."""
    s = s.strip()
    # nvdisasm offset prefix: /*0080*/  (gold rows are stored without it)
    if s.startswith("/*") and "*/" in s:
        s = s.split("*/", 1)[1].strip()
    s = s.rstrip(";").strip()
    # predicate prefix: collapse the gap right after @[!][U]P[T]
    if s.startswith("@"):
        i = 1
        if s[i:i + 1] == "!":
            i += 1
        if s[i:i + 1] == "U":
            i += 1
        if s[i:i + 1] == "P":
            i += 1
            if s[i:i + 1] == "T":
                i += 1
            j = i
            while j < len(s) and s[j].isspace():
                j += 1
            if j > i:
                s = s[:i] + " " + s[j:]
    # (*"..."*) annotations -> one space, surrounding whitespace eaten
    while True:
        a = s.find('(*"')
        b = s.find('"*)')
        if a == -1 or b == -1 or b <= a:
            break
        lo = a
        while lo > 0 and s[lo - 1].isspace():
            lo -= 1
        hi = b + 3
        while hi < len(s) and s[hi].isspace():
            hi += 1
        s = s[:lo] + " " + s[hi:]
    s = s.strip().rstrip(";").strip()
    # collapse internal whitespace runs + tighten ' ,'
    s = re.sub(r"\s+", " ", s)
    return s.replace(" ,", ",")


def absolute_targets(texts: Sequence[str],
                     addrs: Optional[Sequence[int]] = None) -> list:
    """texts with every PC-relative literal made absolute (row i at addrs[i], default 16*i). Our
    decoder and assembler spell a displacement; the scheduler of record reads an absolute pc
    (D152). Not idempotent: never pass nvdisasm's text."""
    texts = list(texts)
    if addrs is None:
        addrs = [16 * i for i in range(len(texts))]
    elif len(addrs) != len(texts):
        raise ValueError("absolute_targets: %d texts but %d addrs"
                         % (len(texts), len(addrs)))
    out = []
    for text, pc in zip(texts, addrs):
        m = PCREL_RE.match(text.strip())
        if m is not None:
            try:
                disp = int(m.group("target"), 0)
            except ValueError:            # a symbolic label: nothing to add
                out.append(text)
                continue
            v = pc + disp
            text = "%s%s%s" % (m.group("head"),
                               "-0x%x" % -v if v < 0 else "0x%x" % v,
                               m.group("tail"))
        out.append(text)
    return out


_RET_DISPLACEMENT = re.compile(
    r"^\s*(?:@!?U?P[0-6T]\s+)?RET\.REL(?:\.NODEC)?\s+R\d+\s+"
    r"(?P<base>-?0x[0-9a-fA-F]+|-?\d+)\s*;?\s*$")


def scheduler_targets(texts: Sequence[str], addrs: Optional[Sequence[int]] = None) -> list:
    """Prepare assembler or decoder rows for the scheduler. Never pass nvdisasm's absolute rows.

    In addition to the branch targets that absolute_targets resolves, disambiguate a RET.REL
    whose displacement is itself the first pc. The scheduler accepts either an absolute
    base or a displacement to that pc. A literal zero at pc 0x30 could therefore prove a return
    below the CALL even though the word adds 0x30 to the return register. Spell just that
    ambiguous base as the pc the word names. All other RET rows keep their original spelling.
    """
    out = absolute_targets(texts, addrs)
    first = addrs[0] if addrs is not None and len(addrs) else 0
    for i, text in enumerate(out):
        if "RET.REL" not in text:
            continue
        match = _RET_DISPLACEMENT.match(text)
        if match is None:
            continue
        disp = int(match.group("base"), 0)
        pc = addrs[i] if addrs is not None else 16 * i
        if disp == first and pc + disp != first:
            start, end = match.span("base")
            out[i] = text[:start] + hex(pc + disp) + text[end:]
    return out


#: an nvdisasm label reference: `@P0 BRA `(.L_x_3) ;`, `CALL.REL.NOINC
#: `($__internal_0_$__cuda_sm20_rcp_rn_f32_slowpath) ;`
LABEL_REF_RE = re.compile(r"`\(([\w$.]+)\)")
_LABEL_DEF_RE = re.compile(r"^\s*([\w$.]+):\s*$")
_LISTING_PC_RE = re.compile(r"/\*([0-9a-fA-F]{4,})\*/")
_SECTION_RE = re.compile(r"^\s*\.section\b")


def resolve_labels(listing: str) -> str:
    """An nvdisasm listing with each label reference replaced by its pc, the spelling the scheduler
    reads (D152). Labels resolve only within their own section; an undefined or doubly defined
    one stays and fails closed."""
    lines = listing.splitlines(keepends=True)
    at: dict = {}
    twice: set = set()
    pending: list = []
    last_pc = None
    sec = 0
    line_sec = []

    def bind(pc):
        for name in pending:
            key = (sec, name)
            if key in at:
                twice.add(key)
            at[key] = pc
        pending.clear()

    for line in lines:
        if _SECTION_RE.match(line):
            if pending and last_pc is not None:
                bind(last_pc + 16)
            pending.clear()
            last_pc = None
            sec += 1
            line_sec.append(sec)
            continue
        line_sec.append(sec)
        m = _LABEL_DEF_RE.match(line)
        if m:
            pending.append(m.group(1))
            continue
        m = _LISTING_PC_RE.search(line)
        if m:
            last_pc = int(m.group(1), 16)
            bind(last_pc)
    if pending and last_pc is not None:
        bind(last_pc + 16)

    def resolved(line, s):
        def sub(m):
            key = (s, m.group(1))
            if key not in at or key in twice:
                return m.group(0)
            return "0x%x" % at[key]
        return LABEL_REF_RE.sub(sub, line)
    return "".join(resolved(line, s) if "`(" in line else line
                   for line, s in zip(lines, line_sec))
