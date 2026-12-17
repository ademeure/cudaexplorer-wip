"""Matcher: cubin + ``inline_sass@1`` manifest -> matched block instances (docs/INLINE_SASS_CONTRACT.md §4).

ptxas folds each marker's shared offset into an LDS/STS immediate; this module reads the offsets back and
learns, per instance, which registers hold each bound variable and which rows the patch replaces. Every
check fails closed with an ``InlineSassError`` whose code is in ``REFUSAL_CODES``.
"""
from __future__ import annotations

import functools
import re
import struct
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable, Dict, FrozenSet, Iterable, List, Optional, Sequence, Set, Tuple

from ..sasstext import base_opcode as _base_opcode
from rsi_core import serve_mode
from rsi_core.elf_sections import sections as elf_sections
from rsi_core.sass_text import guard_may_skip, may_fall_through, may_take, never_runs

from . import jumptables as _jt
from .conditionals import written_rows
from .errors import InlineSassError
from .manifest import Block, Manifest, sha256_hex
from .syntax import sync_barrier_id

if TYPE_CHECKING:
    from .calls import CallSite

# What a live-after predicate the region writes does. "warn" is the default: a predicate cannot be bound
# (markers carry 32-256 bits), regflow keeps a predicated def live long after it is dead, and the only
# predicate a marker loop writes is its back-edge condition, which _classify_scaffold proves clock-derived.
PRED_LIVE_OUT = ("warn", "refuse")
DEFAULT_PRED_LIVE_OUT = "warn"

_PRED_UNIT_RE = re.compile(r"^U?P\d+$")

REFUSAL_CODES = (
    "marker_outside_region", "partial_instance", "instance_count_mismatch",
    "guarded_marker", "unresolvable_base", "width_mismatch",
    "foreign_row_in_region", "live_out_def_in_region", "multi_entry_region",
    "two_blocks_one_loop", "refused_function_shape", "live_hoisted_scaffold",
    "cfg_unresolved", "liveness_structural", "marker_base_not_uniform",
    "lineinfo_mismatch", "computed_descriptor", "cubin_sha_mismatch",
    "liveness_opaque", "call_unsummarised", "lane_guard",
)


@dataclass
class FunctionRows:
    """One function's decoded rows in program order. ``texts`` keep nvdisasm's label form; ``labels`` maps a
    label to the row it precedes (``len(texts)`` after the last row)."""
    name: str
    texts: List[str]
    ics: List[Optional[int]]
    addrs: List[int]
    labels: Dict[str, int]
    lines: List[Optional[int]] = field(default_factory=list)
    regcount: Optional[int] = None
    jump_tables: Any = None  # jumptables.JumpTables on the cubin path; None = no record read
    # the pcs EIATTR_SYSCALL_OFFSETS lists: ptxas's calls to system routines (calls.call_sites)
    syscall_pcs: FrozenSet[int] = frozenset()
    kernel_entry: bool = False

    def __post_init__(self):
        if not self.lines:
            self.lines = [None] * len(self.texts)

    def origin(self, i: int) -> str:
        return "0x%x" % self.addrs[i]

    def label_rows(self) -> Dict[int, List[str]]:
        out: Dict[int, List[str]] = {}
        for name, idx in self.labels.items():
            out.setdefault(idx, []).append(name)
        return out

    def regflow_texts(self) -> List[str]:
        """Rows with label references replaced by target addresses, as regflow and sass_sched.cfg read them
        (:func:`label_texts`); a label after the last row names the address past it."""
        n = len(self.addrs)
        return label_texts(self.texts, {name: self.addrs[i] if i < n else 16 * n
                                        for name, i in self.labels.items() if i <= n})


@dataclass
class DescriptorFacts:
    ur: Optional[int]                 # the ONE desc[URn] used by the function (None = no global traffic)
    load_row: Optional[int]           # row of the (LDCU|ULDC).64 URn, c[0x0][slot] that dominates the region
    slot: Optional[int]               # constant slot (varies by arch; never hard-coded)
    mnemonic: Optional[str]           # "LDCU.64" | "ULDC.64" (copied from the load row)
    distinct_urs: List[int] = field(default_factory=list)   # >1 -> desc[AUTO] refuses (v1)
    # sm_80/86/87/89 (docs/INLINE_SASS.md §22): the uses were read from the instruction words (the text never
    # prints the descriptor there); False on such an arch means the uses are unknown, never "none"
    from_words: bool = False
    # each UR's rows (origins), so a descriptor_ambiguous refusal can name them
    ur_rows: Dict[int, List[str]] = field(default_factory=dict)
    # the computed_descriptor or hidden_desc_unread refusal (to_payload()), deferred to a block that needs the
    # descriptor so a block that never reads it (a compute-only block, or one next to a printf) still builds
    refusal: Optional[Dict[str, Any]] = None


@dataclass
class BoundVar:
    name: str
    role: str                                   # in | out | inout
    width: int                                  # 32/64/128/256 (learned or declared)
    regs: Tuple[str, ...]                       # 32-bit units in order; ("RZ",) sentinel possible for in
    entry_regs: Optional[Tuple[str, ...]]       # inout: STS source units when they differ from regs
    marker_rows: Dict[str, List[int]]           # kind -> row indices (part order)
    # out/inout: per 32-bit unit, each register the loaded value passes through inside the loop and the row
    # that writes it there (the load's destination first), when a copy carries it on;
    # region._rebind_live_chain binds the one the code after the loop reads
    chain: Optional[Tuple[Tuple[Tuple[str, int], ...], ...]] = None
    # the one line the compiled file's table gives every marker row: the binder's own marker lambda's
    # line, narrower than 256 bits (rewrite._gen_block), so the bind tags the binder's replayed rows with
    # it (patch._rows_of, contract §13 D7); None without lineinfo, for a shared 256-bit helper or rows that
    # disagree
    home_line: Optional[int] = None


@dataclass
class Instance:
    block_id: int
    function: str
    index: int                                  # program order within the function
    region: Tuple[int, int]                     # row indices [lo, hi] inclusive: label row .. back-edge BRA
    region_origins: Tuple[str, str]             # "0x.." of lo and hi (recipe selectors)
    binders: Dict[str, BoundVar]
    scaffold_rows: List[int]                    # every non-marker row of the region (row_kinds names each one's kind)
    hoisted_scaffold: List[int]                 # rows above the label that die with the patch (verified dead)
    facts: Any                                  # regflow_edge.RegionFacts (None when regflow=False)
    desc: Optional[DescriptorFacts]
    id_rows: List[int] = field(default_factory=list)          # the block-id marker row(s)
    row_kinds: Dict[int, str] = field(default_factory=dict)   # row -> its kind (region._classify_scaffold)
    input_loads: List[str] = field(default_factory=list)     # replayed first: sunk loads, the reported case constants, frame row
    warnings: List[str] = field(default_factory=list)        # what the match and region checks said of it
    # array binders by name (docs/INLINE_SASS.md §26): the shape learned from the slots; `binders` holds each
    # element (or _x128 group) under its own name, `v[3]` (`v.q1`)
    arrays: Dict[str, Any] = field(default_factory=dict)
    # the first and last line of each run of rows the preprocessor dropped here (conditionals.live_block)
    dropped: Tuple[Tuple[int, int], ...] = ()
    # origins of the kernel's own BRAs to the region's first row (region._entry_branches proved them); the
    # replace_region op keeps that row's origin on an entry row for them (a NOP, or the row's own YIELD)
    entry_branches: Tuple[str, ...] = ()
    # hoisted `UMOV URn, URZ|imm` rows above the label whose URn the code after the loop reads, kept as the
    # compiler's code (region._keeps_hoisted); the patch puts them in the dead-producer sweep's keep set
    hoisted_kept: Tuple[int, ...] = ()


@dataclass
class MatchResult:
    instances: List[Instance]
    warnings: List[str]
    functions: Dict[str, FunctionRows]
    timings_ms: Dict[str, Any] = field(default_factory=dict)


_GUARD_RE = re.compile(r"^@(!?U?P\w+)\s+")
#: a label reference in a row, whatever the label: a branch's `(.L_x_3)`, ptxas's internal subroutine that a
#: CALL.REL.NOINC enters, `($__internal_0_$__cuda_sm20_rcp_rn_ftz_f32_slowpath)`, or the function's own name
#: in a RET.REL.NODEC, `(softmax_rows)`
_LABEL_REF_RE = re.compile(r"`\(([^)]+)\)")
_HEX_TGT_RE = re.compile(r"\b(0x[0-9a-fA-F]+)\s*$")
_ADDR_RE = re.compile(
    r"^\[(?P<base>U?R\w+?)(?:\.\w+)?"
    r"(?:\+(?P<reg2>U?R\w+?)(?:\.\w+)?)?"
    r"(?:\+(?P<imm>-?0x[0-9a-fA-F]+|-?\d+))?\]$")
# ptxas' absolute form `LDS R5, [0xd]` (always on sm_8x) resolves like a known UR base of 0.
_ABS_ADDR_RE = re.compile(r"^\[(?P<imm>-?0x[0-9a-fA-F]+|-?\d+)\]$")
_REG_RE = re.compile(r"^(?P<cls>UR|R)(?P<n>\d+)$")
# a memory descriptor, not UTCHMMA/HGMMA's gdesc[]/idesc[] (ktime._DESC_USE)
_DESC_USE_RE = re.compile(r"(?<![\w.])desc\[UR(\d+)\]")
_DESC_LOAD_RE = re.compile(r"^(LDCU|ULDC)\.64 UR(\d+), c\[0x0\]\[(0x[0-9a-fA-F]+)\]$")
_UR_TOK_RE = re.compile(r"^UR(\d+)$")
_R_TOK_RE = re.compile(r"^R(\d+)$")

# Function shapes the length-edit lanes refuse (contract §4.2 step 5).
_REFUSED_ROOTS = ("BRX", "BRXU", "JMX", "JMXU", "JMP", "CALL", "CALLU", "CALLA",
                  "RET", "RETU", "LONGJMP")
_CLOCK_ROOTS = ("CS2R", "CS2UR")
_CLOCK_CONSUMERS = ("LOP3", "ULOP3", "ISETP", "PLOP3", "UISETP", "UPLOP3")
_FENCE_ROOTS = ("MEMBAR",)
_SUBWORD_MODS = ("U16", "S16", "U8", "S8", "16", "8")


def _split_row(text: str) -> Tuple[Optional[str], str, List[str]]:
    """(guard, opcode, operands). Operands split on top-level commas only."""
    guard, op, ops = _split_parts(text)
    return guard, op, list(ops)


# The matcher reads every row of a function many times in one match, so a parse is kept per text (pure);
# 16384 texts cover the largest kernels in a few MB. A guest build's worker keeps it for one build, since a row's
# text holds a visitor's immediates (serve_mode.clear_at_sweep, below).
@functools.lru_cache(maxsize=1 << 14)
def _split_parts(text: str) -> Tuple[Optional[str], str, Tuple[str, ...]]:
    t = text.strip().rstrip(";").strip()
    guard = None
    m = _GUARD_RE.match(t)
    if m:
        guard = m.group(1)
        t = t[m.end():]
    parts = t.split(None, 1)
    if not parts:
        return guard, "", ()
    op = parts[0]
    rest = parts[1] if len(parts) > 1 else ""
    ops: List[str] = []
    depth = 0
    cur = []
    for ch in rest:
        if ch in "[{(":
            depth += 1
        elif ch in "]})":
            depth -= 1
        if ch == "," and depth == 0:
            ops.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
    tail = "".join(cur).strip()
    if tail:
        ops.append(tail)
    if op.split(".", 1)[0] != "NOP" and _base_opcode(text) == "NOP":
        # a control row that can never transfer reads NOP, as sasstext.base_opcode reads it
        op = "NOP"
    return guard, op, tuple(ops)


serve_mode.clear_at_sweep(_split_parts.cache_clear)


def _root(op: str) -> str:
    return op.split(".", 1)[0]


def _mods(op: str) -> List[str]:
    return op.split(".")[1:]


def _reg_token(tok: str) -> str:
    return tok.split(".", 1)[0].strip()


def _units(tok: str, width: int) -> Tuple[str, ...]:
    """32-bit units of a register operand at ``width`` bits. RZ stays RZ."""
    r = _reg_token(tok)
    k = max(1, width // 32)
    if r == "RZ":
        return ("RZ",) * k
    m = _REG_RE.match(r)
    if not m:
        return (r,) * k
    base = int(m.group("n"))
    return tuple("%s%d" % (m.group("cls"), base + j) for j in range(k))


def label_texts(texts: Iterable[str], addr_of: Dict[str, int],
                on_unknown: Optional[Callable[[str], None]] = None) -> List[str]:
    """``texts`` with every label reference whose label ``addr_of`` maps replaced by that byte address, the
    form regflow and sass_sched.cfg read. Every label counts, not only the ``.L_`` ones: a CALL into ptxas's
    internal subroutine left in label form names no row, so the barrier walk lets its callee land anywhere
    and every BSYNC after it goes unresolved. A label ``addr_of`` lacks, such as the function's own
    name in a RET.REL.NODEC, stays as text; ``on_unknown(label)`` sees each one first and may refuse."""
    def sub(m: "re.Match") -> str:
        name = m.group(1)
        if name in addr_of:
            return "0x%x" % addr_of[name]
        if on_unknown is not None:
            on_unknown(name)
        return m.group(0)
    return [_LABEL_REF_RE.sub(sub, t) for t in texts]


def _branch_target(text: str, rows: FunctionRows) -> Optional[int]:
    """Row index a label/hex-targeted row points at, or None."""
    m = _LABEL_REF_RE.search(text)
    if m:
        name = m.group(1)
        if name not in rows.labels:
            raise InlineSassError(
                "cfg_unresolved",
                f"function {rows.name}: row {text!r} targets label {name!r} which is not "
                f"defined in the function; the fix: decode with labels (nvtools.disasm "
                f"include_labels=True) or repair the label table",
                detail={"function": rows.name, "label": name})
        return rows.labels[name]
    m = _HEX_TGT_RE.search(text)
    if m:
        a = int(m.group(1), 16)
        for i, x in enumerate(rows.addrs):
            if x == a:
                return i
        if a == 16 * len(rows.addrs):
            return len(rows.addrs)
        raise InlineSassError(
            "cfg_unresolved",
            f"function {rows.name}: row {text!r} targets address {m.group(1)} which is not "
            f"an instruction boundary of the function",
            detail={"function": rows.name, "target": a})
    return None


class _Unknown:
    __slots__ = ()

    def __repr__(self):
        return "?"


UNKNOWN = _Unknown()


def _ur_defs(op: str, ops: List[str]) -> List[int]:
    """URs a row writes, by destination position (a predicate destination shifts it to the second operand).
    Over-reporting only makes a base unknown, which refuses. A ``.WIDE`` result is a pair (r1:
    ``UIMAD.WIDE.U32 UR8`` writes UR9 too)."""
    if not ops:
        return []
    dest = ops[0]
    if re.match(r"^!?U?P\w+$", dest) and len(ops) > 1:
        dest = ops[1]
    m = _UR_TOK_RE.match(_reg_token(dest))
    if not m:
        return []
    n = int(m.group(1))
    mods = _mods(op)
    root = _root(op)
    if "128" in mods:
        k = 4
    elif "64" in mods or "TRANS64" in mods or "WIDE" in mods \
            or (root == "CS2UR" and "32" not in mods):
        k = 2
    else:
        k = 1
    return [n + j for j in range(k)]


def _parse_imm(tok: str) -> Optional[int]:
    t = tok.strip()
    try:
        if t.lower().startswith("-0x"):
            return -int(t[3:], 16)
        if t.lower().startswith("0x"):
            return int(t, 16)
        return int(t)
    except ValueError:
        return None


def ur_const_transfer(state: Dict[int, Any], text: str) -> Dict[int, Any]:
    guard, op, ops = _split_row(text)
    defs = _ur_defs(op, ops)
    if not defs or never_runs(text):
        return state        # `@!UPT UMOV`: never runs, defines nothing
    new = dict(state)
    for n in defs:
        new[n] = UNKNOWN
    if guard_may_skip(text):
        return new          # a guard that may be false: unknown (`@UPT` runs)
    if _root(op) == "UMOV" and len(ops) == 2 and len(defs) == 1:
        src = ops[1].strip()
        if src == "URZ":
            new[defs[0]] = 0
        else:
            m = _UR_TOK_RE.match(src)
            if m:
                new[defs[0]] = state.get(int(m.group(1)), UNKNOWN)
            else:
                v = _parse_imm(src)
                new[defs[0]] = UNKNOWN if v is None else v
    return new


def ur_const_meet(a: Dict[int, Any], b: Dict[int, Any]) -> Dict[int, Any]:
    out: Dict[int, Any] = {}
    for k in set(a) | set(b):
        va, vb = a.get(k, UNKNOWN), b.get(k, UNKNOWN)
        out[k] = va if (va is not UNKNOWN and vb is not UNKNOWN and va == vb) else UNKNOWN
    return out


# Real ptxas output settles in about loop-nesting-depth passes; hitting the cap refuses (stale state).
UR_CONST_MAX_PASSES = 64

#: the ways ptxas writes 0 to one ordinary register (exact opcode, sources), and to an aligned register pair
_ZERO_32 = {("MOV", ("RZ",)), ("IMAD.MOV.U32", ("RZ", "RZ", "RZ")),
            ("HFMA2", ("-RZ", "RZ", "0", "0")), ("HFMA2.MMA", ("-RZ", "RZ", "0", "0"))}
_ZERO_64 = {("CS2R", ("SRZ",)), ("MOV.64", ("RZ",))}
#: roots whose only register result is their first operand (the second, after a predicate result), as wide as
#: their modifiers spell. A row of another root with a register result may write more registers than it
#: spells (HMMA and LDSM write four, DADD a pair, an F2FP unpack two), so it forgets every register's zero.
_R_SPELLED_ROOTS = frozenset(
    "MOV IMAD IADD IADD3 IADD32I LEA LOP3 LOP32I SHF SEL FSEL IMNMX VIMNMX FMNMX FADD FMUL FFMA FADD32I "
    "FMUL32I FFMA32I HFMA2 HADD2 HMUL2 MUFU F2F F2I I2F I2FP PRMT POPC FLO BREV BMSK SGXT IABS S2R CS2R "
    "LDS LDG LDC LD LDL SHFL VOTE MATCH P2R".split())


def _r_defs(op: str, ops: List[str]) -> Optional[List[int]]:
    """The ordinary registers a row may write, or None when its text does not bound them (a 256-bit load
    names two register groups: ``LDG.E.ENL2.256 R4, R16, ...``). Over-reporting only makes a base unknown,
    which refuses."""
    if not ops:
        return []
    dest = ops[0]
    if re.match(r"^!?U?P\w+$", dest) and len(ops) > 1:
        dest = ops[1]
    tok = _reg_token(dest)
    m = _R_TOK_RE.match(tok)
    if not m and tok != "RZ":
        return []
    root, mods = _root(op), _mods(op)
    if root not in _R_SPELLED_ROOTS or "256" in mods:
        return None     # RZ first too: `LDG.E.ENL2.256 RZ, R12, ...` still writes R12's group
    if not m:
        return []
    if "128" in mods:
        k = 4
    elif any("64" in md for md in mods) or "WIDE" in mods or (root == "CS2R" and "32" not in mods):
        k = 2           # .64, .U64, .F64, .S64 and .WIDE results are pairs, and so is CS2R's
    else:
        k = 1
    n = int(m.group(1))
    return [n + j for j in range(k)]


def r_const_transfer(state: Dict[int, Any], text: str) -> Dict[int, Any]:
    """The ordinary registers proven 0 after ``text`` (a key that maps to 0; a missing key, or the UNKNOWN a join
    adds, is unknown), from ptxas's zero spellings only
    (``MOV R12, RZ``, ``HFMA2 R12, -RZ, RZ, 0, 0``, ``CS2R R12, SRZ``, a ``MOV`` or ``IMAD.MOV.U32`` of 0x0;
    the reported case). Only 0 is kept: a marker base needs nothing else, and 0 + imm is the address whatever a scale
    suffix or a 32-bit wrap would do to another base. A CALL forgets every register, because its callee may
    write any."""
    _guard, op, ops = _split_row(text)
    if never_runs(text):
        return state
    if _root(op).startswith("CALL"):
        return {}
    defs = _r_defs(op, ops)
    if defs is None:
        return {}
    if not defs:
        return state
    new = dict(state)
    for n in defs:
        new.pop(n, None)    # unknown: the key goes, so the state stays small
    if guard_may_skip(text):
        return new          # a guard that may be false: unknown
    srcs = tuple(ops[1:])
    if (op, srcs) in _ZERO_32 and len(defs) == 1:
        new[defs[0]] = 0
    elif (op, srcs) in _ZERO_64 and len(defs) == 2 and defs[0] % 2 == 0:
        new[defs[0]] = new[defs[1]] = 0
    elif len(defs) == 1 and ((op == "MOV" and len(srcs) == 1)
                             or (op == "IMAD.MOV.U32" and len(srcs) == 3 and srcs[:2] == ("RZ", "RZ"))) \
            and _parse_imm(srcs[-1]) == 0:
        new[defs[0]] = 0
    return new


def _ur_constants(rows: FunctionRows, *, transfer=ur_const_transfer, what: str = "uniform-register",
                  extra_succ: Optional[Dict[int, List[int]]] = None) -> List[Dict[int, Any]]:
    """Per row: the known constant of every UR on entry, by forward dataflow over direct control flow (a
    linear scan is wrong at a join, where two paths can set one UR to two constants). With
    ``transfer=r_const_transfer`` and ``extra_succ``, the ordinary registers' instead (_r_constants): those
    edges are added, and every row the CFG does not reach from the entry starts with nothing known."""
    n = len(rows.texts)
    succ: List[List[int]] = [[] for _ in range(n)]
    for i, js in (extra_succ or {}).items():
        succ[i].extend(j for j in js if j < n)
    for i, t in enumerate(rows.texts):
        guard, op, ops = _split_row(t)
        root = _root(op)
        if root == "EXIT" or root.startswith("RET"):
            # An EXIT ends the path unless conditional (@P0 EXIT, or a predicate operand). So does a RET: the
            # row after it is another function body, entered only by its own CALL (otherwise a callee's
            # loads were read as the next callee's).
            if may_fall_through(t) and i + 1 < n:
                succ[i].append(i + 1)
            continue
        if root == "BRA":
            tgt = _branch_target(t, rows)
            if tgt is not None and tgt < n and may_take(t):   # @!PT / !UPT: never taken
                succ[i].append(tgt)
            # a conditional BRA keeps its fallthrough (rsi_core.sass_text.may_fall_through, D128)
            if may_fall_through(t) and i + 1 < n:
                succ[i].append(i + 1)
            continue
        if root in _jt.INDIRECT_ROOTS:
            # a jump table goes to every proven case head
            succ[i].extend(x for x in _jt.landing_rows(rows, i) if x < n)
            if may_fall_through(t) and i + 1 < n:
                succ[i].append(i + 1)
            continue
        if root == "BSSY":
            # A BSSY's reconvergence point is an extra join edge; over-joining only makes constants unknown.
            tgt = _branch_target(t, rows)
            if tgt is not None and tgt < n:
                succ[i].append(tgt)
            if i + 1 < n:
                succ[i].append(i + 1)
            continue
        if i + 1 < n:
            succ[i].append(i + 1)
    pred: List[List[int]] = [[] for _ in range(n)]
    for i, ss in enumerate(succ):
        for s in ss:
            pred[s].append(i)
    from .calls import _call_ur_kills
    # A CALL falls through, but its callee's UR writes are unknown after it (INLINE_SASS_CALLS.md §3).
    call_kills = _call_ur_kills(rows)
    entries = {i for i in range(n) if i == 0 or not pred[i]}
    if extra_succ is not None:
        # Every row the entry does not reach starts with nothing known: dead rows after an
        # EXIT, or a callee only a CALL read as leaving the function names. If such rows' first row is a loop
        # head, its loop's edge in means it is no entry, so it would never be visited and its edges would
        # carry nothing.
        reached, stack = set(), [0] if n else []
        while stack:
            i = stack.pop()
            if i not in reached:
                reached.add(i)
                stack.extend(succ[i])
        entries |= set(range(n)) - reached
    # Unvisited rows are TOP, not UNKNOWN: a loop head meets its back edge before that edge is computed.
    ins: List[Optional[Dict[int, Any]]] = [None] * n
    outs: List[Optional[Dict[int, Any]]] = [None] * n
    changed = True
    passes = 0
    while changed and passes < UR_CONST_MAX_PASSES:
        changed = False
        passes += 1
        for i in range(n):
            st: Optional[Dict[int, Any]] = None
            if i in entries:
                st = {}
            for p in pred[i]:
                po = outs[p]
                if po is None:
                    continue
                st = dict(po) if st is None else ur_const_meet(st, po)
            if st is None:
                continue            # unreachable so far
            o = transfer(st, rows.texts[i])
            if i in call_kills:
                urs = call_kills[i]
                o = {} if urs is None else {k: (UNKNOWN if k in urs else v) for k, v in o.items()}
            if st != ins[i] or o != outs[i]:
                ins[i], outs[i] = st, o
                changed = True
    if changed:
        raise InlineSassError(
            "cfg_unresolved",
            f"function {rows.name}: the {what} constant analysis did not settle within "
            f"{UR_CONST_MAX_PASSES} passes over {n} rows; the control flow is too tangled to resolve marker "
            "bases. The fix: simplify the branches around the marker loop, or report the kernel shape",
            detail={"function": rows.name, "rows": n, "passes": passes})
    return [x if x is not None else {} for x in ins]


def _sync_succ(rows: FunctionRows) -> Optional[Dict[int, List[int]]]:
    """``{row: successors}`` for the transfers the URs' CFG leaves out, over-approximated (sass_sched/cfg.py
    pairs them exactly): a BSYNC may resume at any BSSY's target, a WARPSYNC.COLLECTIVE goes to its label
    when the warp has not converged, an ENDCOLLECTIVE may go back to any WARPSYNC.COLLECTIVE or on to its
    label, and a CALL goes to its callee. A callee in this function's rows (calls.local_callee) carries its
    own BSYNC and ENDCOLLECTIVE edges, so its CALL gets only the edge to its entry. A callee outside them may
    BSYNC a barrier this function set or end its collective region, so its CALL may come back at any of
    those. A barrier a BMOV moves still comes from a BSSY, here or in another function. None, so nothing is
    proven 0, when such a row names no target, a CALL may enter any row, a BSYNC or ENDCOLLECTIVE has
    nothing in the function to pair with, sasstext.base_opcode reads some row's root otherwise, or a row's
    opcode token holds a "?".
    Over-joining only makes a register unknown, which refuses."""
    from .calls import ANY_ROW, local_callee
    roots = [_root(_split_row(t)[1]) for t in rows.texts]
    # A row whose root sasstext.base_opcode reads otherwise may be a control row these edges and r_const_transfer
    # miss: a "?" glued to the opcode (`ENDCOLLECTIVE?` may still go on to its label) or a guard _GUARD_RE does
    # not parse (`@ PT CALL.ABS.NOINC R4` still calls). So may a row whose opcode token holds a "?" anywhere:
    # `WARPSYNC.COLLECTIVE?` reads WARPSYNC both ways, but _mods reads no COLLECTIVE. Nothing is proven then
    # (lr7).
    if any(_base_opcode(t).rstrip(";") != root or "?" in _split_row(t)[1] for t, root in zip(rows.texts, roots)):
        return None
    resume: List[int] = []
    collective: Dict[int, int] = {}     # WARPSYNC.COLLECTIVE row -> its label's row
    for i, (t, root) in enumerate(zip(rows.texts, roots)):
        if root == "BSSY" or (root == "WARPSYNC" and "COLLECTIVE" in _mods(_split_row(t)[1])):
            tgt = _branch_target(t, rows)
            if tgt is None:
                return None
            if root == "BSSY":
                resume.append(tgt)
            else:
                collective[i] = tgt
    if ("BSYNC" in roots and not resume) or ("ENDCOLLECTIVE" in roots and not collective):
        return None
    out: Dict[int, List[int]] = {w: [tgt] for w, tgt in collective.items()}
    back = sorted(set(collective) | set(collective.values()))
    for i, root in enumerate(roots):
        if root == "BSYNC":
            out[i] = resume
        elif root == "ENDCOLLECTIVE":
            out[i] = back
        elif root.startswith("CALL"):
            entry = local_callee(rows, i)
            if entry == ANY_ROW:
                return None
            out[i] = [entry] if entry is not None else resume + back
    return out


def _r_constants(rows: FunctionRows) -> List[Dict[int, Any]]:
    """Per row: the ordinary registers proven 0 on entry, by the URs' dataflow with the edges of _sync_succ
    added. A CALL forgets every register in r_const_transfer, so the URs' call kills leave nothing more to
    change."""
    extra = _sync_succ(rows)
    if extra is None:
        return [{} for _ in rows.texts]     # a transfer to a row the text does not name: nothing is proven 0
    return _ur_constants(rows, transfer=r_const_transfer, what="ordinary-register", extra_succ=extra)


@dataclass
class _MarkerRow:
    row: int
    off: int
    block_id: int
    binder: Optional[str]
    kind: str
    part: int
    is_store: bool
    width: int
    data: str               # the data register token (STS source / LDS dest)
    guard: Optional[str]


def _marker_width(op: str) -> int:
    mods = _mods(op)
    if "128" in mods:
        return 128
    if "64" in mods:
        return 64
    return 32


def holds_markers(rows: FunctionRows, manifest: Manifest) -> bool:
    """Does ``rows`` hold a marker row of one of ``manifest``'s blocks, by the lenient scan? Raises what
    the scan cannot read, such as a switch's indirect branch when ``rows`` carries no jump tables."""
    return bool(_find_markers(rows, manifest, lenient=True)[0])


def _find_markers(rows: FunctionRows, manifest: Manifest, lenient: bool = False,
                  consts: Optional[List[Dict[int, Any]]] = None
                  ) -> Tuple[List[_MarkerRow], List[Tuple[int, str]]]:
    """-> (markers, LDS/STS rows whose shared address cannot be computed). A marker can hide in an
    unresolved row, so a zero-instance block counts as compiled out only when there are none.
    ``lenient``: a row the matcher would refuse (a register base at a marker offset, which ordinary
    byte-array code also makes) counts as unresolved instead."""
    index = manifest.offset_index()
    consts = consts if consts is not None else _ur_constants(rows)
    r_consts: Optional[List[Dict[int, Any]]] = None      # computed at the first register base that needs it
    out: List[_MarkerRow] = []
    unresolved: List[Tuple[int, str]] = []
    for i, text in enumerate(rows.texts):
        try:
            guard, op, ops = _split_row(text)
            root = _root(op)
            if root not in ("LDS", "STS"):
                continue
            if len(ops) < 2:
                unresolved.append((i, text))     # malformed row: cannot rule out a marker
                continue
            # The rewriter makes every marker a .u32, .u64 or .v4.u32 shared access, and Manifest.validate
            # refuses a manifest of any other rewriter, so a byte or half-word row is the kernel's own
            # traffic, such as s[1] or s[i + 1]: never a marker and never refused. It is
            # still an unresolved row at a marker offset or an unknown address, so a block left with no
            # instance is not taken for compiled out while a narrowed copy of its markers could be there.
            narrow = any(md in _SUBWORD_MODS for md in _mods(op))
            is_store = root == "STS"
            addr = ops[0] if is_store else ops[1]
            data = ops[1] if is_store else ops[0]
            addr_c = addr.replace(" ", "")
            m = _ADDR_RE.match(addr_c)
            if not m:
                am = _ABS_ADDR_RE.match(addr_c)
                if am is None:
                    unresolved.append((i, text))     # address form the matcher cannot parse
                    continue
                # `[imm]`: an absolute address, judged like a resolved [URn+imm] base.
                off = _parse_imm(am.group("imm"))
                if off is None or off not in index:
                    continue
                if narrow:
                    unresolved.append((i, text))
                    continue
                block_id, binder, kind, part = index[off]
                width = _marker_width(op)
                out.append(_MarkerRow(row=i, off=off, block_id=block_id, binder=binder,
                                      kind=kind, part=part, is_store=is_store, width=width,
                                      data=data, guard=guard))
                continue
            base, reg2, imm_s = m.group("base"), m.group("reg2"), m.group("imm")
            imm = 0 if imm_s is None else (_parse_imm(imm_s) or 0)
            um = _UR_TOK_RE.match(base)
            if um is None:
                # [Rn+imm] base: real shared traffic, unless the immediate is one of ours
                rm = _R_TOK_RE.match(base)
                if imm in index and reg2 is None and not narrow and rm is not None:
                    # ptxas can hold a block's placeholder base in an ordinary register, as the 0 it sets just
                    # before the block's first marker (`HFMA2 R12, -RZ, RZ, 0, 0` then `STS [R12+0x5], R3`).
                    # A register proven 0 here makes the address the marker offset itself, and a 32-bit or wider
                    # access at a marker offset (1 + 4k) is unaligned, so it is never the kernel's own.
                    if r_consts is None:
                        # every register unknown if the analysis refuses, for the lenient scan; a strict scan
                        # refuses with the analysis's own cfg_unresolved
                        r_consts = [{}] * len(rows.texts)
                        r_consts = _r_constants(rows)
                    if r_consts[i].get(int(rm.group(1)), UNKNOWN) == 0:
                        block_id, binder, kind, part = index[imm]
                        out.append(_MarkerRow(row=i, off=imm, block_id=block_id, binder=binder, kind=kind,
                                              part=part, is_store=is_store, width=_marker_width(op), data=data,
                                              guard=guard))
                        continue
                if imm in index and reg2 is None and not narrow:
                    # Otherwise ptxas may hold the marker base in an ordinary register in a loop it keeps, and a
                    # rebuild cannot help. The kernel's own 32-bit access can also land there, such as a
                    # load off a byte-adjusted pointer, and nothing the matcher reads tells the two apart, so
                    # the reference's words for this code say both and give the loop's fix.
                    from .reference import REFUSALS
                    _stage, what, fix = REFUSALS["marker_base_not_uniform"]
                    raise InlineSassError(
                        "marker_base_not_uniform",
                        f"function {rows.name}: row {rows.origin(i)} {text!r} carries marker offset "
                        f"{imm:#x} on the ordinary register {base}. {what} The fix: {fix[0].lower()}{fix[1:]}",
                        detail={"function": rows.name, "row": i, "offset": imm}, hint=fix)
                unresolved.append((i, text))     # register-held address: value unknown
                continue
            n = int(um.group(1))
            if base == "URZ":
                val = 0
            else:
                val = consts[i].get(n, UNKNOWN)
            if reg2 is not None:
                val = UNKNOWN
            if val is UNKNOWN:
                if imm in index and not narrow:
                    from .reference import REFUSALS
                    _stage, what, fix = REFUSALS["unresolvable_base"]
                    raise InlineSassError(
                        "unresolvable_base",
                        f"function {rows.name}: row {rows.origin(i)} {text!r} carries marker offset "
                        f"{imm:#x} on {base}, which is not a known constant at that row (a placeholder "
                        f"base comes from UMOV URn, URZ|imm; the kernel's own load off a pointer a "
                        f"kernel argument moves does not). {what} The fix: {fix[0].lower()}{fix[1:]}",
                        detail={"function": rows.name, "row": i, "offset": imm, "base": base}, hint=fix)
                unresolved.append((i, text))     # unknown UR base or two-register address
                continue
            off = val + imm
            if off not in index:
                continue
            if narrow:
                unresolved.append((i, text))
                continue
            block_id, binder, kind, part = index[off]
            width = _marker_width(op)
            out.append(_MarkerRow(row=i, off=off, block_id=block_id, binder=binder, kind=kind,
                                  part=part, is_store=is_store, width=width, data=data,
                                  guard=guard))
        except InlineSassError:
            if not lenient:
                raise
            unresolved.append((i, text))
    return out, unresolved


# Rows whose desc[URn] is a global-memory descriptor. UBLKCP/UBLKRED/UTMA* with `.L2::cache_hint` spell a
# cache policy there, which must not make the function look like it has several (field note 4.4/4.5).
_GLOBAL_DESC_ROOTS = frozenset({"LDG", "STG", "ATOM", "ATOMG", "RED", "REDG", "LDGSTS",
                                "LDGDEPBAR", "LD", "ST"})


def _is_global_desc_row(text: str) -> bool:
    _g, op, _o = _split_row(text)
    return _root(op) in _GLOBAL_DESC_ROOTS


def _desc_uses(rows: FunctionRows, lo: int, hi: int, rf: Any, arch: Optional[str]
               ) -> Tuple[Optional[Dict[int, Set[int]]], bool, List[int]]:
    """``({row: descriptor base URs}, from_words, blind rows)`` of the function's global-memory ops. From
    sm_90 the text names them (``desc[URn]``). On sm_80/86/87/89 only the word does (docs/INLINE_SASS.md
    §22): regflow's decode of every row outside the region ``[lo, hi]`` (``regflow_edge.row_desc_urs``); a
    global-memory op there whose word names no pair (field 63) is blind, never "no global op"
    (compare-and-swap, which reads none, is not); rows without words give ``(None, False, [])``."""
    if rf is not None and arch and rf.is_hidden_desc_arch(arch):
        from .hidden_desc import DESC_ROOTS
        ics = list(rows.ics or [])
        if len(ics) != len(rows.texts) or any(ic is None for ic in ics):
            return None, False, []
        uses: Dict[int, Set[int]] = {}
        blind: List[int] = []
        for i, (t, ic) in enumerate(zip(rows.texts, ics)):
            if lo <= i <= hi:
                continue
            urs = rf.row_desc_urs(arch, t, ic)
            if urs:
                uses[i] = {urs[0]}
            else:
                _g, op, _o = _split_row(t)
                if _root(op) in DESC_ROOTS and not rf.is_compare_and_swap(t):
                    blind.append(i)
        return uses, True, blind
    uses = {}
    for i, t in enumerate(rows.texts):
        if _is_global_desc_row(t):
            got = {int(m.group(1)) for m in _DESC_USE_RE.finditer(t)}
            if got:
                uses[i] = got
    return uses, False, []


def _desc_slot_transfer(state: Dict[int, Any], text: str) -> Dict[int, Any]:
    """ur_const_transfer, with an unguarded descriptor load recorded as ``(mnemonic, slot, half)``."""
    out = ur_const_transfer(state, text)
    guard, _op, _ops = _split_row(text)
    m = _DESC_LOAD_RE.match(text.strip().rstrip(";").strip())
    if guard is None and m:
        out = dict(out)
        base = int(m.group(2))
        for half in (0, 1):
            out[base + half] = (m.group(1) + ".64", int(m.group(3), 16), half)
    return out


def _one_descriptor(rows: FunctionRows, uses: Dict[int, Set[int]], lo: int) -> Optional[int]:
    """The UR that desc[AUTO] may read at row ``lo`` when several URs are one descriptor, else None: at every
    use, on every path, each UR pair holds the same constant-bank word (a ``__noinline__`` callee's own reload
    of it), and nothing in the function writes the constant bank."""
    states = _ur_constants(rows, transfer=_desc_slot_transfer)
    words = {_desc_word(states[r], u) for r, urs in uses.items() for u in urs}
    if None in words or len(words) != 1:
        return None
    here = sorted(u for u in set().union(*uses.values()) if _desc_word(states[lo], u) is not None)
    return here[0] if here else None


def _desc_word(state: Dict[int, Any], ur: int) -> Optional[Tuple[str, int]]:
    """``(mnemonic, slot)`` when both halves of the pair at ``ur`` hold one descriptor load in ``state``
    (a ``_desc_slot_transfer`` state), else None."""
    low, high = state.get(ur), state.get(ur + 1)
    if isinstance(low, tuple) and len(low) == 3 and low[2] == 0 and high == (low[0], low[1], 1):
        return low[:2]
    return None


def _descriptor_facts(rows: FunctionRows, lo: int, facts: Any, rf: Any, hi: Optional[int] = None,
                      arch: Optional[str] = None) -> DescriptorFacts:
    uses, from_words, blind = _desc_uses(rows, lo, lo if hi is None else hi, rf, arch)
    if uses is None:
        return DescriptorFacts(ur=None, load_row=None, slot=None, mnemonic=None, distinct_urs=[])
    distinct = sorted(set().union(*uses.values()) if uses else set())
    if blind:
        err = InlineSassError(
            "hidden_desc_unread",
            f"function {rows.name}: row {blind[0]} ({rows.texts[blind[0]]!r}) is a global-memory op whose "
            "word names no descriptor pair (field 63), so the function's descriptor is unproven: neither one "
            "pair every op reads nor no global-memory op at all. The fix: report the kernel shape, or keep "
            "the block's global-memory ops in CUDA",
            detail={"function": rows.name, "rows": blind[:16]})
        return DescriptorFacts(ur=None, load_row=None, slot=None, mnemonic=None, distinct_urs=distinct,
                               from_words=True, refusal=err.to_payload())
    if not distinct:
        return DescriptorFacts(ur=None, load_row=None, slot=None, mnemonic=None, distinct_urs=[],
                               from_words=from_words)
    same = None if from_words or len(distinct) < 2 else _one_descriptor(rows, uses, lo)
    if same is not None:
        distinct = [same]      # every UR holds one constant-bank word on every path
    if len(distinct) > 1:
        ur_rows: Dict[int, List[str]] = {}
        for r in sorted(uses):
            for u in sorted(uses[r]):
                ur_rows.setdefault(u, []).append(rows.origin(r))
        return DescriptorFacts(ur=None, load_row=None, slot=None, mnemonic=None, distinct_urs=distinct,
                               from_words=from_words, ur_rows=ur_rows)
    ur = distinct[0]
    loads: List[Tuple[int, str, int]] = []
    for i, t in enumerate(rows.texts):
        guard, _op, _ops = _split_row(t)
        body = t.strip()
        if guard is not None:
            body = body[len(guard) + 1:].strip()
        m = _DESC_LOAD_RE.match(body.rstrip(";").strip())
        if m and int(m.group(2)) == ur and guard is None:
            loads.append((i, m.group(1) + ".64", int(m.group(3), 16)))
    # A UR pair may hold an unrelated parameter outside its descriptor lifetime: with competing slots, keep
    # the one whose value reaches every descriptor use (both halves, every path).
    if len({load[2] for load in loads}) > 1:
        states = _ur_constants(rows, transfer=_desc_slot_transfer)
        reaching = set()
        proven = True
        for i in sorted(r for r, got in uses.items() if ur in got):
            got = _desc_word(states[i], ur)
            if got is None:
                proven = False
                break
            reaching.add(got)
        if proven and len(reaching) == 1:
            only = next(iter(reaching))
            loads = [load for load in loads if load[1:] == only]
    slot = None
    mnemonic = None
    if loads and len({l[2] for l in loads}) == 1:
        slot = loads[0][2]
        mnemonic = loads[0][1]
    if slot is None or mnemonic is None:
        err = InlineSassError(
            "computed_descriptor",
            f"function {rows.name}: "
            + (f"its global-memory ops read UR{ur}:UR{ur + 1} as their descriptor (decoded from the "
               "instruction words)" if from_words else f"desc[UR{ur}] is used")
            + f" but no unguarded (LDCU|ULDC).64 UR{ur}, c[0x0][slot] load with ONE consistent slot exists "
            f"({len(loads)} candidate loads, slots {sorted({('%#x' % l[2]) for l in loads})}); the "
            "descriptor is computed or relocated, so desc[AUTO] has nothing to copy"
            + ("; on sm_80/sm_89 a cache-hinted load (L2::cache_hint) whose policy pair ptxas sets with "
               "UMOV is the usual cause" if from_words else "")
            + ". The fix: keep the kernel's global traffic on the standard descriptor; in a kernel that calls "
            "printf (print_cycles), ptxas may keep that descriptor in registers across the call, so keep the "
            "block's global-memory access in CUDA or time the block in a kernel without a printf; otherwise "
            "report the kernel shape",
            detail={"function": rows.name, "ur": ur,
                    "loads": [[i, mn, ("%#x" % sl)] for i, mn, sl in loads]})
        return DescriptorFacts(ur=ur, load_row=None, slot=None, mnemonic=None, distinct_urs=distinct,
                               from_words=from_words, refusal=err.to_payload())
    load_row = None
    if facts is not None and rf is not None and len(loads) == 1 and slot is not None:
        i = loads[0][0]
        defs_lo = rf.rows_defining(facts, "UR%d" % ur)
        defs_hi = rf.rows_defining(facts, "UR%d" % (ur + 1))
        live = set(getattr(facts, "live_in_lo", ()))
        # sm_80/89: the pair leaves every free set of the function (regflow_edge region facts), so the one
        # load defining it reaches the block whether or not a later op reads it
        live_ok = from_words or (("UR%d" % ur) in live and ("UR%d" % (ur + 1)) in live)
        if set(defs_lo) == {i} and set(defs_hi) == {i} and live_ok and rf.dominates_row(facts, i, lo):
            load_row = i
    return DescriptorFacts(ur=ur, load_row=load_row, slot=slot, mnemonic=mnemonic, distinct_urs=distinct,
                           from_words=from_words)


def _regflow_module():
    from . import regflow_edge  # lazy (contract §5)
    return regflow_edge


def _regflow_for(rows: FunctionRows, arch: str):
    """The regflow adapter with this arch's R/W tiers loaded, or the ``unavailable`` refusal."""
    try:
        rf = _regflow_module()
    except ImportError as e:
        raise InlineSassError(
            "unavailable",
            f"the regflow adapter (lineinfo_split.inline_sass.regflow_edge) is not importable: {e}. The "
            "fix: install the sass-isa sibling (SASS_ISA_STALL) or pass regflow=False for text-only checks",
            detail={"error": str(e)})
    if rows.regcount is None:
        raise InlineSassError(
            "unavailable",
            f"function {rows.name}: regcount is required for the liveness checks (read it "
            f"from the cubin's .text section header); pass regcount= or regflow=False",
            detail={"function": rows.name})
    rf.load_rw_tiers(arch)
    return rf


def _call_proof_blockers(rows: FunctionRows, sites: List[CallSite], rf: Any,
                         arch: str, first_edit: Optional[int] = None,
                         proofs: Optional[Dict[int, Tuple[bool, Any]]] = None,
                         regions: Sequence[Tuple[int, int]] = ()) -> List[Dict[str, Any]]:
    """One blocker per followed CALL whose bake sass-isa's return-address proof does not license. Without
    ``rows.indirect_targets`` a BRX in the function makes the proof refuse, the safe side. A CALL whose return
    row lies above ``first_edit`` (the first marker region) needs no proof: nothing above it moves, so its bake
    stands and kernelbox never re-bakes it (INLINE_SASS_CALLS.md section 2), unless its callee holds one of the
    marker ``regions``: the block then runs while the address is live, which the proof's holders guard
    (section 7). ``proofs``: the function's cache
    of proofs, which region._CallSteps fills through this too; it fills in the sites it lacks, with the proof's
    "row N" named by pc and text, as every refusal names rows."""
    from .calls import _blocker, _callee_hint, _callee_of, _compiler_helper
    # a system call's return is its LEPC, which kernelbox proves and re-aims itself
    sites = [s for s in sites if not s.syscall and (first_edit is None or s.row + 1 >= first_edit
                                                    or any(lo in s.body for lo, _hi in regions))]
    got = {} if proofs is None else proofs
    pairs = [(s.bake, s.row) for s in sites if s.why is None and s.row not in got]
    if pairs:
        named = (lambda m: f"row {rows.origin(int(m.group(1)))} {rows.texts[int(m.group(1))]!r}"
                 if int(m.group(1)) < len(rows.texts) else m.group(0))
        got.update({c: (ok, re.sub(r"\brow (\d+)\b", named, str(why))) for c, (ok, why) in rf.call_return_proofs(
            rows.regflow_texts(), rows.addrs, pairs, arch=arch, function=rows.name,
            indirect_targets=(getattr(rows, "indirect_targets", None) or _jt.sites(rows)[0] or None)).items()})
    out = []
    for s in sites:
        if s.why is not None:
            continue
        ok, why = got.get(s.row, (False, "no proof was run"))
        if not ok:
            cause = ("" if "reads the address register" not in why else
                     " That row reads the register on some path after the return before anything writes it, and the "
                     "proof cannot tell that read from a use of the address as data; a call site that passes has its "
                     "register written before every later read. The proof walks every path after the return, even "
                     "one that a compare the kernel computes again rules out for every lane, so a read on such a path "
                     "refuses too.")
            # a ptxas helper cannot be inlined: its hint says how to make ptxas call none
            callee = _callee_of(rows.texts[s.row])
            hint = _callee_hint(callee)
            route = ("keep ptxas from calling this helper" + (f" ({hint})" if hint else "")
                     if _compiler_helper(callee) else
                     "stop that later read, for example by inlining this call"
                     if "address register after the return" in why or "may read the address" in why
                     else "inline this call")
            blocker = _blocker(
                rows, s.row, "CALL",
                f"sass-isa's return-address proof does not license its bake {rows.origin(s.bake)} "
                f"{rows.texts[s.bake]!r} ({why}), so kernelbox cannot re-bake it once the patch moves rows.{cause} "
                "Only the sites listed here are refused, because a call above every block moves no row and needs "
                f"no proof. The fix: place the block below this call, {route}, or keep the edit at the same length "
                "(sass_textedit), which moves no row and needs no re-bake")
            if hint:
                blocker.pop("why", None)    # the hint is the reason's fix here, said once
            out.append(blocker)
    return out


def match_rows(texts: Sequence[str], ics: Optional[Sequence[Optional[int]]],
               labels: Dict[str, int], manifest: Manifest, *, function: str, arch: str,
               addrs: Optional[Sequence[int]] = None, lines: Optional[Sequence[Optional[int]]] = None,
               regcount: Optional[int] = None, regflow: bool = True,
               require_lineinfo: bool = False,
               warnings: Optional[List[str]] = None,
               line_translation: Optional[Dict[int, Optional[Dict[int, int]]]] = None,
               pred_live_out: str = DEFAULT_PRED_LIVE_OUT,
               syscall_pcs: Iterable[int] = (),
               ) -> List[Instance]:
    """Match one function given as rows (tests feed edited disassembly here, so fixtures run the cubin
    path's code). ``regflow=False`` skips the liveness/CFG checks and says so in ``warnings``. ``syscall_pcs``
    names the byte offsets of the function's system calls, as decode_functions reads them from the cubin's
    EIATTR_SYSCALL_OFFSETS, so a fixture holding an assert or a printf matches as its cubin does."""
    _check_pred_live_out(pred_live_out)
    n = len(texts)
    rows = FunctionRows(name=function, texts=[str(t) for t in texts],
                        ics=list(ics) if ics is not None else [None] * n,
                        addrs=list(addrs) if addrs is not None else [16 * i for i in range(n)],
                        labels=dict(labels), lines=list(lines) if lines is not None else [None] * n,
                        regcount=regcount, syscall_pcs=frozenset(syscall_pcs))
    wl = warnings if warnings is not None else []
    instances, unresolved = _match_function(rows, manifest, arch=arch, regflow=regflow,
                                            require_lineinfo=require_lineinfo, warnings=wl,
                                            line_translation=line_translation,
                                            pred_live_out=pred_live_out)
    if unresolved:
        seen = {i.block_id for i in instances}
        zero = sorted(b.id for b in manifest.blocks if b.id not in seen)
        if zero:
            r0, t0 = unresolved[0]
            wl.append(
                f"function {function}: {len(unresolved)} shared-memory rows carry addresses "
                f"the matcher cannot resolve (first: {rows.origin(r0)} {t0!r}); blocks {zero} "
                "have zero instances in this function, and that is NOT proof they compiled out")
    return instances


def _check_pred_live_out(v: str) -> None:
    if v not in PRED_LIVE_OUT:
        raise InlineSassError(
            "request",
            f"pred_live_out={v!r} is not a setting; use {' or '.join(repr(x) for x in PRED_LIVE_OUT)}")


def _match_function(rows: FunctionRows, manifest: Manifest, *, arch: str, regflow: bool,
                    require_lineinfo: bool, warnings: List[str],
                    line_translation: Optional[Dict[int, Optional[Dict[int, int]]]] = None,
                    pred_live_out: str = DEFAULT_PRED_LIVE_OUT
                    ) -> Tuple[List[Instance], List[Tuple[int, str]]]:
    """Match one function -> ``(instances, unresolved shared rows)``. ``line_translation`` maps block id to
    its marked->compiled line map (a None value = identity); a matched block missing from it refuses."""
    from .calls import _refuse_function_shape, call_region_blockers, call_sites, function_shape_blockers
    from .region import (_CallSteps, _back_edges, _check_counts, _classify_scaffold, _glue_reads,
                         _innermost_region, _instance_binders, _instance_block, _lane_guards, _lineinfo_check,
                         _marker_loops, _region_facts, _single_entry_labels)
    sites = call_sites(rows)
    _refuse_function_shape(rows, function_shape_blockers(rows, sites))
    # every UR's known constant at each row, read once: the marker bases and the lane zeros use it
    consts = _ur_constants(rows)
    markers, unresolved = _find_markers(rows, manifest, consts=consts)
    if not markers:
        return [], unresolved
    _check_counts(rows, manifest, markers)

    edges = _back_edges(rows)
    rf = None
    # one return-address proof per CALL and one CALL table per function, for the matcher and both walks
    proofs: Dict[int, Tuple[bool, Any]] = {}
    steps = _CallSteps(rows, sites=sites, proofs=proofs, arch=arch)
    if any(s.why is None for s in sites):
        # followed CALLs against the marker loops, and their return-address proofs, in one list first
        pre = sorted({r for r in (_innermost_region(edges, mk.row) for mk in markers)
                      if r is not None})
        blk_calls = call_region_blockers(rows, sites, pre)
        if regflow:
            rf = _regflow_for(rows, arch)
            first_edit = min([lo for lo, _hi in pre] + [mk.row for mk in markers])
            blk_calls += _call_proof_blockers(rows, sites, rf, arch, first_edit, proofs, regions=pre)
        else:
            warnings.append(f"function {rows.name}: regflow checks disabled (regflow=False); "
                            "the return-address proof of its "
                            f"{sum(1 for s in sites if s.why is None)} followed CALL(s) was NOT run")
        if blk_calls:
            _refuse_function_shape(rows, blk_calls)
    loops = _marker_loops(rows, manifest, edges, markers)
    glue = _glue_reads(rows, manifest, loops)
    if regflow:
        if rf is None:
            rf = _regflow_for(rows, arch)
    else:
        warnings.append(f"function {rows.name}: regflow checks disabled (regflow=False); "
                        f"liveness, CFG single-entry, hoisted-scaffold and descriptor dominance "
                        f"were NOT verified")

    seen_warn: Set[str] = set()
    instances: List[Instance] = []
    per_block_index: Dict[int, int] = {}
    # the first marker loop's facts hold regflow's program and liveness of the function, which the others reuse
    flow = None
    for (lo, hi) in sorted(loops):
        marks = loops[(lo, hi)]
        block_id, blk, dropped = _instance_block(rows, manifest, marks, lo, hi)
        entries = _single_entry_labels(rows, lo, hi)
        _jt.check_region(rows, lo, hi)
        idx = per_block_index.get(block_id, 0)
        said_from = len(warnings)
        binders, copy_rows, arrays = _instance_binders(
            rows, blk, marks, lo, hi, warnings, f"function {rows.name}: block {block_id} instance {idx}")
        kinds = _classify_scaffold(rows, lo, hi, {mk.row for mk in marks}, copy_rows, consts=consts,
                                   entry_head=bool(entries), binders=binders,
                                   fence=bool(blk.options.get("fence", False)), lane=blk.lane_guard,
                                   barrier_ids={bid for row in (written_rows(blk.body, blk.segments)
                                                                if blk.body else [])
                                                if (bid := sync_barrier_id(row.opcode, row.guard, row.operands))
                                                is not None})
        if line_translation is None:
            xl = None
        elif block_id in line_translation:
            xl = line_translation[block_id]
        else:
            raise InlineSassError(
                "line_untranslatable",
                f"function {rows.name}: a line translation was given but it has no entry for "
                f"block {block_id}; the lineinfo cross-check cannot run without guessing the "
                f"block's compiled-file coordinates. The fix: rebuild the artifact (its store "
                f"and split line map must come from one build)",
                detail={"function": rows.name, "block": block_id,
                        "translated_blocks": sorted(line_translation)})
        _lineinfo_check(rows, blk, marks, warnings, require_lineinfo, seen_warn, translate=xl)
        facts, input_loads, hoisted, hoisted_kept = _region_facts(
            rows, lo, hi, binders, kinds, rf, arch=arch, pred_live_out=pred_live_out, warnings=warnings,
            glue_reads=glue, flow=flow, steps=steps, entries=tuple(entries))
        if flow is None:
            flow = facts
        landing = "its YIELD" if kinds.get(lo) == "yield" else "a NOP"
        for j in entries:
            warnings.append(
                f"function {rows.name}: block {block_id}: row {rows.origin(j)} {rows.texts[j]!r} (a branch of "
                f"your kernel, such as the back edge of a loop whose body starts with the block) enters the "
                f"block at its first row {rows.origin(lo)}; the patch keeps {landing} there for it to land on")
        _lane_guards(rows, blk, lo, hi, marks, kinds, facts, warnings, consts, steps=steps)
        per_block_index[block_id] = idx + 1
        instances.append(Instance(
            block_id=block_id, function=rows.name, index=idx, region=(lo, hi),
            region_origins=(rows.origin(lo), rows.origin(hi)), binders=binders,
            scaffold_rows=sorted(i for i, k in kinds.items() if k != "marker"),
            hoisted_scaffold=hoisted, hoisted_kept=tuple(hoisted_kept), facts=facts,
            desc=_descriptor_facts(rows, lo, facts, rf, hi=hi, arch=arch),
            id_rows=[mk.row for mk in marks if mk.kind == "id"], row_kinds=kinds,
            input_loads=input_loads, warnings=warnings[said_from:], arrays=arrays, dropped=dropped,
            entry_branches=tuple(rows.origin(j) for j in entries)))
    return instances, unresolved


def function_regcounts(cubin: bytes) -> Dict[str, int]:
    """Declared register count per kernel: EIATTR_REGCOUNT from the global ``.nv.info``, over the older
    ``.text.<name>`` sh_info high byte (CUDA 13.4 keeps the symbol index there)."""
    try:
        headers = elf_sections(cubin)
    except ValueError as e:
        raise InlineSassError("unavailable", f"the cubin's section table does not read: {e}") from None
    names = [h.name or "" for h in headers]
    out: Dict[str, int] = {}
    # sh_info high-byte convention (older toolkits)
    for h, name in zip(headers, names):
        if name.startswith(".text.") and h.info >> 24:
            out[name[len(".text."):]] = h.info >> 24
    # EIATTR_REGCOUNT in the global .nv.info, symbol-resolved
    sym_names: List[str] = []
    for h, name in zip(headers, names):
        if name == ".symtab":
            sym_off, sym_size = h.offset, h.size
            st_off, st_size = headers[h.link].offset, headers[h.link].size
            for p in range(0, sym_size - 23, 24):
                noff = struct.unpack_from("<I", cubin, sym_off + p)[0]
                end = cubin.find(b"\0", st_off + noff, st_off + st_size)
                sym_names.append(cubin[st_off + noff:end].decode("ascii", "replace"))
            break
    for h, name in zip(headers, names):
        if name != ".nv.info":
            continue
        off, size = h.offset, h.size
        p = 0
        while p + 4 <= size:
            fmt, attr = cubin[off + p], cubin[off + p + 1]
            val = struct.unpack_from("<H", cubin, off + p + 2)[0]
            payload = val if fmt == 0x04 else 0
            if fmt == 0x04 and attr == 0x2F and val == 8 and p + 12 <= size:
                sym_idx, rc = struct.unpack_from("<II", cubin, off + p + 4)
                if 0 <= sym_idx < len(sym_names):
                    out[sym_names[sym_idx]] = rc
            p += 4 + payload
    return out


def decode_functions(cubin: "bytes | str", only: Optional[str] = None
                     ) -> Tuple[Dict[str, FunctionRows], bytes]:
    """Decode a cubin into per-function rows (labels, encodings, lineinfo) -> (functions, cubin
    bytes); ``only``: that function's rows alone (nvtools.disasm), the same rows."""
    from .. import nvtools, toolbox
    if isinstance(cubin, (bytes, bytearray)):
        data = bytes(cubin)
        with toolbox.tool_copy(data, prefix="inline_sass_", suffix=".cubin") as path:
            insns = nvtools.disasm(path, include_labels=True, encodings=True, only=only)
    else:
        with open(str(cubin), "rb") as fh:
            data = fh.read()
        insns = nvtools.disasm(str(cubin), include_labels=True, encodings=True, only=only)
    regs = function_regcounts(data)
    from .patch import _kbox
    se = _kbox()
    entries = se.kernel_entries(data)
    from ..ktime.driver.cubin_io import syscall_offsets
    out: Dict[str, FunctionRows] = {}
    for fn, lst in nvtools.by_function(insns).items():
        texts, ics, addrs, lines, labels = [], [], [], [], {}
        for r in lst:
            if r.label is not None and r.idx < 0:
                labels[r.label] = len(texts)
                continue
            texts.append(r.sass)
            ics.append(r.ic)
            addrs.append(r.addr)
            lines.append(r.line)
        out[fn] = FunctionRows(name=fn, texts=texts, ics=ics, addrs=addrs, labels=labels,
                               lines=lines, regcount=regs.get(fn), kernel_entry=fn in entries,
                               syscall_pcs=frozenset(syscall_offsets(data, fn)))
    return out, data


def left_marker_functions(match: MatchResult, manifest: Manifest,
                          selected: Optional[Sequence[str]]) -> Dict[str, List[int]]:
    """``{function: [block id, ...]}`` for every function a scoped match did not select that still
    holds marker rows: a build patching ``selected`` leaves those blocks as their marker loops,
    which fault the GPU when run. Nothing for an unscoped match."""
    if selected is None:
        return {}
    keep = set(selected)
    out: Dict[str, List[int]] = {}
    for fn, rows in (match.functions or {}).items():
        if fn in keep:
            continue
        # every block's id marker is a 32-bit store at a uniform base or a register ptxas sets to 0, which
        # only a marker loop makes at its offset; a row the strict scan would refuse is ordinary byte-array code
        markers, _unresolved = _find_markers(rows, manifest, lenient=True)
        ids = sorted({m.block_id for m in markers})
        if ids:
            out[fn] = ids
    return out


def _may_hide(fns: Dict[str, FunctionRows], unresolved_by_fn: Dict[str, List[Tuple[int, str]]], blk: Block,
              line_translation: Optional[Dict[int, Optional[Dict[int, int]]]]) -> Dict[str, List[Tuple[int, str]]]:
    """The functions whose unresolved shared rows may hide a marker of ``blk``: a function whose line table
    proves it holds none of the block's lines cannot."""
    return {fn: v for fn, v in unresolved_by_fn.items() if _may_hold_block(fns[fn], v, blk, line_translation)}


def proven_compiled_out(cubin: "bytes | str", manifest: Manifest, *, arch: str,
                        line_translation: Optional[Dict[int, Optional[Dict[int, int]]]] = None) -> bool:
    """Is it proven that no marker loop of ``manifest`` reached ``cubin``? No function holds a marker row,
    and no shared row whose address the scan could not read may hide one (``_may_hide``, match_cubin's
    rule). A build for which this holds has nothing to patch and no marker loop to fault on, so it is a
    plain build. Raises what the scan cannot read, as match_cubin does."""
    fns, data = decode_functions(cubin)
    _jt.attach(fns, data, arch=arch)        # a switch's jump table, as match_cubin reads it
    hidden: Dict[str, List[Tuple[int, str]]] = {}
    for fn, rows in fns.items():
        markers, unresolved = _find_markers(rows, manifest, lenient=True)
        if markers:
            return False
        if unresolved:
            hidden[fn] = unresolved
    return not any(_may_hide(fns, hidden, blk, line_translation) for blk in manifest.blocks)


def _block_compiled_lines(blk: Block, line_translation: Optional[Dict[int, Optional[Dict[int, int]]]]
                          ) -> Optional[Set[int]]:
    """The compiled-file lines of ``blk``'s source, from its first line (lambdas, loop) to its closing
    brace, or None when a line translation cannot place its marker lines."""
    marker_lines = {int(blk.loop_line()), *blk.lambda_lines()}
    lo = min(marker_lines | {int(blk.line), int(blk.brace_line)})
    hi = max(marker_lines | {int(blk.end_line)})
    if line_translation is None:
        return set(range(lo, hi + 1))
    if blk.id not in line_translation:
        return None
    xl = line_translation[blk.id]
    if xl is None:
        return set(range(lo, hi + 1))
    out: Set[int] = set()
    for marked in range(lo, hi + 1):
        images = xl.get(marked)
        if images is None:
            if marked in marker_lines:
                return None
            continue
        out.update((int(images),) if isinstance(images, int) else (int(x) for x in images))
    return out


def _may_hold_block(rows: FunctionRows, unresolved: List[Tuple[int, str]], blk: Block,
                    line_translation: Optional[Dict[int, Optional[Dict[int, int]]]]) -> bool:
    """Could one of ``unresolved`` (this function's shared rows with a register-held address) be a
    marker of ``blk``? Only the line table says no: the function has line info, every unresolved row
    carries a line, and no row of the function falls on the block's lines. A marker the compiler
    emitted would be attributed to the block's loop or lambda lines (_lineinfo_check), and a function
    that inlined the block carries the block's lines on its rows. A #line directive that renumbers the
    block's lines leaves only a line translation that covers the block with a map to place them:
    None, a file mirrored verbatim, is compiled with the marked file's own numbers, which the directive
    moved. The directive reader also counts one the preprocessor skips (an #if 0 block), so the block's
    own lines must hold no row either. Below a directive inside a conditional region, which the
    preprocessor may keep or skip, no numbering places the block."""
    if blk.conditional_line_directive is not None:
        return True
    lines = _block_compiled_lines(blk, line_translation)
    if blk.line_directive and lines is not None:
        if not (line_translation or {}).get(blk.id):
            return True
        lines |= _block_compiled_lines(blk, None)
    if lines is None or not any(ln is not None for ln in rows.lines):
        return True
    if any(r >= len(rows.lines) or rows.lines[r] is None for r, _t in unresolved):
        return True
    return any(ln in lines for ln in rows.lines if ln is not None)


def match_cubin(cubin: "bytes | str", manifest: Manifest, *, arch: str,
                functions: Optional[List[str]] = None, regflow: bool = True,
                require_lineinfo: bool = False,
                line_translation: Optional[Dict[int, Optional[Dict[int, int]]]] = None,
                pred_live_out: str = DEFAULT_PRED_LIVE_OUT
                ) -> MatchResult:
    """Match every block of ``manifest`` in ``cubin`` (contract §4.1); ``line_translation`` as in
    _match_function (contract §13.1)."""
    from .calls import blockers_with_sources, shape_refusal_message
    _check_pred_live_out(pred_live_out)
    t0 = time.perf_counter()
    fns, _data = decode_functions(cubin)
    t_decode = (time.perf_counter() - t0) * 1000.0
    if manifest.cubin_sha256:
        got = sha256_hex(_data)
        if got != manifest.cubin_sha256:
            raise InlineSassError(
                "cubin_sha_mismatch",
                f"the manifest is bound to cubin sha256 {manifest.cubin_sha256} but this "
                f"cubin's sha256 is {got}; a register map is valid for exact bytes only. "
                f"The fix: rebuild, or match the cubin the driver stored beside this manifest",
                detail={"manifest_sha256": manifest.cubin_sha256, "cubin_sha256": got})
    if functions is not None:
        missing = [f for f in functions if f not in fns]
        if missing:
            raise InlineSassError(
                "function_not_found",
                f"functions {missing} are not in the cubin (present: {sorted(fns)})",
                detail={"missing": missing, "present": sorted(fns)})
        names = list(functions)
    else:
        names = list(fns)
    # every function's, not only the selected ones': left_marker_functions scans the others' rows
    # too, and a function with an indirect branch has no control-flow graph without its jump tables
    _jt.attach(fns, _data, arch=arch)
    warnings: List[str] = []
    instances: List[Instance] = []
    per_fn_ms: Dict[str, float] = {}
    unresolved_by_fn: Dict[str, List[Tuple[int, str]]] = {}
    for fn in names:
        t1 = time.perf_counter()
        try:
            inst, unres = _match_function(fns[fn], manifest, arch=arch, regflow=regflow,
                                          require_lineinfo=require_lineinfo,
                                          warnings=warnings,
                                          line_translation=line_translation,
                                          pred_live_out=pred_live_out)
        except InlineSassError as e:
            if e.code == "refused_function_shape" and e.detail.get("blockers"):
                srcd = blockers_with_sources(e.detail["blockers"], _data, fn)
                raise InlineSassError(
                    e.code, shape_refusal_message(fn, srcd),
                    detail=dict(e.detail, blockers=srcd)) from None
            raise
        instances.extend(inst)
        if unres:
            unresolved_by_fn[fn] = unres
        per_fn_ms[fn] = (time.perf_counter() - t1) * 1000.0
    seen_blocks = {i.block_id for i in instances}
    for blk in manifest.blocks:
        if blk.id in seen_blocks:
            continue
        may_hide = _may_hide(fns, unresolved_by_fn, blk, line_translation)
        if may_hide:
            # a marker can hide behind a register-held address: zero instances proves nothing
            from .reference import REFUSALS
            _stage, _what, fix = REFUSALS["unresolvable_base"]
            fn0 = min(may_hide)
            r0, t0 = may_hide[fn0][0]
            total = sum(len(v) for v in may_hide.values())
            held = blk.conditional_line_directive
            why = ("" if held is None else
                   f", and the #line directive on line {held} above the block lies inside a "
                   "conditional region, which the preprocessor may keep or skip, so the line table "
                   "cannot show where the block's markers went")
            if held is not None:
                fix = "Move the directive out of the conditional region, or move the block above it."
            raise InlineSassError(
                "unresolvable_base",
                f"block {blk.id} has zero matched instances, and {total} shared-memory rows "
                f"in functions {sorted(may_hide)} carry addresses the matcher cannot "
                f"resolve (first: {fn0} at {fns[fn0].origin(r0)} {t0!r}); a marker can hide "
                f"behind a register-held address{why}, so the block is not proven compiled out. The "
                f"fix: {fix[0].lower()}{fix[1:]}",
                hint=fix, detail={"block": blk.id,
                        "counts": {f: len(v) for f, v in may_hide.items()},
                        "unresolved": {f: [[r, t] for r, t in v[:8]]
                                       for f, v in may_hide.items()},
                        **({} if held is None else {"conditional_line_directive": held})})
        if functions is not None:
            # a block of a function nobody selected is not "compiled out"
            warnings.append(f"block {blk.id} has zero instances in the selected "
                            f"function(s) {list(functions)}: it lives in another function "
                            "(or compiled out), and this build neither patches nor checks it")
        else:
            warnings.append(f"block {blk.id} has zero instances (compiled out)")
    return MatchResult(instances=instances, warnings=warnings, functions=fns,
                       timings_ms={"decode": t_decode, "functions": per_fn_ms,
                                   "total": (time.perf_counter() - t0) * 1000.0})
