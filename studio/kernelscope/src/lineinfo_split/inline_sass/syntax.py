"""Grammar of a ``__sass__`` block: binders, options, body rows, control spans (docs/INLINE_SASS_CONTRACT.md
§2, §3, §7). Pure text: the rewriter refuses a bad block before nvcc and the binder parses the manifest rows
again. Refusal codes: ``SYNTAX_CODES``."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple, Union

from rsi_core import sched_presets as _presets
from rsi_core import serve_mode as _serve_mode

from .errors import InlineSassError
from ..ktime_edges import tag_why as _tag_why
from ..vsass import (VREG_ALT as _VREG_ALT, VPRED_ALT as _VPRED_ALT,
                     TOKEN_START as _TOKEN_START, VREG_ALIASES as _VREG_ALIASES,
                     VsassError as _VsassError, normal_part,
                     scratch_to_flat as _scratch_to_flat, show as _show)

__all__ = [
    "BinderSpec", "BlockOptions", "BinderList", "ParsedRow", "Ref",
    "parse_binders", "parse_body", "normalize_span", "span_control",
    "strip_comments", "split_top_level", "is_digit_separator",
    "SYNTAX_CODES", "WIDTH_SUFFIX",
    "CONTROL_FLOW_OPCODES", "BRANCH_OPCODES", "EXIT_OPCODES",
    "BLOCK_CONTROL_OPCODES", "CONTROL_FLOW_ALLOWED", "BlockCfg", "block_cfg",
    "DIRECTIVE_KINDS", "MARK_NAME_MAX", "mark_name_why", "body_marks",
]

# Every code this module and the rewriter raise; the driver maps all of them to REFUSED_SYNTAX.
SYNTAX_CODES = frozenset({"syntax", "sched_mode", "label", "control_flow",
                          "barrier", "membar", "cs2r_laneid", "empty_body", "span",
                          "bracket", "mark_scope", "raw_block_row_unpinned",
                          "raw_word_control", "raw_arch_missing",
                          "scratch_unit_access"})

# Timeline directives in a block body (docs/KTIME_PLAN.md D2.4): an instant before the next row and a named
# span. They emit no SASS.
DIRECTIVE_KINDS = ("mark", "begin", "end")
MARK_NAME_MAX = 80
_DIRECTIVE_RE = re.compile(r"^\.(?P<kind>mark|begin|end)\b(?P<rest>.*)$", re.S)
_DIRECTIVE_IDENT_RE = re.compile(r"^[A-Za-z_]\w*$")


def mark_name_why(name: str) -> Optional[str]:
    """Why ``name`` is not a mark or bracket name, or None; one rule wherever a name is written."""
    if not isinstance(name, str) or not name:
        return "a mark name is 1-80 printable characters"
    if len(name) > MARK_NAME_MAX:
        return (f"a mark name is at most {MARK_NAME_MAX} characters "
                f"({len(name)} given)")
    if not name.isprintable():
        return "a mark name holds printable characters only (no tab or line break)"
    if '"' in name or "\\" in name:
        return "a mark name holds no quote or backslash"
    if name != name.strip():
        return "a mark name does not start or end with a space"
    # " · N/M" spells a copy of a mark (serve/ktime_marks.py base_name), so it is reserved
    if re.search(r" · [0-9]+/[0-9]+\Z", name):
        return ("a mark name does not end in \" · N/M\": that is how the "
                "copies of one mark are named (tile · 1/2)")
    # '<' and '>' start dependency tags (ktime_edges, docs/KTIME_PLAN.md D2.4)
    return _tag_why(name)

ROLES = ("in", "out", "inout")
WIDTH_SUFFIX: Dict[str, int] = {"_32": 32, "_64": 64, "_128": 128, "_2x32": 64, "_4x32": 128, "_2x128": 256}
# Scheduling presets (rsi_core.sched_presets, docs/sched/SCHED_MODES.md), canonical spellings only: an old
# name (exact_safe, unsafe_measured) resolves to its new spelling where it is read (sched_spelling).
# nvidia_mimicry (the default): NVIDIA's predicted spacing plus sass_sched's raise-only evidence floors;
# exact: the bare prediction with no floor layer (a pair ptxas never emitted can under-stall);
# conservative: never tighter than NVIDIA's tightest observed spacing.
# The inline fill runs one Scheduler posture per apply, and no product fill path runs the throughput
# lowering (a whole-kernel post-pass with its own re-verify), so a spelling with it is refused by name.
_UNFILLED_OPTIONS = {
    "throughput": "the inline fill does not run the throughput lowering, and no product fill path does yet "
                  "(it is a whole-kernel post-pass with its own re-verification)",
}


def _filled(spelling: str) -> bool:
    return not any(o in _UNFILLED_OPTIONS for o in _presets.parse(spelling).options)


#: Every spelling a block's sched(...) takes, default first. The ones with a lowering go below NVIDIA's
#: contract and are labelled unverified_schedule kind below_contract (KNOWN_DEFECTS D147):
#: nvidia_mimicry+rows (whitelisted rows at silicon's observed value) and hardware (the filled rows lowered
#: to the timing law's silicon floors; sass-isa tools/stall/HARDWARE_MODE.md, only the arches
#: hardware_timing.census_arches names).
BLOCK_SCHED_MODES = tuple(s for s in _presets.spellings(product=True) if _filled(s))
#: What a request's mode (and a global default) takes: no lowering, which every block names itself.
SCHED_MODES = tuple(s for s in BLOCK_SCHED_MODES if not _presets.parse(s).lowerings)
DEFAULT_SCHED_MODE = _presets.DEFAULT
BELOW_CONTRACT_MODES = tuple(s for s in BLOCK_SCHED_MODES if _presets.parse(s).lowerings)
HARDWARE_SCHED_MODE = _presets.PRESETS["hardware"].name
UNSAFE_SCHED_MODE = next(s for s in BELOW_CONTRACT_MODES if "rows" in _presets.parse(s).options)
EXACT_SCHED_MODE = _presets.PRESETS["exact"].name
#: The request presets with a floor layer: exact's bare prediction has none to check or force past.
FLOOR_SCHED_MODES = tuple(m for m in SCHED_MODES if m != EXACT_SCHED_MODE)
#: Postures that exist only as import-time environment of sass_sched (research options, never a mode).
SCHED_ENV_POSTURES = {"ultra": "CONS_ULTRA", "risky": "CONS_RISKY"}


def sched_unoffered(sched: "_presets.Sched") -> Optional[str]:
    """Why KernelScope does not run a parsed spelling at all, or None."""
    if not sched.preset.product:
        return (f"{sched.preset.name} is a sass-isa preset ({sched.preset.summary}), which CUDA Explorer "
                "does not run")
    for o in sched.options:
        if o in _UNFILLED_OPTIONS:
            return _UNFILLED_OPTIONS[o]
    return None


def sched_spelling(spelling: str, *, allowed: Sequence[str] = BLOCK_SCHED_MODES,
                   where: str = "") -> "_presets.Sched":
    """The ``Sched`` a spelling names, its old name resolved, or ``SchedSpellingError`` in words: a spelling
    KernelScope does not run, or one ``allowed`` leaves out, is refused with the reason, never run as
    something else."""
    try:
        sched = _presets.parse(spelling, where=where)
    except _presets.SchedSpellingError:
        _presets.parse(spelling, allowed=allowed, where=where)   # the same refusal, naming what is offered
        raise
    at = f" for {where}" if where else ""
    why = sched_unoffered(sched)
    if why is None and sched.spelling not in allowed and sched.lowerings:
        why = (f"it goes below NVIDIA's own spacing ({', '.join(sched.lowerings)}), which only a block's "
               "own sched(...) may ask for")
    if why is None and sched.spelling not in allowed:
        why = "it is not offered here"
    if why is not None:
        raise _presets.SchedSpellingError(
            f"{spelling!r}{at} is refused: {why}. Want one of {', '.join(allowed)}"
            f" (old names still work: {', '.join(sorted(_presets.ALIASES))})")
    return sched


def global_sched(spelling: str, *, where: str) -> "_presets.Sched":
    """A global level's preset (a serve setting, ``KG_SCHED_DEFAULT``): never a lowering, refused in
    ``check_global``'s words (only a block or one edit asks for one), and one a request may name."""
    try:
        sched = _presets.parse(spelling)
    except _presets.SchedSpellingError:
        sched = None                    # sched_spelling refuses it below, naming what is offered
    if sched is not None:
        _presets.check_global(sched, where=where)
    return sched_spelling(spelling, allowed=SCHED_MODES, where=where)


def canonical_mode(mode: Any) -> Any:
    """``mode``'s canonical spelling when it parses, else ``mode`` itself: what a record stored before the
    presets (exact_safe, unsafe_measured) reads back as, so comparisons treat old and new names as one."""
    if not isinstance(mode, str) or not mode:
        return mode
    try:
        return _presets.parse(mode).spelling
    except _presets.SchedSpellingError:
        return mode


#: Base mnemonics that change control flow. WARPSYNC is allowed.
CONTROL_FLOW_OPCODES = frozenset({
    "BRA", "BRX", "JMP", "JMX", "CAL", "CALL", "RET", "EXIT", "BSSY", "BSYNC",
    "BREAK", "BPT", "KILL", "JCAL", "RTT", "PRET", "PBK", "PCNT", "BRK",
    "CONT", "PLONGJMP", "LONGJMP", "SSY", "SYNC",
})

# Branches legal inside a block (D21): direct, to a label of the same block (a label on the last row is the
# block's end). The label is the last operand; before it, one predicate or BRA.DIV's uniform mask.
BRANCH_OPCODES = frozenset({"BRA", "BRA.U", "BRA.U.ANY", "BRA.DIV"})
# EXIT ends the thread (D21): plain EXIT only, with a guard and at most one predicate operand.
EXIT_OPCODES = frozenset({"EXIT"})
BLOCK_CONTROL_OPCODES = BRANCH_OPCODES | EXIT_OPCODES
# The words every control_flow refusal ends with (sass-isa/viewer/inline_copy.js repeats them).
CONTROL_FLOW_ALLOWED = (
    "Allowed: EXIT, and BRA, BRA.U, BRA.U.ANY or BRA.DIV to a label of the same block (a "
    "label on the last row is the block's end); each may carry a guard and, as nvcc writes "
    "them, one predicate operand (@!P0 EXIT P1, BRA.U !UP0, loop) or BRA.DIV's uniform mask "
    "register (BRA.DIV UR4, loop). RET, calls, indirect jumps, BRA.INC/BRA.DEC/BRA.CONV, "
    "EXIT modifiers and convergence barriers (BSSY/BSYNC) stay in CUDA (D21)")
# Why each refused control-flow form stays out (D21). B0..B15 are warp state (KNOWN_DEFECTS D107), so a
# block may not arm, sync or break one; BMOV builds with bind's warp-state warning.
_CONTROL_FLOW_WHY = {
    "RET": ("a block has no call frame to return from: CUDA's return in an "
            "inlined device function is a branch nvcc owns, and a function "
            "with a real CALL/RET is refused at match time"),
    "CALL": ("a call needs the calling convention and a callee, and a "
             "function that calls is refused at match time"),
    "BRX": "an indirect jump has no target the block CFG can resolve",
    "JMP": "an indirect or absolute jump has no label the block CFG can resolve",
    "BSSY": ("convergence barriers pair across rows the block cannot see "
             "(nvcc owns the warp's reconvergence)"),
    "KILL": "KILL discards the thread outside EXIT's bookkeeping (a graphics op)",
    "BPT": "a breakpoint or trap stops the kernel",
    "PRE_VOLTA": "a pre-Volta control transfer no arch here encodes",
    "BRA.INC": ("no nvcc output uses it (0 of 41,318 corpus kernels) and every "
                "CFG walk reads it as a plain BRA, so what it counts is "
                "invisible to the scheduler and the verifier"),
    "BRA.CONV": ("the block CFG models BRA.DIV's fall-through only; write "
                 "BRA.DIV, or keep BRA.CONV in CUDA"),
    "BRA": "the block CFG models no other BRA form",
    "EXIT": ("an EXIT modifier changes what exiting does, and no tool models "
             "it; write plain EXIT"),
}
_WHY_KEY = {"CAL": "CALL", "JCAL": "CALL", "JMX": "BRX", "BSYNC": "BSSY",
            "BREAK": "BSSY", "SSY": "BSSY", "SYNC": "BSSY", "PBK": "BSSY",
            "PCNT": "BSSY", "BRK": "BSSY", "CONT": "BSSY", "RTT": "PRE_VOLTA",
            "PRET": "PRE_VOLTA", "PLONGJMP": "PRE_VOLTA",
            "LONGJMP": "PRE_VOLTA", "BRA.DEC": "BRA.INC"}


def control_flow_refusal(opcode: str) -> str:
    """The ``control_flow`` refusal for ``opcode``: why, then what is allowed."""
    base = opcode.split(".", 1)[0]
    mods = opcode.split(".")[1:]
    key = base
    if base == "BRA":
        key = next((f"BRA.{m}" for m in mods
                    if f"BRA.{m}" in _CONTROL_FLOW_WHY or f"BRA.{m}" in _WHY_KEY),
                   "BRA")
    key = _WHY_KEY.get(key, key)
    why = _CONTROL_FLOW_WHY.get(key, "the block CFG does not model it")
    return (f"{opcode} changes control flow in a way a __sass__ block does "
            f"not support: {why}. {CONTROL_FLOW_ALLOWED}")


# A condition operand: one real predicate, maybe negated. PT/UPT refuse: nvcc never writes one, and a
# constant belongs in the guard.
_PRED_OPERAND_RE = re.compile(r"^!?(?:P[0-6]|UP[0-6]|VP\d+|UVP\d+)$")
#: EXIT's operand is a P register in the schema (EXIT_094D): no UP/UVP.
_EXIT_OPERAND_RE = re.compile(r"^!?(?:P[0-6]|VP\d+)$")
# BRA.DIV's mask: a UR, a UV scratch or a binder. ~URZ refuses: kernelbox's branch anchor ignores the ~.
_DIV_MASK_RE = re.compile(r"^(?:UR\d+|URZ|UV\d+|(?:!\$?|\$)[A-Za-z_]\w*(?:\.[0-7])?)$")
# lowercase-initial, so a label never reads as a register, an opcode or a vsass class
_BLOCK_LABEL_RE = re.compile(r"^[a-z_]\w*$")

_NAME_RE = re.compile(r"^[A-Za-z_]\w*$")
#: Names main already reserved. New short class names remain valid C++ binders;
# `$D0` or `!$D0` distinguishes a binder from the scratch register D0.
_REGLIKE_NAME_RE = re.compile(
    r"^(?:R\d+|UR\d+|P\d|UP\d|RZ|URZ|PT|UPT|(?:%s)\d+|(?:%s)\d+)$"
    % ("|".join(["V", "UV", *_VREG_ALIASES]), _VPRED_ALT))
#: a binder named like a named predicate (VPtr): in an operand, its `!VPtr` stays the binder's last use, as before
#: names (vsass.scratch_to_flat's ``binders``): `!VPtr-0x10` is the binder minus 0x10, and `!VPtr-x` the predicate
#: VPtr-x
_PRED_LIKE_NAME_RE = re.compile(r"(?:%s)[a-z_]\w*" % _VPRED_ALT)
_BINDER_RE = re.compile(
    r"^(?P<role>inout|in|out)(?P<suffix>_2x128|_2x32|_4x32|_x128|_32|_64|_128)?(?P<many>_array)?"
    r"\s*\((?P<inner>.*)\)$", re.S)
# an array binder's name: `v[]` (the length from v's type) or `v[N]` (N any constant expression)
_ARRAY_NAME_RE = re.compile(r"^(?P<name>[A-Za-z_]\w*)\s*\[(?P<length>.*)\]$", re.S)
_OPTION_RAW_RE = re.compile(r"^(?P<key>arch|clobber)\s*\((?P<val>[^()]*)\)$", re.S)
# `cycles(t)` / `cycles(t = lvalue)`: a 32-bit out the block's timing rows write (cycles.py)
_CYCLES_RE = re.compile(r"^cycles\s*\((?P<inner>.*)\)$", re.S)
# `print_cycles("text")`: printf("text %u\n", <count>) after the block; a plain string, no escapes
_PRINT_CYCLES_RE = re.compile(r'^print_cycles\s*\(\s*"(?P<text>[^"\\]*)"\s*\)$', re.S)
#: the count's variable when a block prints its cycles without a cycles(...) binder; the rewriter declares
#: it in the block's scope
CYCLES_HIDDEN = "__cycles"
#: names the rewriter gives a block's own glue after the block's prefix (the lane mask ``eq`` and its test
#: ``lm``, the marker helpers, the 256-bit pair type ``P``, and ``ref_<name>`` for a declared binder's
#: lvalue); a declared binder's variable takes the same prefix, so it may not use one of them
GLUE_NAMES = frozenset({"eq", "lm", "st", "st2", "io", "io2", "out", "out2", "P"})
GLUE_NAME_PREFIX = "ref_"
#: the glue a block with a declared array adds: its element-type helper cp, and at_<name>, the source address
#: of each declared array <name>. Reserved only in such a block, so that no other block's names change
#: (docs/INLINE_SASS.md §26)
ARRAY_GLUE_NAMES = frozenset({"cp"})
ARRAY_GLUE_PREFIX = "at_"
PRINT_CYCLES_MAX = 120


def print_text_ok(text: str) -> bool:
    """A print_cycles or __clk__ text: printable ASCII, at most PRINT_CYCLES_MAX characters (the
    callers' regexes keep out quotes and backslashes)."""
    return len(text) <= PRINT_CYCLES_MAX and all(" " <= ch <= "~" for ch in text)
_OPTION_SCHED_RE = re.compile(r"^sched\s*\(\s*(?P<mode>[A-Za-z_\-+]*)\s*\)$", re.S)
_LABEL_RE = re.compile(r"^[A-Za-z_.$][\w.$]*\s*:\s*$")
# any brace group; _is_span_candidate tells a control span from an operand list like {R4, R5}
_BRACE_RE = re.compile(r"\{[^{}]*\}")
_CTRL_SPAN_TOKEN_RE = re.compile(r"^(?:(?P<pin>!)|(?P<key>[SsYyWwRrBb])(?P<val>[-0-9,]*))$")
_CONTROL_LIMITS = {"stall": 15, "yield": 1, "wr_barrier": 7, "rd_barrier": 7, "wait_mask": 63}

_GUARD_RE = re.compile(r"^@!?(?:U?P[0-6T]|U?VP\d+)$")
_OPCODE_RE = re.compile(r"^[A-Z][A-Z0-9_]*(?:\.[A-Za-z0-9_]+)*$")
#: `$name`, `!name` / `!$name` (last use), with an optional array index (`$v[3]`, docs/INLINE_SASS.md §26)
#: and sub-element. A part number past a binder's own (`.q2`, `.d12`) is an _x128 array's group, and refused
#: on anything else (_scan_refs).
_REF_RE = re.compile(
    r"(?<![\w$!.])(?P<kind>[$!])(?:(?<=!)\$)?(?P<name>[A-Za-z_]\w*)(?:\[(?P<idx>[^\]\s]*)\])?"
    r"(?:\.(?P<sub>[0-7]|[xyzw]|lo|hi|d[0-3xyzw]|q[01]|[dq][0-9]+)(?!\w))?")
# an array index: a decimal or hex literal
_INDEX_RE = re.compile(r"^(?:0[xX][0-9a-fA-F]+|0|[1-9][0-9]*)$")
_REF_BAD_SUB_RE = re.compile(r"^\.([89]|d[4-9]|q[2-9]|[DQ][0-9xyzw]|LO|HI|[XYZW])(?!\w)")
_RAW_PRED_RE = re.compile(r"^(?:P[0-6]|PT|UP[0-6]|UPT|R\d+|RZ|UR\d+|URZ)$")
# vsass tokens from vsass's class table: the whole token, no groups
_VREG_RE = re.compile(_TOKEN_START + r"(?:%s)\d+\b" % _VREG_ALT)
_VPRED_RE = re.compile(_TOKEN_START + r"(?:%s)\d+\b" % _VPRED_ALT)
_RAW_R_RE = re.compile(r"(?<![\w$!])(?:R\d+|UR\d+|P[0-6]|UP[0-6])\b")
_DESC_AUTO_RE = re.compile(r"\bdesc\[AUTO\]")
#: `.r`, the short spelling of the operand reuse flag `.reuse` (docs/INLINE_SASS.md §3), where `.reuse` may stand:
#: right after a register, a binder reference or one of its parts (`R4.r`, `$x.r`, `$q.w.r`, `$v[3].r`, `|R4|.r`),
#: a scratch name that ends in a hyphen (`Vtmp-.r`) or an interpolated one (`V{0}.r`), with another modifier after
#: it or none (`$y.1.r.H1`). No part modifier, opcode modifier or operand modifier of any arch's schema is spelled
#: `r`, so nothing else can be meant. A hyphen there is always a name's last character: a negation stands before
#: its operand, and an offset or a float has a digit after the sign or the dot.
_REUSE_SHORT_RE = re.compile(r"(?<=[\w\]|}\-])\.r(?!\w)")


def long_reuse(text: str) -> str:
    """``text``, a row or a part of one, with each short reuse flag `.r` spelled `.reuse`. The row parser does it
    first, so bind, the assembler, the reuse check and every message read one spelling."""
    return _REUSE_SHORT_RE.sub(".reuse", text)


def _bad_sub_message(ref: str, bad: str) -> str:
    """Why ``ref.bad`` is no part modifier, and what to write."""
    if bad in "89":
        why = "a value has at most eight 32-bit parts (.0 to .7)."
    elif bad[0] == "d":
        why = "a value has at most four 64-bit parts (.d0 to .d3)."
    elif bad[0] == "q":
        why = "a value has at most two 128-bit parts (.q0 and .q1)."
    else:
        why = f"part modifiers are lowercase: write {ref}.{bad.lower()}."
    return f"{ref}.{bad}: {why}"


@dataclass
class ArraySpec:
    """An array binder's brackets (docs/INLINE_SASS.md §26): ``v[]`` or ``v[N]``, and ``_x128``."""
    length: Optional[str]           # the text between the brackets, or None for `v[]` (the type's length)
    align128: bool = False          # role_x128(...): held as aligned 128-bit groups

    def to_json(self) -> Dict[str, Any]:
        return {"length": self.length, "align128": self.align128}


@dataclass
class BinderSpec:
    role: str                       # in | out | inout
    name: str
    width: Optional[int]            # asserted bits (32/64/128/256; an array's element) or None = deferred
    suffix: Optional[str]           # "_64", "_2x32", ... or None
    expr: Optional[str]             # initializer / lvalue text for a declared binder
    declared: bool                  # True for `role(name = expr)`
    text: str                       # the binder as written
    offset: int = -1  # of the binder's first character in parse_binders' text (-1 unknown)
    array: Optional[ArraySpec] = None   # an array binder, `role(v[...])`

    @property
    def count_first(self) -> bool:
        """An array binder written with its count first, ``role_array(N, v)``, not ``role(v[N])``."""
        return self.array is not None and self.text.split("(")[0].strip().endswith(ARRAY_HELPER_SUFFIX)

    @property
    def bytes(self) -> Optional[int]:
        return None if self.width is None else self.width // 8


@dataclass
class BlockOptions:
    sched: Optional[str] = None     # a canonical spelling from BLOCK_SCHED_MODES, or None
    fence: bool = False
    # the old name the block wrote (sched(exact_safe)), which results report as ``spelled``; emitted only
    # when set, so other manifests keep their bytes
    sched_spelled: Optional[str] = None
    # raw words (INLINE_SASS_RAW.md R1a, R3a); emitted only when set, so other manifests keep their bytes
    arch: Optional[str] = None
    clobber: Optional[List[str]] = None
    force: bool = False  # force.py, docs/INLINE_SASS.md §20
    no_ldgsts_guard: bool = False  # ldgsts_guard.py, §21; refused unless forced
    # the build sets the block's .reuse flags itself (docs/INLINE_SASS.md §28); emitted only when set
    auto_reuse: bool = False
    # the binder the timing rows write (cycles.py, docs/INLINE_SASS.md §23); emitted only when set
    cycles: Optional[str] = None
    print_cycles: Optional[str] = None   # the text print_cycles("...") prints before the count
    # a block __clk__ generates (bracket.py, docs/INLINE_SASS.md §24): its role ("open" or "close"),
    # its partner's id, the body's first and last lines and the text; emitted only when set
    bracket: Optional[Dict[str, Any]] = None

    def to_json(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {"sched": self.sched, "fence": self.fence}
        if self.sched_spelled is not None:
            out["sched_spelled"] = self.sched_spelled
        if self.arch is not None:
            out["arch"] = self.arch
        if self.clobber:
            out["clobber"] = list(self.clobber)
        if self.force:
            out["force"] = True
        if self.no_ldgsts_guard:
            out["no_ldgsts_guard"] = True
        if self.auto_reuse:
            out["auto_reuse"] = True
        if self.cycles is not None:
            out["cycles"] = self.cycles
        if self.print_cycles is not None:
            out["print_cycles"] = self.print_cycles
        if self.bracket is not None:
            out["bracket"] = dict(self.bracket)
        return out


#: Option words the parser still reads, so a source that names one still builds, but that no help, completion or
#: reference offers. auto_reuse set back only 53.3 % of ptxas's own .reuse flags, so it is withdrawn until its model
#: of the operand cache sets at least 99 %.
WITHDRAWN_OPTIONS = frozenset({"auto_reuse"})

#: Every option word a binder list offers: BlockOptions' fields less the two the parser fills on its own (the old
#: name a sched(...) used, and the bracket __clk__ generates) and the withdrawn ones. The editor's help covers each.
OPTION_WORDS = tuple(n for n in BlockOptions.__dataclass_fields__
                     if n not in ("sched_spelled", "bracket") and n not in WITHDRAWN_OPTIONS)


@dataclass
class BinderList:
    binders: List[BinderSpec] = field(default_factory=list)
    options: BlockOptions = field(default_factory=BlockOptions)

    def binder(self, name: str) -> Optional[BinderSpec]:
        for b in self.binders:
            if b.name == name:
                return b
        return None


_HEX_DIGITS = "0123456789abcdefABCDEF"


def is_digit_separator(text: str, i: int) -> bool:
    """C++14 digit separator (``1'000``): the number before the quote starts with a digit, or a point
    and a digit (``.1'000``), and a digit follows. The number runs back over its earlier separators and
    its point, so ``0x12'AB'CD`` and ``0x1.f'ffp3`` are one number each."""
    if i + 1 >= len(text) or text[i] != "'" or text[i + 1] not in _HEX_DIGITS:
        return False
    j = i - 1
    while j >= 0 and (text[j].isalnum() or text[j] in "_'."):
        j -= 1
    start = j + 1
    if text[start:start + 1] == ".":
        start += 1
    return start < i and text[start] in "0123456789"


def blank_literals(text: str) -> str:
    """``text`` with each string and character literal's contents turned to spaces, at the same length (a digit
    separator is a plain character), so that a bracket, an ``=`` or a newline inside a literal reads as none."""
    out = list(text)
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch in "\"'" and not (ch == "'" and is_digit_separator(text, i)):
            j = i + 1
            while j < n and text[j] != ch:
                j += 2 if text[j] == "\\" else 1
            out[i + 1:min(j, n)] = " " * (min(j, n) - i - 1)
            i = j
        i += 1
    return "".join(out)


def split_top_level(text: str, sep: str = ",") -> List[str]:
    """Split at ``sep`` outside brackets and literals (a digit separator is a plain character)."""
    out: List[str] = []
    depth = 0
    cur: List[str] = []
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch == "'" and is_digit_separator(text, i):
            cur.append(ch)
            i += 1
            continue
        if ch in "\"'":
            j = i + 1
            while j < n and text[j] != ch:
                j += 2 if text[j] == "\\" else 1
            cur.append(text[i:j + 1])
            i = j + 1
            continue
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
            if depth < 0:
                raise ValueError(f"unbalanced {ch!r}")
        if ch == sep and depth == 0:
            out.append("".join(cur))
            cur = []
        else:
            cur.append(ch)
        i += 1
    if depth != 0:
        raise ValueError("unbalanced brackets")
    out.append("".join(cur))
    return out


def _syntax(message: str, line: Optional[int], col: Optional[int], **detail: Any) -> InlineSassError:
    return InlineSassError("syntax", message, line=line, col=col, detail=detail or None)


def parse_binders(text: str, *, line: Optional[int] = None, col: Optional[int] = None) -> BinderList:
    """Parse the text between the parentheses of ``__sass__( ... )``: ``role[_width](name)``,
    ``role[_width](name = expr)``, ``role[_width]_array(N, name)``, ``sched(mode)``, ``fence`` and the raw-word
    options."""
    result = BinderList()
    try:
        items = split_top_level(text)
    except ValueError as e:
        raise _syntax(f"binder list '{text.strip()}' has {e}; write role(name), "
                      f"role(name = expr), sched(mode) or fence separated by commas",
                      line, col) from None
    # item k starts at the earlier items' lengths plus one separator each
    starts: List[int] = []
    pos = 0
    for raw in items:
        starts.append(pos)
        pos += len(raw) + 1
    seen_names: Dict[str, str] = {}
    seen_opts: set = set()
    print_off = -1

    def claim(name: str, item: str) -> None:
        """Record that ``item`` binds ``name``, which no other item may bind."""
        if name in seen_names:
            first = seen_names[name]
            raise _syntax(f"binder name '{name}' used twice ({first} and {item}); "
                          f"each variable binds once", line, col, item=item)
        seen_names[name] = item

    def bind(item: str, item_off: int, role: str, suffix: Optional[str], name: str, expr: Optional[str],
             array: Optional[ArraySpec], is_cycles: bool, text: str) -> None:
        """Check one binder's name and append it."""
        if not _NAME_RE.match(name):
            raise _syntax(f"binder '{item}': '{name}' is not an identifier", line, col, item=item)
        if _REGLIKE_NAME_RE.match(name):
            raise _syntax(f"binder '{item}': the name '{name}' looks like a register or a "
                          f"vsass class; rename the variable", line, col, item=item)
        if name == CYCLES_HIDDEN:
            raise _syntax(f"binder '{item}': '{CYCLES_HIDDEN}' is the name print_cycles gives its count; "
                          "rename the variable", line, col, item=item)
        if expr is not None and (name in GLUE_NAMES or name.startswith(GLUE_NAME_PREFIX)):
            glue = ", ".join(sorted(GLUE_NAMES))
            raise _syntax(f"binder '{item}': a declared binder's variable takes the block's prefix, and "
                          f"'{name}' is a name the rewriter gives the block's own glue ({glue} or "
                          f"{GLUE_NAME_PREFIX}...); rename the variable", line, col, item=item)
        claim(name, item)
        width = WIDTH_SUFFIX[suffix] if suffix else None
        if array is not None and width == 256:
            raise _syntax(f"binder '{item}': on an array a width suffix asserts the element's width, and an "
                          f"element is 4, 8 or 16 bytes; {suffix} asserts 32. Bind a 32-byte element's halves "
                          "as two arrays", line, col, item=item)
        if is_cycles:
            result.options.cycles = name
        result.binders.append(BinderSpec(role=role, name=name, width=width, suffix=suffix,
                                         expr=expr, declared=expr is not None, text=text,
                                         offset=item_off, array=array))
    for raw, start in zip(items, starts):
        item = raw.strip()
        item_off = start + (len(raw) - len(raw.lstrip()))
        if not item:
            if len(items) == 1:
                return result           # `__sass__()` : no binders, id marker only
            raise _syntax("empty item in the binder list (a stray comma); remove it", line, col)
        if item in ("force", "no_ldgsts_guard", "fence", "auto_reuse"):
            if item in seen_opts:
                raise _syntax(f"option '{item}' given twice; keep one", line, col)
            seen_opts.add(item)
            setattr(result.options, item, True)
            continue
        m = _PRINT_CYCLES_RE.match(item)
        if m or item.startswith("print_cycles"):
            if m is None:
                raise _syntax(f"cannot read '{item}'; write print_cycles(\"text\") with a plain string "
                              "(no quotes or backslashes inside)", line, col, item=item)
            text = m.group("text")
            if not print_text_ok(text):
                raise _syntax(f"'{item}': print_cycles takes printable ASCII text of at most "
                              f"{PRINT_CYCLES_MAX} characters", line, col, item=item)
            if "print_cycles" in seen_opts:
                raise _syntax("option 'print_cycles(...)' given twice; keep one", line, col)
            seen_opts.add("print_cycles")
            result.options.print_cycles = text
            print_off = item_off
            continue
        m = _OPTION_RAW_RE.match(item)
        if m:
            key = m.group("key")
            if key in seen_opts:
                raise _syntax(f"option '{key}(...)' given twice; keep one", line, col)
            seen_opts.add(key)
            from . import rawword as _rw
            if key == "arch":
                val = m.group("val").strip()
                if not re.fullmatch(r"(?i)sm_?\d+[a-z]?", val):
                    raise _syntax(f"arch({val}): name an arch like arch(sm_120a)", line, col)
                result.options.arch = _rw.canonical_arch(val)
            else:
                result.options.clobber = _rw.parse_clobber(m.group("val"), line)
            continue
        m = _OPTION_SCHED_RE.match(item)
        if m:
            mode = m.group("mode")
            if "sched" in seen_opts:
                raise _syntax(f"option '{item}' given twice; keep one sched(...)", line, col)
            seen_opts.add("sched")
            choices = ", ".join(f"sched({m})" for m in BLOCK_SCHED_MODES)
            if mode in SCHED_ENV_POSTURES:
                env = SCHED_ENV_POSTURES[mode]
                raise InlineSassError(
                    "sched_mode",
                    f"sched({mode}) is not a per-block option: '{mode}' is an import-time posture "
                    f"of sass_sched (env {env}=1), a research option that CUDA Explorer never runs (the "
                    f"sass_sched API and fill_ctrl.py take it); use one of {choices}",
                    line=line, col=col, detail={"mode": mode, "env": env})
            try:
                parsed = _presets.parse(mode)
            except _presets.SchedSpellingError as e:
                if mode.split("+")[0] in _presets.PRESETS or mode in _presets.ALIASES:
                    # a known preset with an option it cannot take
                    raise InlineSassError("sched_mode", f"sched({mode}): {e}", line=line, col=col,
                                          detail={"mode": mode})
                raise _syntax(f"sched({mode}) is unknown; use one of {choices} (old names still work: "
                              f"{', '.join(sorted(_presets.ALIASES))})", line, col)
            why = sched_unoffered(parsed)
            if why is not None:
                raise InlineSassError(
                    "sched_mode", f"sched({mode}) is refused: {why}; use one of {choices}",
                    line=line, col=col, detail={"mode": mode, "preset": parsed.spelling})
            result.options.sched = parsed.spelling
            result.options.sched_spelled = parsed.alias
            continue
        m = _BINDER_RE.match(item)
        cm = None if m else _CYCLES_RE.match(item)
        if not m and not cm:
            raise _syntax(f"cannot read binder '{item}'; write in(name), out(name), "
                          f"inout(name), a width suffix like in_64(name), "
                          f"role(name = expr) or cycles(name)", line, col, item=item)
        if cm:
            # the count is an out the timing rows write, always 32 bits
            if result.options.cycles is not None:
                raise _syntax(f"'{item}': a block has one cycles(...) binder", line, col, item=item)
            role, suffix, inner = "out", "_32", cm.group("inner").strip()
        else:
            role = m.group("role")
            suffix = m.group("suffix")
            inner = m.group("inner").strip()
        if m and m.group("many"):
            # in_128_array(4, rows) is the array binder in_128(rows[4]), with its count written first
            base, count = _array_helper(item, role, suffix, inner, line, col)
            name, expr = f"{base}[{count}]", None
        else:
            if not inner:
                raise _syntax(f"binder '{item}' has no name", line, col, item=item)
            # `name = expr`: split at the first top-level '=' that is not part of == / <= / >=
            name, expr = _split_name_expr(inner)
            if expr is not None and expr == "":
                raise _syntax(f"binder '{item}' has an empty expression after '='", line, col, item=item)
        array = _array_spec(item, name, suffix, cm is not None, expr, line, col)
        if array is not None:
            # an array's glue (its copy-in, markers and write-back) holds its length and source on the line the
            # binder starts on, and the rewrite keeps the file's line count. No join of lines keeps what a line
            # break means to C++: a // comment would hide the rest of the glue, a raw string would change, a
            # directive would land mid-expression, a continuation would leave its backslash, and __LINE__ would
            # read another line. So an array binder is written on one line.
            if "\n" in item or "\r" in item:            # a bare CR breaks the line for the compiler too
                shown = re.sub(r"\s*[\r\n]\s*", " ", item)
                raise _syntax(f"binder '{shown}' is an array binder written across lines; its glue goes on the line "
                              "it starts on, and joining lines can change what it means (a // comment, a raw string, "
                              "a directive, a line continuation, __LINE__). Write it on one line, with any comment in "
                              "it as /* */, naming a long length or source before the block: a constexpr for a "
                              "length, or `auto&& row = ...;` for a source, which keeps an array's length as a "
                              "pointer local would not",
                              line, col, item=item)
            name = _ARRAY_NAME_RE.match(name).group("name")
            if suffix == ARRAY_ALIGN_SUFFIX:
                suffix = None
        bind(item, item_off, role, suffix, name, expr, array, cm is not None, item)
    glue = {ARRAY_GLUE_PREFIX + b.name for b in result.binders if b.array is not None and b.declared}
    if glue:
        glue |= ARRAY_GLUE_NAMES
        clash = next((b for b in result.binders if b.declared and b.name in glue), None)
        if clash is not None:
            raise _syntax(f"binder '{clash.text}': a block with a declared array names its own glue "
                          f"{', '.join(sorted(ARRAY_GLUE_NAMES))} and {ARRAY_GLUE_PREFIX}<array>, so a declared "
                          f"binder there may not be named '{clash.name}'; rename the variable",
                          line, col, item=clash.text)
    if result.options.print_cycles is not None and result.options.cycles is None:
        # the count goes to a variable of the block's own scope
        result.options.cycles = CYCLES_HIDDEN
        result.binders.append(BinderSpec(role="out", name=CYCLES_HIDDEN, width=32, suffix="_32", expr=None,
                                         declared=False, text="print_cycles", offset=print_off))
    return result


#: the suffix that holds an array as aligned 128-bit groups (docs/INLINE_SASS.md §26)
ARRAY_ALIGN_SUFFIX = "_x128"
#: the suffix that binds the C++ array ``rows[4]`` with its count written first, ``in_128_array(4, rows)``
#: (docs/INLINE_SASS.md §2); it is the array binder ``in_128(rows[4])``
ARRAY_HELPER_SUFFIX = "_array"


def _array_helper(item: str, role: str, suffix: Optional[str], inner: str,
                  line: Optional[int], col: Optional[int]) -> Tuple[str, str]:
    """The array's name and its count as written of ``role[_width]_array(N, name)``. The count is the array's
    length, so it is any constant expression, as in ``role(name[N])``."""
    head = item.split("(")[0].strip()
    if suffix == ARRAY_ALIGN_SUFFIX:
        raise _syntax(f"binder '{item}': {ARRAY_ALIGN_SUFFIX} holds one C++ array as aligned 128-bit groups, and an "
                      f"_array binder binds each element on its own; write {role}_x128(v[N]) or "
                      f"{role}_128_array(N, name)",
                      line, col, item=item)
    parts = split_top_level(inner)
    if len(parts) != 2 or not parts[0].strip():
        raise _syntax(f"binder '{item}': an _array binder takes the count and the array's name, like "
                      f"{head}(4, rows), which binds the C++ array rows[4]", line, col, item=item)
    count, base = parts[0].strip(), parts[1].strip()
    if _split_name_expr(base)[1] is not None:
        raise _syntax(f"binder '{item}': an _array binder takes no '= expr'; declare the array from a pointer "
                      f"with {role}(v[N] = p) instead",
                      line, col, item=item)
    if "[" in base:
        raise _syntax(f"binder '{item}': an _array binder's name has no brackets, because its count is written "
                      f"first; write {head}(N, name), or {role}(v[]) to take the length from the type",
                      line, col, item=item)
    if not _NAME_RE.match(base):
        raise _syntax(f"binder '{item}': '{base}' is not an identifier", line, col, item=item)
    return base, count


def _array_spec(item: str, name: str, suffix: Optional[str], is_cycles: bool, expr: Optional[str],
                line: Optional[int], col: Optional[int]) -> Optional[ArraySpec]:
    """The brackets of an array binder's name (``v[]``, ``v[N]``), or None for a plain binder; ``_x128`` on a
    name without brackets refuses."""
    m = _ARRAY_NAME_RE.match(name)
    if m is None:
        if suffix == ARRAY_ALIGN_SUFFIX:
            raise _syntax(f"binder '{item}': {ARRAY_ALIGN_SUFFIX} holds an array as aligned 128-bit groups, and "
                          f"'{name}' names no array; write the brackets, like {item.split('(')[0]}({name}[])",
                          line, col, item=item)
        return None
    if is_cycles:
        raise _syntax(f"'{item}': the cycle count is one 32-bit value, not an array", line, col, item=item)
    length = m.group("length").strip() or None
    # the brackets outside string and character literals, so sizeof("]") is one length
    depth = 0
    seen = blank_literals(length or "")
    for ch in seen:
        depth += {"[": 1, "]": -1}.get(ch, 0)
        if depth < 0:                     # m[2][4]: the regex read "2][4" as one length
            raise _syntax(f"binder '{item}': a binder takes one array dimension; bind one row of a 2-D array, "
                          f"like {item.split('(')[0]}(v[] = {m.group('name')}[k])", line, col, item=item)
    if length is not None and (";" in seen or "{" in seen or "}" in seen):
        raise _syntax(f"binder '{item}': the length '{length}' is not a constant expression; write a number, a "
                      "macro or a constexpr name, like v[8] or v[N]", line, col, item=item)
    return ArraySpec(length=length, align128=suffix == ARRAY_ALIGN_SUFFIX)


def _split_name_expr(inner: str) -> Tuple[str, Optional[str]]:
    """``"x"`` -> ("x", None); ``"x = a[i]"`` -> ("x", "a[i]"). A literal counts for nothing, so an array
    length such as ``v[sizeof("]")]`` splits after its own brackets."""
    seen = blank_literals(inner)
    depth = 0
    i = 0
    n = len(inner)
    while i < n:
        ch = seen[i]
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        elif ch == "=" and depth == 0:
            nxt = inner[i + 1] if i + 1 < n else ""
            prev = inner[i - 1] if i > 0 else ""
            if nxt != "=" and prev not in "=<>!":
                return inner[:i].strip(), inner[i + 1:].strip()
        i += 1
    return inner.strip(), None


# Control spans: the .hsass grammar, with kerneltools.sass_workflow's messages.
def _is_span_candidate(group: str) -> bool:
    """A ``{...}`` group is a control span when every token is a span token and one is an S field."""
    body = group.strip()
    if not (body.startswith("{") and body.endswith("}")):
        return False
    body = body[1:-1].strip()
    if body.startswith("!"):
        body = body[1:].strip()
    toks = body.split()
    if not toks:
        return False
    has_s = False
    for t in toks:
        m = _CTRL_SPAN_TOKEN_RE.match(t)
        if m is None:
            return False
        key = m.group("key")
        if key and key.upper() == "S":
            has_s = True
    return has_s


def _parse_span(span: str, *, where: str = "",
                block_rules: bool = True) -> Dict[str, int]:
    body = span.strip()
    if body.startswith("{") and body.endswith("}"):
        body = body[1:-1]
    body = body.strip()
    if body.startswith("!"):
        body = body[1:].strip()
    control: Dict[str, int] = {}
    seen: set = set()
    ctx = f"{where}: " if where else ""

    def refuse(msg: str) -> InlineSassError:
        return InlineSassError("span", msg, detail={"span": span})

    for tok in body.split():
        m = _CTRL_SPAN_TOKEN_RE.match(tok)
        if m is None:
            raise refuse(f"{ctx}bad control token {tok!r} in {span!r} "
                         "(want S<0-15> [Y] W<0-5|-> R<0-5|-> B<0-5,...|-> [!])")
        if m.group("pin"):
            continue
        key = m.group("key").upper()
        val = m.group("val")
        if key in seen:
            raise refuse(f"{ctx}duplicate {key} in control span {span!r}")
        seen.add(key)
        if key == "Y":
            if val:
                raise refuse(f"{ctx}Y takes no value in control span {span!r}")
            control["yield"] = 0
            continue
        if key == "S":
            if val == "-" and block_rules:
                continue                   # S-: the stall and yield are the scheduler's (scoreboards only)
            if not val.isdigit():
                raise refuse(f"{ctx}S needs a stall count 0-15 in {span!r}"
                             + (", or S- in a __sass__ block to leave it to the scheduler"
                                if val == "-" else ""))
            control["stall"] = int(val)
            continue
        if key in ("W", "R"):
            fld = "wr_barrier" if key == "W" else "rd_barrier"
            if val == "-":
                control[fld] = 7
            elif val.isdigit() and int(val) <= 5:
                control[fld] = int(val)
            else:
                raise refuse(f"{ctx}{key}{val}: scoreboard index must be 0-5 or - in {span!r}")
            continue
        if val == "-" or val == "":
            control["wait_mask"] = 0
            continue
        mask = 0
        for part in val.split(","):
            if not part.isdigit() or int(part) > 5:
                raise refuse(f"{ctx}B{val}: wait scoreboards must be 0-5 (comma list) "
                             f"or - in {span!r}")
            mask |= 1 << int(part)
        control["wait_mask"] = mask
    if block_rules and "S" not in seen:
        raise refuse(f"{ctx}control span {span!r} needs S<0-15>: a new row must spell its "
                     "stall count (S and optional Y alone leave barriers to the scheduler), or "
                     "S- with W, R or B to pin only the scoreboards")
    if "S" in seen and "stall" not in control:
        # S- pins the scoreboards and leaves the stall and yield to the scheduler. The stall and yield
        # below are a placeholder the fill replaces, as W, R and B are on a stalls-only row
        if "Y" in seen:
            raise refuse(f"{ctx}S- leaves the stall and yield to the scheduler, so {span!r} cannot "
                         "spell Y; write S<0-15> Y to pin them")
        if not {"W", "R", "B"} & seen:
            raise refuse(f"{ctx}S- pins only the scoreboards, so {span!r} must spell W, R or B "
                         "(W- R- B- pins none)")
        control["stall"] = 1
    if "Y" not in seen:
        control["yield"] = 1               # an explicit S without Y = keep issuing
    control.setdefault("wr_barrier", 7)
    control.setdefault("rd_barrier", 7)
    control.setdefault("wait_mask", 0)
    for key, value in control.items():
        limit = _CONTROL_LIMITS[key]
        if not (0 <= value <= limit):
            raise refuse(f"{ctx}control field {key}={value} outside 0..{limit}")
    st = control.get("stall")          # absent only for a lint's partial span
    if control["yield"] == 1 and st is not None and (st == 0 or st >= 12):
        # an encoding rule: raw yield 1 has no word with stall 0 or 12-15 (nvdisasm rejects it)
        raise refuse(f"{ctx}S{control['stall']} without Y in {span!r}: stall 0 and "
                     "stall 12-15 must yield (no keep-issuing word exists); add Y")
    return control


@lru_cache(maxsize=1024)
def _span_items(span: str, block_rules: bool = True):
    return tuple(_parse_span(span, block_rules=block_rules).items())


# a span is a visitor's text in a guest build's worker, which keeps the parse for one build
_serve_mode.clear_at_sweep(_span_items.cache_clear)


def span_control(span: str, *, where: str = "",
                 block_rules: bool = True) -> Dict[str, int]:
    """The assembler control dict of a span (raw yield: 1 = keep issuing, no ``Y``). ``block_rules=False``
    (serve/sasslint.py, checking existing SASS) drops the one hand-written-block rule: a new row spells S."""
    try:
        return dict(_span_items(span, block_rules))
    except InlineSassError:
        # errors are not cached: rerun for this caller's diagnostic
        return _parse_span(span, where=where, block_rules=block_rules)


def normalize_span(span: str, *, where: str = "") -> str:
    """Canonical leading form ``{S.. [Y] W.. R.. B..}`` with every field
    spelled, ``S-`` for a scoreboards-only span. A leading ``!`` is accepted and dropped (every span pins)."""
    c = span_control(span, where=where)
    parts = ["S-"] if span_scoreboards_only(span) else [f"S{c['stall']}"]
    if c["yield"] == 0:
        parts.append("Y")
    parts.append("W-" if c["wr_barrier"] == 7 else f"W{c['wr_barrier']}")
    parts.append("R-" if c["rd_barrier"] == 7 else f"R{c['rd_barrier']}")
    waits = ",".join(str(k) for k in range(6) if (c["wait_mask"] >> k) & 1)
    parts.append(f"B{waits}" if waits else "B-")
    return "{" + " ".join(parts) + "}"


def span_has_barriers(span: str) -> bool:
    """Whether ``span`` explicitly spells any W, R, or B barrier token."""
    for tok in span.strip().strip("{}").strip().lstrip("!").split():
        m = _CTRL_SPAN_TOKEN_RE.match(tok)
        if m and m.group("key") and m.group("key").upper() in ("W", "R", "B"):
            return True
    return False


def span_scoreboards_only(span: str) -> bool:
    """Whether ``span`` spells ``S-``: it pins the W, R and B scoreboards and leaves the stall and yield to the
    scheduler, the mirror of a stalls-only span."""
    for tok in span.strip().strip("{}").strip().lstrip("!").split():
        m = _CTRL_SPAN_TOKEN_RE.match(tok)
        if m and m.group("key") and m.group("key").upper() == "S":
            return m.group("val") == "-"
    return False


@dataclass
class Ref:
    kind: str                       # "$" or "!"
    name: str
    sub: Union[int, str, None]      # vsass.normal_part's form of the modifier, or None (full width)
    text: str                       # the token as written ("$x.1", "!y", "$v[3].x")
    idx: Optional[int] = None       # an array element's index (`$v[3]`), docs/INLINE_SASS.md §26

    def as_tuple(self) -> Tuple[Any, ...]:
        return (self.kind, self.name, self.sub) if self.idx is None else (self.kind, self.name, self.sub, self.idx)


@dataclass
class ParsedRow:
    text: str                       # canonical row: guard + opcode + operands, no span, no ';'
    span: Optional[str]             # the raw `{...}` control span or None
    guard: Optional[str]            # "@P0", "@!UP1", ... or None
    opcode: str                     # "FADD", "STG.E", "LDS.128", ...
    operands: List[str]             # split at top-level commas, stripped
    refs: List[Ref]                 # `$x`, `!y.1` in operand order
    vregs: List[str]                # V0, D1, Q2, UV0, VP0, ... (vsass tokens)
    raw_regs: List[str]             # R42, UR9, P3, UP1 (sentinels excluded)
    has_desc_auto: bool
    line: int                       # ORIGINAL source line
    span_norm: Optional[str] = None # normalize_span(span) when a span is present
    control: Optional[Dict[str, int]] = None   # span_control(span) when present
    stall_only: bool = False        # True when span pinned stall/yield without W/R/B barriers
    sb_only: bool = False           # True when span spelled S-: W/R/B pinned, stall/yield the scheduler's
    kind: str = "insn"              # only "insn" emits SASS; "label" | "mark" | "begin" | "end"
    label: Optional[str] = None     # label rows: the defined name
    branch_target: Optional[str] = None  # BRA rows: the label they name (D21)
    mark: Optional[str] = None      # directive rows: the mark or bracket name
    word: Optional[int] = None      # a raw word's 128-bit IC; opcode ".word" until rawword.resolve_rows
    pasted: Optional[str] = None    # a dump paste's instruction text
    opaque: bool = False            # a raw word modelled as no opcode (rawword.RAW_OPAQUE_ROOTS)
    source_text: Optional[str] = None  # instruction as authored (`.r` spelled `.reuse`), before scratch translation

    @property
    def base_opcode(self) -> str:
        return self.opcode.split(".", 1)[0]

    def ref_tuples(self) -> List[Tuple[str, str, Union[int, str, None]]]:
        return [r.as_tuple() for r in self.refs]


def line_span(first: int, last: int) -> str:
    """``line 16`` for one line, ``lines 16-18`` for more: a range's words, never ``lines 16-16``."""
    return f"line {first}" if first == last else f"lines {first}-{last}"


def _source_row(row: ParsedRow) -> str:
    """Quote the authored row before canonicalization and register lowering."""
    return row.source_text if row.source_text is not None else _show(row.text)


_COMMENT_START_RE = re.compile(r"//|/\*")


def strip_comments(rows: Sequence[Tuple[int, str]]) -> List[Tuple[int, str]]:
    """Remove ``//`` and ``/* */`` comments (a block comment may span rows) from ``(line, text)`` pairs."""
    out: List[Tuple[int, str]] = []
    in_block = False
    for line, text in rows:
        buf: List[str] = []
        i = 0
        n = len(text)
        while i < n:
            if in_block:
                j = text.find("*/", i)
                if j < 0:
                    i = n
                    break
                in_block = False
                i = j + 2
                continue
            marker = _COMMENT_START_RE.search(text, i)
            if marker is None:
                buf.append(text[i:])
                break
            buf.append(text[i:marker.start()])
            if marker.group() == "//":
                break
            in_block = True
            i = marker.end()
        out.append((line, "".join(buf)))
    return out


def _row_error(code: str, message: str, line: int, **detail: Any) -> InlineSassError:
    return InlineSassError(code, message, line=line, detail=detail or None)


def _flat_part(part: str, text: str, line: int, binders: Sequence[str] = ()) -> str:
    """A row's guard or operands in flat member tokens, names as their numbers (vsass.scratch_to_flat); ``text`` is
    the row as written, for the refusal, and after `!` each of ``binders`` stays the binder's last use."""
    try:
        return _scratch_to_flat(part, binders=binders, row_part=True)
    except _VsassError as e:
        # the row's own line number is the block's, and the error adds it; a part refusal names its token, as a
        # binder's does
        why = re.sub(r'^line [0-9]+: ', '', e.args[0])
        raise _row_error(e.code or "syntax", why if e.code == "scratch_unit_access" else f"'{text}': {why}",
                         line) from None


def _split_operands(text: str, line: int) -> List[str]:
    try:
        parts = split_top_level(text)
    except ValueError as e:
        raise _row_error("syntax", f"operands '{_show(text)}' have {e}", line)
    return [p.strip() for p in parts if p.strip()] if text.strip() else []


#: a part a binder of at most 256 bits has (`.q1`, `.d3`); past these, a part number is an array group's
_BINDER_GROUP_PARTS = frozenset({"q0", "q1", "d0", "d1", "d2", "d3"})


def _scan_refs(text: str, line: int, arrays: Optional[Dict[str, ArraySpec]] = None) -> List[Ref]:
    """The references of one row's operands. ``arrays``: the block's array binders by name, when the binder
    list is known; then an index or an array group on anything else refuses here (without it, the rewriter has
    already judged the row)."""
    refs: List[Ref] = []
    for m in _REF_RE.finditer(text):
        kind, name, sub, idx = m.group("kind"), m.group("name"), m.group("sub"), m.group("idx")
        if kind == "!" and (_RAW_PRED_RE.match(name) or _VPRED_RE.fullmatch(name)):
            continue                      # `!P0`, `!PT`, `!VP0`: predicate negation, not a binder
        shown = m.group(0)
        array = None if arrays is None else arrays.get(name)
        if sub is not None and array is not None and array.align128 and idx is None \
                and re.fullmatch(r"[dq]0[0-9]+", sub):
            # an _x128 group: arrays.resolve would bind `.q01` as group 1, but the viewer's width words
            # (sass-isa/viewer/width_words.js) read a part's first digit, `.q0`, so the one spelling keeps the two
            # agreeing. Anywhere else the checks below refuse it with the parts message, as any part past .q1 or .d3
            raise _row_error("syntax", f"'{shown}': write the part without a leading 0, "
                             f"{shown[:-len(sub)]}{sub[0]}{int(sub[1:])}", line, ref=shown)
        if sub is not None and sub[0] in "dq" and sub[1:].isdigit() and sub not in _BINDER_GROUP_PARTS \
                and arrays is not None and (array is None or idx is not None):
            # what _REF_BAD_SUB_RE says of `.q2` on a binder, as before arrays. `.q10` and `.d12` refuse here
            # too: before arrays the row kept them for a later stage to refuse, and the renderer, which reads
            # `[dq][0-9]+` as an array group, must never see them on a binder that is no array
            raise _row_error("syntax", _bad_sub_message(shown[:-len(sub) - 1], sub), line)
        tail = text[m.end():]
        bad = _REF_BAD_SUB_RE.match(tail)
        if bad:
            raise _row_error("syntax", _bad_sub_message(shown, bad.group(1)), line)
        index = None
        if idx is not None and arrays is not None and array is None:
            index = 0             # no array binder: _check_array_refs refuses the index, however it is spelled
        elif idx is not None:
            if re.fullmatch(r"0[0-9]+", idx):
                raise _row_error(
                    "syntax", f"'{shown}': write the index without a leading 0, ${name}[{int(idx, 10)}] or "
                    f"${name}[{int(idx, 10):#x}]. C++ reads a leading 0 as octal, so the tool takes neither "
                    "meaning", line, ref=shown)
            if not _INDEX_RE.match(idx):
                raise _row_error(
                    "syntax", f"'{shown}': an array index is a decimal or hex literal, like ${name}[3] or "
                    f"${name}[0x3]. A row never passes through the C preprocessor, so a macro such as "
                    f"${name}[N] does not reach it: write the number", line, ref=shown)
            index = int(idx, 0)
        refs.append(Ref(kind=kind, name=name, sub=normal_part(sub), text=shown, idx=index))
    return refs


def _check_array_refs(refs: List[Ref], binders: "BinderList", line: int) -> None:
    """An array binder is named by element (``$v[i]``) or, held ``_x128``, by group (``$v.q<k>``, ``$v.d<k>``);
    an index on any other binder refuses (docs/INLINE_SASS.md §26). The index's range is the bind's to judge,
    since the length is known only once the kernel compiles."""
    for r in refs:
        b = binders.binder(r.name)
        if b is None:
            continue
        if b.array is None:
            if r.idx is not None:
                raise _row_error("syntax", f"'{r.text}': {r.name} is not an array binder, so it takes no index; "
                                 f"bind the whole array as {b.role}({r.name}[]), or write ${r.name}", line, ref=r.text)
            continue
        if r.idx is not None:
            continue
        group = r.sub if isinstance(r.sub, str) and r.sub[:1] in ("d", "q") and r.sub[1:].isdigit() else None
        if group is None:
            raise _row_error("syntax", f"'{r.text}': {r.name} is an array; name an element, ${r.name}[0] for the "
                             "first" + (f", or a 128-bit group, ${r.name}.q0" if b.array.align128 else ""),
                             line, ref=r.text)
        if not b.array.align128:
            raise _row_error("syntax", f"'{r.text}': only an array bound {b.role}{ARRAY_ALIGN_SUFFIX}(...) is held "
                             f"in aligned 128-bit groups, so {r.name} has no .{group[0]}<k> parts; write "
                             f"{b.role}{ARRAY_ALIGN_SUFFIX}({r.name}[...]) or name the elements, ${r.name}[i]",
                             line, ref=r.text)


def _control_row(opcode: str, guard: Optional[str], operands: List[str],
                 line: int) -> Optional[str]:
    """Judge one control-flow row (D21) -> the branch's label, None for EXIT."""
    if opcode not in BLOCK_CONTROL_OPCODES:
        raise _row_error("control_flow", control_flow_refusal(opcode), line, opcode=opcode)
    if opcode in EXIT_OPCODES:
        if guard is not None and guard.lstrip("@!").startswith("U"):
            raise _row_error(
                "control_flow", f"{_show(guard)} {opcode}: EXIT takes a non-uniform "
                f"guard (@P0, @!P0, @VP0); nvcc never writes a uniform one "
                f"and it does not assemble (checked on sm_120a). "
                f"{CONTROL_FLOW_ALLOWED}", line, opcode=opcode)
        if len(operands) > 1 or (operands
                                 and not _EXIT_OPERAND_RE.match(operands[0])):
            raise _row_error(
                "control_flow", f"'{opcode} {_show(', '.join(operands))}': EXIT takes at "
                "most one predicate operand (P0-P6 or a VP scratch, maybe negated, like @!P0 EXIT P1; "
                f"not a uniform one, and a constant PT belongs in the guard). {CONTROL_FLOW_ALLOWED}",
                line, opcode=opcode)
        return None
    if not operands:
        raise _row_error("label", f"{opcode} needs a target label defined in this "
                         f"block (like 'BRA loop'); add the label operand", line,
                         opcode=opcode)
    tgt, cond = operands[-1], operands[:-1]
    if opcode == "BRA.DIV":
        if len(cond) != 1 or not _DIV_MASK_RE.match(cond[0]):
            raise _row_error(
                "control_flow", f"'{opcode} {_show(', '.join(operands))}': BRA.DIV takes "
                f"one uniform mask register before its label (URn, URZ, a UV "
                f"scratch or a binder, like BRA.DIV UR4, loop; ~URZ is not "
                f"supported). {CONTROL_FLOW_ALLOWED}", line, opcode=opcode)
    elif len(cond) > 1 or (cond and not _PRED_OPERAND_RE.match(cond[0])):
        raise _row_error(
            "control_flow", f"'{opcode} {_show(', '.join(operands))}': {opcode} takes at "
            f"most one predicate operand before its label (like BRA.U !UP0, "
            f"loop; a constant PT belongs in the guard). {CONTROL_FLOW_ALLOWED}",
            line, opcode=opcode)
    if not _BLOCK_LABEL_RE.match(tgt):
        kindmsg = ("a numeric displacement/address"
                   if (tgt.lstrip("-").split() or [""])[0][:1].isdigit() or
                   tgt.lstrip("-").startswith("0x")
                   else f"'{_show(tgt)}'")
        raise _row_error("label", f"{opcode} {_show(tgt)}: a block branch targets a "
                         f"label defined in the SAME block ('BRA loop'), never "
                         f"{kindmsg}; targets outside the block are refused by "
                         f"construction", line, opcode=opcode)
    return tgt


def _cond_operands(row: "ParsedRow") -> List[str]:
    """The condition operands: all of an EXIT's, those before a branch's label."""
    if row.opcode in EXIT_OPCODES:
        return list(row.operands)
    if row.branch_target is not None:
        return list(row.operands[:-1])
    return []


def fires(row: "ParsedRow") -> str:
    """When a control row transfers control: ``"always"``, ``"never"`` (@!PT/@!UPT) or ``"cond"``.

    Any guard, predicate operand or ``.DIV`` makes it conditional, as every sass-isa walk reads it
    (sass_sched.cfg build_cfg, verify_barriers _falls_through). A bare ``BRA.U.ANY L`` is always taken:
    ``.ANY`` widens a guard's condition over the warp but adds none."""
    if row.guard in ("@!PT", "@!UPT"):
        return "never"
    if "DIV" in row.opcode.split(".")[1:]:
        return "cond"
    if row.guard in (None, "@PT", "@UPT") and not _cond_operands(row):
        return "always"
    return "cond"


SYNC_BARRIER_OPCODES = frozenset(("BAR.SYNC", "BAR.SYNC.DEFER_BLOCKING"))


def sync_barrier_id(opcode, guard, operands):
    """Constant full-CTA synchronization supported by the marker compiler."""
    if opcode not in SYNC_BARRIER_OPCODES or guard is not None or len(operands) != 1:
        return None
    value = operands[0]
    if not re.fullmatch(r"(?:0[xX][0-9a-fA-F]+|[0-9]+)", value):
        return None
    ident = int(value, 16 if value.lower().startswith("0x") else 10)
    return ident if 0 <= ident < 16 else None


def parse_body(rows: Iterable[Any], *, binders: Optional[BinderList] = None,
               where: str = "", whole: bool = True) -> List[ParsedRow]:
    """Parse a block's body rows (``BodyRow`` objects or ``(line, text)`` pairs; comments stripped, blanks
    dropped), each ``[{span}] [@guard] OPCODE operands [{span}] [;]``. With ``binders``, every
    ``$``/``!`` reference must name one. ``whole=False``: part of a body, so no check across its rows."""
    pairs: List[Tuple[int, str]] = []
    for r in rows:
        if isinstance(r, tuple):
            pairs.append((int(r[0]), str(r[1])))
        else:
            pairs.append((int(r.line), str(r.text)))
    out: List[ParsedRow] = []
    # a declared binder wins over a named predicate: in the operands, `!VPtr` ends binder VPtr
    pred_like = [b.name for b in binders.binders if _PRED_LIKE_NAME_RE.fullmatch(b.name)] if binders is not None else []
    from . import rawword as _rw
    for k, (line, clean, raw) in enumerate(_rw.fold_words(pairs)):
        if raw is not None:
            out.append(_word_row(raw, line, where))
            continue
        text = clean.strip()
        if not text:
            continue
        dm = _DIRECTIVE_RE.match(text)
        if dm:
            out.append(_directive_row(dm.group("kind"), dm.group("rest"), text, line))
            continue
        if _LABEL_RE.match(text):
            name = text.rstrip(":").strip()
            if not _BLOCK_LABEL_RE.match(name):
                raise _row_error("label", f"'{text}': a block label is a lowercase-initial "
                                 f"identifier (like 'loop:' or 'skip_2:'); '{name}' would "
                                 f"read as a register, opcode or vsass token", line)
            out.append(ParsedRow(
                text=name + ":", span=None, guard=None, opcode="", operands=[],
                refs=[], vregs=[], raw_regs=[], has_desc_auto=False, line=line,
                kind="label", label=name))
            continue
        text = long_reuse(text)                 # `.r` is `.reuse` from here on, in every refusal that quotes the row
        span: Optional[str] = None
        if text.startswith("{"):
            close = text.find("}")
            head = text[:close + 1] if close >= 0 else ""
            if head and _is_span_candidate(head):
                span, text = head, text[close + 1:].strip()
        if text.endswith(";"):
            text = text[:-1].rstrip()
        if text.endswith("}"):
            open_ = text.rfind("{")
            tail = text[open_:] if open_ >= 0 else ""
            if tail and _is_span_candidate(tail):
                if span is not None:
                    raise _row_error("syntax", f"row has two control spans ({span} and "
                                     f"{tail}); keep one, at the start or before the ';'",
                                     line)
                span, text = tail, text[:open_].strip()
        if ";" in text:
            raise _row_error("syntax", f"'{text}': one instruction per row; a ';' may only "
                             f"end the row (a control span goes before it)", line)
        for grp in _BRACE_RE.findall(text):
            if _is_span_candidate(grp):
                raise _row_error("syntax", f"'{text}': a control span must be at the start of "
                                 f"the row or at its end before the ';'", line)
        if "{" in text or "}" in text:
            # only `{0,1}`-style operand lists may remain; they must balance
            try:
                split_top_level(text)
            except ValueError as e:
                raise _row_error("syntax", f"'{text}': {e}", line)
        if not text:
            raise _row_error("syntax", f"row {span} has no instruction after the control span", line)
        source_text = text
        toks = text.split(None, 1)
        guard: Optional[str] = None
        if toks[0].startswith("@"):
            guard = _flat_part(toks[0], text, line)     # `@!VPdone` is a named predicate's number from here on
            if not _GUARD_RE.match(guard):
                raise _row_error("syntax", f"'{toks[0]}' is not a predicate guard "
                                 f"(want @P0, @!P0, @UP0, @!UP0, @VP0); binding a predicate "
                                 f"with '$' is not supported", line)
            text = toks[1].strip() if len(toks) > 1 else ""
            if not text:
                raise _row_error("syntax", f"guard {toks[0]} has no instruction after it", line)
            toks = text.split(None, 1)
        opcode = toks[0]
        if not _OPCODE_RE.match(opcode):
            raise _row_error("syntax", f"'{opcode}' is not an opcode (want an upper-case "
                             f"mnemonic like FADD, STG.E, LDS.128)", line)
        base = opcode.split(".", 1)[0]
        operand_text = toks[1].strip() if len(toks) > 1 else ""
        # scratch syntax v2 ends here: from now on scratch tokens are flat members (vsass.scratch_to_flat)
        operand_text = _flat_part(operand_text, text, line, pred_like)
        operands = _split_operands(operand_text, line)
        branch_target: Optional[str] = None
        if base in CONTROL_FLOW_OPCODES:
            branch_target = _control_row(opcode, guard, operands, line)
        if base == "MEMBAR":
            raise _row_error("membar", f"{opcode} is not allowed inside a __sass__ block: ptxas often writes "
                             "four `@!PT LDS RZ, [RZ]` rows directly in front of a MEMBAR (every run of "
                             "those rows in an sm_120a corpus grep was followed by one, #4549), what they "
                             "protect is not measured, and a block's own MEMBAR would ship without them "
                             "(#2415), so use the fence option (__sass__(fence, ...)), whose membar.cta "
                             "ptxas compiles itself, to fence the block",
                             line, opcode=opcode)
        # it assembles, and read 0 in every lane on B200 and a GB202; S2R is right on every arch
        if base == "CS2R" and "SR_LANEID" in operands[1:]:
            raise _row_error("cs2r_laneid", f"'{text}': CS2R reads SR_LANEID as 0 in every lane "
                             f"(measured on sm_100a and sm_120a); read the lane with "
                             f"S2R {_show(operands[0])}, SR_LANEID", line, opcode=opcode)
        if base.startswith("BAR") and sync_barrier_id(opcode, guard, operands) is None:
            raise _row_error("barrier", f"{opcode} is a barrier form not supported inside "
                             f"a __sass__ block; use unpredicated BAR.SYNC or "
                             f"BAR.SYNC.DEFER_BLOCKING with one constant barrier ID 0..15. "
                             f"All participating threads must reach the same synchronization",
                             line, opcode=opcode)
        refs = _scan_refs(operand_text, line, None if binders is None else
                          {b.name: b.array for b in binders.binders if b.array is not None})
        if binders is not None:
            for r in refs:
                if binders.binder(r.name) is None:
                    # `$rows2` under in_128_array(4, rows): until 2026-11-28 that binder bound the variables rows0 to
                    # rows3; it binds the C++ array rows[4]
                    # every way to read the name as an array's name and an index: $c10 is c1's element 0, or c's 10
                    digits = len(r.name) - len(r.name.rstrip("0123456789"))
                    olds = [(binders.binder(r.name[:-n]), r.name[-n:]) for n in range(1, digits + 1)]
                    for owner, k in ((o, k) for o, k in olds if o is not None and o.count_first):
                        base = owner.name
                        raise _row_error("syntax", f"'{r.text}': {owner.text} binds the C++ array "
                                         f"{base}[{owner.array.length}], not the variables {base}0, {base}1 and so "
                                         f"on; declare {base} as an array and write ${base}[{int(k)}]",
                                         line, ref=r.text)
                    known = ", ".join(b.name for b in binders.binders) or "(none)"
                    raise _row_error("syntax", f"'{r.text}' names no binder of this block "
                                     f"(binders: {known}); add {r.name} to the binder list",
                                     line, ref=r.text)
            _check_array_refs(refs, binders, line)
        span_norm = control = None
        stall_only = sb_only = False
        if span is not None:
            wh = where or f"line {line}"
            control = span_control(span, where=wh)
            span_norm = normalize_span(span, where=wh)
            sb_only = span_scoreboards_only(span)
            stall_only = not span_has_barriers(span)
            if control["stall"] == 0 and base != "NOP":
                raise InlineSassError("span", f"{wh}: {span} on {opcode}: stall 0 is legal "
                                      f"only on NOP; use S1 or more", line=line,
                                      detail={"span": span, "opcode": opcode})
        canon = " ".join(t for t in (guard, opcode, ", ".join(operands)) if t)
        out.append(ParsedRow(
            text=canon, span=span, guard=guard, opcode=opcode, operands=operands,
            refs=refs, vregs=_VREG_RE.findall(operand_text) + _VPRED_RE.findall(operand_text),
            raw_regs=_RAW_R_RE.findall(operand_text),
            has_desc_auto=bool(_DESC_AUTO_RE.search(operand_text)), line=line,
            span_norm=span_norm, control=control, stall_only=stall_only, sb_only=sb_only,
            branch_target=branch_target, source_text=source_text))
    if not whole:
        return out
    if any(r.word is not None for r in out):
        for r in out:
            if r.kind != "insn" or r.word is not None:
                continue
            if r.control is None:
                raise _row_error(
                    "raw_block_row_unpinned",
                    f"'{_source_row(r)}': this block holds a raw word, so every row "
                    "ships as written and needs an explicit control span; "
                    "add one like {S1 W- R- B-} (help {topic: \"inline_sass\"}: "
                    "Spans)",
                    r.line)
            if r.sb_only:
                raise _row_error(
                    "raw_block_row_unpinned",
                    f"'{_source_row(r)}': this block holds a raw word, so every row you write ships as "
                    "written; S- leaves the stall to the scheduler, so spell S<0-15> instead "
                    "(help {topic: \"inline_sass\"}: Spans)",
                    r.line)
            # Every authored row of a block with a raw word ships as written (INLINE_SASS_RAW.md R4b; only the
            # tool's glue rows are filled, R4c), so a span without W, R or B pins the whole word there, with those
            # fields '-', as every such span did before stalls-only spans existed (demos/tutorial/raw_sass
            # teaches {S4} on every row).
            r.stall_only = False
    if not any(r.kind == "insn" for r in out):
        raise InlineSassError("empty_body", "the __sass__ block has no instruction row; write at least one instruction",
                              line=(pairs[0][0] if pairs else None))
    # D21: labels are block-local, so a branch out of the block is impossible by construction
    defined: Dict[str, int] = {}
    for r in out:
        if r.kind != "label":
            continue
        if r.label in defined:
            raise _row_error("label", f"'{r.label}:' is defined twice in this block "
                             f"(first on line {defined[r.label]}); a label is defined "
                             f"once", r.line)
        defined[r.label] = r.line
    for r in out:
        if r.kind == "insn" and r.branch_target is not None \
                and r.branch_target not in defined:
            known = ", ".join(sorted(defined)) or "(none defined)"
            raise _row_error("label", f"'{r.opcode} {r.branch_target}': no label "
                             f"'{r.branch_target}:' in this block (labels here: {known}); "
                             f"a block branch only targets its own block's labels", r.line)
    _check_directives(out)
    if any(r.kind == "label" or r.branch_target is not None
           or r.opcode in EXIT_OPCODES for r in out):
        block_cfg(out, where=where)
    return out


def _word_row(raw: Any, line: int, where: str) -> ParsedRow:
    """A ``.word`` row before decoding, pinned by the word's own control field (R2d)."""
    from . import rawword as _rw
    why = _rw.control_why(raw.word, None)
    if why is not None:
        raise _row_error("raw_word_control", f"{where or 'block'}: the raw word "
                         f"{_rw.word_hex(raw.word)} has {why}", line)
    c = _rw.word_control(raw.word)
    parts = [f"S{c['stall']}"] + (["Y"] if c["yield"] == 0 else [])
    parts.append("W-" if c["wr_barrier"] == 7 else f"W{c['wr_barrier']}")
    parts.append("R-" if c["rd_barrier"] == 7 else f"R{c['rd_barrier']}")
    waits = ",".join(str(k) for k in range(6) if (c["wait_mask"] >> k) & 1)
    parts.append(f"B{waits}" if waits else "B-")
    return ParsedRow(
        text=f".word 0x{_rw.word_hex(raw.word)}", span=None, guard=None,
        opcode=_rw.WORD_OPCODE, operands=[], refs=[], vregs=[], raw_regs=[],
        has_desc_auto=False, line=line, span_norm="{" + " ".join(parts) + "}",
        control=c, word=raw.word, pasted=raw.pasted)


def _directive_row(kind: str, rest: str, text: str, line: int) -> ParsedRow:
    """One ``.mark``/``.begin``/``.end`` row: an identifier or quoted name, nothing after it."""
    rest = rest.strip()
    if rest.endswith(";"):
        rest = rest[:-1].rstrip()
    if not rest:
        raise _row_error("bracket", f"'.{kind}' needs a name: write .{kind} "
                         f"tile or .{kind} \"tile loop\"", line)
    if rest.startswith("{") or rest.endswith("}"):
        raise _row_error("bracket", f"'{text}': a .{kind} row emits no SASS, "
                         "so it takes no control span", line)
    if rest.startswith('"'):
        close = rest.find('"', 1)
        if close < 0 or rest[close + 1:].strip():
            raise _row_error("bracket", f"'{text}': a quoted name is one "
                             "string with nothing after it, like "
                             f".{kind} \"tile loop\"", line)
        name = rest[1:close]
    else:
        name = rest
        if not _DIRECTIVE_IDENT_RE.match(name):
            raise _row_error("bracket", f"'{text}': a .{kind} name is one "
                             "identifier (like .{0} tile) or a quoted string "
                             "(like .{0} \"tile loop\")".format(kind), line)
    why = mark_name_why(name)
    if why is not None:
        raise _row_error("bracket", f"'{text}': {why}", line)
    # re-parseable: a name that is not one identifier keeps its quotes
    shown = name if _DIRECTIVE_IDENT_RE.match(name) else f'"{name}"'
    return ParsedRow(text=f".{kind} {shown}", span=None, guard=None, opcode="",
                     operands=[], refs=[], vregs=[], raw_regs=[],
                     has_desc_auto=False, line=line, kind=kind, mark=name)


def _check_directives(rows: Sequence[ParsedRow]) -> None:
    """Brackets nest and close inside their block, each holding an instruction; every name is used once."""
    open_: List[Tuple[str, int, int]] = []     # (name, line, insns so far)
    seen: Dict[str, int] = {}
    insns = 0
    for r in rows:
        if r.kind == "insn":
            insns += 1
            continue
        if r.kind not in DIRECTIVE_KINDS:
            continue
        name = r.mark or ""
        if r.kind in ("mark", "begin"):
            if name in seen:
                raise _row_error("bracket", f"'{name}' is named twice in this "
                                 f"block (first on line {seen[name]}); a mark "
                                 "or bracket name is used once", r.line)
            seen[name] = r.line
            if r.kind == "begin":
                open_.append((name, r.line, insns))
            continue
        # .end
        if not open_:
            raise _row_error("bracket", f"'.end {name}' closes nothing: no "
                             f"'.begin {name}' is open before it in this block",
                             r.line)
        top, top_line, at = open_[-1]
        if top != name:
            if any(n == name for n, _l, _i in open_):
                raise _row_error("bracket", f"'.end {name}' crosses bracket "
                                 f"'{top}' (opened on line {top_line}): "
                                 f"brackets nest, so close '{top}' first",
                                 r.line)
            raise _row_error("bracket", f"'.end {name}' has no '.begin {name}' "
                             "in this block", r.line)
        if insns == at:
            raise _row_error("bracket", f"bracket '{name}' holds no instruction "
                             f"(lines {top_line}-{r.line}); put at least one "
                             "row between .begin and .end", r.line)
        open_.pop()
    if open_:
        name, line, _at = open_[-1]
        raise _row_error("bracket", f"'.begin {name}' is never closed: add "
                         f"'.end {name}' before the block's closing brace (a "
                         "bracket cannot leave its block)", line)


def body_marks(rows: Iterable[Any]) -> List[Dict[str, Any]]:
    """The Timeline directives of a body as ``[{"kind", "name", "line"}]``; raw rows are parsed (and
    refused) as ``parse_body`` does."""
    rows = list(rows)
    if not all(isinstance(r, ParsedRow) for r in rows):
        rows = parse_body(rows)
    return [{"kind": r.kind, "name": r.mark, "line": r.line} for r in rows if r.kind in DIRECTIVE_KINDS]


@dataclass
class BlockCfg:
    """The block-local CFG over instruction rows (D21). ``branch_ord``: branch ordinal -> target ordinal;
    ordinal ``n`` is the block's end. An EXIT that always fires has no successor. ``exits``: EXITs that can
    fire; ``to_end``: branches to the end, never-taken ones included (their displacement lands there);
    ``reach_after[j]``: every ordinal reachable after j.

    Rows run out of text order only around a taken backward branch, whether it closes a loop or comes back from
    a step placed out of line. ``back_spans`` holds one (target, branch) span per such branch, and ``loop_spans``
    those of them that close a loop. ``hold_spans`` is ``back_spans`` with every two spans that share a row
    merged into one. No path leaves a hold span and comes back to it, so a binder released inside one is held to
    the span's last row (``widen_release``). A scratch name lives over a row range of its own, which
    ``widen_range`` widens until no path leaves it and comes back. ``detours`` serves that: one (target, branch,
    rows that reach the branch, rows the target reaches) per backward branch that closes no loop, the two row sets
    as bit masks."""
    insns: List["ParsedRow"]
    succ: List[List[int]]
    branch_ord: Dict[int, int]
    loop_spans: List[Tuple[int, int]]
    reach_after: Sequence[Set[int]]
    exits: Set[int] = field(default_factory=set)
    to_end: Set[int] = field(default_factory=set)
    back_spans: List[Tuple[int, int]] = field(default_factory=list)
    hold_spans: List[Tuple[int, int]] = field(default_factory=list)
    detours: List[Tuple[int, int, int, int]] = field(default_factory=list)

    @property
    def has_branch(self) -> bool:
        return bool(self.branch_ord)

    def widen_range(self, lo: int, hi: int) -> Tuple[int, int]:
        """The smallest row range that holds rows lo..hi and that no path leaves and comes back to.

        It takes in every loop span it touches, whole, as the allocator always has. It takes in a detour (a
        backward branch that closes no loop) only when a path from one of its rows to another runs through that
        branch: one of its rows reaches the branch, and the branch's target reaches one of its rows. A value
        that is not live across an out-of-line step is therefore not held over it."""
        loops = _merge_spans(self.loop_spans)
        while True:
            rows = (1 << (hi + 1)) - (1 << lo)
            taken = [(a, b) for a, b in loops if a <= hi and lo <= b]
            taken += [(t, j) for t, j, before, after in self.detours if rows & before and rows & after]
            wider = (min([lo] + [a for a, _b in taken]), max([hi] + [b for _a, b in taken]))
            if wider == (lo, hi):
                return wider
            lo, hi = wider

    def hold_span(self, k: int) -> Optional[Tuple[int, int]]:
        """The hold span that row k lies in, or None."""
        return next(((lo, hi) for lo, hi in self.hold_spans if lo <= k <= hi), None)

    def widen_release(self, k: int) -> int:
        """A release inside a hold span frees its unit only after the span's last row: earlier rows may run again."""
        span = self.hold_span(k)
        return k if span is None else span[1]


class _ReachAfter(Sequence):
    """Exact reachability, computed only for rows whose releases need it."""
    def __init__(self, succ):
        self.succ = succ
        self.cache = {}

    def __len__(self):
        return len(self.succ)

    def __getitem__(self, j):
        if isinstance(j, slice):
            return [self[k] for k in range(*j.indices(len(self)))]
        if j < 0:
            j += len(self)
        if not 0 <= j < len(self):
            raise IndexError(j)
        if j not in self.cache:
            acc = set()
            work = list(self.succ[j])
            while work:
                v = work.pop()
                if v in acc:
                    continue
                acc.add(v)
                if v < len(self):
                    work.extend(self.succ[v])
            self.cache[j] = acc
        return self.cache[j]


def _merge_spans(spans: Sequence[Tuple[int, int]]) -> List[Tuple[int, int]]:
    """``spans`` in row order, with every two that share a row merged into one. Nested spans become the outer
    one, and two that only follow each other, as rows 0..3 and 4..7 do, stay apart."""
    out: List[Tuple[int, int]] = []
    for lo, hi in sorted(spans):
        if out and lo <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], hi))
        else:
            out.append((lo, hi))
    return out


def _refuse_irreducible(insns: List["ParsedRow"], succ: List[List[int]], pred: List[List[int]],
                        branch_ord: Dict[int, int], wh: str) -> None:
    """Refuse a loop that is entered at more than one row (irreducible control flow).

    A depth-first walk from the entry finds every edge that goes back to a row the walk is still inside. The flow
    is reducible exactly when the target of each such edge dominates its source, which means that every path from
    the entry to the source passes the target. Every row is reachable here (``block_cfg`` checked)."""
    n = len(insns)
    post: List[int] = []
    done = {0: False}                       # False while the walk is still inside the row
    stack = [(0, iter(succ[0]))]
    going_back: List[Tuple[int, int]] = []
    while stack:
        v, edges = stack[-1]
        w = next(edges, None)
        if w is None:
            stack.pop()
            done[v] = True
            post.append(v)
        elif w not in done:
            done[w] = False
            stack.append((w, iter(succ[w] if w < n else ())))
        elif not done[w]:
            going_back.append((v, w))
    if not going_back:
        return
    # immediate dominators (Cooper, Harvey and Kennedy), over the rows in reverse postorder
    order = post[::-1]
    rank = {v: i for i, v in enumerate(order)}
    idom = {0: 0}
    changed = True
    while changed:
        changed = False
        for v in order[1:]:
            new = None
            for p in pred[v]:
                if p not in idom:
                    continue
                a, b = p, p if new is None else new
                while a != b:
                    while rank[a] > rank[b]:
                        a = idom[a]
                    while rank[b] > rank[a]:
                        b = idom[b]
                new = a
            if idom.get(v) != new:
                idom[v], changed = new, True
    for u, v in going_back:
        d = u
        while rank[d] > rank[v]:
            d = idom[d]
        if d != v:
            raise _irreducible(insns, succ, branch_ord, u, v, wh)


def _irreducible(insns: List["ParsedRow"], succ: List[List[int]], branch_ord: Dict[int, int], u: int, v: int,
                 wh: str) -> InlineSassError:
    """The refusal for the loop that runs from row v round to row u and back, which a path enters past row v.

    The loop it shows is the shortest way from row v to row u. The entry it shows is the edge on which the
    shortest path from the block's first row to row u that misses row v first meets that loop. Such a path exists
    because row v does not dominate row u."""
    n = len(insns)

    def shortest(start: int, miss: int) -> List[int]:
        came = {start: start}
        found = [start]
        for r in found:                     # breadth first: ``found`` grows while it is read
            for w in succ[r] if r < n else ():
                if w not in came and w != miss:
                    came[w] = r
                    found.append(w)
        rows = [u] if u in came else []
        while rows and rows[-1] != start:
            rows.append(came[rows[-1]])
        return rows[::-1]
    loop = set(shortest(v, -1))
    way_in = shortest(0, v)
    at = next((i for i, r in enumerate(way_in) if r in loop), 0)
    rule = ("a loop is entered at its first row only (this control flow is irreducible). The fix: enter the loop "
            f"at row {v}, or give the rows that both ways run a copy of their own")
    if at == 0:                             # no entry edge to show
        return InlineSassError(
            "control_flow",
            f"{wh}: the loop that runs from row {v} round to row {u} ({_source_row(insns[u])!r}) and back is "
            f"entered at more than one row; {rule}", line=insns[u].line)
    x, y = way_in[at - 1], way_in[at]
    verb = "jumps into" if branch_ord.get(x) == y else "runs on into"
    return InlineSassError(
        "control_flow",
        f"{wh}: row {x} ({_source_row(insns[x])!r}) {verb} the middle of a loop, at row {y} "
        f"({_source_row(insns[y])!r}); the loop runs from row {v} round to row {u} "
        f"({_source_row(insns[u])!r}) and back, and {rule}", line=insns[x].line)


def block_cfg(rows: Sequence["ParsedRow"], *, where: str = "") -> BlockCfg:
    """Build and validate the block CFG: refuse an unreachable row, a row from which no path ends, and a loop
    that is entered at more than one row (irreducible flow)."""
    wh = where or "the block"
    insns: List[ParsedRow] = []
    label_ord: Dict[str, int] = {}
    for r in rows:
        if r.kind == "label":
            label_ord[r.label] = len(insns)
        elif r.kind == "insn":
            # .mark/.begin/.end emit no SASS: like labels, not rows
            insns.append(r)
    n = len(insns)
    succ: List[List[int]] = []
    branch_ord: Dict[int, int] = {}
    never_taken: Set[int] = set()
    exits: Set[int] = set()
    for j, r in enumerate(insns):
        edges: List[int] = []
        # an opaque raw word (a raw EXIT) falls through like any row
        is_exit = r.opcode in EXIT_OPCODES and not r.opaque
        fire = fires(r) if (r.branch_target is not None or is_exit) else None
        if r.branch_target is not None:
            t = label_ord[r.branch_target]   # existence checked by parse_body
            branch_ord[j] = t
            # a never-firing branch adds no edge (its target would look reachable) but keeps its ordinal
            if fire == "never":
                never_taken.add(j)
            else:
                edges.append(t)
        elif is_exit and fire != "never":
            # The thread ends: no edge to any row, nor to the block's end.
            exits.add(j)
        if fire != "always":
            edges.append(j + 1)
        succ.append(sorted(set(edges)))
    # reachability from the entry
    seen: Set[int] = set()
    work = [0] if n else []
    while work:
        v = work.pop()
        if v in seen or v >= n:
            seen.add(v)
            continue
        seen.add(v)
        work.extend(succ[v])
    for j, r in enumerate(insns):
        if j not in seen:
            raise InlineSassError(
                "control_flow",
                f"{wh}: row {j} ({_source_row(r)!r}) is unreachable: no path from the block entry reaches it (an "
                "unpredicated BRA skips it on every path, an unconditional EXIT ends the path before it, or "
                "the only branch to it has a constant-false @!PT/@!UPT guard, which never fires); delete "
                "the row, put a label on it that a branch reaches, or give the branch a real predicate",
                line=r.line)
    # every path must be able to end, at the block's end or an EXIT; otherwise it loops forever
    pred: List[List[int]] = [[] for _ in range(n + 1)]
    for j, edges in enumerate(succ):
        for v in edges:
            pred[v].append(j)
    can_end: Set[int] = set()
    work = ([n] if n in seen else []) + sorted(exits)
    while work:
        v = work.pop()
        if v in can_end:
            continue
        can_end.add(v)
        work.extend(pred[v])
    if n and 0 not in can_end:
        raise InlineSassError(
            "control_flow",
            f"{wh}: the block can never fall through to the code after it or reach an EXIT "
            "(every path loops; a @!PT/@!UPT guard never fires, so such a branch is no exit); "
            "give the loop a predicated back edge (@P0 BRA loop) with a real predicate so "
            f"the block has an exit", line=insns[-1].line)
    for j, r in enumerate(insns):
        if j not in can_end:
            raise InlineSassError(
                "control_flow",
                f"{wh}: row {j} ({_source_row(r)!r}) loops forever: no path from it reaches the block's "
                "end or an EXIT, so every thread that gets there hangs (a @!PT/@!UPT guard "
                "never fires, so such a branch is no exit); give its loop a predicated exit",
                line=r.line)
    # a never-taken backward branch is no edge: it closes no loop and must not widen releases
    back_spans = sorted({(t, j) for j, t in branch_ord.items() if t <= j and j not in never_taken})
    if back_spans:                          # without one, every edge goes forward and nothing repeats
        _refuse_irreducible(insns, succ, pred, branch_ord, wh)
    after = _ReachAfter(succ)               # its own cache: reach_after stays lazy for the releases
    loop_spans = [(t, j) for t, j in back_spans if j in after[t]]

    def mask(found: Iterable[int]) -> int:
        return sum(1 << r for r in set(found) if r < n)

    def reaching(j: int) -> Set[int]:
        found: Set[int] = set()
        work = [j]
        while work:
            r = work.pop()
            if r not in found:
                found.add(r)
                work.extend(pred[r])
        return found
    detours = [(t, j, mask(reaching(j)), mask({t} | after[t])) for t, j in back_spans if (t, j) not in loop_spans]
    # a branch to the block's end, never-taken too, keeps the row after the block (patch._end_branch_rows)
    to_end = {j for j, t in branch_ord.items() if t == n}
    return BlockCfg(insns=insns, succ=succ, branch_ord=branch_ord, loop_spans=loop_spans,
                    reach_after=_ReachAfter(succ), exits=exits, to_end=to_end,
                    back_spans=back_spans, hold_spans=_merge_spans(back_spans), detours=detours)
