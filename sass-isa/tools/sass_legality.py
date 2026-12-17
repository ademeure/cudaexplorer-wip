"""Silicon-legality advisories for assembled SASS: the tier-(c) oracle.

Tiers: (a) the assembler rejects (AssembleError); (b) nvdisasm rejects the word in context; (c) the
word decodes cleanly but the SM raises CUDA_ERROR_ILLEGAL_INSTRUCTION, knowable only on silicon.
This module remembers tier (c) from the generated schemas/<arch>/silicon_legality.json, plus the
OPERAND_RULES whose verdict turns on a register number. sass_assemble refuses fatal
verdicts unless allow_illegal=True.

SL.check_text("IMAD.HI.U32.X R24, P2, R16, R17, R18, PT ;", "sm_120a")
# -> ("sm-illegal", {advisory}) or ("unknown", None)

DOMAIN LIMIT: the table keys verdicts on instruction text, so control-word legality is invisible
(STS with wr_barrier=4 faults, with rd_barrier=5 runs): Q-CTRLWORD-LEGALITY, listed in KNOWN_GAPS.
A clean assemble means "not known-bad by text", never "legal".

Lookup keys, most specific first: instruction-body bits, canonical text, register-independent shape
(kind_key), sorted-modifier shape, variant key. Bytes lead: a text match whose recorded bytes differ
is demoted (STALE_BYTES) and cannot refuse. "mixed" (legality depends on the setting) is advisory, never fatal.
Path: $SASS_SILICON_LEGALITY, then the schema's sibling file, then schemas/<arch>/.
"""

from __future__ import annotations

import json
import os
import re
import sys
import threading
from functools import lru_cache

from rsi_core import identity
from rsi_core import serve_mode
from rsi_core.sass_text import split_operands

_TOOLS = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.environ.get("SASS_ISA_ROOT") or os.path.dirname(_TOOLS)

ARTIFACT_BASENAME = "silicon_legality.json"
ENV_PATH = "SASS_SILICON_LEGALITY"

STATUS_LEGAL = "legal"
STATUS_SM_ILLEGAL = "sm-illegal"
STATUS_ORACLE_REJECTED = "oracle-rejected"
STATUS_MIXED = "mixed"
STATUS_UNTESTED = "untested"
STATUS_UNKNOWN = "unknown"

# Statuses that mean "this will fail": the only ones a refusal raises on.
FATAL_STATUSES = frozenset((STATUS_SM_ILLEGAL, STATUS_ORACLE_REJECTED))

STALE_BYTES = "-bytes-differ"

# What this table's oracle cannot see, as data a caller can print next to a green light.
DOMAIN = "text-keyed (opcode + modifiers + operand kinds)"

KNOWN_GAPS = ({
    "id": "Q-CTRLWORD-LEGALITY",
    "arch": "sm_120a",
    "measured": "launched on an RTX PRO 6000",
    "class": "control-word-dependent legality (bits 105-121)",
    "example_text": "STS [R17], R16 ;",
    "illegal_when": {"wr_barrier": 4},
    "legal_when": {"rd_barrier": 5},
    "symptom": "nvdisasm rejects the redump: \"Unrecognized operation for functional unit 'uC'\"",
    "why_invisible": "the verdict is keyed on instruction TEXT, and both spellings ARE the same text — "
                     "a store writes no register, so it may carry only a read barrier",
    "consequence": "the table under-counts illegality by whatever this class contains; a refusal "
                   "that does not fire is NOT a legality proof",
    "nvdisasm_part_closed_by": "sass_assemble's control-word vocabulary check: the control values each "
                               "variant accepts, in sass-isa/control_vocab/<arch>.json",
    "still_open": "control words nvdisasm accepts but the SM refuses",
},)
QUIET_STATUSES = frozenset((STATUS_LEGAL, STATUS_UNTESTED, STATUS_UNKNOWN))

# Instruction-body bits; 105-121 control, 122-125 reuse.
_BODY_MASK = (1 << 105) - 1

_WS_RE = re.compile(r"\s+")
_REUSE_RE = re.compile(r"\.reuse\b")


def canon_text(text):
    """Whitespace-collapsed, no trailing ';', no .reuse (reuse cannot change whether the SM accepts
    it)."""
    return _canon_text(str(text))


@lru_cache(maxsize=16384)
def _canon_text(text):
    t = _REUSE_RE.sub("", text).strip()
    while t.endswith(";"):
        t = t[:-1].rstrip()
    t = _WS_RE.sub(" ", t)
    return t.replace(" ,", ",").strip()


def body_key(ic):
    if isinstance(ic, str):
        ic = int(ic.strip().lower().replace("0x", ""), 16)
    return f"{int(ic) & _BODY_MASK:027x}"


_KIND_RE = (
    (re.compile(r"^-?\|?~?UR\d+\|?$"), "UR"),
    (re.compile(r"^-?\|?~?R\d+(\.reuse)?\|?$"), "R"),
    (re.compile(r"^!?U?P[T\d]$"), "P"),
    (re.compile(r"^!?UPT?\d*$"), "P"),
    (re.compile(r"^-?RZ$"), "R"),
    (re.compile(r"^c\[.*\]$"), "C"),
    (re.compile(r"^cx?\[.*\]$"), "C"),
    (re.compile(r"^a\[.*\]$"), "A"),
    (re.compile(r"^\[.*\]$"), "M"),
    (re.compile(r"^desc\[.*$"), "D"),
)
_GUARD_RE = re.compile(r"^@!?U?P[T\d]+\s+")


def _operand_kind(tok):
    t = tok.strip()
    for rx, k in _KIND_RE:
        if rx.match(t):
            return k
    return "I"


def kind_key(text):
    return _kind_key(str(text))


@lru_cache(maxsize=16384)
def _kind_key(text):
    s = text.strip().rstrip(";").strip()
    s = _GUARD_RE.sub("", s)
    s = s.replace(".reuse", "")
    parts = s.split(None, 1)
    if not parts:
        return "|"
    if len(parts) == 1:
        return parts[0] + "|"
    return parts[0] + "|" + ",".join(_operand_kind(o) for o in split_operands(parts[1]) if o)


# in a guest build's worker (KernelScope's serve/guest_build.py) both parses last one build, since a line holds a
# visitor's instruction text
serve_mode.clear_at_sweep(_canon_text.cache_clear)
serve_mode.clear_at_sweep(_kind_key.cache_clear)


def sort_mods(kind_key_str):
    """kind_key with sorted head modifiers: nvdisasm orders them differently from the table text
    (29/900 units). Coarser, so consulted only after exact and kind keys miss.
    """
    return _sort_mods(str(kind_key_str))


@lru_cache(maxsize=16384)
def _sort_mods(kind_key_str):
    op, _sep, rest = kind_key_str.partition("|")
    mods = op.split(".")
    return ".".join([mods[0]] + sorted(mods[1:])) + "|" + rest


def shape_key(text):
    return sort_mods(kind_key(text))


# Operand constraints by architecture.
_SILICON_BY_SM = {89: "L4", 90: "H100", 100: "B200", 103: "B300",
                  120: "RTX PRO 6000"}
_FLEET_NAME_BY_SM = {89: "sm_89", 90: "sm_90a", 100: "sm_100a",
                     103: "sm_103a", 120: "sm_120a"}

_HADD2_F32_MEASURED = {
    120: "R16, -R16 and a plain RZ in operand A each faulted at launch, as did -RZ moved to operand B, "
         "and only -RZ in operand A ran; a compiled kernel holding HADD2.F32 R24, -R40, R56.H0_H0 "
         "faulted on every launch",
    **dict.fromkeys((89, 90, 100, 103), "every setting launched with R16 in operand A faulted"),
}
# Arches whose own ptxas writes a real register in operand A (sm_75), so a refusal would reject
# compiler output.
_HADD2_F32_EXCLUDED = {75: "sm_75's ptxas writes a real register in operand A (208,020 of the 209,468 "
                           "HADD2.F32 instructions in the sm_75 kernels examined)"}
_HADD2_F32_UNMEASURED = ("every arch measured faults (sm_89, sm_90a, sm_100a, sm_103a, sm_120a), and ptxas "
                         "writes operand A as -RZ in every HADD2.F32 of the sm_80, sm_86, sm_89, sm_90a, "
                         "sm_100a, sm_103a and sm_120a kernels examined (2,641,612 instructions)")

_CLMAD_MEASURED = {120: "odd destinations faulted at launch (CLMAD.LO/.HI R17 and R19, R28, R28, R28), and so "
                        "did a source on the destination's odd half (CLMAD.LO R20, R21, R12, R14); every "
                        "even form ran, R28, R28, R28, R28 included"}
_CLMAD_UNMEASURED = ("nvdisasm's life ranges read and write every CLMAD register operand as a 64-bit pair "
                     "on this arch too, and a misaligned pair faulted every time it was measured (sm_120a)")

_IMAD_HI_MEASURED = {120: "odd c registers faulted in every form, each read 4,000 times by one warp, at 10 "
                          "warps per SMSP and beside competing warps, while the same form with an even c "
                          "ran clean: IMAD.HI.U32 R24, R29, 0x5, R33 / R24, R29, R31, R33 / R24, P4, R29, "
                          "R31, R33, IMAD.HI.U32.X R24, P4, R29, R31, R33, P5 and IMAD.HI R24, R29, R31, R33"}
_UIMAD_HI_MEASURED = {120: "UIMAD.HI.U32 UR22, UR16, UR17, UR21 and UIMAD.HI.U32 UR22, UP1, UR16, UR17, UR21 "
                           "faulted in every launch configuration tried, while UR20 in the c operand ran clean"}
_HI_PAIR_UNMEASURED = ("the high half of a multiply-add takes a 64-bit addend, which the SM reads as an "
                       "aligned register pair; every odd c measured faulted (sm_120a), and ptxas writes an "
                       "even c in every IMAD.HI and UIMAD.HI of the kernels examined")

_HMNMX2_BF16_FTZ_MEASURED = {
    sm: f"all {n} .BF16_V2.FTZ settings launched faulted (register, |register| and immediate sources, "
        f"with and without .NAN, .XORSIGN and .IS_A), and every .BF16_V2 setting without .FTZ ran"
    for sm, n in ((89, 8), (90, 20), (100, 20), (103, 16), (120, 20))}
_HMNMX2_BF16_FTZ_UNMEASURED = ("every .BF16_V2.FTZ setting faulted on every arch measured (sm_89, sm_90a, "
                               "sm_100a, sm_103a and sm_120a), whatever its registers")

_CS2R_LANEID_MEASURED = dict.fromkeys(
    (100, 120), "a warp read 0 in every lane from CS2R.32 Rx, SR_LANEID, and 0..31 from S2R beside it")
_CS2R_LANEID_UNMEASURED = ("it read 0 in every lane on both arches measured (sm_100a and sm_120a), and "
                           "inline SASS refuses it on every arch")

# The uniform register file holds UR0..UR79 on the 8-bit-field arches; UR80..UR254 encode and
# nvdisasm renders them, but the SM raises 715 when the kernel runs.
UR_FILE_SIZE = 80
_UR_FILE_MEASURED = {
    **dict.fromkeys((100, 103), "a kernel using UR80 or above faulted at launch"),
    120: "the uniform register file is exactly 80 registers: UR79 ran and UR80 faulted at launch"}
_UR_FILE_UNMEASURED = ("sm_100a, sm_103a and sm_120a each fault from UR80, and wherever this arch's UR "
                       "field encodes UR80 it is taken to fault the same way (a 6-bit field cannot encode it)")
_UR_GROUP_UNMEASURED = ("no uniform group based at UR{last} was measured, but it reaches UR{nxt}, and a "
                        "register from UR80 up faults wherever one was measured")
_HI_UR_C_UNMEASURED = ("the measurements put R registers in IMAD.HI's c operand, not uniform ones; IMAD.HI "
                       "reads c as a 64-bit pair, and every odd c measured faulted")

_REG_TOKEN_RE = re.compile(r"^(U?R)(\d+|Z)(?![A-Za-z0-9_])")
# A uniform register operand starts the operand or follows an address's `[` or `+`, a sign or `|`;
# a symbol such as `($fn$UR80)` names no register, so backquoted spans are dropped first.
_UR_OPERAND_RE = re.compile(r"(?:^|(?<=[\s\[+\-|!~,]))UR(\d+)(?![A-Za-z0-9_])")
_SYMBOL_RE = re.compile(r"`[^`]*`")
_PRED_OUT_RE = re.compile(r"^!?U?P(?:\d|T)$")


_ARCH_TOKEN_RE = re.compile(r"^\s*(?:sm_?)?(\d{2,3})([a-z]?)\s*$", re.IGNORECASE)


def _sm_number(arch):
    m = _ARCH_TOKEN_RE.match(str(arch or ""))
    return int(m.group(1)) if m else None


def _arch_name(arch):
    m = _ARCH_TOKEN_RE.match(str(arch or ""))
    return f"sm_{m.group(1)}{m.group(2).lower()}" if m else None


def _split_line(text):
    """(opcode, [operands]) with guard, ';' and whitespace removed; ('', []) for an empty line."""
    s = _GUARD_RE.sub("", str(text or "").strip()).strip()
    while s.endswith(";"):
        s = s[:-1].rstrip()
    parts = s.split(None, 1)
    if not parts:
        return "", []
    return parts[0], [o for o in split_operands(parts[1]) if o] if len(parts) > 1 else []


def _reg_token(tok):
    """(negated, 'R'|'UR', number|'Z', suffixes) of a register operand like '|R0|.H0_H0'; None
    otherwise."""
    t = tok.strip()
    neg = t.startswith("-")
    t = t.lstrip("-~!").lstrip("|")
    m = _REG_TOKEN_RE.match(t)
    if m is None:
        return None
    rest = t[m.end():].replace("|", "").replace(".reuse", "")
    return neg, m.group(1), m.group(2), rest


def _hadd2_f32_violation(opcode, ops):
    mods = opcode.split(".")
    if mods[0] != "HADD2" or "F32" not in mods[1:] or len(ops) < 2:
        return None
    a = _reg_token(ops[1])
    if a is None or a[1] != "R":
        return None
    neg, _kind, num, rest = a
    if neg and num == "Z" and not rest:
        return None
    why = f"operand A is `{ops[1]}`"
    if num == "Z" and not neg:
        why += " (the zero register not negated faults too)"
    elif num == "Z":
        why += (" (a swizzled -RZ is a different encoding that was never "
                "measured and that ptxas never writes; drop the swizzle)")
    return {"operand": ops[1], "operand_index": 1, "detail": why}


def _clmad_violation(opcode, ops):
    if opcode.split(".")[0] != "CLMAD":
        return None
    odd = []
    for i, tok in enumerate(ops):
        r = _reg_token(tok)
        if r is None or r[2] == "Z":
            continue
        if int(r[2]) % 2:
            odd.append((i, f"{r[1]}{r[2]}"))
    if not odd:
        return None
    names = [n for _i, n in odd]
    roles = ", ".join(("destination " if i == 0 else "source ") + n
                      for i, n in odd)
    return {"odd_registers": names,
            "operand_index": odd[0][0],
            "detail": f"{roles} {'is' if len(odd) == 1 else 'are'} odd"}


def _hi_pair_violation(opcode, ops):
    """IMAD.HI / UIMAD.HI read the c operand as an aligned 64-bit pair: an odd c faults. The
    sources start after the destination and its predicate outputs (a carry-out, PT)."""
    mods = opcode.split(".")
    if mods[0] not in ("IMAD", "UIMAD") or "HI" not in mods[1:]:
        return None
    i = 1
    while i < len(ops) and _PRED_OUT_RE.match(ops[i].strip()):
        i += 1
    if len(ops) < i + 3:
        return None
    c = ops[i + 2]
    r = _reg_token(c)
    if r is None or r[2] == "Z" or int(r[2]) % 2 == 0:
        return None
    name = f"{r[1]}{r[2]}"
    hit = {"operand": c, "operand_index": i + 2, "odd_registers": [name],
           "detail": f"the c operand {name} is odd"}
    if mods[0] == "IMAD" and r[1] == "UR":
        hit["unmeasured"] = _HI_UR_C_UNMEASURED
    return hit


# A group can span 8 uniform registers (a TMA's descriptor and coordinates), so a row naming UR72 or
# above may reach UR80; sass_rw's classifier, the scheduler's register reader, knows each width.
_GROUP_REACH = 8
_RW = []                # [the sass_rw module], [None] when tools/ has no stall/, or [the load error]


def _rw_registers(text):
    """The registers sass_rw says `text` reads or writes; None when tools/ carries no stall/ (the
    text checks answer alone) or the classifier cannot read this row; the load error, a str, when
    sass_rw is present but will not load (a part missing or rewritten since its import, a bad
    synth artifact, another checkout's copy), because then nothing knows whether the row's groups reach UR80. This never
    raises."""
    if not _RW:
        # A plain import (the retired factory's chain keyed its steps by import statements). A
        # box carries many sass_rw.py copies and a bare import takes whichever reached sys.path or
        # sys.modules first, so a copy from anywhere but this stall/ counts as a load failure.
        stall = os.path.join(os.path.dirname(os.path.abspath(__file__)), "stall")
        path = os.path.join(stall, "sass_rw.py")
        if not os.path.isfile(path):
            _RW.append(None)
        else:
            try:
                if stall not in sys.path:
                    sys.path.append(stall)
                try:
                    import sass_rw
                except ImportError:
                    import sass_rw  # one stale .pyc fails the import that removes it
                got = getattr(sass_rw, "__file__", None)
                if not got or os.path.realpath(got) != os.path.realpath(path):
                    raise ImportError(f"sass_rw resolved to {got or 'a module with no file'}, "
                                      "not this checkout's copy")
                _RW.append(sass_rw)
            except (Exception, SystemExit) as exc:  # noqa: BLE001 - untrusted, broken or foreign
                _RW.append(f"{path} did not load: {type(exc).__name__}: {exc}"[:400])
    if _RW[0] is None or isinstance(_RW[0], str):
        return _RW[0]
    # The analytic rules alone, not classify(): the module is the scheduler's, and the learned or
    # synth tables it has loaded (or activated in this context) could read a group narrower than
    # its rule, which would let the row through.
    mod = _RW[0]
    try:
        _guard, _opc, root, mods, ops = mod.parse_inst(text)
        rule = mod.RULES.get(root)
        if rule is None:
            return None
        rw = mod.RW()
        rule(mods, ops, rw)
    except (Exception, SystemExit):       # noqa: BLE001 - a row the classifier cannot read
        return None
    if rw.guessed:
        return None
    return set(rw.reads) | set(rw.writes)


def _ur_group_reach(text):
    """(first, top) uniform registers past the file that the groups in `text` reach, by sass_rw,
    or None."""
    regs = _rw_registers(text)
    if isinstance(regs, str):
        return regs
    over = sorted(int(r[2:]) for r in regs or () if re.fullmatch(r"UR\d+", r)
                  and int(r[2:]) >= UR_FILE_SIZE)
    return (over[0], over[-1]) if over else None


# Conversions name their destination type, then their source type: F2F.F32.F64 reads a 64-bit
# source, which sass_rw's analytic tier counts as one register.
_CVT_ROOTS = frozenset(("F2F", "F2I", "I2F", "I2I"))
# A uniform branch target is a 64-bit address; sass_rw's analytic tier reads BRXU's as one register.
_UR_TARGET_ROOTS = frozenset(("BRXU", "JMXU"))
_TYPES_64 = frozenset(("F64", "S64", "U64"))
_TYPES = _TYPES_64 | frozenset(("F16", "BF16", "F32", "S8", "U8", "S16", "U16", "S32", "U32"))


def _hmnmx2_bf16_ftz_violation(opcode, ops):
    mods = opcode.split(".")[1:]
    if "BF16_V2" not in mods or "FTZ" not in mods:
        return None
    return {"detail": "this row sets both"}


def _cs2r_laneid_violation(opcode, ops):
    for i, tok in enumerate(ops[1:], 1):
        if tok.strip() == "SR_LANEID":
            return {"operand": tok, "operand_index": i, "detail": "this row's source is SR_LANEID",
                    "fix": "read the lane with S2R, as in `S2R %s, SR_LANEID`" % ops[0].strip()}
    return None


def _ur_file_violation(opcode, ops):
    """The first operand naming a uniform register past the file, or a group that reaches past it.
    The text alone shows a 64-bit group based at the file's last register in a descriptor
    `desc[URn]`, a .64 op whose opcode starts with U, and a .WIDE multiply-add's destination or
    c; sass_rw's
    classifier shows every other group (a .64 or fp64 source, a TMA's) when it can load."""
    mods = opcode.split(".")
    all64 = mods[0].startswith("U") and "64" in mods[1:]
    wide = "WIDE" in mods[1:]
    types = [m for m in mods[1:] if m in _TYPES]
    cvt64 = mods[0] in _CVT_ROOTS and len(types) >= 2 and types[-1] in _TYPES_64
    src = 1
    while src < len(ops) and _PRED_OUT_RE.match(ops[src].strip()):
        src += 1
    last = UR_FILE_SIZE - 1
    for i, tok in enumerate(ops):
        t = _SYMBOL_RE.sub("", tok)
        over = [int(n) for n in _UR_OPERAND_RE.findall(t) if int(n) >= UR_FILE_SIZE]
        if over:
            return {"operand": tok, "operand_index": i,
                    "detail": f"UR{over[0]} is past the uniform register file"}
        r = _reg_token(t)
        whole = r is not None and r[1] == "UR" and r[2] == str(last)
        if (re.search(r"desc\[UR%d\]" % last, t)
                or (whole and (all64 or (wide and i in (0, src + 2))
                               or (cvt64 and i == len(ops) - 1)
                               or mods[0] in _UR_TARGET_ROOTS))):
            return {"operand": tok, "operand_index": i,
                    "detail": (f"UR{last} starts a 64-bit group here, whose second register "
                               f"UR{last + 1} is past the uniform register file"),
                    "unmeasured": _UR_GROUP_UNMEASURED.format(last=last, nxt=last + 1)}
    near = [(i, n) for i, tok in enumerate(ops)
            for n in map(int, _UR_OPERAND_RE.findall(_SYMBOL_RE.sub("", tok)))
            if n >= UR_FILE_SIZE - _GROUP_REACH]
    if near:
        reach = _ur_group_reach(opcode + " " + ", ".join(ops))
        if isinstance(reach, str):
            i, n = max(near, key=lambda x: x[1])
            return {"operand": ops[i], "operand_index": i,
                    "detail": (f"it names UR{n}, and the register classifier that says whether "
                               f"its groups reach UR80 is unavailable ({reach})"),
                    "unmeasured": ("sass_rw is present but did not load, so this row's register "
                                   "widths are unknown; a refusal is not a pass"),
                    "fix": ("restore tools/stall/sass_rw.py and its parts, or restart the process "
                            "after an edit, or build the word with allow_illegal=True")}
        if reach is not None:
            first, top = reach
            # the highest-numbered register named is the likeliest base of the group that reaches
            i, n = max(near, key=lambda x: x[1])
            starts = ", ".join(f"UR{m}" for _i, m in near)
            return {"operand": ops[i], "operand_index": i,
                    "detail": (f"its uniform register groups (named from {starts}) reach "
                               f"UR{top}, past the uniform register file, by sass_rw's "
                               "register widths"),
                    "unmeasured": _UR_GROUP_UNMEASURED.format(last=n, nxt=first),
                    "fix": (f"start the group at UR{last - (top - n)} or below, so it ends by "
                            f"UR{last}")}
    return None


# Each rule applies everywhere but `excluded`; `measured` maps SM number to evidence, unless the hit
# names its own `unmeasured` reason (a form the measurement did not cover). An opcode of "*" applies
# to every opcode, and `trigger` is a substring a line needs for the rule to look. The first rule a
# row breaks answers, so the uniform register file comes first.
OPERAND_RULES = (
    {"id": "uniform-register-file",
     "opcode": "*",
     "trigger": "UR",
     "constraint": (f"only UR0..UR{UR_FILE_SIZE - 1} exist on silicon; UR{UR_FILE_SIZE}..UR254 "
                    "encode, but the SM faults on them"),
     "fix": (f"use a uniform register below UR{UR_FILE_SIZE}, and start a 64-bit group at "
             f"UR{UR_FILE_SIZE - 2} or below; a probe that needs the word builds it with "
             "allow_illegal=True"),
     "check": _ur_file_violation,
     "measured": _UR_FILE_MEASURED,
     "unmeasured": _UR_FILE_UNMEASURED,
     # 6-bit UR field: UR80 cannot encode, and the assembler refuses it as out of field first
     "excluded": {75: "6-bit UR field", 80: "6-bit UR field", 86: "6-bit UR field",
                  89: "6-bit UR field", 90: "6-bit UR field"},
     "experiment": None},
    {"id": "hadd2-f32-operand-a",
     "opcode": "HADD2",
     "constraint": ("HADD2.F32 runs only as the f16->f32 idiom `HADD2.F32 Rd, "
                    "-RZ, Rb.H0_H0`: operand A must be -RZ"),
     "fix": ("write -RZ as operand A (`HADD2.F32 Rd, -RZ, Rb.H0_H0` converts "
             "Rb's low half to f32, `.H1_H1` its high half); an f16 add with "
             "an f32 result is two such conversions and an FADD"),
     "check": _hadd2_f32_violation,
     "measured": _HADD2_F32_MEASURED,
     "unmeasured": _HADD2_F32_UNMEASURED,
     "excluded": _HADD2_F32_EXCLUDED,
     "experiment": None},
    {"id": "clmad-register-pairs",
     "opcode": "CLMAD",
     "constraint": ("CLMAD reads and writes 64-bit register pairs, so every "
                    "register operand must be even"),
     "fix": ("use an even destination and even sources, e.g. `CLMAD.LO R20, "
             "R10, R12, R14`; a source may be the destination pair itself "
             "(`CLMAD.LO R28, R28, R28, R28` runs) but never its odd half "
             "(`CLMAD.LO R20, R21, R12, R14` faults)"),
     "check": _clmad_violation,
     "measured": _CLMAD_MEASURED,
     "unmeasured": _CLMAD_UNMEASURED,
     "excluded": {},
     "experiment": None},
    {"id": "imad-hi-c-pair",
     "opcode": "IMAD",
     "constraint": ("IMAD.HI reads its c operand as a 64-bit register pair, so the c "
                    "register must be even"),
     "fix": ("use an even c register, e.g. `IMAD.HI.U32 R24, R29, 0x5, R32`; the carry-out and "
             ".X forms take the same even c"),
     "check": _hi_pair_violation,
     "measured": _IMAD_HI_MEASURED,
     "unmeasured": _HI_PAIR_UNMEASURED,
     "excluded": {},
     "experiment": None},
    {"id": "uimad-hi-c-pair",
     "opcode": "UIMAD",
     "constraint": ("UIMAD.HI reads its c operand as a 64-bit uniform register pair, so the c "
                    "register must be even"),
     "fix": "use an even c register, e.g. `UIMAD.HI.U32 UR22, UR16, UR17, UR20`",
     "check": _hi_pair_violation,
     "measured": _UIMAD_HI_MEASURED,
     "unmeasured": _HI_PAIR_UNMEASURED,
     "excluded": {},
     "experiment": None},
    {"id": "hmnmx2-bf16-ftz",
     "opcode": "HMNMX2",
     "constraint": ".BF16_V2 and .FTZ together fault with any operands",
     "fix": "drop .FTZ (a .BF16_V2 min/max without it runs)",
     "check": _hmnmx2_bf16_ftz_violation,
     "measured": _HMNMX2_BF16_FTZ_MEASURED,
     "unmeasured": _HMNMX2_BF16_FTZ_UNMEASURED,
     "excluded": {},
     "experiment": None},
    # Not a fault: the row runs and reads a wrong value, so it carries its own effect.
    {"id": "cs2r-laneid",
     "opcode": "CS2R",
     "constraint": "CS2R reads SR_LANEID as 0 in every lane",
     "label": "WRONG VALUE",
     "effect": "The assembler and nvdisasm accept this word, and it runs, but every lane reads 0.",
     "error_class": "WRONG_VALUE",
     "fix": "read the lane with S2R, as in `S2R R4, SR_LANEID`",
     "check": _cs2r_laneid_violation,
     "measured": _CS2R_LANEID_MEASURED,
     "unmeasured": _CS2R_LANEID_UNMEASURED,
     "excluded": {},
     "experiment": None},
)
_RULE_OPCODES = frozenset(r["opcode"] for r in OPERAND_RULES if r["opcode"] != "*")
# Substrings a line needs before any rule parses it: an opcode root, or a "*" rule's trigger.
_QUICK_TOKENS = tuple(sorted(_RULE_OPCODES)) + tuple(
    r["trigger"] for r in OPERAND_RULES if r["opcode"] == "*")


def operand_advisory(text, arch=None, vk=None):
    """Advisory for the first operand-value rule `text` breaks on `arch`, or None. Same keys as a
    table advisory plus rule, measured_here, measured_on and the operand. Never raises."""
    text = str(text or "")
    if not any(tok in text for tok in _QUICK_TOKENS):
        return None
    try:
        opcode, ops = _split_line(text)
    except Exception:             # pragma: no cover - the parser is total
        return None
    root = opcode.split(".")[0]
    sm = _sm_number(arch)
    for rule in OPERAND_RULES:
        if rule["opcode"] not in (root, "*") or sm in rule["excluded"]:
            continue
        hit = rule["check"](opcode, ops)
        if hit is not None:
            return _operand_rule_advisory(rule, hit, arch, sm, vk)
    return None


def _operand_rule_advisory(rule, hit, arch, sm, vk):
    name = _arch_name(arch) or "an unnamed arch"
    measured = None if hit.get("unmeasured") else rule["measured"].get(sm)
    measured_on = [_FLEET_NAME_BY_SM[n] for n in sorted(rule["measured"])]
    fix = hit.get("fix") or rule["fix"]
    effect = rule.get("effect") or ("The assembler and nvdisasm accept this word, but the SM "
                                    "raises CUDA_ERROR_ILLEGAL_INSTRUCTION (715) at launch.")
    if measured:
        evidence = f"measured on {name} ({_SILICON_BY_SM.get(sm, 'silicon')}): {measured}"
    else:
        evidence = f"not measured on {name}; refused because {hit.get('unmeasured') or rule['unmeasured']}"
    advice = (f"{rule.get('label', 'SM-ILLEGAL')} on {name}: {rule['constraint']}; {hit['detail']}. {effect} "
              f"Fix: {fix}. Evidence: {evidence}")
    adv = {
        "status": STATUS_SM_ILLEGAL,
        "fatal": True,
        "advisory_only": False,
        "variant_key": vk,
        "matched_by": "operand-rule",
        "generality": "operand-value",
        "rule": rule["id"],
        "error_class": rule.get("error_class", "ILLEGAL_INSTRUCTION"),
        "n_tested": None,
        "n_illegal": None,
        "evidence": {"measured_on": measured_on,
                     "basis": measured or hit.get("unmeasured") or rule["unmeasured"]},
        "arch": arch,
        "measured_here": bool(measured),
        "measured_on": measured_on,
        "silicon": _SILICON_BY_SM.get(sm) if measured else None,
        "experiment": rule["experiment"],
        "schema_sha": None,
        "source": f"sass_legality.OPERAND_RULES[{rule['id']}]",
        "advice": advice,
    }
    for k in ("operand", "operand_index", "odd_registers"):
        if k in hit:
            adv[k] = hit[k]
    return adv


class LegalityTable:
    """Indexed silicon_legality.json; read-only and thread-safe."""

    def __init__(self, data, path=None):
        if not isinstance(data, dict):
            raise ValueError(f"{path or ARTIFACT_BASENAME}: expected a JSON "
                             f"object, got {type(data).__name__}")
        self.path = path
        self.meta = dict(data.get("_meta") or {})
        self.arch = self.meta.get("arch")
        self.verdicts = data.get("verdicts") or {}
        if not isinstance(self.verdicts, dict):
            raise ValueError(f"{path or ARTIFACT_BASENAME}: 'verdicts' must be "
                             f"an object keyed by variant_key, got "
                             f"{type(self.verdicts).__name__}")
        self._by_text = {}
        self._by_body = {}
        self._by_kind = {}
        self._by_shape = {}
        self._conflict = set()
        self._bases = set()
        for vk, rec in self.verdicts.items():
            if not isinstance(rec, dict):
                continue
            self._bases.add(_base_of_vk(vk))
            settings = [s for s in (rec.get("settings") or [])
                        if isinstance(s, dict)]
            # With per-setting rows, they own the shape index, or a 'mixed' variant row would
            # conflict with them.
            self._index(vk, rec, None, kinds=not settings)
            for s in settings:
                self._index(vk, rec, s)
        self._bases.discard(None)

    def _index(self, vk, rec, setting, kinds=True):
        obj = rec if setting is None else setting
        entry = (vk, rec, setting)

        def _own_summary(prev):
            # A variant row summarizes its own settings, so it cannot disagree with them.
            return setting is not None and prev[0] == vk and prev[2] is None

        texts = _rec_texts(obj)
        for t in texts:
            self._bases.add(_base_of(t))
            k = canon_text(t)
            prev = self._by_text.get(k)
            if prev is None:
                self._by_text[k] = entry
            elif prev[0] != vk or (setting is not None and prev[2] is None):
                # Prefer the per-setting row but remember the disagreement.
                if (_status_of(prev) != _status_of(entry)
                        and not _own_summary(prev)):
                    self._conflict.add(k)
                if setting is not None:
                    self._by_text[k] = entry
        if obj.get("ic_hex"):
            try:
                bk = body_key(obj["ic_hex"])
                prev = self._by_body.get(bk)
                if (prev is not None and _status_of(prev) != _status_of(entry)
                        and not _own_summary(prev)):
                    self._conflict.add(bk)
                self._by_body[bk] = entry
            except (ValueError, TypeError):
                pass
        if not kinds:
            return
        # Index both the stored key and our derivation, so the query side stays consistent if they
        # drift.
        keys = {k for k in (obj.get("text_key"),) if isinstance(k, str) and k}
        keys.update(kind_key(t) for t in _rec_texts(obj))
        for index, ks in ((self._by_kind, keys),
                          (self._by_shape, {sort_mods(k) for k in keys})):
            for kk in ks:
                prev = index.get(kk)
                if prev is None:
                    index[kk] = entry
                elif _status_of(prev) != _status_of(entry):
                    self._conflict.add(kk)

    def __len__(self):
        return len(self.verdicts)

    def __repr__(self):
        return (f"<LegalityTable {self.arch} n={len(self.verdicts)} "
                f"path={self.path!r}>")

    def key_mismatches(self):
        """[(variant, stored_text_key, derived)] where kind_key disagrees with the producer; full
        scan, diagnostics only."""
        out = []
        for vk, rec in self.verdicts.items():
            if not isinstance(rec, dict):
                continue
            rows = [rec] + [s for s in (rec.get("settings") or [])
                            if isinstance(s, dict)]
            for obj in rows:
                stored, texts = obj.get("text_key"), _rec_texts(obj)
                if stored and texts:
                    got = kind_key(texts[0])
                    if got != stored:
                        out.append((vk, stored, got))
        return out

    def _pin_setting(self, rec, key, text, ic):
        """(setting, matched_by, conflict): the first granularity that matches wins; disagreeing
        matches say 'mixed'."""
        settings = [s for s in (rec.get("settings") or []) if isinstance(s, dict)]
        kk = kind_key(text) if (text and key) else None
        sk = sort_mods(kk) if kk else None
        bk = None
        if ic is not None:
            try:
                bk = body_key(ic)
            except (ValueError, TypeError):
                bk = None

        def _texts(s):
            return _rec_texts(s)

        # Bytes first: a text hit used to short-circuit the only comparison that tells two encodings
        # of one text apart.
        grans = (
            ("setting-ic",
             lambda s: bool(bk) and _body_eq(s.get("ic_hex"), bk)),
            ("setting-text",
             lambda s: bool(key) and any(canon_text(t) == key for t in _texts(s))),
            ("setting-shape",
             lambda s: bool(kk) and (s.get("text_key") == kk
                                     or any(kind_key(t) == kk for t in _texts(s)))),
            ("setting-shape-unordered",
             lambda s: bool(sk) and (sort_mods(s.get("text_key") or "\x00") == sk
                                     or any(shape_key(t) == sk for t in _texts(s)))),
        )
        def _conflict(rows):
            return len({_coerce_status(s.get("status")) for s in rows}) > 1

        for gran, pred in grans:
            cands = [s for s in settings if pred(s)]
            if not cands:
                continue
            # No setting's bytes matched, so these candidates were measured on another encoding:
            # keep the shape fact, strip its authority to refuse.
            if (bk is not None and gran != "setting-ic"
                    and any(s.get("ic_hex") for s in cands)):
                gran += STALE_BYTES
            return cands[0], gran, _conflict(cands)
        return None, None, False

    def resolve(self, vk=None, text=None, ic=None):
        """(status, variant_key, record, setting, matched_by) for one encoding; never raises.

        A known `vk` is authoritative (a global text index must never override the router) and only
        the setting is resolved. Otherwise: text, kind_key, sorted shape, body bits; disagreement
        gives 'mixed'.
        """
        key = canon_text(text) if text else None
        rec = self.verdicts.get(vk) if vk else None
        if not isinstance(rec, dict):
            rec = None
        conflict = False
        bk0 = None
        if ic is not None:
            try:
                bk0 = body_key(ic)
            except (ValueError, TypeError):
                bk0 = None
        if rec is not None:
            hvk, matched, setting = vk, "variant", None
            if rec.get("settings"):
                setting, gran, conflict = self._pin_setting(rec, key, text, ic)
                if setting is not None:
                    matched = gran
            elif key and any(canon_text(t) == key for t in _rec_texts(rec)):
                # A record without settings still carries the bytes it was measured on.
                matched = _demote_if_stale("text", rec, bk0)
        else:
            hit, matched = (self._by_text.get(key) if key else None), "text"
            if hit is not None:
                conflict = key in self._conflict
            if hit is None and key:
                kk = kind_key(text)
                hit = self._by_kind.get(kk)
                if hit is not None:
                    matched, conflict = "shape", kk in self._conflict
                else:
                    sk = sort_mods(kk)
                    hit = self._by_shape.get(sk)
                    if hit is not None:
                        matched, conflict = "shape-unordered", sk in self._conflict
            if hit is None and ic is not None:
                try:
                    bk = body_key(ic)
                except (ValueError, TypeError):
                    bk = None
                if bk is not None:
                    hit = self._by_body.get(bk)
                    if hit is not None:
                        matched, conflict = "ic", bk in self._conflict
            if hit is None:
                return STATUS_UNKNOWN, vk, None, None, None
            hvk, rec, setting = hit
            if setting is None and rec.get("settings"):
                s, gran, c = self._pin_setting(rec, key, text, ic)
                if s is not None:
                    setting, matched, conflict = s, gran, conflict or c
                else:
                    matched = _demote_if_stale(matched, rec, bk0)
            elif setting is not None:
                # The global index returned a setting directly without comparing bytes.
                matched = _demote_if_stale("setting-" + matched, setting, bk0)
            else:
                matched = _demote_if_stale(matched, rec, bk0)
        status = _coerce_status((setting or rec).get("status"))
        if conflict:
            set_status = _coerce_status((setting or {}).get("status"))
            if setting is not None and set_status in FATAL_STATUSES:
                status = set_status
                matched = (matched or "key") + "-setting-wins"
            else:
                status = STATUS_MIXED
                matched = (matched or "key") + "-conflict"
        return status, hvk, rec, setting, matched

    def advise(self, vk=None, text=None, ic=None, include_legal=False,
               vk_authoritative=False):
        """Advisory dict for one encoding, or None for legal / untested / unknown unless
        include_legal.

        vk_authoritative answers single-verdict variants from one dict lookup; an unlisted variant
        falls back to text/shape since router and artifact keys differ on 42/900 units.
        """
        if vk_authoritative and vk is not None:
            rec = self.verdicts.get(vk)
            if not isinstance(rec, dict):
                if not text or _base_of(text) not in self._bases:
                    return None
            elif not rec.get("settings"):
                status = _coerce_status(rec.get("status"))
                if status in QUIET_STATUSES and not include_legal:
                    return None
                matched = "variant"
                if text:
                    k = canon_text(text)
                    if any(canon_text(t) == k for t in _rec_texts(rec)):
                        matched = "text"
                        if ic is not None:
                            try:
                                _bk = body_key(ic)
                            except (ValueError, TypeError):
                                _bk = None
                            matched = _demote_if_stale(matched, rec, _bk)
                return self._advisory(status, vk, rec, None, matched)
        status, hvk, rec, setting, matched = self.resolve(vk=vk, text=text, ic=ic)
        if rec is None:
            return None
        if status in QUIET_STATUSES and not include_legal:
            return None
        return self._advisory(status, hvk, rec, setting, matched)

    def _advisory(self, status, hvk, rec, setting, matched):
        gen = _generality(matched)
        adv = {
            "status": status,
            "fatal": status in FATAL_STATUSES and gen != "shape",
            "advisory_only": status in FATAL_STATUSES and gen == "shape",
            "variant_key": hvk,
            "matched_by": matched,
            "generality": gen,
            "error_class": (setting or rec).get("error_class")
                           or rec.get("error_class"),
            # Per-setting counts win when the setting matched.
            "n_tested": (setting or {}).get("n_tested", rec.get("n_tested")),
            "n_illegal": (setting or {}).get("n_illegal", rec.get("n_illegal")),
            "evidence": (setting or {}).get("evidence") or rec.get("evidence"),
            "arch": self.arch,
            "silicon": self.meta.get("silicon") or self.meta.get("gpu"),
            "experiment": self.meta.get("experiment"),
            "schema_sha": self.meta.get("schema_sha"),
            "source": self.path,
        }
        if setting is not None:
            adv["tokens"] = setting.get("tokens")
            if setting.get("ic_hex"):
                adv["ic_hex"] = setting["ic_hex"]
        adv["advice"] = _advice_line(adv)
        return adv

    def check_text(self, text, ic=None, vk=None):
        """(status, advisory|None). Operand-value rules answer first; one resolve feeds the
        advisory, since re-querying by the resolved variant could change the answer."""
        adv = operand_advisory(text, self.arch, vk=vk)
        if adv is not None:
            return adv["status"], adv
        status, hvk, rec, setting, matched = self.resolve(vk=vk, text=text, ic=ic)
        if rec is None:
            return STATUS_UNKNOWN, None
        return status, self._advisory(status, hvk, rec, setting, matched)


def _coerce_status(v):
    """Malformed fields become 'unknown': a record is data and must never raise on a query path."""
    return v if (isinstance(v, str) and v) else STATUS_UNKNOWN


def _status_of(entry):
    _vk, rec, setting = entry
    src = setting or rec
    st = _coerce_status(src.get("status"))
    if st == STATUS_MIXED:
        for src2 in (src, rec):
            n_t = src2.get("n_tested")
            n_i = src2.get("n_illegal")
            if isinstance(n_t, int) and isinstance(n_i, int) and n_t > 0 \
                    and n_i == n_t:
                return STATUS_SM_ILLEGAL
    return st


def _demote_if_stale(matched, obj, bk):
    """Append STALE_BYTES when a text/shape match landed on an entry whose recorded bytes differ.
    Every path that reaches a verdict without _pin_setting (settings-less records, the global
    index, advise's fast path) calls this, e.g. sm_90a `LEA.HI.SX32 R24, P2, R16, 0x5, 0x3`
    answered exact/fatal on stale bytes."""
    if bk is None or not matched or STALE_BYTES in matched:
        return matched
    if matched.split("-")[-1] == "ic":
        return matched
    ic_hex = (obj or {}).get("ic_hex")
    if ic_hex and not _body_eq(ic_hex, bk):
        return matched + STALE_BYTES
    return matched


def _body_eq(ic_hex, bk):
    if not ic_hex or bk is None:
        return False
    try:
        return body_key(ic_hex) == bk
    except (ValueError, TypeError):
        return False


def _base_of(text):
    s = _GUARD_RE.sub("", str(text).strip()).split(None, 1)
    return (s[0].split(".")[0] or None) if s else None


def _base_of_vk(vk):
    s = str(vk)
    s = s.split(".", 1)[1] if "." in s else s
    return s.split("_", 1)[0] or None


def schema_sha16(schema_path):
    """sha256[:16] of the schema file, to compare with _meta.schema_sha; reads the whole file."""
    import hashlib
    h = hashlib.sha256()
    with open(schema_path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def _rec_texts(obj):
    out = []
    t = obj.get("text")
    if isinstance(t, str) and t.strip():
        out.append(t)
    for t in (obj.get("texts") or []):
        if isinstance(t, str) and t.strip():
            out.append(t)
    return out


_GENERALITY = {"text": "exact", "setting-text": "exact",
               "ic": "exact", "setting-ic": "exact"}


def _generality(matched):
    """'exact' (this encoding), 'shape' (opcode, modifiers, operand kinds) or 'variant' (coarsest).
    'exact' (this encoding), 'shape' (opcode, modifiers, operand kinds) or 'variant' (coarsest)."""
    m = matched or ""
    # Before the exact table: matched by text but missed by bytes is not exact, and the substring
    # fallback would wrongly send it to the fatal `variant`.
    if STALE_BYTES in m:
        return "shape"
    if m in _GENERALITY:
        return _GENERALITY[m]
    return "shape" if "shape" in m else "variant"


def _advice_line(adv):
    where = " ".join(x for x in (adv.get("arch"), adv.get("silicon")) if x)
    n = ""
    if adv.get("n_illegal") is not None and adv.get("n_tested"):
        n = f" [{adv['n_illegal']}/{adv['n_tested']} illegal]"
    tail = ""
    if adv.get("generality") == "variant":
        tail += "; VARIANT-level verdict — operand-VALUE effects not covered"
    if STALE_BYTES in (adv.get("matched_by") or ""):
        tail += ("; the TEXT matches a measured setting but its recorded bytes "
                 "DIFFER from the ones being assembled — the verdict was taken "
                 "on an encoding this assembler no longer emits, so it is a "
                 "shape-level fact here and cannot refuse this encoding")
    elif adv.get("advisory_only"):
        tail += ("; ADVISORY ONLY (generality=%s, not this exact encoding) — "
                 "not refused: a %s-level verdict is measured NOT to transfer "
                 "within its own key"
                 % (adv.get("generality"), adv.get("generality")))
    if adv["status"] == STATUS_SM_ILLEGAL:
        head = (f"SM-ILLEGAL on {where}: assembles and decodes cleanly, but the "
                f"SM raises CUDA_ERROR_ILLEGAL_INSTRUCTION (715) at launch")
    elif adv["status"] == STATUS_ORACLE_REJECTED:
        head = (f"ORACLE-REJECTED on {where}: nvdisasm refuses this word in "
                f"context — the build (apply-project/roundtrip) will fail")
    elif adv["status"] == STATUS_MIXED:
        head = (f"MIXED on {where}: legality of this variant depends on the "
                f"modifier setting; this exact setting was not measured")
    elif adv["status"] == STATUS_LEGAL:
        head = f"legal on {where}: measured on silicon, ran clean"
    else:
        head = f"{adv['status']} on {where}"
    return head + n + tail


_cache = {}
_cache_lock = threading.Lock()
_warned = set()
_warn_lock = threading.Lock()


def _warn_once(key, msg):
    with _warn_lock:
        if key in _warned:
            return False
        _warned.add(key)
    print(msg, file=sys.stderr)
    return True


def _statkey(path):
    """The full stat (ctime too: a same-size rewrite that puts mtime back still moves it)."""
    return identity.file_sig(path)


def resolve_path(arch=None, schema_path=None):
    """Artifact path for an arch and/or schema path, or None. A set-but-missing
    $SASS_SILICON_LEGALITY warns once."""
    env = os.environ.get(ENV_PATH)
    if env:
        if os.path.isfile(env):
            return os.path.realpath(env)
        _warn_once(f"env:{env}",
                   f"sass_legality: {ENV_PATH}={env!r} is not a file; "
                   f"continuing without silicon-legality advisories")
        return None
    cands = []
    if schema_path:
        cands.append(os.path.join(os.path.dirname(os.path.realpath(
            os.fspath(schema_path))), ARTIFACT_BASENAME))
    if arch:
        cands.append(os.path.join(_ROOT, "schemas", str(arch),
                                  ARTIFACT_BASENAME))
    for c in cands:
        if os.path.isfile(c):
            return os.path.realpath(c)
    return None


def _arch_of_dir(p):
    d = os.path.dirname(p)
    return os.path.basename(d) if os.path.basename(os.path.dirname(d)) \
        == "schemas" else None


class LegalityIdentityError(ValueError):
    """Existing evidence belongs to a different schema or architecture."""


def _identity_ok(tbl, arch, schema_path, verify_schema):
    """Refuse a table about another schema. Arch is always checked (variant keys collide across
    arches); the schema hash only in strict mode."""
    want = arch or _arch_of_dir(tbl.path or "")
    if want and tbl.arch and str(want) != str(tbl.arch):
        if verify_schema:
            raise LegalityIdentityError(
                f"silicon evidence {tbl.path} is for {tbl.arch}, expected {want}")
        _warn_once(f"legality-arch:{tbl.path}",
                   f"sass_legality: {tbl.path} is for arch {tbl.arch!r}, not "
                   f"{want!r} — advisories OFF (variant keys collide across "
                   f"architectures)")
        return False
    if not verify_schema:
        return True
    sp = schema_path or os.path.join(os.path.dirname(tbl.path or ""),
                                     "schema.json")
    want_sha = tbl.meta.get("schema_sha")
    if not (want_sha and sp and os.path.isfile(sp)):
        return True
    key = ("sha", tbl.path, os.path.realpath(sp), _statkey(sp))
    with _cache_lock:
        cached = _cache.get(key)
    if cached is None:
        cached = schema_sha16(sp)
        with _cache_lock:
            _cache[key] = cached
    if cached != want_sha:
        raise LegalityIdentityError(
            f"silicon evidence {tbl.path} is bound to schema {want_sha}, "
            f"but the loaded schema is {cached}. Re-key or regenerate the "
            "evidence against this schema before assembling with the legality gate")
    return True


def load(arch=None, schema_path=None, path=None, reload=False,
         verify_schema=False):
    """LegalityTable for an arch / schema / file, or None if absent or mismatched. Cached per file
    identity; a regenerated artifact is seen only with reload=True."""
    p = os.path.realpath(os.fspath(path)) if path else \
        resolve_path(arch=arch, schema_path=schema_path)
    if not p or not os.path.isfile(p):
        return None
    sk = _statkey(p)
    with _cache_lock:
        hit = _cache.get(p)
    if hit is not None and hit[0] == sk and not reload:
        tbl = hit[1]
    else:
        with open(p) as f:
            data = json.load(f)
        tbl = LegalityTable(data, path=p)
        with _cache_lock:
            _cache[p] = (sk, tbl)
    if not arch and schema_path:
        arch = _arch_of_dir(os.path.join(os.path.dirname(
            os.path.realpath(os.fspath(schema_path))), ARTIFACT_BASENAME))
    return tbl if _identity_ok(tbl, arch, schema_path, verify_schema) else None


def check_text(text, arch=None, ic=None, vk=None, schema_path=None):
    """(status, advisory|None) for one SASS line. Operand-value rules first; ("unknown", None) when
    the artifact is absent, malformed or mis-pointed, or the encoding was never tested."""
    tbl = None
    try:
        tbl = load(arch=arch, schema_path=schema_path)
    except Exception as e:
        print(f"sass_legality: artifact unusable ({e}); advisories off",
              file=sys.stderr)
    rule_arch = arch or (tbl.arch if tbl is not None else None)
    if not rule_arch and schema_path:
        rule_arch = _arch_of_dir(os.path.join(os.path.dirname(
            os.path.realpath(os.fspath(schema_path))), ARTIFACT_BASENAME))
    adv = operand_advisory(text, rule_arch, vk=vk)
    if adv is not None:
        return adv["status"], adv
    if tbl is None:
        return STATUS_UNKNOWN, None
    try:
        return tbl.check_text(text, ic=ic, vk=vk)
    except Exception as e:
        print(f"sass_legality: artifact unusable ({e}); advisories off",
              file=sys.stderr)
        return STATUS_UNKNOWN, None


def _main(argv):
    if not argv or argv[0] in ("-h", "--help"):
        print("usage: sass_legality.py <arch> ['<SASS line>' ...]\n"
              "  no lines -> summarise the artifact (counts per status)")
        return 0
    arch, lines = argv[0], argv[1:]
    tbl = load(arch=arch)
    if tbl is None and lines:
        # No measured table for this arch: the operand-value rules still answer.
        rc = 0
        for line in lines:
            adv = operand_advisory(line, arch)
            status = adv["status"] if adv else STATUS_UNKNOWN
            print(f"{status:>16}  {line}")
            if adv:
                print(f"                  {adv['advice']}")
                rc = 1
        return rc
    if tbl is None:
        print(f"no {ARTIFACT_BASENAME} for {arch} "
              f"(looked in {os.path.join(_ROOT, 'schemas', arch)})",
              file=sys.stderr)
        return 2
    if not lines:
        counts = {}
        for rec in tbl.verdicts.values():
            counts[rec.get("status")] = counts.get(rec.get("status"), 0) + 1
        print(f"{tbl.path}\n  meta: {json.dumps(tbl.meta, sort_keys=True)}")
        for k in sorted(counts, key=lambda s: (s is None, s)):
            print(f"  {k:>16}: {counts[k]}")
        sp = os.path.join(_ROOT, "schemas", arch, "schema.json")
        want = tbl.meta.get("schema_sha")
        if want and os.path.isfile(sp):
            got = schema_sha16(sp)
            verdict = "MATCH" if got == want else (
                "STALE — variant keys may not correspond; re-run the sweep")
            print(f"  schema_sha: {want} vs {got}  {verdict}")
        mism = tbl.key_mismatches()
        note = "agrees" if not mism else f"{len(mism)} MISMATCHES e.g. {mism[0]}"
        print(f"  text_key derivation: {note}")
        return 0
    rc = 0
    for line in lines:
        status, adv = tbl.check_text(line)
        print(f"{status:>16}  {line}")
        if adv and adv.get("advice"):
            print(f"                  {adv['advice']}")
        if status in FATAL_STATUSES:
            rc = 1
    return rc


if __name__ == "__main__":
    raise SystemExit(_main(sys.argv[1:]))
