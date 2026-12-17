#!/usr/bin/env python3
"""regflow.program: kernel loading and probe-attributed InstRegs.

Per-register attribution is differential against sass_rw.classify: rewrite
every textual occurrence of X to a far probe register Y, classify both texts,
and require the change to be exactly X->Y at every width; anything else makes
the instruction opaque. Opaque, exact, bank-move and call/indirect semantics
are in DESIGN.md ("Data model").
"""

import gzip
import hashlib
import os
import pickle
import re
import struct
import sys

_TOOLS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _TOOLS not in sys.path:
    sys.path.insert(0, _TOOLS)

import artifact_io  # noqa: E402
import sass_rw  # noqa: E402
from verify_barriers import BOUNDARY_ROOTS  # noqa: E402
from rsi_core.sass_text import definite_writes, guard_may_skip, never_transfers  # noqa: E402
from rsi_core import plain_pickle, serve_mode  # noqa: E402
from analyze_deps import dead_transfer  # noqa: E402
from analyze_deps import bank_move_rw, BANK_MOVE_ROOTS  # noqa: E402
from analyze_deps import (_HIDDEN_DESC_BASES, _DESC_HI0_ROOTS, _DESC_LO32_ROOTS,  # noqa: E402
                          hidden_desc_reads)

# Control overlay (fail closed on top of the shared substrates): cfg.py treats
# only BRX/BRXU/JMX as indirect and sass_rw flags only CALL/RET as barriers.

CALL_OVERLAY = frozenset({"CALL", "CALLU", "CALLA", "RET", "RETU",
                          "LONGJMP"})
_INDIRECT_ROOTS = frozenset({"BRX", "BRXU", "JMX", "JMXU"})
# control roots whose edges cfg.py models exactly: a missing register rule does
# not make their control flow uncertain, so they skip the unknown-root refusal
CERTIFIED_CONTROL = frozenset(BOUNDARY_ROOTS) | {"BSSY"}


def is_indirect_root(root):
    """Indirect transfer the CFG cannot resolve -> whole function refused."""
    return (root in _INDIRECT_ROOTS
            or root.startswith(("BRX", "JMX", "JCAL")))


def _load_noncontrol_roots():
    """The committed schema-derived non-control allowlist (noncontrol.py
    --regen): an rw.unknown root here cannot be a hidden branch, so it skips
    the function refusal but stays an opaque fence. Absent -> empty (fail
    closed)."""
    import json
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "noncontrol_roots.json")
    try:
        with open(path) as f:
            return frozenset(json.load(f)["roots"])
    except (OSError, ValueError, KeyError):
        return frozenset()


CERTIFIED_NONCONTROL = _load_noncontrol_roots()

# overlay root -> the BOUNDARY root whose cfg.py semantics it shares (Program.metas)
_CFG_ROOT_MAP = {"CALLU": "CALL", "CALLA": "CALL",
                 "RETU": "RET", "LONGJMP": "RET"}


# Unit space: one bit per 32-bit unit, sentinels (RZ/URZ/PT/UPT) excluded.

# The UR space matches R (UR0..UR254): sm_100-class parts have 256 URs. Rename
# ceilings stay per arch in rename.py (UR_MAX_INDEX).
R_N, UR_N, P_N, UP_N = 255, 255, 7, 7
CLASS_BASE = {"R": 0, "UR": R_N, "P": R_N + UR_N, "UP": R_N + UR_N + P_N}
CLASS_SIZE = {"R": R_N, "UR": UR_N, "P": P_N, "UP": UP_N}
N_UNITS = R_N + UR_N + P_N + UP_N
ALL_MASK = (1 << N_UNITS) - 1
R1_UNIT = 1          # ABI stack pointer — RESERVED (DESIGN.md)
CLASS_ORDER = ("R", "UR", "P", "UP")

_NAME_RE = re.compile(r"^(UR|UP|R|P)(\d+)$")


#: The address-mode bit of the desc[UR] form: the sass-isa assembler sets it on
#: `LDG.E R0, desc[UR4][R2.64]`, ptxas emits the same word with it clear, and
#: nvdisasm prints that one as `LDG.E R0, [R2.64]`.
HIDDEN_DESC_FORM_BIT = 101


def is_hidden_desc_arch(arch):
    """True for the hidden-descriptor arches (sm_89 or sm_89a spellings)."""
    return bool(arch) and arch.rstrip("a") in _HIDDEN_DESC_BASES


def hidden_desc_urs(arch, root, enc):
    """UR units implicitly read by `root` at encoding `enc` ((lo64, hi64) or
    None) on the hidden-descriptor arches, else () (analyze_deps.hidden_desc_reads)."""
    if enc is None:
        return ()
    return tuple(int(u[2:]) for u in hidden_desc_reads(arch, root.split(".")[0], enc[0], enc[1]))


def _desc_pair(ur):
    return (62,) if ur == 62 else (ur, ur + 1)


def hidden_desc_word(arch, root, desc_word, ur):
    """``desc_word`` (the assembler's word for a ``desc[UR<ur>]`` spelling) with bit 101
    cleared: ptxas's word for the row on sm_80/sm_89 (LDG, STG, ATOMG and LDGSTS match
    bit for bit outside the control field).  ValueError unless the result reads exactly
    ``ur``'s pair, so a word reading another pair, or none, never leaves here."""
    if not is_hidden_desc_arch(arch):
        raise ValueError("hidden_desc_word: %r is not a hidden-descriptor "
                         "arch" % (arch,))
    if not isinstance(ur, int) or not 0 <= ur <= 62:
        raise ValueError("hidden_desc_word: descriptor base %r is not "
                         "UR0..UR62" % (ur,))
    word = int(desc_word) & ~(1 << HIDDEN_DESC_FORM_BIT)
    mask = (1 << 64) - 1
    got = hidden_desc_urs(arch, root, (word & mask, word >> 64))
    if got != _desc_pair(ur):
        raise ValueError(
            "hidden_desc_word: %s word %032x reads %s on %s, not UR%d's pair"
            % (root, word, ", ".join("UR%d" % u for u in got) or "no "
               "descriptor", arch, ur))
    if (word >> HIDDEN_DESC_FORM_BIT) & 1:
        raise ValueError("hidden_desc_word: bit 101 is still set")
    return word


#: The roots whose words carry a descriptor field (analyze_deps' one table).
HIDDEN_DESC_ROOTS = frozenset(_DESC_LO32_ROOTS + _DESC_HI0_ROOTS)
_GUARD_RE = re.compile(r"^\s*@!?U?P(?:\d|T)\s+")
_DESC_RE = re.compile(r"(?<![\w.])desc\[[^\]]*\]")
# an address operand's opening bracket, not a constant bank's second one
_ADDRESS_RE = re.compile(r"(?<![\w.\]])\[")
# a global address whose register is a .64 pair, RZ.64 included, with no uniform-register offset: the only
# address a desc[URk] form takes (`[R2.64+UR4]` already names the uniform source in the field), as in
# kerneltools' hidden_desc rule (whose pattern still leaves out RZ.64)
_WIDE_ADDRESS_RE = re.compile(r"\[R(?:\d+|Z)\.64(?![\w.])(?![^\]]*\+\s*UR[\dZ])")


def _text_opcode(text):
    body = _GUARD_RE.sub("", text.strip())
    return body.split(None, 1)[0] if body else ""


def _text_root(text):
    return _text_opcode(text).split(".", 1)[0]


def _global_address(text, root):
    """``(start, operand)`` of a row's global address (an LDGSTS's second address), or None."""
    at = [m.start() for m in _ADDRESS_RE.finditer(text)]
    k = 1 if root == "LDGSTS" else 0
    if len(at) <= k:
        return None
    end = text.find("]", at[k])
    return at[k], text[at[k]:end + 1 if end >= 0 else len(text)]


def _may_read_hidden_desc(text):
    """Whether a row's text leaves open that its word reads a hidden pair: a global-memory root
    naming no descriptor, other than a compare-and-swap, whose words have no field (analyze_deps
    _DESC_NO_FIELD_OPCODES), other than an address without .64, which reads its register pair
    and no descriptor, and other than an address with a uniform-register offset, which names the
    uniform source in its field (``name_hidden_desc``)."""
    mods = _text_opcode(text).split(".")
    if mods[0] not in HIDDEN_DESC_ROOTS or _DESC_RE.search(text):
        return False
    address = _global_address(text, mods[0])
    if address is not None and not _WIDE_ADDRESS_RE.match(address[1]):
        return False
    return not (mods[0] in ("ATOM", "ATOMG") and "CAS" in mods[1:])


def name_hidden_desc(arch, texts, encodings):
    """``texts`` as the scheduler of record must read them. On sm_80/86/87/89 a global-memory word
    whose address is a 64-bit register pair (``[Rn.64]``) reads a uniform descriptor pair that
    nvdisasm never prints (``hidden_desc_urs``), and the scheduler reads only the text, so each such
    row gets ``desc[URk]`` before its global address (the second address of an LDGSTS), the spelling
    nvdisasm gives the form that names its pair. sass_rw.classify then reads the pair, and the floor
    signatures stay the same. A row that names a descriptor already keeps its text, and so does a
    row whose word reads none: a URZ field, a compare-and-swap, or an address without .64 (the
    generic ``LD.E.64 R2, [R6+0x108]`` of a 64-bit atomicCAS fallback reads R6 and R7 and no UR
    under nvdisasm -plr, while its field bits hold the offset or a data register, which the decode
    would read as a pair; naming it would also turn the address 32-bit and drop R7's read). A row
    whose address has a uniform-register offset (``[R2.64+UR4]``, ``+URZ``) keeps its text too: that
    offset names the uniform source in the field, as kerneltools' hidden_desc rule reads it. The
    texts are analysis input only: never assemble them.

    ``encodings`` holds each row's ``(lo64, hi64)``, as ``Program`` takes them. Without them, or
    with a different count, the texts alone cannot say which pair a global-memory row reads, or
    whether it reads one (a URZ field reads none), so ValueError (``hidden_desc_words``) when any
    row is such a root, names no descriptor and is no compare-and-swap. Other arches get the texts
    back unchanged."""
    texts = list(texts)
    if not is_hidden_desc_arch(arch):
        return texts
    if encodings is None or len(encodings) != len(texts):
        plain = [i for i, t in enumerate(texts) if _may_read_hidden_desc(t)]
        if plain:
            raise ValueError(
                "hidden_desc_words: on %s row %d %r may read a descriptor pair its text does not "
                "print, and only its word says which: pass one (lo64, hi64) encoding per text "
                "(got %s), or spell the pair as desc[URk]"
                % (arch, plain[0], texts[plain[0]],
                   "none" if encodings is None else "%d for %d texts" % (len(encodings), len(texts))))
        return texts
    out = []
    for text, enc in zip(texts, encodings):
        root = _text_root(text)
        urs = () if _DESC_RE.search(text) else hidden_desc_urs(arch, root, enc)
        if urs:
            address = _global_address(text, root)
            if address is None:
                raise ValueError(
                    "hidden_desc_text: %r reads UR%d's pair on %s, and its text has no global "
                    "address to name it at" % (text, urs[0], arch))
            if _WIDE_ADDRESS_RE.match(address[1]):
                text = "%sdesc[UR%d]%s" % (text[:address[0]], urs[0], text[address[0]:])
        out.append(text)
    return out


def kernel_encodings(kernel):
    """``[(lo64, hi64)]`` of a kernel dict's ``los`` and ``his`` (extract_dataset.parse_cubin's,
    a pool's), or None when either is absent or ragged."""
    texts, los, his = kernel.get("texts") or [], kernel.get("los"), kernel.get("his")
    if not los or not his or len(los) != len(texts) or len(his) != len(texts):
        return None
    return list(zip(los, his))


def unit_of(name):
    """Canonical register name -> unit index, or None if out of range."""
    m = _NAME_RE.match(name)
    if not m:
        return None
    kind, n = m.group(1), int(m.group(2))
    if n >= CLASS_SIZE[kind]:
        return None
    return CLASS_BASE[kind] + n


def name_of(unit):
    for kind in ("UP", "P", "UR", "R"):        # descending base order
        if unit >= CLASS_BASE[kind]:
            return "%s%d" % (kind, unit - CLASS_BASE[kind])
    raise ValueError("bad unit %r" % (unit,))


def class_of(unit):
    for kind in ("UP", "P", "UR", "R"):
        if unit >= CLASS_BASE[kind]:
            return kind
    raise ValueError("bad unit %r" % (unit,))


def bits_of(names):
    """Names -> bitset int, or None when any name is outside the unit space."""
    b = 0
    for n in names:
        u = unit_of(n)
        if u is None:
            return None
        b |= 1 << u
    return b


def units_of(bits):
    """Set bits of a bitset, ascending."""
    out = []
    while bits:
        low = bits & -bits
        out.append(low.bit_length() - 1)
        bits ^= low
    return out


def names_of(bits):
    return [name_of(u) for u in units_of(bits)]


def popcount_class(bits, kind):
    lo = CLASS_BASE[kind]
    mask = ((1 << CLASS_SIZE[kind]) - 1) << lo
    return (bits & mask).bit_count()






_PROBE_BASES = {"R": (240, 224, 200), "UR": (240, 224, 200),
                "P": (5, 6, 4), "UP": (5, 6, 4)}
_PROBE_SPAN = {"R": 8, "UR": 8, "P": 1, "UP": 1}


def _word_re(name):
    # \b never fires between two word chars, so R4 cannot match inside UR4 or
    # R40; operand prefixes and suffixes are non-word chars and survive
    return re.compile(r"\b%s\b" % name)


def _pow2ceil(w):
    return 1 << (max(w, 1) - 1).bit_length()


class RegAttr:
    """One textual register of one instruction: its contributed units."""
    __slots__ = ("kind", "base", "read_units", "write_units", "units",
                 "width", "align")

    def __init__(self, kind, base, read_units, write_units):
        self.kind = kind
        self.base = base
        self.read_units = read_units
        self.write_units = write_units
        self.units = read_units | write_units
        locs = [u - CLASS_BASE[kind] for u in self.units]
        self.width = max(locs) - min(locs) + 1 if locs else 0
        self.align = _pow2ceil(self.width)


def _textual_regs(text):
    """Unique (kind, num) register tokens in textual order (no sentinels)."""
    seen, out = set(), []
    for m in sass_rw.REG_RE.finditer(text):
        kind, num = m.group(1), m.group(2)
        if num in ("Z", "T"):
            continue
        key = (kind, int(num))
        if key not in seen:
            seen.add(key)
            out.append(key)
    return out


def _diff_translate(rw0, rw1, kind, num, pbase):
    """None unless orig -> probed is exactly an X->Y translation in both sets."""
    out = []
    for s0, s1 in ((rw0.reads, rw1.reads), (rw0.writes, rw1.writes)):
        removed, added = s0 - s1, s1 - s0
        expect, units = set(), []
        for n in removed:
            m = _NAME_RE.match(n)
            if m is None or m.group(1) != kind:
                return None
            u = unit_of(n)
            if u is None:
                return None
            expect.add("%s%d" % (kind, pbase + int(m.group(2)) - num))
            units.append(u)
        if expect != added:
            return None
        out.append(frozenset(units))
    return out[0], out[1]


def _attribute_reg(text, rw0, kind, num):
    """-> (read_units, write_units) frozensets, or None (failed)."""
    pat = _word_re("%s%d" % (kind, num))
    present = set(rw0.reads) | set(rw0.writes)
    for pbase in _PROBE_BASES[kind]:
        span = ["%s%d" % (kind, pbase + k)
                for k in range(_PROBE_SPAN[kind])]
        if any(s in present or _word_re(s).search(text) for s in span):
            continue
        try:
            rw1 = sass_rw.classify(pat.sub(span[0], text), allow_guess=True)
        except Exception:
            return None
        res = _diff_translate(rw0, rw1, kind, num, pbase)
        if res is not None:
            return res
    return None


class Inst:
    """One instruction: classifier sets (bitsets), liveness gen/kill and the
    per-textual-register attribution. ``poison``: opaque, touching registers
    and not ``exact``, a full register fence. ``exact``: opaque but with exact
    sets (untouchable, not poison). ``unknown``: classify had no rule, so the
    function's renames are refused unless the root's control is certified.
    ``failed``: its sets came from a reading that raised. See DESIGN.md
    "Data model"."""
    __slots__ = ("idx", "text", "root", "reads", "writes", "gen", "kill",
                 "opaque", "barrier", "kills", "poison", "unknown",
                 "exact", "regs", "failed", "_owners")

    def owner_of(self, unit, role):
        """The textual register contributing `unit` in `role` ('r'/'w'), or
        None; unique, or the translation diff would have opaqued the inst."""
        try:
            owners = self._owners
        except AttributeError:
            owners = None
        if owners is None:
            rmap, wmap = {}, {}
            for name in sorted(self.regs):
                attr = self.regs[name]
                for u in attr.read_units:
                    rmap.setdefault(u, name)
                for u in attr.write_units:
                    wmap.setdefault(u, name)
            owners = (rmap, wmap)
            self._owners = owners
        return owners[0 if role == "r" else 1].get(unit)


def _rule_only_sets(text, root):
    """Classify sets from the analytic rule alone, or None when it throws
    (the learned-drop cross-check in _analyze). The operand model's source
    forms apply here as classify applies them to every tier, so a write the
    forms read only (an LDG's trailing predicate on sm_120a) is not
    taken for a unit the learned tier dropped."""
    try:
        guard, _opc, _root, mods, ops = sass_rw.parse_inst(text)
        rw = sass_rw.RW()
        rw.reads.update(guard)
        sass_rw.RULES[root](mods, ops, rw)
        sass_rw._apply_source_forms(rw, root, ops, guard)
        return set(rw.reads), set(rw.writes)
    except Exception:
        return None


# Predicate-bank moves (P2R/R2P/UP2UR/UR2UP): a regflow-local whole-bank model
# (DESIGN.md, P2R_SEMANTICS.md). The bank operands have no token, so
# attribution can never succeed, but the mask is a literal in every corpus row:
#
#   P2R[.Bk] Rd, PR, Rs, 0xM   reads {Pi : M bit i} + Rs, writes Rd
#   R2P PR, Rs[.Bk], 0xM       reads Rs + P0-P6, writes {Pi : M bit i}, non-killing
#   UP2UR URd, UPR, URs, 0xM   reads {UPi : M bit i} + URs, writes URd
#   UR2UP UPR, URs, 0xM        reads URs + UP0-UP6, writes {UPi : M bit i}, non-killing
#
# R2P/UR2UP read their whole bank (D58). The bank writes do not kill: -plr
# cannot see them, and a kill cut live ranges below the oracle (9,615 unders
# on one cubin). Kept out of sass_rw so classify() stays byte-identical.
# Any other shape keeps the full-poison fence.

def _bank_move_sets(text):
    """(reads, writes, kills) of an attested bank move (analyze_deps.bank_move_rw
    plus the kill flag), else None (full poison)."""
    bm = bank_move_rw(text)
    if bm is None:
        return None
    reads, writes = bm
    root = sass_rw.parse_inst(text)[2]
    # P2R/UP2UR kill their GPR/UR dest when unconditional; R2P/UR2UP never kill
    kills = root in ("P2R", "UP2UR") and not guard_may_skip(text)
    return reads, writes, kills


# Test hook: True makes a rule-exact instruction with failed attribution a full
# poison fence again, for the depcheck differential. Production never sets it;
# part of the analysis cache key.
LEGACY_EXACT_POISON = False

# cache keyed by sass_rw.rw_generation(): any tier change invalidates every
# cached attribution
_cache = {}
_cache_gen = None


def analyze_text(text):
    global _cache, _cache_gen
    g = sass_rw.rw_generation()
    if g != _cache_gen:
        _cache = {}
        _cache_gen = g
    key = (text, LEGACY_EXACT_POISON)
    r = _cache.get(key)
    if r is None:
        # a request that keeps nothing keeps its rows in its batch's own memo only
        kept = serve_mode.memo(("regflow.program", g), _cache)
        if kept is not None and kept is not _cache:
            r = kept.get(key)
        if r is None:
            r = _analyze(text)
            if kept is not None:
                kept[key] = r
    return r


def _analyze(text):
    """-> (root, reads, writes, gen, kill, opaque, barrier, kills, poison,
    unknown, exact, regs, failed). ``failed``: the sets came from a reading
    that raised (classify, or the analytic rule's cross-check), which the row
    reads as opaque."""
    try:
        root = sass_rw.parse_inst(text)[2]
        # allow_guess=True: regflow makes a guessed row opaque itself (D21)
        rw = sass_rw.classify(text, allow_guess=True)
    except Exception:
        # unparseable: opaque and a barrier, so every spanning web refuses
        return ("?", 0, 0, ALL_MASK, 0, True, True, False, True, True,
                False, {}, True)
    reads, writes = bits_of(rw.reads), bits_of(rw.writes)
    if reads is None or writes is None:
        # a name outside the unit space cannot be represented: full poison
        return (root, 0, 0, ALL_MASK, 0, True, True, False, True,
                rw.unknown, False, {}, False)
    if rw.barrier or root in CALL_OVERLAY:
        # CALL/RET and the overlay roots: the callee may touch anything, so
        # all-ones gen, no kill, no attribution; the overlay is their control
        # model, so `unknown` is cleared.
        return (root, reads, writes, ALL_MASK, 0, False, True, False,
                False, False, False, {}, False)
    if root in BANK_MOVE_ROOTS:
        # the bank-move model replaces the learned-drop cross-check's poison
        # for these roots (LEGACY_EXACT_POISON restores it)
        if not LEGACY_EXACT_POISON:
            bm = _bank_move_sets(text)
            if bm is not None:
                b_reads, b_writes, b_kills = bm
                rbits, wbits = bits_of(b_reads), bits_of(b_writes)
                if rbits is not None and wbits is not None:
                    # exact + untouchable: gen = reads; only the GPR dest kills
                    return (root, rbits, wbits, rbits,
                            wbits if b_kills else 0, True, False,
                            b_kills, False, False, True, {}, False)
        # fail closed: the full-poison fence
        textual = _textual_regs(text)
        poison = bool(reads or writes or textual)
        return (root, reads, writes, ALL_MASK if poison else reads, 0,
                True, False, not guard_may_skip(text), poison, rw.unknown,
                False, {}, False)
    # learned-fallback roots (no analytic rule) are opaque even on a match
    opaque = rw.unknown or root not in sass_rw.RULES
    # Learned-drop cross-check: a learned spec cannot represent implicit
    # operands (P2R/R2P banks), which -plr does not render either. If the
    # analytic rule claims any unit classify() lacks, fail closed to full
    # poison; specs that only add units are fine.
    learned_dropped = failed = False
    if not opaque and sass_rw._resource_state().LEARNED:
        rs = _rule_only_sets(text, root)
        failed = rs is None
        if rs is None or not (rs[0] <= set(rw.reads)
                              and rs[1] <= set(rw.writes)):
            learned_dropped = True
            opaque = True
    textual = _textual_regs(text)
    regs = {}
    if not opaque:
        for kind, num in textual:
            a = _attribute_reg(text, rw, kind, num)
            if a is None or (not a[0] and not a[1]):
                # a failed translation, or a textual register in neither set: opaque
                opaque, regs = True, {}
                break
            regs["%s%d" % (kind, num)] = RegAttr(kind, num, a[0], a[1])
    if not opaque:


        got_r, got_w = set(), set()
        for a in regs.values():
            got_r |= a.read_units
            got_w |= a.write_units
        if (got_r != set(units_of(reads))
                or got_w != set(units_of(writes))):
            opaque, regs = True, {}
    # A regflow instruction has one kill flag for all classified writes.
    kills = not guard_may_skip(text) and definite_writes(text, rw.writes) == rw.writes
    # opaque by attribution failure with exact rule sets: untouchable but not
    # poison. rw.unknown, rule-less and learned-dropped rows keep full poison.
    exact = (opaque and not learned_dropped and not rw.unknown
             and root in sass_rw.RULES and not LEGACY_EXACT_POISON)
    kill = writes if (kills and (not opaque or exact)) else 0
    poison = opaque and not exact and bool(reads or writes or textual)
    # full register fence at poison points: everything live across them
    gen = ALL_MASK if poison else reads
    return (root, reads, writes, gen, kill, opaque, False, kills,
            poison, rw.unknown, exact, regs, failed)



# indirect roots whose block/edge semantics cfg.py models exactly, so a proven
# target edge can attach at the block end. JMXU/JCAL* never qualify.
_RESOLVABLE_INDIRECT = frozenset({"BRX", "BRXU", "JMX"})


class Program:
    def __init__(self, texts, addrs=None, name=None, arch=None,
                 branch_targets=None, encodings=None):
        self.texts = list(texts)
        self.n = len(self.texts)
        self.addrs = (list(addrs) if addrs is not None
                      else [16 * i for i in range(self.n)])
        self.name = name
        self.arch = arch
        self.insts = []
        for i, t in enumerate(self.texts):
            (root, reads, writes, gen, kill, opaque, barrier, kills,
             poison, unknown, exact, regs, failed) = analyze_text(t)
            if (dead_transfer(root, t) or (
                    (root in CALL_OVERLAY or is_indirect_root(root))
                    and never_transfers(t, root))):
                # a control row that can never transfer (`CALL.REL !PT`) is a
                # NOP to regflow; its operand reads stay (fail closed)
                root, gen, kill = "NOP", reads, 0
                opaque = barrier = kills = poison = unknown = False
            inst = Inst()
            inst.idx, inst.text, inst.root = i, t, root
            inst.reads, inst.writes = reads, writes
            inst.gen, inst.kill = gen, kill
            inst.opaque, inst.barrier, inst.kills = opaque, barrier, kills
            inst.poison, inst.unknown, inst.exact = poison, unknown, exact
            inst.regs, inst.failed = regs, failed
            inst._owners = None
            if encodings is not None and i < len(encodings):
                for ur in hidden_desc_urs(arch, root, encodings[i]):
                    b = 1 << (CLASS_BASE["UR"] + ur)
                    inst.reads |= b
                    inst.gen |= b
            self.insts.append(inst)
        self.indirect_roots = sorted(
            {x.root for x in self.insts if is_indirect_root(x.root)})
        self.unknown_control_roots = sorted(
            {x.root for x in self.insts
             if x.unknown and x.root not in CERTIFIED_CONTROL
             and x.root not in CERTIFIED_NONCONTROL
             and not is_indirect_root(x.root)})
        # schema-certified non-control unknowns (opaque, but no function refusal)
        self.noncontrol_unknown_roots = sorted(
            {x.root for x in self.insts
             if x.unknown and x.root in CERTIFIED_NONCONTROL
             and x.root not in CERTIFIED_CONTROL
             and not is_indirect_root(x.root)})
        # keep the raw loader map so derived Programs (discharge, mover,
        # dualpath) can re-thread it; without it a BRX kernel is refused
        self.branch_targets_raw = branch_targets
        self.brx_targets, self.brx_refusal = \
            self._resolve_branch_targets(branch_targets)

    def _resolve_branch_targets(self, raw):
        """Validate a loader map {branch_byte_off: (target_offs...)} against
        this program: ({site_idx: (tgt_idx, ...)}, None) or (None, reason).
        Duplicate addresses, an unresolvable indirect root, a site without a
        record at its exact address, a record off every site, or a target off
        this program's instructions refuse; a missing map leaves the existing
        `cfg_unresolved` refusal."""
        if raw is None:
            return None, None
        sites = [i for i, x in enumerate(self.insts)
                 if is_indirect_root(x.root)]
        if not sites:
            return None, "no_indirect_sites"
        a2i = {}
        for i, a in enumerate(self.addrs):
            if a in a2i:
                return None, "ambiguous_addrs"
            a2i[a] = i
        bad = sorted({self.insts[i].root for i in sites
                      if self.insts[i].root not in _RESOLVABLE_INDIRECT})
        if bad:
            return None, "unsupported_root:%s" % ",".join(bad)
        site_addrs = {self.addrs[i] for i in sites}
        if site_addrs - set(raw):
            return None, "sites_uncovered"
        if set(raw) - site_addrs:
            return None, "record_at_nonsite"
        out = {}
        for i in sites:
            tgts = raw[self.addrs[i]]
            if not tgts:
                return None, "empty_targets"
            idxs = set()
            for t in tgts:
                j = a2i.get(t)
                if j is None:
                    return None, "target_off_boundary"
                idxs.add(j)
            out[i] = tuple(sorted(idxs))
        return out, None

    def _max_class_index(self, kind):
        hi = -1
        mask = ((1 << CLASS_SIZE[kind]) - 1) << CLASS_BASE[kind]
        for inst in self.insts:
            b = (inst.reads | inst.writes) & mask
            if b:
                hi = max(hi, b.bit_length() - 1 - CLASS_BASE[kind])
        return hi

    @property
    def max_r_index(self):
        """Highest R unit the kernel touches (classifier sets), or -1."""
        return self._max_class_index("R")

    def metas(self):
        """Minimal metas for build_cfg (m[3], the root). Overlay roots map to
        their cfg-equivalent root (CALLU/CALLA -> CALL, RETU/LONGJMP -> RET) so
        they get CALL/RET block semantics; Inst.root keeps the original."""
        return [(None, None, None,
                 _CFG_ROOT_MAP.get(inst.root, inst.root), None)
                for inst in self.insts]


_ADDR_COMMENT_RE = re.compile(r"^/\*[^*]*\*/\s*")


def load_sass_lines(lines):
    """Plain SASS text lines -> instruction texts (addrs become 16*i)."""
    out = []
    for ln in lines:
        t = ln.strip()
        if not t or t.startswith(("//", ".")):
            continue
        t = _ADDR_COMMENT_RE.sub("", t).strip().rstrip(";").strip()
        if t:
            out.append(t)
    return out


# Pool sidecar: compiler-proven indirect-branch target maps per pool kernel,
# auto-attached by load_pool.
BRT_SIDECAR_SUFFIX = ".brtargets"
# v3 pins each map's payload to its kernel (`mpins`); older blobs self-invalidate.
BRT_SIDECAR_VERSION = 3


def brtargets_sidecar_path(pool_path):
    """chunkNNN.pkl[.gz|.zst] -> chunkNNN.brtargets."""
    pool_path = pool_path[:-4] if pool_path.endswith(".zst") else pool_path
    base = pool_path[:-3] if pool_path.endswith(".gz") else pool_path
    if base.endswith(".pkl"):
        base = base[:-4]
    return base + BRT_SIDECAR_SUFFIX


def pool_text_bytes(kernel):
    """The kernel's raw instruction bytes from the pool's los/his words, or
    None when absent or ragged: the sidecar's content identity."""
    texts = kernel.get("texts") or []
    los, his = kernel.get("los"), kernel.get("his")
    if (not los or not his
            or len(los) != len(texts) or len(his) != len(texts)):
        return None
    try:
        mask = (1 << 64) - 1
        return b"".join(struct.pack("<QQ", lo & mask, hi & mask)
                        for lo, hi in zip(los, his))
    except (struct.error, TypeError):
        return None


def words_pin(kernel):
    """16-byte digest of the kernel's words, required to match at attach, so
    a rebuilt pool never inherits old maps."""
    b = pool_text_bytes(kernel)
    if b is None:
        return None
    return hashlib.blake2b(b, digest_size=16).digest()


# the one loud rebuild recipe, shared by every sidecar warn path
_BRT_REBUILD = ("rebuild: cd sass-isa/tools/stall && PYTHONHASHSEED=0 python3 regflow/brtargets_sidecar.py "
                "build --chunk-dir <pool-dir> --cubin-root <the cubins the pool was built from> --force, "
                "or delete the sidecar to run without BRX maps")


def map_pin(wpin, m, name):
    """16-byte digest binding a map to its kernel (blake2b of the words pin
    ``wpin``, the kernel name and the canonical map), so a slid, swapped or
    edited map cannot attach, even between byte-identical kernels."""
    canon = repr((name,
                  sorted((int(o), tuple(sorted(int(t) for t in ts)))
                         for o, ts in m.items()))).encode()
    return hashlib.blake2b(wpin + canon, digest_size=16).digest()


def _sane_targets_map(m):
    """Shape gate for a sidecar map: {int: nonempty tuple/list of ints}."""
    if not isinstance(m, dict) or not m:
        return False
    for a, ts in m.items():
        if not isinstance(a, int) or isinstance(a, bool):
            return False
        if not isinstance(ts, (tuple, list)) or not ts:
            return False
        for t in ts:
            if not isinstance(t, int) or isinstance(t, bool):
                return False
    return True


def _attach_brtargets(pool, path):
    """Fail-closed sidecar attach: any inconsistency attaches nothing; a
    words-pin mismatch or malformed map skips that kernel. The maps stay raw
    byte offsets, so _resolve_branch_targets re-validates them."""
    sp = brtargets_sidecar_path(path)
    if not os.path.exists(sp):
        return                       # no sidecar is the normal case: silent
    try:
        with open(sp, "rb") as f:
            sc = plain_pickle.loads(f.read())
        if not isinstance(sc, dict):
            raise TypeError("sidecar pickle is %s, not dict"
                            % type(sc).__name__)
        maps, pins, mpins = (sc.get("maps"), sc.get("pins"),
                             sc.get("mpins"))
        if (sc.get("version") != BRT_SIDECAR_VERSION
                or sc.get("n") != len(pool)
                or not isinstance(maps, list) or len(maps) != len(pool)
                or not isinstance(pins, list) or len(pins) != len(pool)
                or not isinstance(mpins, list) or len(mpins) != len(pool)
                or sc.get("names") != [k.get("name") if isinstance(k, dict)
                                       else None for k in pool]):
            # nothing attaches, but say so: a pool rebuilt under its sidecar
            # silently lost all BRX resolution
            sys.stderr.write(
                "[brtargets] %s: sidecar stale/mismatched (version %r, "
                "want %d — pool rebuilt after the sidecar, or a pre-v3 "
                "blob: v3 binds the MAP PAYLOAD into the pin) — NO BRX "
                "maps attached; %s\n"
                % (sp, sc.get("version"), BRT_SIDECAR_VERSION,
                   _BRT_REBUILD))
            return
    except Exception as exc:
        # warn on every malformed path
        sys.stderr.write(
            "[brtargets] %s: unreadable/malformed sidecar (%s: %.120s) "
            "— NO BRX maps attached; %s\n"
            % (sp, type(exc).__name__, exc, _BRT_REBUILD))
        return
    skipped = payload_mism = pinless = 0
    for k, m, pin, mp in zip(pool, maps, pins, mpins):
        try:
            if not (m and _sane_targets_map(m)
                    and "branch_targets" not in k):
                continue
            if pin is None or mp is None:
                # a None pin under a map is a corrupt slot: drop it, loudly
                pinless += 1
                continue
            wp = words_pin(k)
            if wp != pin:
                skipped += 1        # had a valid map but the code changed
            elif map_pin(wp, m, k.get("name")) != mp:
                payload_mism += 1   # the map is NOT the map built for it
            else:
                k["branch_targets"] = m
        except Exception:
            continue
    if pinless:
        sys.stderr.write(
            "[brtargets] %s: %d kernel(s) carry a map with a missing pin "
            "— hand-edited/corrupt sidecar slot; their BRX maps dropped, "
            "%s\n" % (sp, pinless, _BRT_REBUILD))
    if skipped:
        sys.stderr.write(
            "[brtargets] %s: %d kernel(s) with a words-pin mismatch — code "
            "changed under the sidecar; their BRX maps dropped, %s\n"
            % (sp, skipped, _BRT_REBUILD))
    if payload_mism:
        sys.stderr.write(
            "[brtargets] %s: %d kernel(s) with a MAP-PAYLOAD pin mismatch "
            "— the stored target map is not the map built for that kernel "
            "(slid/swapped/edited sidecar?); their BRX maps DROPPED "
            "(functions refuse cfg_unresolved — fail-safe), %s\n"
            % (sp, payload_mism, _BRT_REBUILD))


def load_pool(path):
    if path.endswith(".gz"):
        with gzip.open(path, "rb") as stream:
            pool = plain_pickle.loads(stream.read())
    else:
        pool = artifact_io.load_pickle(path)
    _attach_brtargets(pool, path)
    return pool


def select_kernel(pool, index=None, name=None):
    if name is not None:
        for k in pool:
            if k.get("name") == name:
                return k
        raise KeyError("kernel %r not in pool" % (name,))
    return pool[index if index is not None else 0]


def from_pool(path, index=None, name=None):
    k = select_kernel(load_pool(path), index, name)
    return Program(k["texts"], k["addrs"], name=k.get("name"),
                   arch=k.get("arch"),
                   branch_targets=k.get("branch_targets"))


def from_sass(path):
    with open(path) as f:
        texts = load_sass_lines(f)
    return Program(texts, name=os.path.basename(path))
