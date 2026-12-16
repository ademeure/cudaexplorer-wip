#!/usr/bin/env python3
"""Classify SASS instruction operands as register reads and writes.

classify(text) -> RW(reads, writes, unknown, tier). Names are canonical
("R5", "UR10", "P0", "UP1"); RZ/URZ/PT/UPT are dropped. Memory is not modeled:
scoreboards, not stall counts, order it. Tiers, strongest first: the synth
oracle (synth_rw.py), the learned table, the analytic rules (sass_rw_rules.py),
then a guess, which is refused (RW_SYNTH.md). operand_roles() (sass_rw_roles.py)
gives each register's operand position. RWResources / resources_for() own the
tiers per arch; module-level loading stays for standalone tools.

The operand model derives roles from what an instruction does, and nvdisasm's
--print-life-ranges (-plr) is evidence for it, not its definition. One rule
settles a case where the two disagree: an operand that can carry a source
modifier is a source. The schema says so with a flag, cNOT (a predicate) or
cNEG, cINV or cABS (a register or constant), or with a value table that spells
a modified value (LDG's trailing ``!P0``). A modifier changes a value on its
way into the instruction, and no destination has that path, so the operand is
read and never written, and -plr's 'x' (used and reassigned) on it means read.
classify applies the rule once, after whichever tier answers (synth, learned
or rule), for every opcode: at such an operand's position, a unit the row both
reads and writes, and that no other token may hold, is read only
(_apply_source_forms). The schema marks operands per variant, and the text
cannot name the variant: two variants can render the same text (on sm_80,
LDG's RUR variant, whose trailing predicate the schema leaves unmarked, and
its marked RURI_P variant both render `[R2.U32+UR4], P3`), and only the word's
bits tell them apart, so routing the text to one variant would guess. The
positions come from SOURCE_FORMS instead, which synth_rw records from its probe
words and stores in rw_synth: a form (form_key) gets a position only when
every probe of every variant whose bits accept a word that renders it holds a
marked operand there, and every variant of the root has probes, and the load
re-derives each position from the shipped schema whenever the trust table
does not vouch for the artifact (_source_forms_audit). So the rule is conservative exactly
where the text is ambiguous: a form that an unmarked variant also renders
(LDG's on sm_75 and sm_80, the 3502 desc LDGSTS variants) keeps the tier's
answer. No tier or rule repeats the model: _load keeps -plr's write of a
trailing predicate, and this step removes it. docs/design/OPERAND_MODEL.md says how to handle the next disagreement
between this model and a measured floor.
"""

import collections
from types import MappingProxyType
import hashlib
import importlib.abc
import importlib.util
import itertools
import json
import os
import re
import sys
try:
    from floor_shards import diagnostic_write as _diagnostic_write
except ModuleNotFoundError as e:
    # Loaded standalone (crossval_rw, the ISA atlas) with no sibling on sys.path.
    if e.name != "floor_shards":
        raise
    def _diagnostic_write(message):
        sys.stderr.write(message)
from dataclasses import dataclass, field

# A load runs the code its rules sha names (#1855). Python runs a stale .pyc when the source kept
# its size and its mtime's second, so the first thing this file does is check that the code
# running is the compile of its bytes. When it is not, the import removes the .pyc and fails, so
# stale code never runs past this check, and the next import compiles the source. A .pyc that
# cannot be removed (a read-only __pycache__) fails every import, naming the file to delete. The
# parts run the bytes they hashed (_PartLoader), so no .pyc reaches them.
with open(__file__, "rb") as _f:
    _SOURCE = _f.read()
if sys._getframe().f_code != compile(_SOURCE, __file__, "exec", dont_inherit=True):
    _PYC = globals().get("__cached__")
    try:
        if _PYC:
            os.remove(_PYC)
    except OSError:
        pass                # another process removed it first, or it cannot be
    raise ImportError("sass_rw: Python ran the stale bytecode %s instead of %s. This import "
                      "removed it if it could, so import again; if this repeats, delete %s"
                      % (_PYC or "its .pyc", __file__, _PYC or "its .pyc"))
_SOURCE_SHA256 = hashlib.sha256(_SOURCE).hexdigest()
del _f, _SOURCE

_HERE = os.path.dirname(os.path.abspath(__file__))


def _source(path):
    with open(path, "rb") as f:
        data = f.read()
    return data, hashlib.sha256(data).hexdigest()


class _PartLoader(importlib.abc.Loader):
    """Runs a part from the bytes it hashed, never from a .pyc. A loader of its own, so
    rsi_core.identity names the part by its source's bytes."""

    def __init__(self, source):
        self.source = source

    def exec_module(self, module):
        exec(compile(self.source, module.__file__, "exec", dont_inherit=True), vars(module))


def _load_part(part):
    """This load's part ``part``, run from the bytes read beside this file, and their sha256.
    sass_rw's are sys.modules' sass_rw_rules and sass_rw_roles. A load of this file by path under
    another name (the ISA atlas, crossval_rw, KernelBox's def-use check) runs its own copies, its
    own checkout's, listed nowhere, so it shares no RULES with sass_rw."""
    path = os.path.join(_HERE, part + ".py")
    source, sha = _source(path)
    spec = importlib.util.spec_from_file_location(
        part if __name__ == "sass_rw" else "%s.%s" % (__name__, part), path,
        loader=_PartLoader(source))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if __name__ == "sass_rw":
        sys.modules[part] = mod
    return mod, sha


sass_rw_rules, _RULES_PART_SHA256 = _load_part("sass_rw_rules")
sass_rw_roles, _ROLES_PART_SHA256 = _load_part("sass_rw_roles")
# the text model and the rules, read as sass_rw's
_r = sass_rw_rules
GUARD_RE, REG_RE, RULES, UNKNOWN_DEP_WIDTH = _r.GUARD_RE, _r.REG_RE, _r.RULES, _r.UNKNOWN_DEP_WIDTH
_MMA_REG_ROOTS, _MMA_SHAPE_ROOTS, _mma_oracle_floor = (
    _r._MMA_REG_ROOTS, _r._MMA_SHAPE_ROOTS, _r._mma_oracle_floor)
_is_pred_tok, _is_reg_tok, _reg, _tok_ctx = _r._is_pred_tok, _r._is_reg_tok, _r._reg, _r._tok_ctx
_load256_mask, _loadg, _unknown_default = _r._load256_mask, _r._loadg, _r._unknown_default
mem_width, operand_shape, parse_inst = _r.mem_width, _r.operand_shape, _r.parse_inst
regs_in, split_operands = _r.regs_in, _r.split_operands


def _note_identity(path):
    """Record a read of ``path`` in rsi_core.identity when available."""
    try:
        from rsi_core import identity
    except ImportError:
        return
    identity.note(path)


_SASSRW_NATIVE_MOD = None
_IMPORTED = None    # set at the end of this module's import


def _native_lib():
    """Return the verified sassrw native library handle, or None in mode 0 / unavailable. None
    too for a copy of this module loaded by path under another name (_IMPORTED is None), which
    runs Python. While the library serves, sassrw_native watches the names the port copies."""
    global _SASSRW_NATIVE_MOD
    if os.environ.get("SASSRW_NATIVE", "").strip().lower() == "0" or _IMPORTED is None:
        return None
    mod = _SASSRW_NATIVE_MOD
    if mod is None:
        try:
            import sassrw_native as mod
        except ModuleNotFoundError as exc:
            if exc.name != "sassrw_native":
                raise
            return None
        _SASSRW_NATIVE_MOD = mod
    lib = mod.get()
    if lib is not None:
        mod.watch(_IMPORTED)
    return lib


def _native_port():
    """libsassrw when the Rust port may be used at all right now: the library loads and the
    Python it copies is still the stamped Python (two flags, sassrw_native.MODULES_OK and
    RULES.intact). Else None. Both a call (_native_state) and a load (load_synth) ask it, so a
    replaced artifact reader turns off the image's build and open as well as the per-call port."""
    lib = _native_lib()
    native = _SASSRW_NATIVE_MOD
    if lib is None or not (native.MODULES_OK and RULES.intact):
        return None
    return lib


def _native_state():
    """(sassrw_native, its library, the active state, the state's image or None) when the Rust
    port may answer for that state: the port may be used (_native_port), and the state's tables
    are one image's proxies or empty. Else None, and Python answers."""
    lib = _native_port()
    if lib is None:
        return None
    st = _resource_state()
    ok, store = _native_store_for_state(st)
    return (_SASSRW_NATIVE_MOD, lib, st, store) if ok else None


def _shadow_differs(mode, what, text, nat, py):
    """A shadow run's difference: reported, and raised under shadow-strict."""
    msg = "sassrw shadow: %s differs on %r: native %r, Python %r" % (what, text, nat, py)
    if mode == "shadow-strict":
        raise AssertionError(msg)
    _diagnostic_write("WARNING [%s]\n" % msg)


def _native_store_for_state(st):
    """Return (eligible, store_or_None) if live tables match native store or are all empty. With
    a store, the MMA width memo must be the table its load installed (store.mma_memo, by
    identity), or absent as main leaves it (not keyed by the live SYNTH, so Python builds it from
    the image's proxy): a memo set by hand would make Python read other widths than the image.
    The installed memo is read-only all the way down (_read_only_memo), so it cannot be edited in
    place behind this identity check, and load_synth uses no image without one."""
    store = getattr(st, "_SRW_STORE", None)
    if store is not None:
        memo = getattr(st, "_MMA_ORACLE", (None, {}))
        if (getattr(st.SYNTH, "_store", None) is store
                and getattr(st.SYNTH_BARRIERS, "_store", None) is store
                and (getattr(st.SOURCE_FORMS, "_store", None) is store
                     or (store.n_forms == 0 and not st.SOURCE_FORMS))
                and (memo[0] is not st.SYNTH or memo[1] is store.mma_memo)):
            return True, store
    if not st.SYNTH and not st.SYNTH_BARRIERS and not st.SOURCE_FORMS:
        return True, None
    return False, None


class ClassifierChangedError(RuntimeError):
    """The classifier's code on disk (sources()) is not the code this process
    imported, so only a restart runs it. It is an ordinary error, so a pool, a
    serve's op worker or an MCP call fails that one call with it, and its
    message starts with the restart, so a handler that turns a load failure
    into a refusal still says what cures it. sass_sched's own such handlers let
    it through unchanged."""


def _file_sha256(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def sources():
    """The classifier's code: this file and its two parts."""
    return (os.path.abspath(__file__), os.path.abspath(sass_rw_rules.__file__),
            os.path.abspath(sass_rw_roles.__file__))


def sources_sha256(file_sha256=_file_sha256):
    """The rules sha of the classifier's code on disk now: sha256 over the
    sha256 of each of sources(), as ``file_sha256(path)`` gives it (rowrw
    passes its memo)."""
    return hashlib.sha256(" ".join(file_sha256(p) for p in sources()).encode()).hexdigest()


# The sha of the code this load runs; resources_for refuses once the disk has moved on.
_LOADED_RULES_SHA256 = sources_sha256(dict(zip(sources(), (
    _SOURCE_SHA256, _RULES_PART_SHA256, _ROLES_PART_SHA256))).__getitem__)


@dataclass
class RW:
    reads: set = field(default_factory=set)
    writes: set = field(default_factory=set)
    unknown: bool = False  # no rule: the default heuristic applied
    barrier: bool = False  # CALL/RET etc: a full scheduling barrier
    # 'synth', 'learned', 'rule', 'guess' (not evidence) or 'none' (empty text)
    tier: str = ""
    guessed: bool = False  # True iff the sets came from the fallback guess

    @staticmethod
    def state():
        """The classifier state a rule reads (the MMA oracle reads its synth
        tier): the activated owner's, else this module's tables."""
        return _resource_state()


# Paired-FP32 roots: a `.F32x2` source is a pair, a `.F32` one a register, but
# both get one shape letter, so rw_key lowercases the scalar's (D45).
_PAIRED_F32 = frozenset({"FFMA2", "FADD2", "FMUL2"})
_F32_SCALAR_RE = re.compile(r"\.F32(?!x)")


def rw_key(opc, ops, ntoks):
    """The learned/synth tier key ``opc|shape|ntoks``, shared by the producers
    and classify() so neither side misses (see _PAIRED_F32)."""
    shape = operand_shape(ops)
    if opc.split(".", 1)[0] in _PAIRED_F32:
        shape = "".join(
            ch.lower() if ch in "RU" and _F32_SCALAR_RE.search(op) else ch
            for ch, op in zip(shape, ops))
    return f"{opc}|{shape}|{ntoks}"


def operand_reg_tokens(ops):
    """[(op_idx, sub_idx, kind, base_int, ctx)] for real regs (no RZ/PT)."""
    toks = []
    for i, op in enumerate(ops):
        ctx = _tok_ctx(op)
        for j, m in enumerate(REG_RE.finditer(op)):
            kind, num = m.group(1), m.group(2)
            if num in ("Z", "T"):
                continue
            toks.append((i, j, kind, int(num), ctx))
    return toks


def form_key(root, ops, toks=None):
    """``root|shape|ntoks|posset``: rw_key without the modifiers, with the token
    positions. SOURCE_FORMS is keyed by it, so a modifier combination that no
    probe rendered still finds the variants that render its operands."""
    toks = operand_reg_tokens(ops) if toks is None else toks
    shape = rw_key(root, ops, len(toks)).split("|")[1]
    posset = ",".join(f"{i}.{j}" for i, j in sorted({(t[0], t[1]) for t in toks}))
    return f"{root}|{shape}|{len(toks)}|{posset}"


def _apply_source_forms(rw, root, ops, guard=()):
    """The operand model after any tier: at a source form's position, a unit the
    row reads and writes is read only, unless another token of its kind may hold
    it (the same predicate, or a register at or past that token's base), as
    synth_rw.source_writes decides for one probe word. A unit the guard reads
    stays written too: the guard's read hides whether the tier read it there,
    and a source the tier does not read is not explained by the rule."""
    forms = _resource_state().SOURCE_FORMS
    if not forms or not rw.writes:
        return
    toks = operand_reg_tokens(ops)
    pos = forms.get(form_key(root, ops, toks))
    if not pos:
        return
    for i, j, kind, base, _ctx in toks:
        if (i, j) not in pos:
            continue
        one = kind in ("P", "UP")
        others = [t[3] for t in toks if (t[0], t[1]) != (i, j) and t[2] == kind]
        val = base
        while f"{kind}{val}" in rw.writes and not any(
                b == val if one else b <= val for b in others):
            if f"{kind}{val}" in rw.reads and f"{kind}{val}" not in guard:
                rw.writes.discard(f"{kind}{val}")
            if one:
                break
            val += 1


LEARNED = {}

# The synth tier: {key: {posset: [spec, ...]}}, by token position set, since
# one key renders from encodings with tokens at different positions. A posset
# miss falls back to the learned table, then the rule.
SYNTH = {}
# Keys whose -plr truth has unattributable implicit units: classified as a
# full scheduling barrier.
SYNTH_BARRIERS = set()
# The operand model's source forms: {form_key: frozenset((op, sub), ...)}, the
# token positions that hold an operand able to carry a source modifier in every
# variant that renders the form. They load with the synth tier; empty, they
# change no answer. A read-only mapping, so only a replacement changes them, and a
# replacement moves rw_generation().
NO_SOURCE_FORMS = MappingProxyType({})
SOURCE_FORMS = NO_SOURCE_FORMS
VK_KEYS = NO_SOURCE_FORMS
VK_STATUS = NO_SOURCE_FORMS
_SRW_STORE = None

# (table object, (abspath, size, sha256)) of each loaded tier, for sched_cache's
# stamps; a directly replaced table reports None, not a stale identity. The synth
# tier's also holds the source forms loaded with it, as a third part.
_LEARNED_SOURCE = None
SYNTH_SOURCE = None
# The MMA oracle's memo (sass_rw_rules._mma_oracle_widths): (synth table,
# {key: {ordinal: (w_w, w_r)}}), rebuilt when the live synth table is replaced.
_MMA_ORACLE = (None, {})


def learned_source():
    """(abspath, size, sha256) of the file behind the live learned table,
    or None (no table, direct injection, failed load)."""
    if _resource_state()._LEARNED_SOURCE is not None and _resource_state().LEARNED is _resource_state()._LEARNED_SOURCE[0]:
        return _resource_state()._LEARNED_SOURCE[1]
    return None


def synth_source():
    """(abspath, size, sha256) of the artifact behind the live synth tier,
    or None (no tier, direct injection, failed load). A replaced table or replaced
    source forms are a direct injection too."""
    st = _resource_state()
    src = st.SYNTH_SOURCE
    if src is not None and st.SYNTH is src[0] and st.SOURCE_FORMS is src[2]:
        return src[1]
    return None


# Bumped by every table mutator, so text-keyed classify memos (analyze_deps)
# invalidate.
RW_GEN = 0
_RW_TABLES = (LEARNED, SYNTH, SYNTH_BARRIERS, SOURCE_FORMS)


def rw_generation():
    # Callers may replace the module tables directly; holding the observed
    # objects keeps id reuse from hiding a replacement.
    tables = (_resource_state().LEARNED, _resource_state().SYNTH, _resource_state().SYNTH_BARRIERS,
              _resource_state().SOURCE_FORMS)
    if any(a is not b for a, b in zip(tables, _resource_state()._RW_TABLES)):
        _resource_state()._RW_TABLES = tables
        _resource_state().RW_GEN += 1
    state = _resource_state()
    return ((state._identity_token, state.RW_GEN)
            if RW_RESOURCE.get() is not None else state.RW_GEN)


def _rules_sha256():
    """The sha an audit of the rules is bound to: sass_rw.py and sass_rw_rules.py as this load
    runs them. The roles part, which no audit reads, is left out. The rw_synth narrowing audit
    (its fast-load key, synth_rw's stamp) and rowrw_trusted.json are bound to it."""
    return hashlib.sha256((_SOURCE_SHA256 + " " + _RULES_PART_SHA256).encode()).hexdigest()


# Roots answered by the rule and the synth spec together, so neither can leave out
# what the other claims. -plr marks no mask-selected predicate-bank access, so for
# P2R, R2P, UP2UR and UR2UP a spec only widens textual operands, after the analytic
# rule. TLD4's key holds its dimension operand as a letter but not its value (2D or
# ARRAY_2D), which decides how many coordinate registers it reads, so the CUDA 13.5
# tables read one coordinate register of
# `TLD4.SCR.R RZ, R7, R8, R6, 0x0, 0x5c, ARRAY_2D, 0x1` where -plr reads two
# (ruled 11-13 11:26Z), and the rule covers -plr on every build7 TLD4 row of every
# arch. But the rule claims one register per operand on forms it does not model,
# such as `TLD4.A.AOFFI.DC`, where the spec holds the pairs -plr reads (R104 and R105,
# UR8 and UR9), so rw_synth's soundness gate failed on 52,358 sm_75 probes while TLD4
# was in SYNTH_SKIP. Together they cover both, and on every build7 TLD4 row of
# every arch they answer exactly as the rule alone did. test_sass_rw_tld4.py pins it.
_SYNTH_OVERLAY = frozenset({"P2R", "R2P", "UP2UR", "UR2UP", "TLD4"})

# Roots whose rule beats the synth tier: the shipped specs claim a pair for
# `CS2UR.32` (-plr marks one UR) and a phantom Rd read for `B2R.RESULT`. The CUDA
# 13.5 sm_90a table reads three registers for LDGSTS's one-register shared address (R11..R13 for
# `LDGSTS.E.BYPASS.128 [R11], desc[UR10][R4.64]`, R0..R2 for `[R0+0x2c00]`; 1.4
# million build7 rows), where -plr reads one (#3323). The rule reads at least what
# -plr reads on every build7 LDGSTS shape of every arch, and on the off-corpus .EF
# row the Codex review built, apart from a read and a write: sm_8x's hidden
# descriptor pair when the shared address shows no UR, which the text cannot show
# and the tables miss as well (#3316), and the zero-fill predicate's write (-plr's
# 'x'), which the operand model reads as a source. test_sass_rw_ldgsts.py pins it.
# The CUDA 13.5 tables write the A fragment of HGMMA, QGMMA, IGMMA and BGMMA as wide
# as the accumulator: 16 registers from R80 in
# `QGMMA.64x64x32.F32.E4M3.E4M3 R24, R80, gdesc[UR16], R24, gsb0`, which -plr reads
# four of and never writes (#3543). The rule claims at least what -plr does there.
# test_sass_rw_gmma.py pins it.
SYNTH_SKIP = frozenset({"CS2UR", "B2R", "LDGSTS", "HGMMA", "QGMMA", "IGMMA", "BGMMA"})


def _synth_skipped(root, mods):
    """SYNTH_SKIP, plus UTCATOMSWS.AND and .OR, whose shipped specs read the destination, though
    nvdisasm -plr on assembled words marks it written only (the _utcatomsws rule's citation)."""
    return root in SYNTH_SKIP or (root == "UTCATOMSWS" and ("AND" in mods or "OR" in mods))

# Likewise for one token: `c[bank][URn+imm]` on these roots reads URn alone
# (-plr), but the shipped specs claim URn+1 too (sm_100a's `CCTL.C.LDCU.IV`, #1782).
_CBANK_INDEX_ROOTS = frozenset({"LDCU", "ULDC", "CCTL"})
_CBANK_INDEX_RE = re.compile(r"^[-~!|]*c\[[^\]]*\]\[\s*UR\d+")

# Learned keys that failed to align on a rule-less root: keys to re-mine.
LEARNED_MISALIGNED = collections.Counter()

# Roots whose analytic rules win over learned widths.
LEARNED_SKIP = frozenset({
    "HGMMA", "QGMMA", "IGMMA", "BGMMA",
    # CS2UR: the dest width is the modifier; a modal width re-widens `.32`
    "CS2UR",
    # B2R: the phantom read of SYNTH_SKIP
    "B2R",
    "HMMA", "IMMA", "DMMA", "QMMA", "OMMA",
    "BMMA", "FFMA2", "FADD2", "FMUL2",
    # F2FP: the learned PACK_AB_MERGE_C key read its second source as a pair
    # (adjacent allocation in all 2,688 rows); -plr reads one register.
    "F2FP",
    "SHFL", "UTCQMMA", "UTCOMMA",
    "UTCATOMSWS", "SYNCS",
    # tcgen05: learned widths carry contiguous-allocation overfit the -plr
    # oracle refutes, plus shape-key collisions on the tmem[imm] forms
    "UTCHMMA", "UTCIMMA", "UTCCP",
    "UTCBAR", "ARRIVES", "REDUX",
    # FP64: shape keys collide across RZ placements and drop pair widths
    "DADD", "DMUL", "DFMA", "DMNMX",
    "DSET", "DSETP",
    # memory ops: dead columns hid the .E address pair halves
    "LDG", "STG", "LD", "ST", "ATOM",
    # LDGSTS: a memory op too, so its store-like rule answers. Its learned keys write the
    # zero-fill predicate (-plr's "x"), and the source forms could not take that back on
    # sm_80 and sm_89, where the unmarked 3502 desc variants render the same text as
    # marked ones (the module docstring), so the skip stays.
    "LDGSTS",
    "ATOMG", "ATOMCAS", "RED", "REDG",
    "LDGMC", "UBLKCP", "UBLKPF", "UBLKRED",
    # UTMA: learned entries leak pooled widths (UTMASTG|MMD|3 op1 w_r=8)
    "UTMALDG", "UTMASTG", "UTMAREDG",
    "UTMAPF", "UTMACCTL",
    "STTM", "STSM", "LDSM",
    # texture: a mined spec would clear rw.unknown (see _tex)
    "TEX", "TLD", "TLD4", "TMML",
    "TXD", "TXQ",
})

# Roots whose rule keeps rw.unknown even on attested renderings (see _tex). The
# synth tier is still consulted, and a spec would clear the flag that
# opaque/poison/memory_blocked and the rename refusal key on, so classify()
# re-sets it. Remove a root here and from LEARNED_SKIP together, after
# regflow/memdeps learn the vocabulary.
_UNKNOWN_STICKY_ROOTS = frozenset({
    "TEX", "TLD", "TLD4", "TMML", "TXD", "TXQ",
})


# ---------------------------------------------------------------------------
# A guessed R/W set is not evidence (it gave HSET2 phantom hazards and broke a
# bf16 MOVM GEMM), so the scheduler and verifier refuse a guessed row. The
# research opt-in marks every output it touches with `guessed_rw`.
# ---------------------------------------------------------------------------
GUESS_ENV = "SASS_RW_ALLOW_GUESS"


class GuessedRWError(RuntimeError):
    """A kernel carries an opcode whose register R/W sets are a GUESS."""

    def __init__(self, sites, where="", arch=""):
        self.sites = list(sites)          # [(row, opcode, text)]
        self.opcodes = sorted({opc for _i, opc, _t in self.sites})
        self.where = where
        self.arch = arch
        super().__init__(guess_message(self.sites, where, arch))


def guess_message(sites, where="", arch=""):
    opcodes = sorted({opc for _i, opc, _t in sites})
    i0, opc0, t0 = sites[0] if sites else (0, "?", "?")
    return (
        "RULELESS R/W: %s%d instruction(s) have register read/write sets that "
        "are a GUESS on %s. Opcodes %s include row %d %r. The scheduler and verifier "
        "require known register dependencies. Keep the original kernel and report "
        "this instruction and target. See docs/assembler.md."
        % (f"kernel {where}: " if where else "", len(sites), arch or "this target", opcodes, i0, t0))


_TIER_MEMO = {}
_TIER_GEN = [-1]


def tier_of(text):
    """classify(text, allow_guess=True).tier, memoized per rw_generation()."""
    g = rw_generation()
    if g != _resource_state()._TIER_GEN[0] or len(_resource_state()._TIER_MEMO) > 1_500_000:
        _resource_state()._TIER_MEMO.clear()
        _resource_state()._TIER_GEN[0] = g
    t = _resource_state()._TIER_MEMO.get(text)
    if t is None:
        t = _resource_state()._TIER_MEMO[text] = classify(text, allow_guess=True).tier
    return t


def guessed_rw(texts):
    """[(row, opcode-with-modifiers, text)] for every guessed row."""
    return [(i, parse_inst(t)[1], t) for i, t in enumerate(texts)
            if tier_of(t) == "guess"]


def guess_allowed():
    """True iff the research opt-in is set (never in production)."""
    return os.environ.get(GUESS_ENV) == "1"


_GUESS_WARNED = set()


def refuse_guessed_rw(texts, where="", arch=""):
    """Raise GuessedRWError on a guessed row. Under SASS_RW_ALLOW_GUESS=1 warn
    once per (where, opcodes) instead and return the opcodes for the output's
    ``guessed_rw`` marker. Returns [] when nothing is guessed."""
    sites = guessed_rw(texts)
    if not sites:
        return []
    if not guess_allowed():
        raise GuessedRWError(sites, where, arch)
    opcodes = sorted({opc for _i, opc, _t in sites})
    key = (where, tuple(opcodes))
    if key not in _resource_state()._GUESS_WARNED:
        _resource_state()._GUESS_WARNED.add(key)
        _diagnostic_write(
            "WARNING [sass_rw]: %s\n  Continuing ONLY because %s=1: the "
            "words of this run rest on a guessed dependency model and are "
            "marked guessed-rw; never ship them.\n"
            % (guess_message(sites, where, arch), GUESS_ENV))
    return opcodes


# ---------------------------------------------------------------------------
# Narrowing audit: a mined spec must never remove a unit an authoritative rule
# claims. It catches a bad table at load time.
# ---------------------------------------------------------------------------

# Audit renderings per shape letter, spaced so expanded widths cannot collide.
_SHAPE_SYNTH = {
    "P": lambda i: (f"P{(i % 6) + 1}",),
    "V": lambda i: (f"UP{(i % 6) + 1}",),
    "R": lambda i: (f"R{8 * i + 8}",),
    "U": lambda i: (f"UR{8 * i + 8}",),
    "I": lambda i: ("0x0",),
    "M": lambda i: (f"[R{8 * i + 8}]", f"[R{8 * i + 8}+UR{8 * i + 12}]"),
    "D": lambda i: (f"desc[UR{8 * i + 8}]",
                    f"desc[UR{8 * i + 8}][R{8 * i + 12}.64]"),
    "T": lambda i: (f"tmem[UR{8 * i + 8}]",),
    # rw_key's paired-FP32 scalar letters (D45)
    "r": lambda i: (f"R{8 * i + 8}.F32",),
    "u": lambda i: (f"UR{8 * i + 8}.F32",),
}


def synth_texts(key):
    """Instruction texts that reproduce a learned key through classify()'s key
    derivation; empty when the shape cannot be synthesized."""
    try:
        opc, shape, ntoks = key.rsplit("|", 2)
        ntoks = int(ntoks)
    except ValueError:
        return []
    alts = []
    paired = opc.split(".", 1)[0] in _PAIRED_F32
    for i, ch in enumerate(shape):
        gen = _SHAPE_SYNTH.get(ch)
        if gen is None:
            return []
        if paired and i > 0 and ch in "RU":
            # a paired-FP32 source is a pair only with its `.F32x2` selector
            alts.append(tuple(t + ".F32x2.HI_LO" for t in gen(i)))
            continue
        alts.append(gen(i))
    outs = []
    for combo in itertools.product(*alts):
        ops = list(combo)
        if len(operand_reg_tokens(ops)) != ntoks \
                or rw_key(opc, ops, ntoks) != key:
            continue
        outs.append(f"{opc} {', '.join(ops)}" if ops else opc)
    return outs


def _matches_unknown_default(text, base):
    """True iff ``base`` (classify() with empty tables) is exactly the generic
    ``_unknown_default``: the rule claims nothing for the audit to protect."""
    guard, _opc, _root, _mods, ops = parse_inst(text)
    ref = RW()
    ref.reads.update(guard)
    _unknown_default(ops, ref)
    return base.reads == ref.reads and base.writes == ref.writes


_UNIT_RE = re.compile(r"(UP|UR|P|R)(\d+)")


# The only roots whose rule widths the -plr oracle may narrow: the GMMA and
# tcgen05 tensor families, whose widths are shape-derived guesses. Every other
# root's widths are ISA semantics. Extending the list needs evidence and the
# lockstep test in tests/test_synth_rw.py.
_ORACLE_OVERRIDE_OK = frozenset({
    "HGMMA", "QGMMA", "IGMMA", "BGMMA",
    "UTCHMMA", "UTCIMMA", "UTCQMMA", "UTCOMMA",
})


def _narrow_owner_attested(root, text, spec_for_key, missing_units):
    """True iff ``root`` is in _ORACLE_OVERRIDE_OK and every missing unit
    belongs to an operand whose spec entry has oracle evidence (n > 0)."""
    if root not in _ORACLE_OVERRIDE_OK:
        return False
    _g, _opc, _root, _mods, ops = parse_inst(text)
    toks = operand_reg_tokens(ops)
    ps = ",".join(f"{i}.{j}" for i, j in sorted({(t[0], t[1]) for t in toks}))
    entries = spec_for_key.get(ps) if isinstance(spec_for_key, dict) else None
    if not entries:
        return False
    by_pos = {(e["op"], e["sub"]): e for e in entries}
    for unit in missing_units:
        m = _UNIT_RE.fullmatch(unit)
        if not m:
            return False
        kind, num = m.group(1), int(m.group(2))
        owner = None
        for i, j, k2, base, _ctx in toks:
            if k2 == kind and base <= num and \
                    (owner is None or base > owner[2]):
                owner = (i, j, base)
        if owner is None:
            return False
        e = by_pos.get((owner[0], owner[1]))
        if e is None or int(e.get("n") or 0) <= 0:
            return False
    return True


# Refuse even the oracle-attested descriptor narrowings instead of loading them.
NARROW_STRICT_ENV = "SASS_RW_SYNTH_STRICT_NARROW"

# The attested-narrowing note goes to stderr only on request (this or
# NARROW_STRICT_ENV): users read it as a kernel fault.
VERBOSE_ENV = "SASS_RW_VERBOSE"


def _verbose() -> bool:
    return os.environ.get(VERBOSE_ENV) == "1"


def _attested_note_wanted() -> bool:
    return _verbose() or os.environ.get(NARROW_STRICT_ENV, "") != ""


def synth_fastload_key(content_sha256):
    """load_synth's fast-load key: artifact bytes, classifier rules, audit
    semantics and every knob env (sass_sched.api.fastload_keys reads it too)."""
    import artifact_io
    # fl@3 names the cache entry (note wording), not the artifact format.
    # Key native (.srw) and pure-Python ("py") entries separately so a SASSRW_NATIVE=0
    # run never serves or forces a 700 MiB Python dict unpickle in native mode. The native
    # backend names the library (its srw_src_hash), so an entry one library wrote, an audit
    # entry or a fall-back pickle (load_synth), is never read by another library's load.
    lib = _native_lib()
    backend = "srw:%016x" % lib.src_hash if lib is not None else "py"
    return ("rw_synth-fl@3", content_sha256, _rules_sha256(),
            NARROW_AUDIT_VERSION, artifact_io.env_knobs(), backend)


def write_attested_note(path, note):
    if note and _attested_note_wanted():
        sys.stderr.write("note [sass_rw]: %s: %s" % (path, note))

# The narrowing audit's version, bound beside _rules_sha256() into the fast-load key, the trust
# table (_vouched) and synth_rw's narrow_audit=pass stamp. Bump it on any change to
# learned_rule_narrowings, _narrow_owner_attested, the carve-out sets, _matches_unknown_default or
# their synth_rw twins; a mismatch forces the full audit at load. 5: classify applies
# the artifact's source forms on both sides of the audit. 6: the audit also
# re-derives every source-form position from the schema alone
# (_source_forms_audit, synth_rw.check_source_forms).
NARROW_AUDIT_VERSION = 6


def _synth_payload_sha256(art):
    """Digest of a synth artifact's ``specs``, ``barrier_keys`` and, when it has
    them, ``source_forms``, canonically serialized. synth_rw.py stamps it as
    ``specs_sha256`` for provenance only: no load reads it to skip an audit,
    because the trust table vouches for an artifact's bytes instead (_vouched)."""
    if not isinstance(art, dict):
        return None
    payload = {"specs": art.get("specs") or {},
               "barrier_keys": art.get("barrier_keys") or []}
    if art.get("source_forms") is not None:
        payload["source_forms"] = art["source_forms"]
    blob = json.dumps(payload, sort_keys=True,
                      separators=(",", ":")).encode()
    return hashlib.sha256(blob).hexdigest()


def learned_rule_narrowings(learned=None, skip_roots=LEARNED_SKIP,
                            synth_tier=False, attested_out=None):
    """[(key, text, missing_reads, missing_writes)] for every candidate key
    that would remove textual units an authoritative rule claims, found by
    running classify() on synthesized texts. ``skip_roots``: roots the tier
    never serves; ``synth_tier`` audits through SYNTH, the serving path;
    ``attested_out`` collects _narrow_owner_attested narrowings to census
    instead of refuse. Python, the reference, answers both sides whatever
    SASSRW_NATIVE says, so what the audit passes does not depend on a library."""
    src = _resource_state().LEARNED if learned is None else learned
    saved = _resource_state().LEARNED
    saved_synth = _resource_state().SYNTH
    saved_barriers = _resource_state().SYNTH_BARRIERS
    _resource_state().SYNTH = {}  # a live synth tier would mask the candidates
    _resource_state().SYNTH_BARRIERS = set()
    out = []
    try:
        for key in src:
            root = key.split("|", 1)[0].split(".", 1)[0]
            if root not in RULES or root in skip_roots:
                continue
            texts = synth_texts(key)
            if not texts:
                continue
            spec = src[key]
            for text in texts:
                _resource_state().LEARNED = {}
                _resource_state().SYNTH = {}
                base = _classify_py(text, True, True)   # the bare tier is a guess by construction
                if base.unknown and _matches_unknown_default(text, base):
                    continue   # generic fail-closed default: no authority
                if synth_tier:
                    _resource_state().SYNTH = {key: spec}
                else:
                    _resource_state().LEARNED = {key: spec}
                got = _classify_py(text, True, True)
                txt_units = set()
                for op in (text.split(" ", 1)[1].split(", ")
                           if " " in text else []):
                    txt_units.update(regs_in(op, width=64, ur_width=64))
                mr = (base.reads - got.reads) & txt_units
                mw = (base.writes - got.writes) & txt_units
                if mr or mw:
                    if synth_tier and attested_out is not None and \
                            _narrow_owner_attested(root, text, spec,
                                                   mr | mw):
                        attested_out.append((key, text, mr, mw))
                    else:
                        out.append((key, text, mr, mw))
                    break
    finally:
        _resource_state().LEARNED = saved
        _resource_state().SYNTH = saved_synth
        _resource_state().SYNTH_BARRIERS = saved_barriers
        _resource_state().RW_GEN += 1   # memos taken mid-audit must not survive it
    return out


# A narrowed table drops real dependency edges, so load_learned refuses;
# ALLOW_RW_NARROWING=1 makes that a loud warning, for forensic loads.
NARROW_ESCAPE_ENV = "ALLOW_RW_NARROWING"


def load_learned(path):
    _resource_state().RW_GEN += 1
    _resource_state()._LEARNED_SOURCE = None
    with open(path, "rb") as f:
        blob = f.read()
    _resource_state().LEARNED = json.loads(blob.decode())
    # Corpus suffix keys cannot represent packed-F32x2 operand widths.
    for key in list(_resource_state().LEARNED):
        if key.split("|", 1)[0].split(".", 1)[0] in _PAIRED_F32:
            del _resource_state().LEARNED[key]
    try:
        bad = learned_rule_narrowings()
    except BaseException:
        # never leave an unaudited table live after an audit crash
        _resource_state().LEARNED = {}
        raise
    if bad:
        key, text, mr, mw = bad[0]
        msg = (
            "%d learned signature(s) NARROW an authoritative analytic "
            "rule (dropped dependency units); e.g. %s on %r misses "
            "reads=%s writes=%s.  Mined tables must only ever ADD units "
            "where a rule is authoritative -- re-mine or extend "
            "LEARNED_SKIP." % (len(bad), key, text, sorted(mr), sorted(mw)))
        if os.environ.get(NARROW_ESCAPE_ENV) == "1":
            _diagnostic_write(
                "WARNING [sass_rw]: %s\n  Loading anyway ONLY because "
                "%s=1 -- a missed write is a missed producer edge (silent "
                "under-sync on silicon); the outputs of this run are "
                "tainted unless owner-audited.\n"
                % (msg, NARROW_ESCAPE_ENV))
        else:
            _resource_state().LEARNED = {}  # never leave the poisoned table live
            raise SystemExit(
                "LEARNED-RW NARROWING GUARD: %s  (Owner-audited escape: "
                "%s=1, loud.)" % (msg, NARROW_ESCAPE_ENV))
    _resource_state()._LEARNED_SOURCE = (_resource_state().LEARNED, (os.path.abspath(path), len(blob),
                                  hashlib.sha256(blob).hexdigest()))
    return len(_resource_state().LEARNED)


SYNTH_ENV = "SASS_RW_SYNTH"


def clear_synth():
    _resource_state().SYNTH = {}
    _resource_state().SYNTH_BARRIERS = set()
    _resource_state().SOURCE_FORMS = NO_SOURCE_FORMS
    _resource_state().VK_KEYS = NO_SOURCE_FORMS
    _resource_state().VK_STATUS = NO_SOURCE_FORMS
    _resource_state()._SRW_STORE = None
    _resource_state().SYNTH_SOURCE = None
    _resource_state()._MMA_ORACLE = (None, {})   # drop the old tier's width table with it
    _resource_state().RW_GEN += 1


def _norm_arch_token(a):
    return str(a or "").strip().lower().replace("sm", "").lstrip("_")


# Arch aliases -> canonical schema arch; identical to predict_stall.ARCH_ALIAS
# (tests/test_sass_rw.py). sm_121a is retired.
ARCH_ALIAS = {"sm_100f": "sm_100a", "sm_100": "sm_100a", "sm_103": "sm_103a",
              "sm_90": "sm_90a", "sm_120": "sm_120a"}


def canon_arch(arch):
    """Canonical schema-arch spelling for any accepted alias/case/'sm'
    spelling ('' for empty): canon_arch('SM100') == 'sm_100a'."""
    a = _norm_arch_token(arch)
    if not a:
        return ""
    a = "sm_" + a
    return ARCH_ALIAS.get(a, a)


def synth_path_for_arch(arch):
    """The committed rw_synth artifact for ``arch`` (alias-aware; an exact
    directory wins), or None. The SASS_RW_SYNTH env is the caller's contract."""
    for p in synth_candidates(arch):
        if os.path.exists(p):
            return p
    return None


def synth_candidates(arch):
    """Every path :func:`synth_path_for_arch` looks at for ``arch``, in its order (absolute), so a
    caller that vouches for its answer can name the ones that are absent too."""
    canon = canon_arch(arch)
    if not canon:
        return []
    dirs = (canon,) if canon.endswith("a") else (canon, canon + "a")
    root = schemas_root()
    return [os.path.abspath(os.path.join(root, d, name))
            for d in dirs for name in ("rw_synth.json.gz", "rw_synth.json")]


# load_synth warns once when an artifact's schema_sha256 is stale (every shipped
# one is: the drift only adds keys, which fall back to fail-closed tiers, and
# the narrowing guards cover the other direction); this env refuses instead.
SCHEMA_STRICT_ENV = "SASS_RW_SYNTH_STRICT_SCHEMA"

# The tree holding `<arch>/rw_synth.json.gz` beside its schema (the live viewer
# serves one outside the checkout). SASS_RW_SYNTH overrides one arch.
SCHEMAS_DIR_ENV = "SASS_RW_SYNTH_DIR"
SCHEMAS_ROOT_DEFAULT = os.path.normpath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "..", "schemas"))


def schemas_root():
    """The sidecar tree, honouring SASS_RW_SYNTH_DIR. Read per call, not
    frozen at import: a server may set it after this module is imported."""
    return os.path.expanduser(
        (os.environ.get(SCHEMAS_DIR_ENV) or "").strip()
        or SCHEMAS_ROOT_DEFAULT)


_SCHEMA_SHA_MEMO = {}
_SCHEMA_STALE_WARNED = set()


def _schema_sha256(path):
    """sha256 of a schema.json, memoized on (path, mtime, size); None when
    unreadable (deployed tools/stall copies carry no schemas tree)."""
    try:
        st = os.stat(path)
    except OSError:
        return None
    key = (path, st.st_mtime_ns, st.st_size)
    v = _SCHEMA_SHA_MEMO.get(key)
    if v is None:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for block in iter(lambda: f.read(1 << 20), b""):
                h.update(block)
        v = _SCHEMA_SHA_MEMO[key] = h.hexdigest()
    return v


def _check_schema_binding(art_path, meta):
    stamped = meta.get("schema_sha256")
    arch = canon_arch(meta.get("arch"))
    if not stamped or not arch:
        return
    # Judge the artifact against the schema of its own tree, not the checkout's.
    sp = os.path.join(schemas_root(), arch, "schema.json")
    cur = _schema_sha256(sp)
    if cur is None or cur == stamped:
        return
    what = ("rw_synth STALE-SCHEMA: %s was built from schema sha256 %s… "
            "but schemas/%s/schema.json is now %s…"
            % (art_path, stamped[:12], arch, cur[:12]))
    if os.environ.get(SCHEMA_STRICT_ENV) == "1":
        raise SystemExit(
            "SYNTH-RW %s  (%s=1 refuses stale artifacts; regenerate with "
            "tools/stall/synth_rw.py build --arch %s)"
            % (what, SCHEMA_STRICT_ENV, arch))
    key = (os.path.abspath(art_path), stamped, cur)
    if key not in _resource_state()._SCHEMA_STALE_WARNED:
        _resource_state()._SCHEMA_STALE_WARNED.add(key)
        _diagnostic_write(
            "WARNING [sass_rw]: %s.  Loading anyway: coverage may LAG the "
            "schema (keys the stale artifact lacks fall back to the "
            "learned/analytic tiers — fail-closed) but a retired encoding "
            "keeps a stale spec.  Regenerate with tools/stall/synth_rw.py "
            "build --arch %s, or set %s=1 to refuse.\n"
            % (what, arch, SCHEMA_STRICT_ENV))


def _synth_meta_checks(path, meta, expect_arch):
    """Arch and schema-binding checks of a synth artifact's meta, cached or not."""
    if expect_arch:
        got = _norm_arch_token(meta.get("arch"))
        want_c = canon_arch(expect_arch)
        got_c = canon_arch(meta.get("arch"))
        # A bare compatibility spelling accepts its accelerator artifact
        # (sm_100 -> sm_100a); the reverse never holds.
        if not got or not (got_c == want_c or got_c == want_c + "a"):
            raise SystemExit(
                "SYNTH-RW ARCH MISMATCH: %s is %r, expected %s (an artifact "
                "without arch metadata is refused when an arch is expected)"
                % (path, meta.get("arch"), expect_arch))
    if isinstance(meta, dict) and meta.get("schema_sha256"):
        _check_schema_binding(path, meta)   # D4: loud on stale, strict env


def _source_forms_audit(meta, sources, path=None):
    """[(form, pos, vk, text)] for each source-form position the shipped schema does not
    confirm (synth_rw.check_source_forms: every variant whose bits accept a word that renders
    the form must mark the position).  Use the schema beside the artifact, because a private
    classifier copy has no schema tree of its own.  It runs where the narrowing audit runs, so a load
    the trust table vouches for (_vouched) skips it."""
    if not sources:
        return []
    arch = canon_arch(meta.get("arch"))
    near = os.path.join(os.path.dirname(os.path.abspath(path)), "schema.json") if path else None
    sp = near if near and os.path.isfile(near) else (
        os.path.join(schemas_root(), arch, "schema.json") if arch else None)
    if not sp or not os.path.exists(sp):
        return [("*", None, None, "no schema to re-derive the source forms from")]
    here = os.path.dirname(os.path.abspath(__file__))
    if here not in sys.path:
        sys.path.insert(0, here)
    try:
        import synth_rw
        with open(sp) as f:
            schema = json.load(f)
        return synth_rw.check_source_forms(
            schema, {form: [list(p) for p in pos] for form, pos in sources.items()})
    # SystemExit too: synthlib exits at import under SYNTH_REQUIRE_ARCH=1 with no SYNTH_ARCH
    except (Exception, SystemExit) as e:   # noqa: BLE001 -- an audit that cannot run proves nothing
        return [("*", None, None, "the source forms could not be re-derived from the schema "
                 "(%s: %s)" % (type(e).__name__, e))]


def source_forms_of(art):
    """An rw_synth artifact's ``source_forms`` as SOURCE_FORMS: {form_key:
    frozenset((op, sub), ...)}; {} when it has none."""
    raw = art.get("source_forms") if isinstance(art, dict) else None
    return MappingProxyType({form: frozenset(tuple(p) for p in pos)
                             for form, pos in (raw or {}).items()})


#: The trust table rowrw_audit.py --write writes (sass_sched/rowrw.py reads it): it names each
#: arch's rw_synth bytes after loading them under this classifier, which audited them.
TRUSTED_PATH = os.path.join(_HERE, "sass_sched", "rowrw_trusted.json")


def audit_binding(arch, sha256):
    """The value the trust table stores for ``arch``'s rw_synth audit: one sha256 over the rules
    (_rules_sha256), the audit version, the arch and the artifact's sha256, so a table merged
    from two lanes' lines names no combination that no load audited (the lines conflict)."""
    return hashlib.sha256(("rw_synth-audit@1 %s %d %s %s" % (
        _rules_sha256(), NARROW_AUDIT_VERSION, canon_arch(arch), sha256)).encode()).hexdigest()


def _vouched(arch, sha256):
    """Whether the trust table names these rw_synth bytes for ``arch`` under these rules and this
    audit version (audit_binding), so the load-time audits below passed on them. Never under
    SASS_RW_SYNTH_STRICT_NARROW, whose stricter audit the table's load did not run."""
    if os.environ.get(NARROW_STRICT_ENV, ""):
        return False
    try:
        with open(TRUSTED_PATH, "rb") as f:
            binding = json.loads(f.read())["_meta"]["binding"][canon_arch(arch)]
        return binding["audit"] == audit_binding(arch, sha256)
    except (OSError, ValueError, AttributeError, KeyError, TypeError):
        return False


def _audit_synth_load(path, meta, content_sha256, keys, sources):
    """Run narrowing and source-form audits on a candidate synth tier; return (bad, unproven, note)."""
    _fl_note = None
    unproven = []
    if _vouched(meta.get("arch"), content_sha256):
        return [], unproven, _fl_note
    if _verbose() and meta.get("narrow_audit") == "pass":
        why = ("%s is set, so the load runs its strict audit" % NARROW_STRICT_ENV
               if os.environ.get(NARROW_STRICT_ENV, "") else
               "rowrw_trusted.json does not name these bytes under this classifier, so the "
               "load audits them")
        sys.stderr.write("note [sass_rw]: %s: %s (correct, slower once; cached after).\n"
                         % (path, why))
    attested = []
    bad = learned_rule_narrowings(keys, skip_roots=frozenset(),
                                  synth_tier=True,
                                  attested_out=attested)
    if attested:
        if os.environ.get(NARROW_STRICT_ENV) == "1":
            bad = attested + bad
        else:
            k0, t0, mr0, mw0 = attested[0]
            by_root = collections.Counter(
                k.split("|", 1)[0].split(".", 1)[0]
                for k, _t, _r, _w in attested)
            _fl_note = (
                "%d operand widths come from nvdisasm measurements "
                "instead of the analytic rule (by design; roots %s; "
                "e.g. %s on %r drops reads=%s writes=%s).  %s=1 "
                "refuses them.\n"
                % (len(attested),
                   dict(by_root.most_common(6)), k0, t0,
                   sorted(mr0), sorted(mw0), NARROW_STRICT_ENV))
            write_attested_note(path, _fl_note)
    unproven = [] if bad else _source_forms_audit(meta, sources, path)
    if unproven:
        form, pos, vk, why = unproven[0]
        msg = ("%d source-form position(s) do not hold on the shipped schema; first %s at "
               "%s (%s: %r).  A form's position is a source only when every variant that "
               "renders the form marks it -- regenerate with `synth_rw.py sources`."
               % (len(unproven), form, pos, vk, why))
        if os.environ.get(NARROW_ESCAPE_ENV) == "1":
            _diagnostic_write("WARNING [sass_rw]: %s\n  Loading anyway ONLY because "
                              "%s=1.\n" % (msg, NARROW_ESCAPE_ENV))
        else:
            _resource_state().SOURCE_FORMS = NO_SOURCE_FORMS
            raise SystemExit("SYNTH-RW SOURCE-FORMS GUARD: %s  (Owner-audited escape: "
                             "%s=1, loud.)" % (msg, NARROW_ESCAPE_ENV))
    if bad:
        key, text, mr, mw = bad[0]
        msg = (
            "%d synth-probed signature(s) NARROW an authoritative analytic "
            "rule (dropped dependency units); e.g. %s on %r misses "
            "reads=%s writes=%s.  Probed tables must only ever ADD units "
            "where a rule is authoritative -- re-probe or extend "
            "LEARNED_SKIP." % (len(bad), key, text, sorted(mr), sorted(mw)))
        if os.environ.get(NARROW_ESCAPE_ENV) == "1":
            _diagnostic_write(
                "WARNING [sass_rw]: %s\n  Loading anyway ONLY because "
                "%s=1.\n" % (msg, NARROW_ESCAPE_ENV))
        else:
            _resource_state().SOURCE_FORMS = NO_SOURCE_FORMS
            raise SystemExit(
                "SYNTH-RW NARROWING GUARD: %s  (Owner-audited escape: "
                "%s=1, loud.)" % (msg, NARROW_ESCAPE_ENV))
    return bad, unproven, _fl_note


def load_synth(path, expect_arch=None):
    """Load a synth_rw artifact (schemas/<arch>/rw_synth.json.gz) as the synth tier, after the
    narrowing and source-form audits, which a fast-load hit or the trust table (_vouched) stands
    for; ``expect_arch`` refuses another arch's artifact. Its own build stamp is provenance only,
    so a classifier edit leaves the shipped artifacts as they are."""
    st = _resource_state()
    st.RW_GEN += 1
    st.SYNTH = {}  # fail closed: an error below leaves no stale tier
    st.SYNTH_BARRIERS = set()
    st.SOURCE_FORMS = NO_SOURCE_FORMS
    st.VK_KEYS = NO_SOURCE_FORMS
    st.VK_STATUS = NO_SOURCE_FORMS
    st._SRW_STORE = None
    st.SYNTH_SOURCE = None
    st._MMA_ORACLE = (None, {})
    _note_identity(path)
    with open(path, "rb") as f:
        blob = f.read()
    src_sig = (os.path.abspath(path), len(blob),
               hashlib.sha256(blob).hexdigest())
    # A fast-load hit skips derivation, never the meta checks.
    import artifact_io
    _fl_key = synth_fastload_key(src_sig[2])
    _fl = artifact_io.fastload_get("rw_synth", _fl_key)
    # the port may be used at all (_native_port): a replaced artifact reader or rule leaves the
    # load on main's Python path, as it leaves every call to Python
    lib = _native_port()
    if lib is not None and path.endswith(".gz") != blob.startswith(b"\x1f\x8b"):
        # plain bytes under a .gz path, or gzip bytes under another path: main's parse raises
        # (gzip.BadGzipFile, UnicodeDecodeError), and an image of the same bytes that a load under
        # the other kind of path built must not answer for it, so Python's path runs at once
        lib = None
    # main's pickle under this key (the fall-back below wrote it) is main's path, unchanged, and
    # told as the refusal that wrote it was, so each process's log says the tier is Python's
    if lib is not None and _fl is not None and "synth" in _fl:
        import native_lib
        native_lib.tell_python("libsassrw", "%s is parsed by Python (libsassrw did not take it, "
                               "so its fast-load entry is the Python tables)" % path,
                               "sass_rw's synth tier", "SASSRW_NATIVE")
    if lib is not None and not (_fl is not None and "synth" in _fl):
        import sassrw_native
        image = sassrw_native.cache_path(src_sig[2], lib.src_hash)
        if sassrw_native._utf8(image) is None:
            # XDG_CACHE_HOME or HOME holds bytes that are not UTF-8 (Python decodes them with
            # surrogateescape), so the image path has no name the library can take, and its
            # encode would raise where main loads the tier: main's Python path, told once
            import native_lib
            native_lib.tell_python("libsassrw", "%s is parsed by Python (its image path has no "
                                   "UTF-8 form)" % path, "sass_rw's synth tier", "SASSRW_NATIVE")
            lib = None
    if lib is not None and not (_fl is not None and "synth" in _fl):
        store, built = lib.open_srw(image, src_sig[2]), False
        if store is not None:
            _note_identity(image)
            artifact_io.image_cache_touch(image)
        else:
            store, why = lib.build_artifact(blob, path.endswith(".gz"))
            built = True
            if store is not None and sassrw_native.mode().startswith("shadow"):
                why = _image_differs(path, blob, store)
                if why is not None:
                    store = None
                    why = "shadow: the image differs from Python's parse: " + why
                    if sassrw_native.mode() == "shadow-strict":
                        raise AssertionError("sassrw " + why)
                    _diagnostic_write("WARNING [sassrw]: %s; Python's tables serve\n" % why)
            if store is None:
                import native_lib
                native_lib.tell_python("libsassrw", "%s is parsed by Python (%s)" % (path, why[:300]),
                                       "sass_rw's synth tier", "SASSRW_NATIVE")
        if store is not None:
            table = store.mma_table()
            if table is None:
                # an image whose MMA width table cannot be read is not used, so that a state with
                # a store always holds the image's memo: main's Python path, told once
                import native_lib
                native_lib.tell_python("libsassrw", "%s is parsed by Python (libsassrw gives no "
                                       "MMA width table for its image)" % path,
                                       "sass_rw's synth tier", "SASSRW_NATIVE")
                store = None
            else:
                store.mma_memo = _read_only_memo(table)
        if store is not None:
            del blob
            return _load_synth_image(st, lib, store, built, image, path, expect_arch, src_sig,
                                     _fl_key, _fl)
        # Rust does not take this artifact: main's path below with this key, whose fast-load put
        # of main's pickle sends the next load to main's path at once
        _fl = None

    if _fl is not None and ("sources" not in _fl or _fl.get("srw_audit")):
        _fl = None      # an entry without the source forms or native-only is derived again
    st.SYNTH_FASTLOAD = "hit" if _fl is not None else "built"
    if _fl is not None:
        meta = _fl["meta"]
        _synth_meta_checks(path, meta, expect_arch)
        write_attested_note(path, _fl.get("note"))
        st.SYNTH = _fl["synth"]
        st.SYNTH_BARRIERS = set(_fl["barriers"])
        st.SOURCE_FORMS = MappingProxyType(dict(_fl["sources"]))
        st.SYNTH_SOURCE = (st.SYNTH, src_sig, st.SOURCE_FORMS)
        return len(st.SYNTH)
    art = _synth_doc(path, blob)
    del blob
    meta = art.get("_meta", {}) if isinstance(art, dict) else {}
    _synth_meta_checks(path, meta, expect_arch)
    raw, barrier_keys, sources = _synth_parts(art)
    # the source forms are the operand model's, so both sides of the audit below read them
    st.SOURCE_FORMS = sources
    keys = _synth_keys(raw)
    bad, unproven, _fl_note = _audit_synth_load(path, meta, src_sig[2], keys, sources)
    if not bad and not unproven:
        # only clean loads are cached
        artifact_io.fastload_put("rw_synth", _fl_key, {
            "meta": meta, "synth": keys, "barriers": sorted(barrier_keys),
            "sources": dict(sources), "note": _fl_note})
    st.SYNTH = keys
    st.SYNTH_BARRIERS = barrier_keys
    st.SYNTH_SOURCE = (keys, src_sig, st.SOURCE_FORMS)
    return len(st.SYNTH)


def _synth_doc(path, blob):
    """An rw_synth artifact's document: ``blob`` gunzipped when ``path`` ends in .gz, as JSON."""
    if path.endswith(".gz"):
        import gzip
        return json.loads(gzip.decompress(blob).decode())
    return json.loads(blob.decode())


def _synth_parts(art):
    """(the specs table as the artifact holds it, the barrier keys, the source forms) of an
    rw_synth document."""
    raw = (art["specs"] if isinstance(art, dict) and "specs" in art
           else art["keys"] if isinstance(art, dict) and "keys" in art
           else art)
    barrier_keys = set(art.get("barrier_keys") or ()) \
        if isinstance(art, dict) else set()
    return raw, barrier_keys, source_forms_of(art)


def _synth_keys(raw):
    """The synth tier {key: {posset: [entry dict, ...]}} of an artifact's specs table, whose
    values are nested (rw_synth@3) or flat entry lists, an entry a dict or a five-element list."""

    def _expand(e):
        if isinstance(e, list):
            return {"op": e[0], "sub": e[1], "w_w": e[2], "w_r": e[3],
                    "n": e[4], "conf": 1.0}
        return e

    def _ps_of(specs):
        return ",".join(f"{s['op']}.{s['sub']}" for s in
                        sorted(specs, key=lambda s: (s["op"], s["sub"])))

    keys = {}
    for k, v in raw.items():
        if isinstance(v, dict):                      # rw_synth@3 nested
            keys[k] = {ps: [_expand(e) for e in entries]
                       for ps, entries in v.items()}
        else:                                        # flat: derive posset
            specs = [_expand(e) for e in v]
            keys[k] = {_ps_of(specs): specs}
    return keys


def _image_differs(path, blob, store):
    """None when the image ``store`` that libsassrw built from ``blob`` holds main's parse of it
    (load_synth's shadow check of a cold build, before anything is cached): the meta, every key's
    possets and entries, the barrier keys, the source forms and the MMA width table. Else the
    first difference; a parse Python refuses is one too."""
    import sassrw_native
    try:
        art = _synth_doc(path, blob)
        meta = art.get("_meta", {}) if isinstance(art, dict) else {}
        raw, barrier_keys, sources = _synth_parts(art)
        keys = _synth_keys(raw)
    except Exception as e:  # noqa: BLE001 -- Python refuses what Rust took
        return "Python's parse raises %s: %s" % (type(e).__name__, e)
    del art, raw
    if store.meta_dict() != meta:
        return "the meta is %r in the image, %r in Python" % (store.meta_dict(), meta)
    synth = sassrw_native.SrwSpecMap(store)
    if len(synth) != len(keys) or set(synth) != set(keys):
        return "the spec keys differ (%d in the image, %d in Python)" % (len(synth), len(keys))
    for k, by_ps in keys.items():
        got = synth.get(k)
        if got != by_ps:
            return "key %r is %r in the image, %r in Python" % (k, got, by_ps)
    if set(sassrw_native.SrwBarriersSet(store)) != barrier_keys:
        return "the barrier keys differ"
    forms = dict(sassrw_native.SrwSourceFormsMap(store)) if store.n_forms else {}
    if forms != dict(sources):
        return "the source forms differ"
    table = store.mma_table()
    if table is not None:
        state = SimpleNamespace(SYNTH=keys, _MMA_ORACLE=(None, {}))
        try:
            sass_rw_rules._mma_oracle_widths("", "", state)
        except Exception as e:  # noqa: BLE001 -- Python refuses what Rust took
            return "Python's MMA width table raises %s: %s" % (type(e).__name__, e)
        if table != state._MMA_ORACLE[1]:
            return "the MMA width table differs"
    return None


def _load_synth_image(st, lib, store, built, image, path, expect_arch, src_sig, key, entry):
    """load_synth's native tier from the image ``store`` (mapped from ``image``, or ``built`` in
    memory from the artifact): its meta's checks, the audits unless the fast-load ``entry`` is an
    audit entry bound to this image (its digest and meta), then, for a clean tier, a built image
    persisted, mapped again and named by a new bound audit entry, and last the proxies installed
    once. The tier's key count."""
    import artifact_io
    import sassrw_native
    meta = store.meta_dict()     # the image's meta, which is the one these checks pass on
    _synth_meta_checks(path, meta, expect_arch)
    digest = "%016x" % store.image_id()[1]
    # an entry of another shape (no "sources", as main derives such an entry again) or of another
    # image is no verdict on this one
    clean = (entry is not None and entry.get("srw_audit") and "sources" in entry
             and entry.get("image") == digest and entry.get("meta") == meta)
    st.SYNTH_FASTLOAD = "hit" if clean else "built"
    if clean:
        write_attested_note(path, entry.get("note"))
    else:
        forms = sassrw_native.SrwSourceFormsMap(store) if store.n_forms else NO_SOURCE_FORMS
        # the source forms are the operand model's, so both sides of the audit read them
        st.SOURCE_FORMS = forms
        try:
            bad, unproven, note = _audit_synth_load(
                path, meta, src_sig[2], sassrw_native.SrwSpecMap(store), forms)
        finally:
            st.SOURCE_FORMS = NO_SOURCE_FORMS     # installed below, with the rest of the tier
        clean = not bad and not unproven
        if clean:
            entry = {"meta": meta, "sources": True, "srw_audit": True, "note": note,
                     "image": digest}
            artifact_io.fastload_put("rw_synth", key, entry)
    if clean and built and store.persist_atomic(image):
        artifact_io.image_cache_sweep(os.path.dirname(image))
        mapped = lib.open_srw(image, src_sig[2])
        if mapped is not None:
            mapped.mma_memo = store.mma_memo      # the same bytes, so the same table, built once
            store = mapped
    synth = sassrw_native.SrwSpecMap(store)
    barriers = sassrw_native.SrwBarriersSet(store)
    forms = sassrw_native.SrwSourceFormsMap(store) if store.n_forms else NO_SOURCE_FORMS
    vk_keys, vk_status = sassrw_native.SrwVkKeysMap(store), sassrw_native.SrwVkStatusMap(store)
    st._SRW_STORE = store
    st.SYNTH = synth
    st.SYNTH_BARRIERS = barriers
    st.SOURCE_FORMS = forms
    st.VK_KEYS = vk_keys
    st.VK_STATUS = vk_status
    st.SYNTH_SOURCE = (synth, src_sig, forms)
    # sass_rw_rules._mma_oracle_widths' memo from the image, so a row Python answers never walks
    # every key of the proxy to build it. It is store.mma_memo itself, which load_synth made
    # read-only (_read_only_memo), and the port answers only while this is the memo (or none is)
    st._MMA_ORACLE = (synth, store.mma_memo)
    return len(synth)


def _read_only_memo(table):
    """The image's MMA width table (store.mma_table()) as the memo load_synth installs, read-only
    all the way down: a MappingProxyType over a dict whose values are MappingProxyTypes over dicts
    of (w_w, w_r) tuples. An edit of the memo in place then raises TypeError at the edit, where on
    main it changes Python's answers, and a replaced memo turns the port off
    (_native_store_for_state), so Python and the library always read the same widths.
    sass_rw_rules._mma_oracle_widths only reads a memo whose table is the live SYNTH, and builds a
    new dict for any other, so it never writes into this one."""
    return MappingProxyType({key: MappingProxyType(dict(row)) for key, row in table.items()})


#: How the last load_synth got its tier: "hit" (fast-load cache) or "built"
SYNTH_FASTLOAD = None


def _guess(rw, text, opc, allow_guess):
    """Tier ``guess``: raise GuessedRWError unless ``allow_guess`` (None reads
    SASS_RW_ALLOW_GUESS; D21)."""
    rw.tier = "guess"
    if allow_guess is None:
        allow_guess = guess_allowed()
    if not allow_guess:
        raise GuessedRWError([(0, opc, text)])
    return rw


def _classify_py(text, allow_guess=None, prefer_rule=True):
    """Pure-Python reference implementation of classify()."""
    rw = RW()
    guard, opc, root, mods, ops = parse_inst(text)
    rw.reads.update(guard)
    if not opc:
        rw.tier = "none"
        return rw

    # Table keys omit immediates, and an LDG.256 mask decides the dest shape.
    if RULES.get(root) is _loadg and _load256_mask(mods, ops) is not None:
        _loadg(mods, ops, rw)
        rw.tier = "rule"
        _apply_source_forms(rw, root, ops, guard)
        return rw

    # The synth tier may augment rule roots (skipping it brings back the
    # high-half underclaims it found); bank movers keep their analytic banks.
    synth_overlay = bool(_resource_state().SYNTH) and root in _SYNTH_OVERLAY
    if synth_overlay:
        rule = RULES.get(root)
        if rule is not None:
            rule(mods, ops, rw)
    can_synth = bool(_resource_state().SYNTH) and not (prefer_rule and _synth_skipped(root, mods))
    can_learned = bool(_resource_state().LEARNED) and root not in LEARNED_SKIP
    if can_synth or can_learned or _resource_state().SYNTH_BARRIERS:
        all_toks = operand_reg_tokens(ops)
        key = rw_key(opc, ops, len(all_toks))
        if key in _resource_state().SYNTH_BARRIERS:
            rw.barrier = True
        spec = None
        spec_is_synth = False
        if can_synth:
            sv = _resource_state().SYNTH.get(key)
            if sv is not None:
                posset = ",".join(f"{i}.{j}" for i, j in sorted(
                    {(t[0], t[1]) for t in all_toks}))
                spec = sv.get(posset)
                spec_is_synth = spec is not None
        if spec is None and can_learned:
            spec = _resource_state().LEARNED.get(key)
        if spec is not None:
            toks = {(t[0], t[1]): t for t in all_toks}
            # RZ/PT at different positions collide into one key with shifted
            # indices: a mismatch trusts the rule, or on a rule-less root fails
            # closed and is censused.
            spec_keys = {(e["op"], e["sub"]) for e in spec}
            if root in RULES:
                if spec_keys != set(toks):
                    spec = None
            elif not spec_keys <= set(toks):
                _resource_state().LEARNED_MISALIGNED[key] += 1
                _unknown_default(ops, rw)
                return _guess(rw, text, opc, allow_guess)
        if spec is not None:
            # A `.64` suffix makes the token a pair, but the key cannot see it:
            # REDAS.ADD|MR|3 read only R8 of `[R8.64+UR4+0x4]`.
            pair_toks = {(i, j) for i, op in enumerate(ops)
                         for j, m in enumerate(REG_RE.finditer(op))
                         if m.group(3) and m.group(2) not in ("Z", "T")}
            covered = set()
            for e in spec:
                t = toks.get((e["op"], e["sub"]))
                if t is None:
                    continue
                if not e["w_w"] and not e["w_r"]:
                    # zero width is a truncated column, not evidence: leave
                    # the token uncovered (fail closed) and census it
                    _resource_state().LEARNED_MISALIGNED[key] += 1
                    continue
                covered.add((e["op"], e["sub"]))
                _i, _j, kind, base, _ctx = t
                cap = 1 if kind in ("P", "UP") else (
                    # learned desc spans may be allocation overfit (cap 2); a
                    # synth span is oracle truth (HGMMA gdesc claims four)
                    256 if spec_is_synth else 2 if _ctx == "desc" else 256)
                w_w, w_r = e["w_w"], e["w_r"]
                if (e["op"], e["sub"]) in pair_toks and kind in ("R", "UR"):
                    w_w = max(w_w, 2) if w_w else 0
                    w_r = max(w_r, 2) if w_r else 0
                if (root in _CBANK_INDEX_ROOTS and kind == "UR" and e["sub"] == 0
                        and _CBANK_INDEX_RE.match(ops[e["op"]])):
                    w_r = min(w_r, 1)  # _CBANK_INDEX_ROOTS
                if w_w:
                    rw.writes.update(_reg(kind, str(base), min(w_w, cap)))
                if w_r:
                    rw.reads.update(_reg(kind, str(base), min(w_r, cap)))
            uncov = [t for (i, j), t in toks.items()
                     if (i, j) not in covered]
            if uncov:
                # Uncovered tokens get _unknown_default's claims (the leading
                # run both sides, the rest reads), so a real dest keeps its edge.
                rw.unknown = True
                rw.guessed = True
                lead = 0
                while lead < len(ops) and (
                        _is_reg_tok(ops[lead]) or _is_pred_tok(ops[lead])):
                    lead += 1
                for i in sorted({t[0] for t in uncov}):
                    # the whole operand keeps `.64` pairs and desc widths
                    units = regs_in(ops[i], width=UNKNOWN_DEP_WIDTH,
                                    ur_width=UNKNOWN_DEP_WIDTH)
                    rw.reads.update(units)
                    if i < lead:
                        rw.writes.update(units)
            if root in ("CALL", "RET"):
                rw.barrier = True
            if spec_is_synth and root in _MMA_REG_ROOTS | _MMA_SHAPE_ROOTS:
                # a probed rendering's span can be cut short (D134); the
                # oracle max over the opcode's renderings is the floor
                _mma_oracle_floor(opc, ops, rw)
            if root in _UNKNOWN_STICKY_ROOTS:
                # specs never clear the family fence (D1)
                rw.unknown = True
            if rw.guessed:
                return _guess(rw, text, opc, allow_guess)
            rw.tier = "synth" if spec_is_synth else "learned"
            _apply_source_forms(rw, root, ops, guard)
            return rw

    rule = RULES.get(root)
    if rule is None:
        # No rule and no tier: a guess, refused unless opted in.
        _unknown_default(ops, rw)
        return _guess(rw, text, opc, allow_guess)

    rule(mods, ops, rw)
    # a rule's fail-closed branch is the same guess
    if rw.guessed:
        return _guess(rw, text, opc, allow_guess)
    rw.tier = "rule"
    _apply_source_forms(rw, root, ops, guard)
    return rw


def _rw_tuple(rw):
    return (frozenset(rw.reads), frozenset(rw.writes),
            bool(rw.unknown), bool(rw.barrier), rw.tier, bool(rw.guessed))


def classify(text, allow_guess=None, prefer_rule=True):
    """SASS text (no trailing ';') -> RW sets. A guessed row raises
    GuessedRWError unless ``allow_guess`` is True or, when None,
    SASS_RW_ALLOW_GUESS=1. Whichever tier answers, the operand model's source
    forms then apply (_apply_source_forms). ``prefer_rule=False`` lets the
    synth tier answer SYNTH_SKIP's roots as well, for the row audit
    (rowrw_audit.py), which compares the rule with what the tables say.
    The Rust port answers when it may (_native_state), and _classify_py, the
    reference, answers every row it hands over (sassrw_native.classify)."""
    on = _native_state()
    if on is None:
        return _classify_py(text, allow_guess=allow_guess, prefer_rule=prefer_rule)
    native, lib, st, store = on
    m = native.mode()
    got, why = native.classify(lib, store, text, prefer_rule, bool(st.LEARNED))
    native.STATS.note(m, "classify", why)
    if got is None:
        # Python answers, and counts a misaligned spec in LEARNED_MISALIGNED as it always has
        return _classify_py(text, allow_guess=allow_guess, prefer_rule=prefer_rule)
    tier, reads, writes, unknown, barrier, guessed = got
    rw_nat = RW(reads=reads, writes=writes, unknown=unknown,
                barrier=barrier, tier=tier, guessed=guessed)
    if m.startswith("shadow"):
        nat = _rw_tuple(rw_nat)
        if tier == "guess" and not (guess_allowed() if allow_guess is None else allow_guess):
            nat = "GuessedRWError"
        try:
            rw_py = _classify_py(text, allow_guess=allow_guess, prefer_rule=prefer_rule)
        except GuessedRWError:
            if nat != "GuessedRWError":
                _shadow_differs(m, "classify", text, nat, "GuessedRWError")
            raise
        if nat != _rw_tuple(rw_py):
            _shadow_differs(m, "classify", text, nat, _rw_tuple(rw_py))
        return rw_py
    if tier == "guess":
        # Python's census, warning and error for a guessed row
        _guess(rw_nat, text, parse_inst(text)[1], allow_guess)
    return rw_nat


# Families whose scheduling facts live outside the RW sets: control flow (a
# branch target shapes the CFG), scoreboard and sync ops, and the mask-selected
# predicate movers this classifier under-claims. An edit of one is never neutral.
SCHED_NEUTRAL_DENY_RE = re.compile(
    r"^(BRA|BRXU?|BSSY|BSYNC|BREAK|CALL|RET|JMP|JMXU?|EXIT|KILL|NANOSLEEP|YIELD"
    r"|WARPSYNC|BAR|DEPBAR|MEMBAR|ERRBAR|CCTL|P2R|R2P|VOTE|MATCH|ELECT)\b")


def _sched_head(s):
    """(guard, mnemonic-token-with-modifiers) of one SASS text line."""
    t = s.strip()
    guard = ""
    if t.startswith("@"):
        guard, _, t = t.partition(" ")
        t = t.strip()
    return guard, (t.split(None, 1)[0] if t else "")


# Only the displacement in the second bracket is a value. The constant bank
# and any register index participate in the address and keep their spelling.
_CONST_OFFSET = re.compile(
    r"(c\[0x[0-9a-fA-F]+\]|cx\[UR[0-9]+\])"
    r"\[(?:(R[0-9]+)(?:[+-]0x[0-9a-fA-F]+)?|0x[0-9a-fA-F]+)\]")


def _same_sched_operands(before, after):
    """Preserve every operand occurrence except a value in a known source slot."""
    _, opcode, root, _, old = parse_inst(before)
    new = parse_inst(after)[4]
    if old == new:
        return True
    if len(old) != len(new):
        return False
    if root == "LDC" and len(old) == 2 and old[0] == new[0]:
        a, b = _CONST_OFFSET.fullmatch(old[1]), _CONST_OFFSET.fullmatch(new[1])
        return a is not None and b is not None and a.groups() == b.groups()
    if opcode in ("MOV", "UMOV") and len(old) == 2:
        data = (1,)
    elif opcode == "FFMA" and len(old) == 4:
        data = (1, 2, 3)
    elif opcode in ("IADD3", "UIADD3") and 4 <= len(old) <= 6 and all(
            _is_pred_tok(op) for op in old[1:-3]):
        data = range(len(old) - 3, len(old))
    elif root in ("ISETP", "UISETP", "FSETP") and len(old) == 5 and all(
            _is_pred_tok(old[i]) for i in (0, 1, 4)):
        data = (2, 3)
    else:
        return False
    # Compare the complete spelling in every other slot. This preserves guard
    # aliases, implicit wide units, source modifiers, sentinels and partial writes.
    for i, (a, b) in enumerate(zip(old, new)):
        if a == b:
            continue
        if i not in data or not (_r._VA_IMM_RE.fullmatch(a) and _r._VA_IMM_RE.fullmatch(b)):
            return False
        if operand_shape((a, b)) != "II":
            return False
    return True


def schedule_neutral(old_sass, new_sass):
    """Whether an edit may copy the compiler's control word without a refill.
    Guard, mnemonic, register footprint and operand positions must agree. Only
    literal data values in recognized forms can change. No bundle is required."""
    go, mo = _sched_head(old_sass)
    gn, mn = _sched_head(new_sass)
    if go != gn:
        return False, "guard changed (%r -> %r)" % (go, gn)
    if mo != mn:
        return False, "mnemonic changed (%r -> %r)" % (mo, mn)
    if SCHED_NEUTRAL_DENY_RE.match(mo):
        return False, "opcode family %r schedules outside the RW sets" % mo
    if "reuse" in old_sass or "reuse" in new_sass:
        return False, ".reuse flags present (erased by the classifier)"
    try:
        ro, rn = classify(old_sass), classify(new_sass)
    except Exception as e:
        return False, "sass_rw.classify failed (%s)" % e
    if ro.unknown or rn.unknown or ro.guessed or rn.guessed:
        return False, "operands not fully classified (unknown or guessed)"
    if ro.reads != rn.reads or ro.writes != rn.writes:
        return False, ("register footprint changed (reads %s -> %s, "
                       "writes %s -> %s)" % (sorted(ro.reads),
                                             sorted(rn.reads),
                                             sorted(ro.writes),
                                             sorted(rn.writes)))
    if not _same_sched_operands(old_sass, new_sass):
        return False, "operand position or scheduling-sensitive operand changed"
    return True, "same guard, mnemonic, register footprint and scheduling operands"


def operand_roles(text, rw=None, all_srcs=None):
    """sass_rw_roles.operand_roles with this module's classify: ``(dests,
    srcs)``, each register's operand position in one instruction. The Rust
    port answers when it may (_native_state), and Python every call it hands
    over. Without ``rw`` the row is classified first, through the port, so a row
    whose classify Python must answer (a learned row, a misaligned spec Python
    counts) and a guess SASS_RW_ALLOW_GUESS does not allow go to Python whole,
    as classify(text) would send them. On the native path the dicts iterate in
    register-id order, where Python's are in insertion order; the keys and
    values are equal."""
    on = _native_state()
    if on is None:
        return sass_rw_roles.operand_roles(text, classify, sass_rw_rules, rw, all_srcs)
    native, lib, st, store = on
    m = native.mode()
    allow = guess_allowed()
    got = None
    if rw is None:
        row, why = native.classify(lib, store, text, True, bool(st.LEARNED))
        if row is not None and row[0] == "guess" and not allow:
            why = "guess: a guessed row, which classify raises"
        reads, writes = (row[1], row[2]) if why is None else (None, None)
    else:
        reads, writes, why = rw.reads, rw.writes, None
    if why is None:
        got, why = native.operand_roles(lib, store, text, reads, writes, all_srcs is not None,
                                        allow, bool(st.LEARNED))
    native.STATS.note(m, "operand_roles", why)
    if got is None:
        return sass_rw_roles.operand_roles(text, classify, sass_rw_rules, rw, all_srcs)
    dests, srcs, every = got
    if m.startswith("shadow"):
        py_all = {} if all_srcs is not None else None
        try:
            py = sass_rw_roles.operand_roles(text, _classify_py, sass_rw_rules, rw, py_all)
        except GuessedRWError:
            _shadow_differs(m, "operand_roles", text, (dests, srcs), "GuessedRWError")
            raise
        if (dests, srcs) != py or (all_srcs is not None and every != py_all):
            _shadow_differs(m, "operand_roles", text, (dests, srcs, every), py + (py_all,))
        dests, srcs, every = py[0], py[1], py_all
    if all_srcs is not None:
        all_srcs.update(every)
    return dests, srcs


# Classifier ownership: Scheduler and row_rw activate an admitted owner per
# call; standalone tools keep the module-level tables.
from contextlib import contextmanager
from contextvars import ContextVar
from types import SimpleNamespace

RW_RESOURCE = ContextVar("sass_rw_resource", default=None)


def _resource_state():
    owner = RW_RESOURCE.get()
    return owner if owner is not None else _DEFAULT_NAMESPACE


class RWResources:
    """Arch-bound learned/oracle tiers and their classifier scratch state."""

    def __init__(self, arch, learned, synth=None):
        self._rowrw_arch = arch
        self._rowrw_rules_sha256 = _LOADED_RULES_SHA256
        self._state = SimpleNamespace(
            _identity_token=object(),
            LEARNED={}, SYNTH={}, SYNTH_BARRIERS=set(), SOURCE_FORMS=NO_SOURCE_FORMS,
            VK_KEYS=NO_SOURCE_FORMS, VK_STATUS=NO_SOURCE_FORMS, _SRW_STORE=None,
            _LEARNED_SOURCE=None, SYNTH_SOURCE=None, RW_GEN=0,
            _RW_TABLES=(None, None, None, None), _MMA_ORACLE=(None, {}),
            _TIER_MEMO={}, _TIER_GEN=[-1], _GUESS_WARNED=set(),
            LEARNED_MISALIGNED=collections.Counter(), SYNTH_FASTLOAD=None,
            _SCHEMA_STALE_WARNED=set())
        with self.activate():
            load_learned(learned)
            if synth:
                load_synth(synth, expect_arch=arch)
            self.identity = (arch, learned_source(), synth_source(),
                             self._rowrw_rules_sha256)

    @contextmanager
    def activate(self):
        token = RW_RESOURCE.set(self._state)
        try:
            yield self
        finally:
            RW_RESOURCE.reset(token)

    def classify(self, text, **kwargs):
        with self.activate():
            return classify(text, **kwargs)

    def learned_source(self):
        with self.activate():
            return learned_source()

    def synth_source(self):
        with self.activate():
            return synth_source()

    def __getattr__(self, name):
        # rowrw reads an owner's tables (SYNTH, LEARNED, SYNTH_SOURCE, ...) as attributes, as it
        # reads the fleet evidence file's stand-in (rowrw._Tables)
        state = self.__dict__.get("_state")
        if state is not None and hasattr(state, name):
            return getattr(state, name)
        raise AttributeError(name)


class _Namespace:
    """This module's own tables as a state, read and written by name as an owner's are (a load
    by path that is not in sys.modules has only its globals)."""

    def __init__(self, namespace):
        object.__setattr__(self, "namespace", namespace)

    def __getattr__(self, name):
        try:
            return self.namespace[name]
        except KeyError:
            raise AttributeError(name) from None

    def __setattr__(self, name, value):
        self.namespace[name] = value


_DEFAULT_NAMESPACE = _Namespace(globals())
_ADMITTED_RESOURCES = {}


def _read_stamped_bytes(source, stamp):
    """Whether a tier's load parsed the bytes ``stamp`` names. The loader records (abspath,
    size, sha256) of the bytes it parsed, and the stamp is artifact_io.physical_stamp's (path,
    physical path, size, blake2b), taken before the load. One read of the stamp's file gives
    both digests: its blake2b must be the stamp's, so these are the stamp's bytes, and its
    sha256 must be the load's, so they are the bytes the load parsed. Checking only the size
    and that the file still carries the stamp would admit a table of the same size swapped in
    for the load and swapped back before this check."""
    if source is None or stamp is None or stamp[1] is None or stamp[3] is None:
        return False
    blake, sha, size = hashlib.blake2b(), hashlib.sha256(), 0
    try:
        with open(stamp[1], "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                blake.update(chunk)
                sha.update(chunk)
                size += len(chunk)
    except OSError:
        return False
    return (size == stamp[2] == source[1] and blake.hexdigest() == stamp[3]
            and sha.hexdigest() == source[2])


def resources_for(arch, learned, synth=None):
    """An owner for ``arch``'s tiers. The classifier's code on disk must be the
    code this process imported, or ClassifierChangedError asks for a restart."""
    if sources_sha256() != _LOADED_RULES_SHA256:
        raise ClassifierChangedError(
            "restart this process: the classifier's code on disk (%s) is not the code it "
            "imported, so a classifier loaded now would not be the one its rules sha names"
            % ", ".join(sources()))
    import artifact_io
    schema = os.path.join(schemas_root(), canon_arch(arch), "schema.json")
    learned_stamp = artifact_io.physical_stamp(learned)
    synth_stamp = artifact_io.physical_stamp(synth) if synth else None
    schema_stamp = (artifact_io.physical_stamp(schema)
                    if synth and os.path.isfile(schema) else None)
    key = (arch, learned_stamp, synth_stamp, schema_stamp, artifact_io.env_knobs())
    admitted = _ADMITTED_RESOURCES.get(key)
    if admitted is None:
        admitted = RWResources(arch, learned, synth)
        # Never publish a load under a key for different bytes.
        identity = admitted.identity
        if (_read_stamped_bytes(identity[1], learned_stamp)
                and (not synth or _read_stamped_bytes(identity[2], synth_stamp))):
            # One admission per arch: each holds a full copy of the tables (about 230 MiB on
            # sm_120a), and a regenerated table or a new bundle leaves the old bytes' admission
            # unreachable, so a long-lived serve would grow with each one.
            for old in [k for k in list(_ADMITTED_RESOURCES) if k[0] == arch]:
                _ADMITTED_RESOURCES.pop(old, None)
            _ADMITTED_RESOURCES[key] = admitted
    owner = object.__new__(RWResources)
    owner.__dict__.update(admitted.__dict__)
    values = vars(admitted._state).copy()
    values.update(
        _identity_token=object(),
        _TIER_MEMO={}, _TIER_GEN=[-1], _GUESS_WARNED=set(),
        LEARNED_MISALIGNED=collections.Counter(), _SCHEMA_STALE_WARNED=set())
    # An image's MMA width table (load_synth) stays shared: it is keyed by the SYNTH proxy the
    # owner shares and is read-only (_read_only_memo), so it is replaced, never changed in place,
    # and the owner's state stays eligible for the port; no owner walks every key of the
    # proxy to build it again. Python tables start their memo afresh, as they always have.
    if values.get("_SRW_STORE") is None:
        values["_MMA_ORACLE"] = (None, {})
    owner._state = SimpleNamespace(**values)
    return owner


# The Python the Rust port copies, as this import bound it: every name of this module and of its two
# parts. sassrw_native.watch compares the live names with these, so the port answers only while
# they are unchanged. None for a copy loaded by path under another name, which runs Python.
_ME = sys.modules.get(__name__)
_IMPORTED = ({m: dict(vars(m)) for m in (_ME, sass_rw_rules, sass_rw_roles)}
             if __name__ == "sass_rw" and _ME is not None and vars(_ME) is globals() else None)
# A reload (importlib.reload) runs this body again into the same module dict, which the watch never
# sees, and the library cached for the old code would keep answering: so the next call verifies the
# library again against the Python imported now.
if _IMPORTED is not None and "sassrw_native" in sys.modules:
    sys.modules["sassrw_native"].forget()


# SASS_RW_SYNTH=PATH loads that synth tier at import. There is no "auto":
# classify() is arch-blind, only the caller knows which artifact applies.
if os.environ.get(SYNTH_ENV) not in (None, "", "0"):
    _autoload_token = RW_RESOURCE.set(None)
    try:
        load_synth(os.environ[SYNTH_ENV])
    finally:
        RW_RESOURCE.reset(_autoload_token)


if __name__ == "__main__":
    import sys

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        rw = classify(line, allow_guess=True)   # a CLI that prints the sets and says "unknown"
        print(f"{line}\n  R: {sorted(rw.reads)}\n  W: {sorted(rw.writes)}"
              f"{'  (unknown opcode)' if rw.unknown else ''}")
