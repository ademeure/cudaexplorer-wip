"""ptxas's word for an inserted global-memory row on sm_80/86/87/89 (a recipe
``insert`` op's ``ptxas_desc``, studio/kernelbox/docs/SASS_EDITING.md).

On those arches every global-memory op reads a uniform register pair as its
memory descriptor, and only its 128-bit word names it: nvdisasm prints
``STG.E [R2.64], R4`` whatever pair the word reads (regflow
``program.hidden_desc_urs``). The text that names the pair,
``STG.E desc[UR4][R2.64], R4``, assembles with bit 101 set: the form nvcc
uses for an op that names its descriptor (an ``L2::cache_hint`` op names its
createpolicy pair that way). ptxas's own word for an ordinary op keeps the
pair in the same field with bit 101 clear, and no text spells that word.

``ptxas_word`` builds it from the assembler's word for the ``desc[URk]``
text: regflow's ``program.hidden_desc_word`` clears bit 101 and refuses a
word whose field does not decode to ``k``'s pair. Only the roots whose
``desc[URk]`` word with bit 101 cleared equals ptxas's word outside the
control field are taken (``PROVEN_ROOTS``: LDG, STG, ATOMG and LDGSTS, a
probe on both arches, sass-isa tests/test_hidden_desc_helpers.py).
Any other root refuses by name: the word would be a guess.

The caller (recipe.py) checks the result the third way: nvdisasm itself
(``nvdisasm_texts``) must print the word as the row's text without
``desc[URk]`` (``plain``).
"""
from __future__ import annotations

import collections
import contextlib
import contextvars
import re
from typing import Any, Optional

__all__ = ["PROVEN_ROOTS", "HIDDEN_ARCHES", "NAMED_ARCHES", "plain", "check", "ptxas_word", "desc_base",
           "nvdisasm_texts", "name_pairs", "hides_reads", "kernel_pair", "edited_kernel", "kernel_pair_word",
           "kernel_pair_word_needed", "unloaded_reads", "new_unloaded_reads", "unloaded_reads_gate",
           "descriptor_pairs"]

#: The roots whose ``desc[URk]`` word with bit 101 cleared is ptxas's word
#: (kernelscope inline_sass ``hidden_desc.ENCODABLE_ROOTS`` holds the same
#: four). CAS has no descriptor field; LD, ST, ATOM and RED have no
#: ``desc[UR]`` form in the sm_8x schemas; REDG does not exist there.
PROVEN_ROOTS = frozenset({"LDG", "STG", "ATOMG", "LDGSTS"})

#: The arches whose global-memory words read a descriptor pair their text never prints (analyze_deps'
#: _HIDDEN_DESC_BASES, matched here so other arches never load sass-isa).
HIDDEN_ARCHES = ("sm_80", "sm_86", "sm_87", "sm_89")
#: The ones whose scheduler texts name that pair. sm_80 joined once the original report's re-mine with the pairs named
#: found every named pair's pinned floor at or above the mined value, so its tables are safe there.
#: sm_86 and sm_87 have no scheduler tables, so their texts stay plain (hides_reads).
NAMED_ARCHES = ("sm_80", "sm_89")

_DESC_UR = re.compile(r"(?<![\w.])desc\[UR(\d+)\]")
_DESC_ANY = re.compile(r"(?<![\w.])desc\[[^\]]*\]")
_GUARD = re.compile(r"^\s*@!?U?P(?:\d|T)\s+")
# an address operand's opening bracket (not a constant bank's second one)
_ADDRESS = re.compile(r"(?<![\w.\]])\[")
# a global address whose register is a `.64` pair, with no uniform-register offset (which sits in the
# descriptor's field, `[R2.64+UR6]`): the address a `desc[URk]` form takes
_WIDE_ADDRESS = re.compile(r"\[R\d+\.64(?![\w.])(?![^\]]*\+\s*UR[\dZ])")


def _root(sass: str) -> str:
    body = _GUARD.sub("", sass.strip())
    return body.split(None, 1)[0].split(".", 1)[0] if body else ""


def plain(sass: str) -> str:
    """``sass`` without its ``desc[...]``: what nvdisasm prints for ptxas's
    word of the row on these arches."""
    return _DESC_ANY.sub("", sass)


def desc_base(sass: str) -> Optional[int]:
    """The k of the row's one ``desc[URk]``; None when it names none, or
    more than one descriptor."""
    named = _DESC_UR.findall(sass)
    if len(named) != 1 or len(_DESC_ANY.findall(sass)) != 1:
        return None
    return int(named[0])


def _program() -> Any:
    """regflow's ``program`` module, from the stall dir the scheduler of
    record is loaded from (``sched.stall_dir``). No cache of its own: the
    import is ``sys.modules``' (the session lint forbids module state)."""
    from kerneltools.sassedit import sched as _sched
    if not _sched.stall_on_path():
        raise ValueError(
            "ptxas_desc_unavailable: no sass-isa tools/stall resolves (set "
            "SASS_ISA_STALL), so regflow's hidden_desc_word cannot build ptxas's "
            "word; refusing rather than ship the desc[UR] form")
    import regflow
    if not hasattr(regflow, "hidden_desc_word"):
        raise ValueError(
            "ptxas_desc_unavailable: the regflow loaded predates "
            "program.hidden_desc_word: update sass-isa")
    return regflow


def is_hidden_desc_arch(arch: Optional[str]) -> bool:
    return bool(arch) and arch.rstrip("a") in HIDDEN_ARCHES


def hides_reads(arch: Optional[str]) -> bool:
    """Whether the scheduler's texts on ``arch`` leave its hidden descriptor reads unnamed (sm_86 and sm_87,
    which have no scheduler tables), so its junctions keep the fill's stall (sched.junction_need)."""
    base = arch.rstrip("a") if arch else ""
    return base in HIDDEN_ARCHES and base not in NAMED_ARCHES


#: The roots whose text without ``desc[...]`` the engine assembles with 0 in the hidden descriptor field,
#: which names UR0:UR1. LDG, LD, STG, ST, RED and LDGSTS get 63 there (URZ, no pair).
ENGINE_PAIR_ROOTS = frozenset({"ATOM", "ATOMG"})
_UR_TOKEN = re.compile(r"(?<![\w.])UR(\d+)\b")
#: the row that loads a kernel's memory descriptor on these arches
_DESC_LOAD = re.compile(r"^ULDC\.64\s+UR(\d+)\s*,\s*c\[0x0\]\[0x118\]$")
_MASK64 = (1 << 64) - 1


def _regflow_program() -> Optional[Any]:
    """regflow's program module with ``hidden_desc_urs``, or None without a sass-isa tools/stall."""
    from kerneltools.sassedit import sched as _sched
    if not _sched.stall_on_path():
        return None
    import regflow
    return regflow if hasattr(regflow, "hidden_desc_urs") else None


def _code(text: str) -> str:
    """A row's text without its comments (`//`, `/* */`) and its `;`: a JSONL row may carry a comment."""
    return re.sub(r"/\*.*?\*/", " ", str(text).split("//", 1)[0]).strip().rstrip(";").strip()


def _hidden_read(program: Any, code: str, word: Optional[int], arch: str) -> Optional[int]:
    """The k of the pair URk:URk+1 that the row's word reads as its memory descriptor and its text does not
    name, or None. A row whose text names a descriptor (``desc[...]``) reads what it says, and a field
    holding a UR the text names is an address offset like `[R2.64+UR4]`, not a descriptor."""
    if word is None or _DESC_ANY.search(code):
        return None
    urs = program.hidden_desc_urs(arch, _root(code), (int(word) & _MASK64, int(word) >> 64))
    if not urs or set(urs) & {int(n) for n in _UR_TOKEN.findall(code)}:
        return None
    return urs[0]


#: rows that may move control elsewhere (a CALL and a RET too; a BSYNC resumes at its BSSY's target in the
#: repo's flow model, ldgsts_guard): one above the descriptor load could let a path reach a row below it
#: without running the load
_JUMP_ROOTS = frozenset({"BRA", "BRX", "BRXU", "JMP", "JMX", "JMXU", "RET", "RTT", "CALL", "BSYNC", "BREAK",
                         "BPT"})


def kernel_pair(texts: list[str], words: list[Optional[int]], arch: str) -> tuple[Optional[int], str]:
    """(k, "") when every row below the kernel's descriptor load reads its descriptor from URk:URk+1 on every
    path, else (None, why).

    That holds when every global-memory row whose word names a pair names k's (a field holding a UR the
    row's own text names, an address offset like `[R2.64+UR4]`, does not count), a
    ``ULDC.64 URk, c[0x0][0x118]`` loads it, no row above the first such load branches, calls or returns, and
    no row below it writes URk or URk+1 but another such load. Then any path that enters the rows above the
    load, from the entry or from a jump below, runs straight down through the load (or exits), so a path to a
    row below the load runs the load after its last visit above, and nothing below, a subroutine laid out
    there included, changes the pair. ptxas may use the pair for something else above the load. A kernel
    that calls a subroutine above the load, which ptxas lays out below the body (one may hold
    the load itself), or that reloads the descriptor into other pairs, names none."""
    program = _regflow_program()
    if program is None:
        return None, "no sass-isa tools/stall with regflow's hidden_desc_urs resolves (set SASS_ISA_STALL)"
    named, loads = set(), set()
    codes = [_code(t) for t in texts]
    for code, word in zip(codes, words):
        load = _DESC_LOAD.match(code)
        if load is not None:
            loads.add(int(load.group(1)))
            continue
        k = _hidden_read(program, code, word, arch)     # a text-only row: its load and writes still count
        if k is not None:
            named.add(k)
    if len(named) > 1:
        return None, "its rows read the descriptor from several pairs (%s)" % ", ".join(
            f"UR{k}:UR{k + 1}" for k in sorted(named))
    if not named and len(loads) != 1:
        return None, ("no global-memory row names a pair and %s" % (
            "no ULDC.64 URk, c[0x0][0x118] loads one" if not loads else
            "several ULDC.64 rows load one (%s)" % ", ".join(f"UR{k}" for k in sorted(loads))))
    k = next(iter(named or loads))
    if k not in loads:
        return None, f"no ULDC.64 UR{k}, c[0x0][0x118] loads the pair UR{k}:UR{k + 1} its rows read"
    first_load = next(i for i, code in enumerate(codes)
                      if (m := _DESC_LOAD.match(code)) is not None and int(m.group(1)) == k)
    for i, code in enumerate(codes[:first_load]):
        if _root(code) in _JUMP_ROOTS:
            return None, (f"row {i} ({code!r}) branches, calls or returns above row {first_load}, which loads "
                          "the descriptor, so a path may reach a row below it without the load")
    from kerneltools.sassedit import defuse as _defuse
    rw = _defuse._load_sass_rw()
    for i, code in enumerate(codes[first_load + 1:], first_load + 1):
        if (m := _DESC_LOAD.match(code)) is not None and int(m.group(1)) == k:
            continue        # k's own load again; a load into another pair writes half of k's
        hit = {f"UR{k}", f"UR{k + 1}"} & set(_defuse._defuse_row_facts(rw, code).writes)
        if hit:
            return None, (f"row {i} ({code!r}) writes {', '.join(sorted(hit))}, part of its descriptor pair, "
                          f"below row {first_load}, which loads it")
    return k, ""


class _EditedKernel:
    """The kernel an edit is changing: its words (and texts, when the caller has them) before the edit, the
    descriptor pair they name (found on first use), and the pair each arch's atomics were given."""

    def __init__(self, words, texts=None):
        self._words, self._texts = words, texts
        self._pair: dict[str, tuple[Optional[int], str]] = {}
        self.written: dict[str, int] = {}

    def pair(self, arch: str) -> tuple[Optional[int], str]:
        if arch not in self._pair:
            words = self._words() if callable(self._words) else self._words
            texts = self._texts() if callable(self._texts) else self._texts
            words = [None if w is None else int(w) for w in words]
            self._pair[arch] = kernel_pair(_decoded(words, arch) if texts is None else list(texts), words, arch)
        return self._pair[arch]

    def check(self, final_words) -> None:
        """Refuse an edit whose finished kernel no longer holds its descriptor in the pair this context gave
        its atomics, or that puts such an atomic above the row that loads the pair (an
        insert above the load, an edited load, an inserted write of the pair). A no-op when no atomic got a
        pair."""
        from kerneltools.sassedit import common as _common
        for arch, k in self.written.items():
            words = [int(w) for w in final_words]
            texts = _decoded(words, arch)
            got, why = kernel_pair(texts, words, arch)
            if got != k:
                raise _common.refusal("hidden_desc_pair", (
                    f"hidden_desc_pair: the edit gave its ATOM or ATOMG rows UR{k}:UR{k + 1}, the kernel's "
                    "descriptor pair before the edit, but the edited kernel does not hold its descriptor there "
                    f"({why or f'it holds it in UR{got}:UR{got + 1}'})"))
            load = next(i for i, t in enumerate(texts) if (m := _DESC_LOAD.match(_code(t)))
                        and int(m.group(1)) == k)
            for i, (text, word) in enumerate(zip(texts[:load], words[:load])):
                if kernel_pair_word_needed(text, word, arch):
                    raise _common.refusal("hidden_desc_pair", (
                        f"hidden_desc_pair: row {i} ({text.strip().rstrip(';')!r}) reads the descriptor pair "
                        f"UR{k}:UR{k + 1} above row {load}, which loads it, so it would read whatever the pair "
                        "holds there; move the row below the load"))


def _decoded(words: list[int], arch: str) -> list[str]:
    """``words``' texts, decoded on ``arch``: a cubin verb's session may hold another arch's material."""
    from kerneltools.sassedit import session as _session
    from kerneltools.sassedit import text as _text
    with _session.material(int(arch.split("_", 1)[1].rstrip("a"))):
        return _text._decode_words(words)


_EDITED_KERNEL: contextvars.ContextVar = contextvars.ContextVar("hidden_desc_edited_kernel", default=None)


@contextlib.contextmanager
def edited_kernel(words, texts=None):
    """Within it, an ATOM or ATOMG the seam assembles from text gets this kernel's descriptor pair
    (``kernel_pair``) instead of the engine's UR0:UR1. ``words`` is the kernel's word list before the
    edit (None for a row with no word yet, or whose text the edit changed, so the word is not the row's), or a
    function that returns it, called only when an atomic needs the pair; ``texts``, its rows' texts, saves
    decoding them. Yields the context: the caller passes the finished kernel's words to its ``check`` before
    writing anything."""
    kernel = _EditedKernel(words, texts)
    token = _EDITED_KERNEL.set(kernel)
    try:
        yield kernel
    finally:
        _EDITED_KERNEL.reset(token)


def kernel_pair_word_needed(sass: str, word: int, arch: Optional[str]) -> bool:
    """Whether ``word``, built from ``sass``, is an ATOM or ATOMG whose hidden field names a pair the text
    does not: one that needs its kernel's pair, so no cache may keep it for another kernel.
    True without regflow, which cannot tell."""
    code = sass.strip().rstrip(";")
    if not is_hidden_desc_arch(arch) or _DESC_ANY.search(code) or _root(code) not in ENGINE_PAIR_ROOTS:
        return False
    program = _regflow_program()
    return program is None or _hidden_read(program, code, word, arch) is not None


def kernel_pair_word(sass: str, word: int, arch: Optional[str]) -> int:
    """``word``, an ATOM or ATOMG word the assembler just built from ``sass`` on a hidden-descriptor
    ``arch``, with the edited kernel's descriptor pair in its hidden field; any other word
    unchanged. Refuses (``hidden_desc_pair``) where no single pair is known: outside an edit
    (``edited_kernel``), or in a kernel ``kernel_pair`` cannot name one for.

    Text without ``desc[...]`` names no pair, and the engine writes 0 there for ATOM and ATOMG, which names
    UR0:UR1. The SM reads the field: an sm_89 ATOMG whose field named a pair holding all ones faulted with
    CUDA_ERROR_ILLEGAL_INSTRUCTION (715). Writing nvcc's pair base into bits 64..69 of the engine's word
    gives nvcc's word bit for bit (bits 0..104) on every build7 ATOM and ATOMG row that names one: 3,873 on
    sm_80 and 2,114 on sm_89. An address with a uniform offset (`[R2.64+UR4]`) keeps that UR in the same
    field, chosen by the text, so it is left alone. ``sass`` is the instruction as the engine parsed it (the
    assemble result's `sass`, with no comments; cubin.kernel_pair_word)."""
    code = sass.strip().rstrip(";")
    if not is_hidden_desc_arch(arch) or _DESC_ANY.search(code):
        return word
    root = _root(code)
    if root not in ENGINE_PAIR_ROOTS:
        return word
    from kerneltools.sassedit import common as _common
    program = _regflow_program()
    if program is None:
        raise _common.refusal("hidden_desc_pair", (
            f"hidden_desc_pair: {code!r} on {arch}: no sass-isa tools/stall with regflow's "
            "hidden_desc_urs resolves (set SASS_ISA_STALL), so this word's hidden descriptor field cannot "
            "be checked or given the kernel's pair; refusing rather than ship it"))
    engine_k = _hidden_read(program, code, word, arch)
    if engine_k is None:
        return word
    kernel = _EDITED_KERNEL.get()
    k, why = kernel.pair(arch) if kernel is not None else (None, "no kernel is being edited here")
    if k is None:
        pair = f"UR{engine_k}:UR{engine_k + 1}"
        if "loads one" in why:
            fix = ("load the descriptor first, `ULDC.64 URk, c[0x0][0x118]` near the entry into a pair nothing "
                   "else uses: in the same text edit of the .sass.jsonl, or in an edit before this one (every "
                   "other edit finds the pair in the kernel as it was)")
        elif "rows load one" in why:
            # a .sass.jsonl text edit counts only the rows it leaves as they were
            fix = ("leave unchanged, in this edit, a row of the kernel that reads the descriptor, so its word "
                   "says which pair holds it, and change that row in an edit of its own")
        elif root in PROVEN_ROOTS:
            fix = ("name the pair that holds the descriptor at this row: a recipe insert with `ptxas_desc` and "
                   f"the row spelled with `desc[URk]` (for example `{root}.E... desc[UR4][R2.64]...`)")
        else:
            fix = "keep the compiler's word for this row"
        raise _common.refusal("hidden_desc_pair", (
            f"hidden_desc_pair: {code!r} on {arch}: the assembler writes {pair} into this word's hidden "
            "descriptor field, which nvdisasm never prints, and the SM reads that pair as the op's memory "
            "descriptor, so the word needs the kernel's own pair there, and none is known: "
            f"{why}. The fix: {fix}"))
    fixed = (int(word) & ~(0x3F << 64)) | (k << 64)
    got = program.hidden_desc_urs(arch, root, (fixed & _MASK64, fixed >> 64))
    if got != (k, k + 1):
        raise ValueError(f"hidden_desc_pair: {code!r} on {arch}: writing UR{k} into the hidden field gave a "
                         f"word that reads {got}, not UR{k}:UR{k + 1}.")
    kernel.written[arch] = k        # its check() refuses a finished kernel that no longer holds it there
    return fixed


_UR_NAME = re.compile(r"UR(\d+)$")
#: a copy of one uniform register into another, which carries a descriptor half
_UR_COPY = re.compile(r"^UMOV\s+UR(\d+)\s*,\s*UR(\d+)$")
_PREDICATE = re.compile(r"^@(!?U?P(?:\d|T))\s+")
_DIRECT_JUMPS = frozenset({"BRA", "JMP"})
_INDIRECT_JUMPS = frozenset({"BRX", "BRXU", "JMX", "JMXU"})
#: rows that do not fall through unless predicated
_FLOW_ENDS = _DIRECT_JUMPS | _INDIRECT_JUMPS | {"EXIT", "RET", "KILL"}
#: the facts are bits of an int: bit 2u+h says URu holds half h of the descriptor
#: a CALL's predicate operand (`CALL.REL.NOINC P0, 0x30`), which predicates it as a guard does
_CALL_PREDICATE = re.compile(r"CALL\S*\s+!?P[0-6]\s*,")
_UR_NAMED = re.compile(r"(?<![\w.])UR\d")


class NotJudged(ValueError):
    """The analysis cannot follow these rows exactly, so it does not judge them (it never judges on a
    guess). Never a refusal: the reply names the function and this reason."""


def _ur_bits(u: int) -> int:
    """Both facts of URu."""
    return 3 << (2 * u)


def _pair_bits(k: int) -> int:
    """URk holds the low half and URk+1 the high one."""
    return (1 << (2 * k)) | (1 << (2 * k + 3))


def _holds(facts: Optional[int], k: int) -> bool:
    return facts is not None and facts & _pair_bits(k) == _pair_bits(k)


def _meet(facts: list[int]) -> int:
    out = facts[0]
    for f in facts[1:]:
        out &= f
    return out


class _Flow:
    """A kernel's rows as the descriptor analysis reads them (``unloaded_reads``).

    The facts are (UR, half) bits: ``ULDC.64 URk, c[0x0][0x118]`` puts the descriptor's halves in URk and
    URk+1, ``UMOV URa, URb`` copies one, and any other write of a UR takes it out; a predicated row keeps
    only what holds whether it runs or not. The body is walked from row 0 (a forward must-analysis): a
    direct jump goes to its target, an indirect one may land on any row the body reaches (a row only an
    indirect jump reaches joins the function laid out above it), a BSYNC and a BREAK fall through, and a
    trap and an EXIT end the path. A CALL into code that never returns (nvcc's `@P0 CALL.REL.NOINC` loop
    exit) is a jump, which falls through only when a guard or a predicate operand predicates it; a kernel that
    calls a subroutine that returns is not judged. A CALL into code no row
    shows keeps every pair by default, as nvcc's own kernels assume (UR36 across a register CALL in
    kernelbox/tests/fixtures/sm120a_agent/ic.cu), and none with ``calls_out_keep=False``: then the input's
    own reads across such a CALL are findings of the input too, so only an edit's new ones refuse (where
    nvcc reloads after a CALL, the callee may use the pair). The body starts with no descriptor. Rows the analysis cannot place raise ``NotJudged``."""

    def __init__(self, texts, words, arch, targets, calls_out_keep=True):
        from rsi_core.sass_text import may_fall_through, never_runs
        from kerneltools.sassedit import defuse as _defuse
        from kerneltools.sassedit import ldgsts_guard as _lg
        program = _regflow_program()
        if program is None:
            raise ValueError("no sass-isa tools/stall with regflow's hidden_desc_urs resolves (set SASS_ISA_STALL)")
        self.codes = codes = [_code(t) for t in texts]
        self.n = n = len(codes)
        targets = {i: t for i, t in (targets or {}).items() if 0 <= t < n}
        roots = [_lg._root(c) for c in codes]
        never = [never_runs(_lg._norm(c)) for c in codes]
        rw = _defuse._load_sass_rw()
        self.loads: list[Optional[int]] = [None] * n
        self.copies: list[Optional[tuple[int, int]]] = [None] * n
        self.writes: list[frozenset] = [frozenset()] * n
        self.kills = [0] * n            # the facts a row's writes take out
        self.guarded = [False] * n
        self.reads: dict[int, int] = {}
        for i, (code, word) in enumerate(zip(codes, words)):
            if never[i]:
                continue
            guard = _PREDICATE.match(code)
            self.guarded[i] = guard is not None and guard.group(1) not in ("PT", "UPT")
            body = _PREDICATE.sub("", code)
            if (m := _DESC_LOAD.match(body)) is not None:
                self.loads[i] = int(m.group(1))
            if (m := _UR_COPY.match(body)) is not None:
                self.copies[i] = (int(m.group(1)), int(m.group(2)))
            if _UR_NAMED.search(code):      # a row writes a uniform register only by naming it
                self.writes[i] = frozenset(int(m.group(1)) for r in _defuse._defuse_row_facts(rw, code).writes
                                           if (m := _UR_NAME.match(r)) is not None)
                for u in self.writes[i]:
                    self.kills[i] |= _ur_bits(u)
            k = _hidden_read(program, code, word, arch)
            if k is not None:
                self.reads[i] = k
        self.calls = {i: targets[i] for i in range(n)
                      if roots[i] == "CALL" and i in targets and not never[i] and targets[i] > 0}
        #: CALLs into code no row shows, and what each keeps (None: every pair)
        self.calls_out = [i for i in range(n) if roots[i] == "CALL" and not never[i] and i not in self.calls]
        self.drops = set() if calls_out_keep else set(self.calls_out)
        # successors, before the rows are split into functions: a resolved CALL's return row is its successor
        # (after() applies the callee), a RET leaves its function, an indirect jump is opaque
        succs: list[list[int]] = [[] for _ in range(n)]
        opaque: list[int] = []
        rets: list[int] = []
        for i in range(n):
            r = roots[i]
            ends = r in _FLOW_ENDS or codes[i].startswith("BPT.TRAP")
            if (never[i] or not ends or may_fall_through(_lg._norm(codes[i]))) and i + 1 < n:
                succs[i].append(i + 1)
            if never[i]:
                continue
            if r == "RET":
                rets.append(i)
            elif r in _DIRECT_JUMPS:
                if i in targets:
                    succs[i].append(targets[i])
                else:
                    opaque.append(i)
            elif r in _INDIRECT_JUMPS:
                opaque.append(i)
        # the functions: the rows the body reaches from row 0, then those each callee reaches from its entry;
        # a row reached only through an indirect jump (a jump table's case) joins the function laid out above
        # it, which holds the jump (a BRX inside a callee, for one). self.function[i] is the first row of
        # row i's function, -1 for a row nothing reaches
        self.function = function = [-1] * n

        def claim(start, f):
            todo = [start]
            while todo:
                i = todo.pop()
                if function[i] != -1:
                    continue
                function[i] = f
                todo.extend(succs[i])
        claim(0, 0)
        for t in sorted(set(self.calls.values())):
            claim(t, t)
        if opaque:
            jumping = {function[o] for o in opaque}
            for i in range(1, n):
                if function[i] == -1 and function[i - 1] in jumping and function[i - 1] != -1:
                    claim(i, function[i - 1])
            # a row the split cannot place is not judged, so it never hides a path: a reader,
            # or a RET, which may return from a callee the split takes for one that never does
            lost = next((i for i in sorted(set(self.reads) | set(rets)) if function[i] == -1), None)
            if lost is not None:
                raise NotJudged(f"row {lost} ({codes[lost]!r}) is reached only through an indirect jump, from a "
                                "function the descriptor analysis cannot place it in")
        # a callee with no RET is the rest of its caller, entered by a jump CALL: it joins the caller's
        # function (never the body: row 0's function joins nothing)
        retting = {function[r] for r in rets if function[r] != -1}
        merged = True
        while merged:
            merged = False
            for i, t in sorted(self.calls.items()):
                g, f = function[t], function[i]
                if g not in (f, -1, 0) and f != -1 and g not in retting:
                    function[:] = [f if x == g else x for x in function]
                    merged = True
        # a CALL into rows its own function reaches too is a jump: nvcc leaves a loop with `@P0 CALL.REL.NOINC`
        # to the rest of the kernel, which never returns. It falls through only when a guard or a predicate
        # operand predicates it
        jump_calls = {i: t for i, t in self.calls.items() if function[t] != t and function[t] == function[i]}
        for i, t in sorted(self.calls.items()):
            if function[t] != t and i not in jump_calls:
                raise NotJudged(f"row {i} calls row {t}, which the function at row {function[t]} reaches too: "
                                "shared code")
            if i in jump_calls and any(function[r] == function[i] for r in rets):
                raise NotJudged(f"row {i} calls row {t} inside its own function, which has a RET the call may "
                                "return through")
        self.calls = {i: t for i, t in self.calls.items() if i not in jump_calls}
        # a CALL into a subroutine that returns is not judged: the final looks found summaries of one that
        # hid breaking edits (a predicate operand, a callee's jump into its caller), so such a kernel is left
        # to the reported case's check
        if self.calls:
            i = min(self.calls)
            raise NotJudged(f"row {i} ({codes[i]!r}) calls the subroutine at row {self.calls[i]}, which returns")
        for i, t in jump_calls.items():
            if not self.guarded[i] and not _CALL_PREDICATE.match(codes[i]):
                succs[i] = [j for j in succs[i] if j != i + 1]
            succs[i].append(t)
        self.rows_of: dict[int, list[int]] = {}
        for i, f in enumerate(function):
            if f != -1:
                self.rows_of.setdefault(f, []).append(i)
        # inside each function only
        succs = [[j for j in js if function[j] == function[i]] for i, js in enumerate(succs)]
        self.opaque = [o for o in opaque if function[o] != -1]     # may land on any row of their function
        self.rets: dict[int, list[int]] = {}
        for i in rets:
            if function[i] != -1:
                self.rets.setdefault(function[i], []).append(i)
        self.succs = succs
        self.preds: list[list[int]] = [[] for _ in range(n)]
        for i, js in enumerate(succs):
            for j in js:
                self.preds[j].append(i)
        self._held: Optional[list[Optional[int]]] = None

    def after(self, i: int, held: int) -> int:
        """The facts below row ``i`` given ``held`` above it."""
        if self.loads[i] is not None:
            k = self.loads[i]
            out = (held & ~(_ur_bits(k) | _ur_bits(k + 1))) | _pair_bits(k)
        elif i in self.drops:
            out = 0
        else:
            out = held & ~self.kills[i]
            if self.copies[i] is not None:
                dst, src = self.copies[i]
                out |= ((held >> (2 * src)) & 3) << (2 * dst)
        return out & held if self.guarded[i] else out

    def _walk(self, f: int, start: int) -> tuple[dict[int, Optional[int]], Optional[int]]:
        """Function ``f``'s rows' facts from ``start`` at its first row, and what holds at its RETs (None
        when none is reached)."""
        rows = self.rows_of[f]
        held: dict[int, Optional[int]] = {i: None for i in rows}
        jumps = [o for o in self.opaque if self.function[o] == f]
        jump_out: Optional[int] = None
        queued = set(rows)
        todo = collections.deque(rows)
        while todo:
            i = todo.popleft()
            queued.discard(i)
            ins = [self.after(p, held[p]) for p in self.preds[i] if held[p] is not None]
            if i == f:
                ins.append(start)
            if jump_out is not None:
                ins.append(jump_out)
            if not ins:
                continue
            got = _meet(ins)
            if got == held[i]:
                continue
            held[i] = got
            nxt = self.succs[i]
            if i in jumps:
                jump_out = _meet([held[o] for o in jumps if held[o] is not None])   # a jump writes nothing
                nxt = rows
            for j in nxt:
                if j not in queued:
                    queued.add(j)
                    todo.append(j)
        outs = [self.after(r, held[r]) for r in self.rets.get(f, ()) if held[r] is not None]
        return held, _meet(outs) if outs else None

    def held(self) -> list[Optional[int]]:
        """Each row's facts on every path into it; None for a row no path reaches."""
        if self._held is None:
            held: list[Optional[int]] = [None] * self.n
            for i, facts in self._walk(0, 0)[0].items():
                held[i] = facts
            self._held = held
        return self._held

    def why(self, j: int, k: int) -> str:
        """The nearest cause of row ``j``'s finding: a row that writes the pair on a path into it, or the
        entry when a path from there passes no load."""
        f = self.function[j]
        sources = [o for o in self.opaque if self.function[o] == f]
        seen, frontier = {j}, [j]
        while frontier:
            step = []
            for i in frontier:
                for p in sorted(set(self.preds[i]) | set(sources)):
                    if p in seen or self.loads[p] == k:
                        continue
                    seen.add(p)
                    hit = {k, k + 1} & self.writes[p]
                    if hit:
                        return (f"row {p} ({self.codes[p]!r}) writes {', '.join(f'UR{u}' for u in sorted(hit))} "
                                "on a path into it")
                    step.append(p)
            frontier = step
        why = "a path from the kernel's entry reaches it without passing a row that loads the pair"
        below = [i for i in range(j + 1, self.n) if self.loads[i] == k and self.function[i] == f]
        if below:       # a hand reorder moved the row above its load
            why += f"; row {below[0]} ({self.codes[below[0]]!r}) loads it, below the row, so move the row below it"
        return why

    def findings(self) -> dict[int, int]:
        held = self.held()
        return {j: k for j, k in sorted(self.reads.items()) if held[j] is not None and not _holds(held[j], k)}


def unloaded_reads(texts: list[str], words: list[Optional[int]], arch: str,
                   targets: Optional[dict[int, int]] = None) -> dict[int, int]:
    """``{row: k}`` of every global-memory row of a kernel whose word reads its descriptor from URk:URk+1
    (the read nvdisasm never prints) where, on some path into the row, that pair does not hold the
    descriptor (the reported case; the analysis is ``_Flow``'s). ``targets``: {row: target row} of each branch
    and CALL (``noppad.branch_targets``). A row no path reaches never counts. Raises ``NotJudged`` for rows
    the analysis cannot follow exactly."""
    return _Flow(texts, words, arch, targets).findings()


def _fix(texts, j, k, arch, new):
    """What to change for row ``j``'s finding; ``new``: the row is the edit's own."""
    fix = (f"keep `ULDC.64 UR{k}, c[0x0][0x118]` on every path to row {j} and write nothing else into UR{k} "
           f"or UR{k + 1} between them")
    if new:
        code = _code(texts[j])
        if _desc_spellable(code) and _root(code) not in ENGINE_PAIR_ROOTS:
            return (f"the row is the edit's own, and its word reads UR{k}:UR{k + 1}: insert it as a `ptxas_desc` "
                    f"row spelled with the kernel's pair, `desc[URk]`; or {fix}")
        # Otherwise no spelling changes the pair: an ATOM or ATOMG word already gets the kernel's, RED,
        # LD and ST have no `desc[URk]` form, nor has an address that is not a bare `.64` pair, such as the
        # older encoding's `[R2]`, whose pair on sm_86 and sm_87 (no schema table) comes from its own bits
        #. Only the load can.
        return f"the row is the edit's own, and its word reads UR{k}:UR{k + 1}: {fix}"
    return fix


def new_unloaded_reads(before_words: Optional[list[int]], after_words: list[int],
                       origin_rows: Optional[list[Optional[int]]], arch: str, *, limit: int = 3) -> list[str]:
    """The refusal lines (at most ``limit``, then a count) of a kernel's edit from ``before_words`` to
    ``after_words``: each row that reads a descriptor pair nothing loaded (``unloaded_reads``) where the row
    it came from (``origin_rows[i]``, None for a new row) did not. Without ``before_words`` every such row
    counts. [] off the hidden-descriptor arches. Raises ``NotJudged`` where the analysis cannot follow the
    rows. A CALL into code no row shows keeps no pair in either kernel, since that code may use any pair:
    a read across it the input also made is the input's own, and one after a reload the edit
    deleted, or after a CALL it added, is new. Without the input or its row map such a kernel is not
    judged."""
    from kerneltools.sassedit import noppad as _noppad
    if not is_hidden_desc_arch(arch):
        return []
    arch = arch.rstrip("a")

    def flow(words, keep=True):
        texts = _decoded([int(w) for w in words], arch)
        return texts, _Flow(texts, words, arch, _noppad.branch_targets([_code(t) for t in texts]), keep)

    texts, after = flow(after_words)
    keep = not after.calls_out
    if not keep:
        if before_words is None or origin_rows is None:
            raise NotJudged(f"row {after.calls_out[0]} ({after.codes[after.calls_out[0]]!r}) calls code outside "
                            "the kernel, and no input (or no row map) shows which reads across it the input made")
        texts, after = flow(after_words, keep=False)
    got = after.findings()
    if not got:
        return []
    old = flow(before_words, keep)[1].findings() if before_words is not None else {}
    new = []
    for j, k in sorted(got.items()):
        was_row = origin_rows[j] if origin_rows is not None and j < len(origin_rows) else None
        if was_row is None or old.get(was_row) != k:
            new.append((j, k, was_row is None))
    lines = [
        f"row {j} ({_shown(_code(texts[j]), k, arch)!r}) reads its memory descriptor from "
        f"UR{k}:UR{k + 1}, which nvdisasm never prints, and the edited kernel does not hold the descriptor "
        f"there on every path into the row: {after.why(j, k)}. The fix: {_fix(texts, j, k, arch, is_new)}."
        for j, k, is_new in new]
    if len(lines) > limit:
        lines = lines[:limit] + [f"and {len(lines) - limit} more"]
    return lines


#: why a device function is not judged
DEVICE_FUNCTION = ("a device function: its callers' pairs are not known here, so it is left to the check of "
                   "the pair its atomics are given")


def unloaded_reads_gate(before_words: Optional[list[int]], after_words: list[int],
                        origin_rows: Optional[list[Optional[int]]], arch: Optional[str], *, label: str,
                        entry: bool = True) -> Optional[str]:
    """Refuse (``hidden_desc_pair``) an edit whose finished kernel has a row that reads a descriptor pair
    nothing loaded on some path, where its original row did not. Returns None when the kernel was
    judged (or the arch reads no hidden pair), and why when it was not: a device function (``entry=False``),
    or rows the analysis cannot follow exactly (``NotJudged``). Called on the words that ship:
    apply.hidden_desc_gate (every apply) and the cubin `text` verb."""
    if not arch or not is_hidden_desc_arch(arch):
        return None
    if not entry:
        return DEVICE_FUNCTION
    from kerneltools.sassedit import common as _common
    try:
        lines = new_unloaded_reads(before_words, after_words, origin_rows, arch)
    except NotJudged as exc:
        return str(exc)
    except Exception as exc:        # noqa: BLE001 - a check that fails refuses
        raise _common.refusal("hidden_desc_pair", (
            f"hidden_desc_pair: {label}: on {arch} every global-memory row reads a descriptor pair nvdisasm "
            f"never prints, and the check that the edit keeps it loaded failed "
            f"({type(exc).__name__}: {exc}); nothing written")) from None
    if lines:
        raise _common.refusal("hidden_desc_pair", f"hidden_desc_pair: {label}: " + "; ".join(lines))
    return None


def hidden_ur_reads_for_words(texts: list[str], words: Optional[list[int]],
                              arch: Optional[str]) -> dict[int, tuple[int, ...]]:
    """``{row: (URk, ...)}`` for every row whose word reads a hidden uniform descriptor pair across all
    ``HIDDEN_ARCHES`` (empty when not on a hidden-descriptor arch, words missing, or regflow unavailable)."""
    if not texts or not arch or not is_hidden_desc_arch(arch) or words is None or len(words) != len(texts):
        return {}
    rf = _regflow_program()
    if rf is None:
        return {}
    reads = rf.hidden_desc_urs
    out: dict[int, tuple[int, ...]] = {}
    for i, (text, word) in enumerate(zip(texts, words)):
        if word is None or _DESC_ANY.search(text):
            continue
        urs = reads(arch, _root(text), (int(word) & _MASK64, int(word) >> 64))
        if urs:
            out[i] = tuple(int(u) for u in urs)
    return out


def name_pairs(texts: list[str], words: Optional[list[int]], arch: Optional[str], *,
               arches: tuple[str, ...] = NAMED_ARCHES) -> list[str]:
    """The scheduler's ``texts`` with each hidden descriptor read named, on a ``NAMED_ARCHES`` arch. There
    every global-memory row's word reads a uniform pair that nvdisasm never prints (regflow
    ``program.hidden_desc_urs``), so the row's text gets ``desc[URk]`` before its global address, the
    spelling nvdisasm gives the form that names its pair. The classifier then reads the pair, while the
    floor signatures stay the same. A row that already names a descriptor keeps its text. These texts
    are analysis input only and are never assembled. On those arches it refuses without one word per
    text, since the texts alone would hide the read."""
    if not texts or not arch or arch.rstrip("a") not in arches:
        return texts
    if words is None or len(words) != len(texts):
        raise ValueError(f"hidden_desc_words: {len(texts)} texts on {arch} need one word each to name "
                         f"the descriptor pairs they read; got {'none' if words is None else len(words)}")
    reads = _program().hidden_desc_urs
    out = []
    for text, word in zip(texts, words):
        urs = () if _DESC_ANY.search(text) else reads(arch, _root(text), (int(word) & _MASK64, int(word) >> 64))
        out.append(_spelled(text, urs[0], arch) if urs else text)
    return out


def _global_address(text: str) -> Optional[int]:
    """Where ``text``'s global address opens, or None without one."""
    at = [m.start() for m in _ADDRESS.finditer(text)]
    # LDGSTS [shared], [global]: the global address is the second
    nth = 1 if _root(text) == "LDGSTS" else 0
    return at[nth] if len(at) > nth else None


def _desc_spellable(text: str) -> bool:
    """Whether ``text`` has a ``desc[URk]`` spelling: a root with that form (``PROVEN_ROOTS``) and a `.64`
    global address with no uniform offset."""
    at = _global_address(text)
    return _root(text) in PROVEN_ROOTS and at is not None and _WIDE_ADDRESS.match(text, at) is not None


def _shown(text: str, k: int, arch: str) -> str:
    """The row as a refusal names it: ``name_pairs``' spelling where ``desc[URk]`` exists, else its text."""
    return _spelled(text, k, arch) if _desc_spellable(text) else text


def _spelled(text: str, k: int, arch: str) -> str:
    """``text`` with ``desc[URk]`` before its global address: the row as ``name_pairs`` prints it."""
    at = _global_address(text)
    if at is None:
        raise ValueError(f"hidden_desc_text: {text!r} reads UR{k}'s pair on {arch}, and its "
                         "text has no global address to name it at")
    return f"{text[:at]}desc[UR{k}]{text[at:]}"


def nvdisasm_texts(words: list[int], arch: str) -> list[Optional[str]]:
    """nvdisasm's own text of each word (``rsi_core.nvdisasm.words``, one
    batch; None for a word it rejects): the oracle the ptxas word is checked
    against, never the schema decoder that read the assembler's word. Refuses
    when no nvdisasm can answer."""
    from rsi_core import nvdisasm as nvd
    try:
        return list(nvd.words([int(w) for w in words], arch))
    except (nvd.Unavailable, nvd.Error) as e:
        raise ValueError(
            f"ptxas_desc_unavailable: no nvdisasm verdict ({e}), so ptxas's word "
            f"cannot be checked against nvdisasm; refusing rather than ship it "
            f"unchecked") from e


def check(sass: str, arch: Optional[str], *, label: str) -> tuple[str, int]:
    """``(root, k)`` of a row that asks for ptxas's word (one ``desc[URk]``
    on a hidden-descriptor ``arch``, a proven root). ValueError, by name,
    otherwise; called before the row is assembled."""
    if not arch or not is_hidden_desc_arch(arch):
        raise ValueError(
            f"ptxas_desc_arch: {label}: {sass!r} asks for ptxas's descriptor word, "
            f"and {arch or 'this kernel'} is no hidden-descriptor arch (sm_80/86/"
            f"87/89): there the text names the descriptor. Drop ptxas_desc")
    root = _root(sass)
    if root not in PROVEN_ROOTS:
        raise ValueError(
            f"ptxas_desc_root: {label}: {sass!r}: no check proves ptxas's word for "
            f"{root or 'this row'} on {arch} (proven: "
            f"{', '.join(sorted(PROVEN_ROOTS))}); refusing rather than guess its "
            f"descriptor field")
    ur = desc_base(sass)
    if ur is None:
        raise ValueError(
            f"ptxas_desc_form: {label}: {sass!r} must name exactly one desc[URk], "
            f"the pair its word reads")
    return root, ur


def ptxas_word(sass: str, word: int, arch: Optional[str], *, label: str) -> int:
    """ptxas's word for the inserted row ``sass`` (one ``desc[URk]``), from
    the assembler's ``word`` for it, on a hidden-descriptor ``arch``
    (``check``'s refusals, and ``ptxas_desc_word`` for a word regflow
    refuses)."""
    root, ur = check(sass, arch, label=label)
    try:
        return int(_program().hidden_desc_word(arch, root, int(word), ur))
    except ValueError as exc:
        raise ValueError(
            f"ptxas_desc_word: {label}: {sass!r}: the assembler's word "
            f"{int(word):032x} does not carry UR{ur}'s pair in the descriptor field "
            f"on {arch} ({exc}); refusing rather than ship another descriptor") from None
