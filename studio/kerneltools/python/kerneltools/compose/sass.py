"""The SASS rows the composer reads and writes: decoding and assembling through CUDA Explorer's own engine, and
the few operand forms it rewrites (constant reads, calls, returns, baked return addresses).

Texts are what ``kerneltools.sassedit.api.decode_words`` prints: one instruction, PC-relative operands as a
displacement from the row's own pc (``CALL.REL.NOINC 0x70`` at pc 0x90 calls 0x100), a trailing ``;``.
"""
from __future__ import annotations

import re

ROW = 16


class Refused(Exception):
    """A state the composer cannot prove, named (AGENTS.md: a named refusal, never a guess)."""


CONST = re.compile(r"c\[(0x[0-9a-f]+)\]\[([^\]]+)\]")
CONST_INDEX = re.compile(r"^(?:(?P<reg>U?R\d+|U?RZ)(?:\s*\+\s*)?)?(?P<off>-?0x[0-9a-f]+)?$")
CALL_REL = re.compile(r"^(?P<head>(?:@!?U?P[0-7T]\s+)?CALL\.REL(?:\.NOINC)?\s+)(?P<disp>-?0x[0-9a-f]+)(?P<tail>.*)$")
RET_REL = re.compile(r"^(?P<head>(?:@!?U?P[0-7T]\s+)?RET\.REL\.NODEC\s+(?P<reg>R\d+)\s+)(?P<disp>-?0x[0-9a-f]+)(?P<tail>.*)$")
MOV_LIT = re.compile(r"^(?P<head>(?:@!?U?P[0-7T]\s+)?(?:MOV|IMAD\.MOV\.U32)\s+(?P<reg>R\d+),\s+(?:RZ,\s+RZ,\s+)?)"
                     r"(?P<imm>0x[0-9a-f]+)(?P<tail>\s*;?)$")
_ROOT = re.compile(r"^(?:@!?U?P[0-7T]\s+)?([A-Z0-9_]+)")


def root(text: str) -> str:
    """The opcode without modifiers or guard: ``CALL`` for ``@P0 CALL.REL.NOINC 0x70;``."""
    m = _ROOT.match(text or "")
    return m.group(1) if m else ""


def fmt(v: int) -> str:
    return f"-0x{-v:x}" if v < 0 else f"0x{v:x}"


def imm32(v: int) -> str:
    """A u32 the way the assembler reads a 32-bit immediate: signed, so 0xffffffff is ``-0x1``."""
    return fmt(v - (1 << 32) if v >= 1 << 31 else v)


def const_refs(text: str):
    """Each constant operand of a row: ``(bank, index register or None, offset, match)``."""
    for m in CONST.finditer(text):
        idx = CONST_INDEX.match(m.group(2).replace(" ", ""))
        if idx is None:
            raise Refused(f"a constant operand the composer cannot read: {text!r}")
        reg = idx.group("reg")
        yield int(m.group(1), 16), (None if reg in (None, "RZ", "URZ") else reg), int(idx.group("off") or "0", 16), m


def with_const(text: str, m, bank: int, reg: str | None, off: int) -> str:
    """``text`` with the constant operand ``m`` replaced by ``c[bank][reg + off]``. With no index and offset 0 it
    keeps the zero register it had, the only way the assembler reads that load (``LDCU UR4, c[0x3][URZ]``)."""
    zero = CONST_INDEX.match(m.group(2).replace(" ", "")).group("reg")
    inner = (f"{reg}+{fmt(off)}" if off else reg) if reg else fmt(off) if off or zero is None else zero
    return text[:m.start()] + f"c[0x{bank:x}][{inner}]" + text[m.end():]


_LOAD_MODS = re.compile(r"^(?:@!?U?P[0-7T]\s+)?[A-Z0-9_]+((?:\.[A-Z0-9_]+)*)")
_WIDTHS = {"U8": 1, "S8": 1, "U16": 2, "S16": 2, "64": 8, "128": 16}


def const_bytes(text: str) -> int:
    """The bytes a constant load reads: 4, or what its width modifier says (``LDC.64`` reads 8)."""
    mods = _LOAD_MODS.match(text).group(1).split(".")
    return next((_WIDTHS[mod] for mod in mods if mod in _WIDTHS), 4)


def control(stall: int, *, wait: int = 0, wbar: int = 7, rbar: int = 7) -> int:
    """A word holding only a control word (rsi_core.ctrl owns the bits): yield 1, keep issuing, wherever the
    stall allows it (1 to 11, cubin.YIELD_MAX_STALL)."""
    from rsi_core import ctrl
    return ctrl.pack({"stall": stall, "yield": 1 if 1 <= stall <= 11 else 0, "wbar": wbar, "rbar": rbar,
                      "wait": wait, "reuse": 0})


def words_of(data: bytes, start: int, size: int) -> list[int]:
    return [int.from_bytes(data[o:o + ROW], "little") for o in range(start, start + size, ROW)]


def to_bytes(words) -> bytes:
    return b"".join(int(w).to_bytes(ROW, "little") for w in words)


# -- the engine ------------------------------------------------------------------------------------------------

def sm_of(arch: str) -> int:
    m = re.fullmatch(r"sm_(\d+)[a-z]?", arch)
    if not m:
        raise Refused(f"not an arch: {arch!r}")
    return int(m.group(1))


def decode(words, arch: str) -> list[str]:
    """Each word's text, decoded by the schema of ``arch``."""
    from kerneltools.sassedit import api
    return api.decode_words(list(words), sm_of(arch))


def assemble(texts, controls_from, arch: str, generated: bool = False) -> list[int]:
    """Each text assembled with the control word of the matching word in ``controls_from`` (the row it
    replaces, so its schedule is the compiler's). Not checked one by one: the composer decodes the whole
    composed text once at the end (verify.py). ``generated`` rows are the composer's own, so each needs evidence
    that the SM runs it: one that carries any silicon-legality advisory refuses, and so does one whose variant
    and modifiers no real compiler emits on ``arch`` (sass-isa's corpus attestation, tools/corpus_attest.py)
    unless silicon has measured its form legal (sass_legality). A copied row keeps the form ptxas chose."""
    from kerneltools.sassedit import api, session
    texts = [t.strip().rstrip(";").strip() for t in texts]
    if not texts:
        return []
    with session.material(sm_of(arch)):
        engine = api.assembler_for_schema(api.schema_path_for(sm_of(arch)))
        controls = [api.control_from_word(int(w)) for w in controls_from]
        out = engine.assemble_batch(texts, controls=controls, oracle_verify=False)
    corpus = _corpus(arch) if generated else None
    words = []
    for text, got in zip(texts, out):
        if isinstance(got, BaseException):
            raise Refused(f"the assembler refuses {text!r}: {got}")
        adv = got.get("sm_legality")
        if generated and adv is not None:
            raise Refused(f"the composer writes {text!r}, whose silicon legality is {adv.get('status')!r}, not "
                          f"attested: {adv.get('advice')}")
        if generated and not _attested(corpus, engine.legality, text, got):
            raise Refused(f"the composer writes {text!r}, whose variant {got['vk']} with these modifiers no real "
                          f"compiler emits on {arch} (corpus_attest) and whose form silicon has not measured legal")
        words.append(int(got["ic"]))
    return words


def _corpus(arch: str):
    """sass-isa's corpus attestation for ``arch`` (what a real compiler emits there), or None without one."""
    import corpus_attest      # beside the assembler, which the session's loader put on the path
    return corpus_attest.load(arch)


def _attested(corpus, legality, text: str, got: dict) -> bool:
    """Whether a real compiler emits the assembled row's variant with its modifiers (keyed as the corpus
    attestation's ``head_combos`` table keys them: the opcode's modifiers after any guard, without the row's
    ``;``), or silicon has measured its form legal."""
    toks = got["sass"].strip().rstrip(";").split()
    head = toks[1] if len(toks) > 1 and toks[0].startswith("@") else toks[0] if toks else ""
    combo = head.split(".", 1)[1] if "." in head else ""
    return ((corpus is not None and corpus.rows_head_combo(got["vk"], combo) > 0)
            or (legality is not None and legality.check_text(text)[0] == "legal"))


def disassemble(words, arch: str, base: int = 0) -> list[str]:
    """nvdisasm's text of consecutive rows at ``base`` (PC-relative targets absolute), one pass."""
    from rsi_core import nvdisasm
    text = nvdisasm.disasm(to_bytes(words), "--base-address", hex(base), arch=arch)
    rows = {}
    for line in text.splitlines():
        m = re.match(r"^\s*/\*([0-9a-f]+)\*/\s+(.*?)\s*;", line)
        if m:
            rows[int(m.group(1), 16)] = re.sub(r"\s+", " ", m.group(2)).strip()
    return [rows.get(base + i * ROW) for i in range(len(words))]
