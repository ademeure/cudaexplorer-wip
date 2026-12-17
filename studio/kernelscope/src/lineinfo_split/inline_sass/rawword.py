"""Raw instruction words in a ``__sass__`` block (docs/INLINE_SASS_RAW.md): a ``.word <128 bits>`` row ships
exactly the 16 bytes written. This module owns its grammar (including a pasted dump row: ``/* 0x<lo> */``
on the row, ``/* 0x<hi> */`` alone on the next), its control field, and its decode through nvdisasm with the
refusals for an undecodable, control-flow or position-dependent word. ``resolve_rows`` replaces each word
row with its decoded instruction row, keeping the word and its control as a pinned span.
"""
from __future__ import annotations

import re
from dataclasses import replace
from typing import Any, Dict, List, Optional, Sequence, Tuple

from rsi_core import nvdisasm as nvd

from .errors import InlineSassError

__all__ = ["WORD_OPCODE", "RawSpec", "fold_words", "word_control",
           "control_why", "decode", "resolve_rows", "has_words",
           "RAW_REFUSED_ROOTS", "word_hex", "parse_clobber",
           "canonical_arch"]

WORD_OPCODE = ".word"
_WORD_RE = re.compile(r"^\.word\b(?P<rest>.*)$", re.S)
_GUARDED_WORD_RE = re.compile(r"^@\S+\s+\.word\b")
_HEX16_COMMENT_RE = re.compile(r"^\s*0x([0-9a-fA-F]{16})\s*$")
_COMMENT_START_RE = re.compile(r"//|/\*")
# the second decode's base, to catch a position-dependent word
_SHIFT_BASE = 0x4000000


def word_hex(ic: int) -> str:
    """The 32-hex-digit spelling of an IC, high 64 bits first."""
    return f"{ic:032x}"


def canonical_arch(arch: str) -> str:
    """``SM_120A`` / ``sm120a`` / ``120a`` -> ``sm_120a``."""
    tok = str(arch).strip().lower().removeprefix("sm_").removeprefix("sm")
    return "sm_" + tok


class RawSpec:
    """One ``.word`` row as written; a paste keeps the dump's text, compared with the decode as a warning."""
    __slots__ = ("word", "form", "pasted")

    def __init__(self, word: int, form: str, pasted: Optional[str] = None):
        self.word = word
        self.form = form
        self.pasted = pasted


def _err(code: str, message: str, line: Optional[int], **detail: Any
         ) -> InlineSassError:
    return InlineSassError(code, message, line=line, detail=detail or None)


def _digits(tok: str, base: int, line: int) -> str:
    body = tok[2:].replace("_", "").replace("'", "")
    ok = "0123456789abcdefABCDEF" if base == 16 else "01"
    if not body or any(c not in ok for c in body):
        raise _err("syntax", f"'.word {tok}': not a {'hex' if base == 16 else 'binary'} "
                   f"value", line)
    return body


def _value_form(rest: str, line: int) -> Optional[Tuple[int, str]]:
    """The word of a value form, or None for a dump paste; a wrong digit count refuses."""
    s = rest.strip().rstrip(";").strip()
    if not s[:2].lower() in ("0x", "0b"):
        return None
    parts = [p.strip() for p in s.split(",")]
    if len(parts) == 1 and s[:2].lower() == "0b":
        bits = _digits(parts[0], 2, line)
        if len(bits) != 128:
            raise _err("syntax", f"'.word {s}' has {len(bits)} binary digits; a "
                       "word is exactly 128 (MSB first, leading zeros written)", line)
        return int(bits, 2), "bin128"
    if len(parts) == 1:
        hx = _digits(parts[0], 16, line)
        if len(hx) != 32:
            raise _err("syntax", f"'.word {s}' has {len(hx)} hex digits; one value "
                       "is exactly 32 (high 64 bits first, leading zeros "
                       "written), or write two 16-digit values 'lo, hi'", line)
        return int(hx, 16), "hex128"
    if len(parts) == 2:
        lo, hi = (_digits(p, 16, line) if p[:2].lower() == "0x" else "" for p in parts)
        if len(lo) != 16 or len(hi) != 16:
            raise _err("syntax", f"'.word {s}': a pair is two 16-digit hex values, "
                       "low word first, as cuobjdump -sass and nvdisasm -hex print "
                       "them", line)
        return int(lo, 16) | (int(hi, 16) << 64), "pair"
    raise _err("syntax", f"'.word {s}': write one 128-bit value, 'lo, hi', or "
               "128 binary digits", line)


def _scan(text: str, in_block: bool) -> Tuple[str, List[str], bool]:
    """``strip_comments`` for one row -> (code, bodies of block comments closed on it, in_block after)."""
    buf: List[str] = []
    bodies: List[str] = []
    i, n = 0, len(text)
    while i < n:
        if in_block:
            j = text.find("*/", i)
            if j < 0:
                return "".join(buf), bodies, True
            in_block = False
            i = j + 2
            continue
        m = _COMMENT_START_RE.search(text, i)
        if m is None:
            buf.append(text[i:])
            break
        buf.append(text[i:m.start()])
        if m.group() == "//":
            break
        j = text.find("*/", m.end())
        if j < 0:
            return "".join(buf), bodies, True
        bodies.append(text[m.end():j])
        i = j + 2
    return "".join(buf), bodies, in_block


def fold_words(pairs: Sequence[Tuple[int, str]]
               ) -> List[Tuple[int, str, Optional[RawSpec]]]:
    """``syntax.strip_comments`` plus ``.word`` rows -> ``(line, code, spec)`` per row, ``spec`` set (code
    blank) on a word row; a paste's high-word row is consumed."""
    out: List[Tuple[int, str, Optional[RawSpec]]] = []
    in_block = False
    scanned: List[Tuple[int, str, List[str], bool]] = []
    for line, text in pairs:
        opened_in = in_block
        code, bodies, in_block = _scan(text, in_block)
        scanned.append((line, code, bodies, opened_in))
    skip = -1
    for k, (line, code, bodies, opened_in) in enumerate(scanned):
        if k == skip:
            out.append((line, "", None))
            continue
        s = code.strip()
        if _GUARDED_WORD_RE.match(s):
            raise _err("syntax", f"'{s}': a raw word takes no guard; its predicate "
                       "is in its own bits", line)
        if s.startswith("{") and ".word" in s:
            raise _err("span", f"'{s}': a raw word carries its own control bits; "
                       "drop the span", line)
        m = _WORD_RE.match(s)
        if m is None:
            out.append((line, code, None))
            continue
        rest = m.group("rest")
        if rest.strip()[:2].lower() in ("0x", "0b") and "{" in rest:
            raise _err("span", f"'{s}': a raw word carries its own control bits; "
                       "drop the span", line)
        if re.search(r"\{[^{}]*\}\s*;?\s*$", rest) and not rest.strip().startswith("0"):
            raise _err("span", f"'{s}': a raw word carries its own control bits; "
                       "drop the span", line)
        got = _value_form(rest, line)
        if got is not None:
            out.append((line, "", RawSpec(got[0], got[1])))
            continue
        # the dump paste: lo on this row, hi alone on the next row
        los = [b for b in bodies if _HEX16_COMMENT_RE.match(b)]
        nxt = scanned[k + 1] if k + 1 < len(scanned) else None
        his = ([b for b in nxt[2] if _HEX16_COMMENT_RE.match(b)] if nxt is not None else [])
        if (len(los) != 1 or nxt is None or nxt[1].strip()
                or len(nxt[2]) != 1 or len(his) != 1):
            raise _err("syntax", f"'.word{rest.rstrip()}': write one 128-bit value, "
                       "'lo, hi', 128 binary digits, or paste a dump row: the '.word' row holds exactly "
                       "one '/* 0x<16 hex> */' (the low word) and the next row holds only the high word's "
                       "'/* 0x<16 hex> */'", line)
        if "{" in rest or "}" in rest:
            raise _err("syntax", f"'.word{rest.rstrip()}': pasted text may not hold "
                       "braces", line)
        lo = int(_HEX16_COMMENT_RE.match(los[0]).group(1), 16)
        hi = int(_HEX16_COMMENT_RE.match(his[0]).group(1), 16)
        pasted = rest.strip().rstrip(";").strip() or None
        out.append((line, "", RawSpec(lo | (hi << 64), "paste", pasted)))
        skip = k + 1
    return out


def word_control(ic: int) -> Dict[str, int]:
    """The assembler-facing control dict of a word (raw yield: 1 = keep issuing)."""
    from rsi_core import ctrl as _ctrl
    f = _ctrl.unpack(ic)
    return {"stall": f["stall"], "yield": f["yield"], "wr_barrier": f["wbar"],
            "rd_barrier": f["rbar"], "wait_mask": f["wait"]}


def control_why(ic: int, root: Optional[str]) -> Optional[str]:
    """Why the word's control field cannot ship, or None: a scoreboard index of 6, or stall 0 or 12-15
    without yield (owner ruling 2026-09-29). ``root`` is kept for callers."""
    c = word_control(ic)
    if c["wr_barrier"] == 6 or c["rd_barrier"] == 6:
        return (f"a scoreboard index of 6 (W{c['wr_barrier']} R{c['rd_barrier']}); "
                "W and R are 0-5 or 7 (none)")
    st = c["stall"]
    if c["yield"] == 1 and (st == 0 or st >= 12):
        return (f"stall {st} without yield: stall 0 and stall 12-15 must yield "
                "(no keep-issuing word exists)")
    return None



# Roots a raw word may not have: control transfer, barriers, fences, and the state no operand names (a test
# holds this to sass_sched's CONTROL set). EXIT and BMOV ship as opaque words instead (owner rulings).
RAW_REFUSED_ROOTS = frozenset({
    "BRA", "BRX", "BRXU", "JMP", "JMX", "JMXU", "CAL", "CALL", "CALLU",
    "CALLA", "RET", "RETU", "BSSY", "BSYNC", "BREAK", "BPT", "KILL",
    "JCAL", "RTT", "PRET", "PBK", "PCNT", "BRK", "CONT", "PLONGJMP",
    "LONGJMP", "SSY", "SYNC", "LEPC", "WARPSYNC", "MEMBAR",
    "BAR", "DEPBAR", "ERRBAR", "FENCE", "SYNCS", "USYNCS", "NANOSLEEP",
    "YIELD", "CGAERRBAR", "ACQBULK", "UCGABAR_ARV", "UCGABAR_WAIT",
    "ENDCOLLECTIVE", "PREEXIT", "RPCMOV", "WARPGROUP", "PMTRIG",
    "SETLMEMBASE", "CCTL", "ELECT", "VOTE", "VOTEU", "ULEPC",
    "USETMAXREG", "UVIRTCOUNT", "USETSHMSZ", "ACQSHMINIT", "WARPGROUPSET",
    "SYNCSU", "ARRIVES", "LDGDEPBAR", "UTCBAR", "UTMACMDFLUSH", "B2R",
    "CCTLL", "CCTLT", "UCCTL", "UGETNEXTWORKID", "UTRACEEVENT", "SETCTAID",
    "CREDUX", "BARWARP",
})
# modelled as nothing but an EXIT's table entry (owner ruling 2026-11-19): no CFG terminator, no drain; the word is
# the author's responsibility
RAW_OPAQUE_ROOTS = frozenset({"EXIT", "BMOV"})
_RAW_LINE_RE = re.compile(r"^\s*/\*([0-9a-fA-F]+)\*/\s+(.*?)\s*;?\s*$")


def _texts(blob: bytes, arch: str, base: int = 0) -> List[str]:
    """nvdisasm's text of each word of ``blob`` where it sits (word i at ``base`` + 16 i), "" for a
    word it printed no line for; one call through the door (rsi_core.nvdisasm)."""
    flags = ("--base-address", hex(base)) if base else ()
    got: Dict[int, str] = {}
    for ln in nvd.disasm(blob, *flags, arch=arch).splitlines():
        m = _RAW_LINE_RE.match(ln)
        if m:
            got[(int(m.group(1), 16) - base) // 16] = m.group(2).strip().rstrip(";").strip()
    return [got.get(i, "") for i in range(len(blob) // 16)]


def decode(words: Sequence[int], arch: str) -> List[str]:
    """nvdisasm's text of each word (rsi_core.nvdisasm.words). Refuses ``raw_word_undecodable``
    (with nvdisasm's words for the word alone) and ``raw_pc_relative`` (its text changes at
    another address)."""
    try:
        texts = nvd.words(words, arch)
    except nvd.Unavailable as e:
        raise InlineSassError("unavailable", f"raw words need nvdisasm to decode: {e}") from None
    for w, t in zip(words, texts):
        if t is not None:
            continue
        alone = nvd.disasm(int(w).to_bytes(16, "little"), arch=arch, soft=True)
        if alone.error is None:
            raise InlineSassError(
                "raw_word_undecodable",
                f"nvdisasm printed no instruction for the raw word {word_hex(w)} "
                f"on {arch}", detail={"word": word_hex(w)})
        msg = " ".join((alone.stderr or alone.error).split())
        raise InlineSassError(
            "raw_word_undecodable",
            f"error: nvdisasm rejects the raw word {word_hex(w)} on {arch}: "
            f"{msg}. A word nvdisasm cannot read is an error, never shipped (a "
            "rejected word makes the whole kernel unreadable to every tool)",
            detail={"word": word_hex(w), "nvdisasm": msg})
    blob = b"".join(int(w).to_bytes(16, "little") for w in words)
    for w, t, tb in zip(words, texts, _texts(blob, arch, _SHIFT_BASE)):
        if " ".join(tb.split()) != t:
            raise InlineSassError(
                "raw_pc_relative",
                f"the raw word {word_hex(w)} ({t}) reads differently at another "
                "address: it is position-dependent, and the patch moves rows. "
                "Write it as a text row", detail={"word": word_hex(w)})
    return texts


def has_words(rows: Sequence[Any]) -> bool:
    return any(getattr(r, "word", None) is not None for r in rows)


def resolve_rows(rows: List[Any], arch: str, *, where: str = "") -> List[Any]:
    """``rows`` with each ``.word`` row replaced by its decoded instruction row for ``arch``."""
    from . import syntax
    idx = [i for i, r in enumerate(rows) if getattr(r, "word", None) is not None and r.opcode == WORD_OPCODE]
    if not idx:
        return rows
    texts = decode([rows[i].word for i in idx], arch)
    out = list(rows)
    for i, text in zip(idx, texts):
        r = rows[i]
        if text.split()[0].lstrip("@!").split(".")[0] in RAW_OPAQUE_ROOTS or (
                text.startswith("@") and len(text.split()) > 1
                and text.split()[1].split(".")[0] in RAW_OPAQUE_ROOTS):
            out[i] = _opaque_row(r, text)
            why = control_why(r.word, out[i].base_opcode)
            if why is not None:
                raise InlineSassError(
                    "raw_word_control",
                    f"{where or 'block'}: line {r.line}: the raw word "
                    f"{word_hex(r.word)} ({text}) has {why}", line=r.line,
                    detail={"word": word_hex(r.word)})
            continue
        try:
            dec = syntax.parse_body([(r.line, text)])
        except InlineSassError as e:
            if e.code == "cs2r_laneid":
                raise
            if e.code == "control_flow" or e.code == "label":
                raise InlineSassError(
                    "raw_control_flow",
                    f"{where or 'block'}: line {r.line}: the raw word {word_hex(r.word)} "
                    f"decodes to '{text}', a control transfer. Write control flow, barriers "
                    "and fences as text rows so their targets, attrs and markers are tracked",
                    line=r.line, detail={"word": word_hex(r.word), "decoded": text}
                ) from None
            raise InlineSassError(
                "raw_word_undecodable",
                f"{where or 'block'}: line {r.line}: the raw word "
                f"{word_hex(r.word)} decodes to '{text}', which the block "
                f"grammar cannot read ({e})", line=r.line,
                detail={"word": word_hex(r.word), "decoded": text}) from None
        d = next(x for x in dec if x.kind == "insn")
        root = d.base_opcode
        if root in RAW_REFUSED_ROOTS or root.startswith("BAR"):
            raise InlineSassError(
                "raw_control_flow",
                f"{where or 'block'}: line {r.line}: the raw word {word_hex(r.word)} "
                f"decodes to '{text}' ({root}). Write control flow, barriers and "
                "fences as text rows so their targets, attrs and markers are tracked",
                line=r.line, detail={"word": word_hex(r.word), "decoded": text})
        why = control_why(r.word, root)
        if why is not None:
            raise InlineSassError(
                "raw_word_control",
                f"{where or 'block'}: line {r.line}: the raw word "
                f"{word_hex(r.word)} ({text}) has {why}", line=r.line,
                detail={"word": word_hex(r.word)})
        out[i] = replace(d, line=r.line, span=r.span, span_norm=r.span_norm,
                         control=dict(r.control), word=r.word,
                         pasted=getattr(r, "pasted", None))
    return out


def _opaque_row(r: Any, text: str) -> Any:
    """The row of an opaque raw word: its text, guard, opcode and registers, never control flow."""
    from . import syntax
    toks = text.split(None, 1)
    guard = None
    if toks[0].startswith("@"):
        guard, text_rest = toks[0], (toks[1] if len(toks) > 1 else "")
    else:
        text_rest = text
    parts = text_rest.split(None, 1)
    opcode = parts[0]
    ops = [o.strip() for o in (parts[1].split(",") if len(parts) > 1 else []) if o.strip()]
    regs = re.findall(r"(?<![\w$!])(?:R\d+|UR\d+|P[0-6]|UP[0-6])\b", " ".join(ops))
    return syntax.ParsedRow(
        text=text, span=r.span, guard=guard, opcode=opcode, operands=ops,
        refs=[], vregs=[], raw_regs=regs, has_desc_auto=False, line=r.line,
        span_norm=r.span_norm, control=dict(r.control), word=r.word,
        pasted=getattr(r, "pasted", None), opaque=True)


def parse_clobber(text: str, line: Optional[int] = None) -> List[str]:
    """``clobber(R10, R12-R15, UR4, P0-P6)`` item list -> unit names."""
    units: List[str] = []
    for item in (p.strip() for p in text.split(",")):
        if not item:
            continue
        m = re.fullmatch(r"(UR|R|UP|P)(\d+)(?:\s*-\s*(?:\1)?(\d+))?", item)
        if m is None:
            raise _err("syntax", f"clobber({text}): '{item}' is not a register, "
                       "a predicate or a range like R10-R13", line)
        cls, a, b = m.group(1), int(m.group(2)), m.group(3)
        hi = int(b) if b is not None else a
        if hi < a:
            raise _err("syntax", f"clobber({text}): range '{item}' runs backwards", line)
        if cls in ("P", "UP") and hi > 6:
            raise _err("syntax", f"clobber({text}): {cls}{hi} does not exist "
                       "(P0-P6, UP0-UP6)", line)
        units.extend(f"{cls}{k}" for k in range(a, hi + 1))
    if not units:
        raise _err("syntax", "clobber() lists nothing", line)
    return units
