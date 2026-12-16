"""The tables of code offsets in a function's ``.nv.info.<function>`` section, and the check that an
edit of the function leaves every one of them true.

A function's ``.nv.info.<function>`` section is a run of attribute records: a format byte, an
attribute byte, then a 16-bit value or a 16-bit length and that many bytes. Several attributes are
tables of offsets into the function's code, one entry per instruction of some kind: each EXIT, each
cooperative-group instruction, each warp-wide instruction, each system call, each mbarrier
instruction, and others. The CUDA driver reads some of them at load time to apply hardware
workarounds, and tools read them. So when an edit moves code or changes an instruction, every entry
must still sit on an instruction of the kind it listed. ``cuda-edit`` (cudaparsers) carries each
entry along with its instruction; :func:`check_cubin` checks the bytes it wrote and names, in plain
sentences, everything it cannot prove:

- a table this module cannot read (an attribute that may hold code offsets but has no layout here,
  such as EIATTR_INSTR_OFFSETS) under code the edit moved or changed;
- an entry whose instruction changed kind (a listed SHFL.BFLY that became a MOV or a SHFL.IDX, an
  S2R of SR_CTAID.X that now reads SR_TID.X),
  or, for an entry that carries words about its instruction (a cooperative-group mask, a register
  map, an mbarrier record), whose instruction changed at all, unless the change is only a
  PC-relative target that still names the same instruction (:func:`_re_aimed_word`), in a
  function whose code no relocation patches (:func:`relocated`);
- an entry the edit added for a row it did not come from, or dropped for a row that survived;
- a marked copy (``COPYOF=``) not listed exactly where its original is, with its words;
- an EXIT that EIATTR_EXIT_INSTR_OFFSETS does not list, or a listed row that is no EXIT;
- a jump-table target that did not follow its row;
- an offset off an instruction boundary or past the code;
- EIATTR_COOP_GROUP_MASK_REGIDS no longer pairing one word with each cooperative-group entry.

nvcc lists, for most tables, only some instructions of a kind (the SHFLs that came from cooperative
groups, the warp-wide instructions it generated itself), so those tables cannot be recomputed from
the code alone. They are checked against the input's tables, carried through the edit's row map;
EIATTR_EXIT_INSTR_OFFSETS lists every EXIT and is checked against the code as well. The check
judges what the edit changed: a row the edit left as it was (its control bits aside) keeps what the
input said about it.

``LAYOUTS`` mirrors ``nvinfo::offset_layout`` in cudaparsers/src/nvinfo.rs, the tables cuda-edit
rewrites, and ``NO_CODE_OFFSETS`` the attributes known to hold none. The census behind both is in
cudaparsers/EDITING.md section 5.
"""
from __future__ import annotations

import re
import struct
from typing import Callable, Dict, List, NamedTuple, Optional, Sequence

from . import ctrl as _ctrl
from . import elf_sections

INSTR_BYTES = 16
_SIZED = 4                  # the record format with a payload; 1 to 3 hold their value in the header

EXIT = 0x1c
COOP_GROUP = 0x28
COOP_MASKS = 0x29
BRANCH_TARGETS = 0x34       # (branch, reserved, n, targets[n]) records

#: attribute -> (record words, the word of each record that is a code offset)
LAYOUTS: Dict[int, tuple] = {
    0x03: (1, 0),   # JUMPTABLE_RELOCS
    0x1c: (1, 0),   # EXIT_INSTR_OFFSETS
    0x1d: (1, 0),   # S2RCTAID_INSTR_OFFSETS
    0x25: (1, 0),   # LD_CACHEMOD_INSTR_OFFSETS
    0x27: (1, 0),   # ATOM_SYS_INSTR_OFFSETS
    0x28: (1, 0),   # COOP_GROUP_INSTR_OFFSETS
    0x2d: (1, 0),   # ATOMF16_EMUL_INSTR_OFFSETS
    0x31: (1, 0),   # INT_WARP_WIDE_INSTR_OFFSETS
    0x3a: (1, 0),   # COROUTINE_RESUME_ID_OFFSETS
    0x46: (1, 0),   # SYSCALL_OFFSETS
    0x65: (1, 0),   # IGNOREOOB_CP_ASYNC_BULK_INSTR_OFFSETS
    0x2e: (2, 0),   # ATOM16_EMUL_INSTR_REG_MAP: (offset, register map)
    0x44: (2, 0),   # UNUSED_LOAD_BYTE_OFFSET: (offset, byte mask)
    0x55: (2, 1),   # ANNOTATIONS: (kind, offset)
    0x39: (4, 0),   # MBARRIER_INSTR_OFFSETS: 16-byte records
    0x40: (3, 0),   # INSTR_REG_MAP: 12-byte records
}

NAMES: Dict[int, str] = {
    0x03: "EIATTR_JUMPTABLE_RELOCS", 0x1c: "EIATTR_EXIT_INSTR_OFFSETS",
    0x1d: "EIATTR_S2RCTAID_INSTR_OFFSETS", 0x25: "EIATTR_LD_CACHEMOD_INSTR_OFFSETS",
    0x27: "EIATTR_ATOM_SYS_INSTR_OFFSETS", 0x28: "EIATTR_COOP_GROUP_INSTR_OFFSETS",
    0x29: "EIATTR_COOP_GROUP_MASK_REGIDS", 0x2d: "EIATTR_ATOMF16_EMUL_INSTR_OFFSETS",
    0x2e: "EIATTR_ATOM16_EMUL_INSTR_REG_MAP", 0x31: "EIATTR_INT_WARP_WIDE_INSTR_OFFSETS",
    0x34: "EIATTR_INDIRECT_BRANCH_TARGETS", 0x39: "EIATTR_MBARRIER_INSTR_OFFSETS",
    0x3a: "EIATTR_COROUTINE_RESUME_ID_OFFSETS", 0x40: "EIATTR_INSTR_REG_MAP",
    0x44: "EIATTR_UNUSED_LOAD_BYTE_OFFSET", 0x46: "EIATTR_SYSCALL_OFFSETS",
    0x55: "EIATTR_ANNOTATIONS", 0x65: "EIATTR_IGNOREOOB_CP_ASYNC_BULK_INSTR_OFFSETS",
    0x6c: "EIATTR_INSTR_OFFSETS",
}

#: 16-bit and sized attributes known to hold no code offset: seen in the CUDA 13.4 and 13.5 corpora
#: (78,198 cubins) with no word nvdisasm 13.5 prints as a code label, or a size or a parameter
#: offset by name. A record with no value or a one-byte value cannot hold one.
NO_CODE_OFFSETS = frozenset({
    0x05,   # MAX_THREADS
    0x0a,   # PARAM_CBANK
    0x0b,   # SMEM_PARAM_OFFSETS
    0x0c,   # CBANK_PARAM_OFFSETS
    0x0f,   # EXTERNS
    0x10,   # REQNTID
    0x11,   # FRAME_SIZE
    0x12,   # MIN_STACK_SIZE
    0x17,   # KPARAM_INFO
    0x18,   # SMEM_PARAM_SIZE
    0x19,   # CBANK_PARAM_SIZE
    0x1b,   # MAXREG_COUNT
    0x1e,   # CRS_STACK_SIZE
    0x23,   # MAX_STACK_SIZE
    0x29,   # COOP_GROUP_MASK_REGIDS: one word per COOP_GROUP entry, checked as such
    0x2f,   # REGCOUNT
    0x36,   # SW_WAR
    0x37,   # CUDA_API_VERSION
    0x38,   # NUM_MBARRIERS
    0x3d,   # CTA_PER_CLUSTER
    0x3f,   # MAX_CLUSTER_RANK
    0x45,   # KPARAM_INFO_V2
    0x4f,   # AT_ENTRY_FRAGMENTS
    0x50,   # SPARSE_MMA_MASK
    0x5f,   # MERCURY_ISA_VERSION
    0x64,   # MIN_PER_CTA_MEMORY_SIZE
    0x66,   # LANGUAGE
    0x68,   # GRID_ATTRIBUTES
    0x6b,   # NVSAL_SW_WAR
})


class Record(NamedTuple):
    fmt: int
    attr: int
    payload: bytes          # the sized payload, or the 2 value bytes of formats 1 to 3


def records(info: bytes) -> List[Record]:
    """The records of one ``.nv.info`` section body. Raises ValueError for a body that does not
    divide into whole records (a cut record, an unknown format byte, or a sized payload that is not
    whole words where a table would need them)."""
    out: List[Record] = []
    j = 0
    while j < len(info):
        if j + 4 > len(info) or not 1 <= info[j] <= _SIZED:
            raise ValueError("the .nv.info body does not divide into records at byte %d" % j)
        if info[j] == _SIZED:
            size = struct.unpack_from("<H", info, j + 2)[0]
            if j + 4 + size > len(info):
                raise ValueError("a .nv.info record at byte %d runs past the section" % j)
            out.append(Record(info[j], info[j + 1], bytes(info[j + 4:j + 4 + size])))
            j += 4 + size
        else:
            out.append(Record(info[j], info[j + 1], bytes(info[j + 2:j + 4])))
            j += 4
    return out


def name(attr: int) -> str:
    return NAMES.get(attr, "attribute %#04x" % attr)


def _words(rec: Record) -> List[int]:
    if len(rec.payload) % 4:
        raise ValueError("%s holds %d bytes, not whole words" % (name(rec.attr), len(rec.payload)))
    return list(struct.unpack("<%dI" % (len(rec.payload) // 4), rec.payload))


def holds_no_code_offset(fmt: int, attr: int) -> bool:
    """Whether a record of this format and attribute is known to hold no code offset, as cuda-edit
    rules it (cudaparsers nvinfo::holds_no_code_offset): a record with no value or a one-byte value
    (formats 1 and 2) holds none, and a 16-bit or sized one (formats 3 and 4) holds none when its
    attribute is in NO_CODE_OFFSETS."""
    return fmt < 3 or attr in NO_CODE_OFFSETS


def refuses_move(fmt: int, attr: int) -> bool:
    """Whether a record of this format and attribute keeps a function's code from moving: it has no
    layout here and is not known to hold no code offset (cudaparsers nvinfo::refuses_move). It reads
    the format and the attribute only."""
    return attr not in LAYOUTS and attr != BRANCH_TARGETS and not holds_no_code_offset(fmt, attr)


def unreadable(recs: Sequence[Record]) -> List[Record]:
    """The records that may hold code offsets this module cannot read: each record that
    :func:`refuses_move`, wherever it is and whatever its payload."""
    return [r for r in recs if refuses_move(r.fmt, r.attr)]


class Entry(NamedTuple):
    offset: int
    rest: tuple             # the record's other words, which describe the instruction


def tables(recs: Sequence[Record]) -> Dict[int, List[Entry]]:
    """``{attribute: [Entry]}`` of every table with a layout, in record order. The branch of an
    EIATTR_INDIRECT_BRANCH_TARGETS record is an entry of that attribute; its targets are entries
    of ``-BRANCH_TARGETS``, places control can go rather than instructions of a kind."""
    out: Dict[int, List[Entry]] = {}
    for rec in recs:
        if rec.fmt != _SIZED:
            continue
        if rec.attr in LAYOUTS:
            stride, at = LAYOUTS[rec.attr]
            words = _words(rec)
            if len(words) % stride:
                raise ValueError("%s holds %d words, not whole %d-word records"
                                 % (name(rec.attr), len(words), stride))
            for k in range(0, len(words), stride):
                rec_words = words[k:k + stride]
                out.setdefault(rec.attr, []).append(
                    Entry(rec_words[at], tuple(rec_words[:at] + rec_words[at + 1:])))
        elif rec.attr == BRANCH_TARGETS:
            words = _words(rec)
            k = 0
            while k < len(words):
                if k + 3 > len(words) or k + 3 + words[k + 2] > len(words):
                    raise ValueError("an EIATTR_INDIRECT_BRANCH_TARGETS record is cut short")
                n = words[k + 2]
                out.setdefault(BRANCH_TARGETS, []).append(Entry(words[k], (words[k + 1], n)))
                for t in words[k + 3:k + 3 + n]:
                    out.setdefault(-BRANCH_TARGETS, []).append(Entry(t, ()))
                k += 3 + n
    return out


def masks(recs: Sequence[Record]) -> Optional[List[int]]:
    """The words of EIATTR_COOP_GROUP_MASK_REGIDS, or None when the section has none."""
    found = [r for r in recs if r.attr == COOP_MASKS and r.fmt == _SIZED]
    return [w for r in found for w in _words(r)] if found else None


def _carries_words(attr: int, has_masks: bool) -> bool:
    """Whether a table's entries carry words about their instruction beyond its kind, so any
    change to the instruction may make them wrong. A cooperative-group entry does while
    EIATTR_COOP_GROUP_MASK_REGIDS exists: its word describes the instruction (ptxas writes
    0x500000f for a BAR.SYNC R13, R13 and 0xffffffff for a BAR.SYNC 0x0)."""
    if attr == COOP_GROUP:
        return has_masks
    return attr in LAYOUTS and LAYOUTS[attr][0] > 1


def branch_targets(recs: Sequence[Record]) -> Dict[int, List[List[int]]]:
    """``{branch offset: [targets of each EIATTR_INDIRECT_BRANCH_TARGETS record at it]}``."""
    out: Dict[int, List[List[int]]] = {}
    for rec in recs:
        if rec.fmt == _SIZED and rec.attr == BRANCH_TARGETS:
            words, k = _words(rec), 0
            while k + 3 <= len(words):
                n = words[k + 2]
                out.setdefault(words[k], []).append(words[k + 3:k + 3 + n])
                k += 3 + n
    return out


def _body(word: int) -> int:
    """An instruction word without its control bits."""
    return word & ~_ctrl.CTRL_MASK


def code_words(text: bytes) -> List[int]:
    return [int.from_bytes(text[i:i + INSTR_BYTES], "little")
            for i in range(0, len(text) - INSTR_BYTES + 1, INSTR_BYTES)]


Decoder = Callable[[List[int]], List[Optional[str]]]


_SPECIAL_REGISTER = re.compile(r"\bSR_[A-Za-z0-9_.]+")      # SR_CTAID.X, SR_CgaCtaId


def kind(text: str) -> str:
    """What a table entry says its instruction is: the opcode with its modifiers, without the
    predicate, and every special register it names, since a table can list one by what it reads
    (EIATTR_S2RCTAID_INSTR_OFFSETS lists the S2Rs of SR_CTAID.*):
    ``@P0 SHFL.BFLY PT, R3, R2, 0x1, 0x1f ;`` -> ``SHFL.BFLY``; ``S2R R2, SR_CTAID.X ;`` ->
    ``S2R SR_CTAID.X``."""
    words = text.split()
    if words and words[0].startswith("@"):
        words = words[1:]
    if not words:
        return ""
    return " ".join([words[0].rstrip(";")] + _SPECIAL_REGISTER.findall(" ".join(words[1:])))


def is_exit_kind(kind_: str) -> bool:
    return kind_.split(None, 1)[0].split(".")[0] == "EXIT" if kind_ else False


def _re_aimed(was: Optional[str], now: Optional[str], old_pc: int, new_pc: int,
              origin_row: Dict[int, int]) -> bool:
    """Whether ``now``, the output row at ``new_pc``, is ``was``, the input row at ``old_pc``, with
    nothing changed but a PC-relative target that still names the same instruction. Both are
    nvdisasm's whole text of the word read at offset 0, where a target reads as its distance from
    the row (``CALL.REL.NOINC 0x140``, ``@!P0 BRA -0x1d0``), so the row at pc ``p`` transfers to
    ``p`` plus it. The guard, the opcode with its modifiers and every other operand must be equal,
    and the row map (``origin_row``: input offset to output row) must place the input's target row
    exactly on the output's target. Rows inserted between a call and its callee move the two apart,
    and the edit lane re-aims the call's displacement."""
    from .sass_text import PCREL_RE
    a, b = PCREL_RE.match(was or ""), PCREL_RE.match(now or "")
    if a is None or b is None or (a.group("head"), a.group("tail")) != (b.group("head"), b.group("tail")):
        return False
    try:
        old_target, new_target = old_pc + int(a.group("target"), 0), new_pc + int(b.group("target"), 0)
    except ValueError:
        return False                    # a symbol, which names no row here
    row = origin_row.get(old_target)
    return row is not None and row * INSTR_BYTES == new_target


def _re_aimed_word(texts: Decoder, was_word: int, now_word: int, old_pc: int, new_pc: int,
                   origin_row: Dict[int, int]) -> bool:
    """:func:`_re_aimed` of two words as ``texts`` reads them, and every bit that differs between
    them (control bits aside) moves the target nvdisasm prints: with that one bit flipped, either
    word reads as the same instruction with another target. Equal texts alone would pass a changed
    bit that nvdisasm does not print (sm_89 hides a descriptor register, for one). This is as far
    as nvdisasm's reading goes: a bit of the target that also meant something nvdisasm never
    prints would pass, and no decoder could show it."""
    from .sass_text import PCREL_RE
    differ = _body(was_word) ^ _body(now_word)
    flips = [word ^ (1 << b) for word in (was_word, now_word)
             for b in range(differ.bit_length()) if differ >> b & 1]
    got = texts([was_word, now_word] + flips)
    if len(got) != 2 + len(flips) or not _re_aimed(got[0], got[1], old_pc, new_pc, origin_row):
        return False
    was = PCREL_RE.match(got[0])
    half = len(flips) // 2
    for k, text in enumerate(got[2:]):
        near = PCREL_RE.match(got[k >= half])        # the word this flip was made from
        m = PCREL_RE.match(text or "")
        if m is None or (m.group("head"), m.group("tail")) != (was.group("head"), was.group("tail")) \
                or m.group("target") == near.group("target"):
            return False
    return True


def check_function(function: str, before_text: bytes, after_text: bytes, before_info: bytes,
                   after_info: bytes, rows: Sequence[Optional[int]], kinds: Decoder,
                   copies: Optional[Dict[int, int]] = None,
                   texts: Optional[Decoder] = None) -> List[str]:
    """What is wrong with the tables of ``function`` after an edit, as plain sentences; [] when
    every table is still true. ``rows[i]`` is the input offset the output's row ``i`` came from
    (None for a new row), and ``kinds(words)`` gives each word's :func:`kind` (``EXIT``,
    ``SHFL.BFLY``, ``S2R SR_CTAID.X``), None for a word it cannot read. Every EXIT must be
    listed, an inline-SASS raw word's too (owner ruling 2026-11-19, INLINE_SASS_RAW.md section 0a
    item 2). ``copies`` maps a new row to the input offset it copies verbatim (``COPYOF=`` in the
    .map): such a row must hold its
    original's instruction and be listed exactly where the original is, with its words.
    ``texts(words)`` gives nvdisasm's whole text of each word read at offset 0
    (:func:`nvdisasm_texts`), by which a kept row whose entry carries words may have its
    PC-relative target re-aimed (:func:`_re_aimed_word`); without it no such row may change at
    all."""
    try:
        brecs, arecs = records(before_info), records(after_info)
        btab, atab = tables(brecs), tables(arecs)
        bmasks, amasks = masks(brecs), masks(arecs)
        btargets, atargets = branch_targets(brecs), branch_targets(arecs)
    except ValueError as exc:
        return ["%s: its .nv.info section cannot be read (%s), so whether its tables still hold "
                "cannot be judged" % (function, exc)]
    bw, aw = code_words(before_text), code_words(after_text)
    if len(rows) != len(aw):
        return ["%s: the edit's row map has %d rows for %d instructions" % (function, len(rows), len(aw))]
    origin_row = {}
    for i, o in enumerate(rows):
        if o is not None:
            if o % INSTR_BYTES or not 0 <= o // INSTR_BYTES < len(bw) or o in origin_row:
                return ["%s: the edit's row map names input offset %#x badly" % (function, o)]
            origin_row[o] = i
    copies = dict(copies or {})
    for i, o in copies.items():
        if not 0 <= i < len(rows) or rows[i] is not None or o % INSTR_BYTES \
                or not 0 <= o // INSTR_BYTES < len(bw):
            return ["%s: the edit's row map names a copy badly (row %d, original %#x)" % (function, i, o)]
    moved = len(aw) != len(bw) or any(o != i * INSTR_BYTES for i, o in enumerate(rows))
    changed = {i for i, o in enumerate(rows) if o is None or _body(aw[i]) != _body(bw[o // INSTR_BYTES])}

    # a table this module cannot read: no code under it may move or change
    hidden = unreadable(brecs) + unreadable(arecs)
    if hidden and (moved or changed):
        return ["%s: its .nv.info holds %s (%d bytes), which may list code offsets that this edit "
                "cannot rewrite, so its code may only keep its place and its instructions (control "
                "bits aside)" % (function, name(hidden[0].attr), len(hidden[0].payload))]

    problems: List[str] = []
    listed_anywhere = {e.offset for attr, es in btab.items() if attr > 0 and attr != BRANCH_TARGETS
                       for e in es}
    # a copy of a listed row must be that instruction as nvdisasm reads it: its bits may differ where
    # the assembler re-encodes what nvdisasm hides (sm_89's descriptor register, restored after the
    # apply) or a relative call is rebaked to reach the same function
    listed_copies = [(i, o) for i, o in sorted(copies.items()) if o in listed_anywhere]
    if listed_copies:
        got = kinds([aw[i] for i, _o in listed_copies] + [bw[o // INSTR_BYTES] for _i, o in listed_copies])
        for (i, o), now, was in zip(listed_copies, got, got[len(listed_copies):]):
            if now is None or now != was:
                problems.append("%s: the row at %#x says it copies the row at %#x, which a table lists, "
                                "but holds %s, not %s" % (function, i * INSTR_BYTES, o,
                                                          now or "a word nvdisasm cannot read", was))
    # what each table says now: an unchanged row keeps what the input said of it, so only a
    # changed or new listed row, and the input rows they came from, are decoded
    checks = []                         # (attr, output row, the input entry it came from, or None)
    need_after = set(changed)
    need_before = {rows[i] // INSTR_BYTES for i in changed if rows[i] is not None}
    for attr in sorted(set(btab) | set(atab), key=abs):
        label = name(abs(attr)) + (" (a target)" if attr < 0 else "")
        before, after = btab.get(attr, []), atab.get(attr, [])
        bad = [e for e in after if e.offset % INSTR_BYTES or e.offset >= len(after_text)]
        for e in bad:
            problems.append("%s: %s lists offset %#x, which is %s" % (
                function, label, e.offset, "past the code" if e.offset >= len(after_text)
                else "not on an instruction"))
        if bad or attr < 0:
            continue                    # a target may be any instruction; where it went is below
        before_at: Dict[int, List[Entry]] = {}
        for e in before:
            before_at.setdefault(e.offset, []).append(e)
        after_at: Dict[int, List[Entry]] = {}
        for e in after:
            after_at.setdefault(e.offset, []).append(e)
        for off, entries in sorted(after_at.items()):
            i = off // INSTR_BYTES
            o = rows[i]
            if o is None and i in copies:
                if attr != BRANCH_TARGETS:      # a copied jump table is jtcopy's to declare
                    was = before_at.get(copies[i])
                    if not was:
                        problems.append("%s: the copy at %#x of the row at %#x is listed in %s, "
                                        "which does not list the original" % (function, off, copies[i], label))
                    # cuda-edit lists a copy once in a plain list, and repeats each record of a
                    # strided one, so an original listed twice gives one entry or two of the same words
                    elif {e.rest for e in entries} != {e.rest for e in was}:
                        problems.append("%s: %s's entry for the copy at %#x of the row at %#x does "
                                        "not repeat the original's words" % (function, label, off, copies[i]))
                continue
            if o is None:
                if attr != EXIT:
                    checks.append((attr, i, None))
                    need_before.update(b // INSTR_BYTES for b in before_at
                                       if b % INSTR_BYTES == 0 and b < len(before_text))
                continue
            was = before_at.get(o)
            if not was:
                problems.append("%s: the row at %#x came from %#x, which %s did not list, yet it "
                                "is listed now" % (function, off, o, label))
            elif sorted(e.rest for e in entries) != sorted(e.rest for e in was):
                problems.append("%s: %s's entry for the row at %#x (from %#x) changed its other "
                                "words" % (function, label, off, o))
            elif i in changed and attr != EXIT:     # the EXIT check below judges EXITs
                checks.append((attr, i, was[0]))
        for o in before_at:
            if o in origin_row and origin_row[o] * INSTR_BYTES not in after_at:
                problems.append("%s: the row from %#x is still in the code but %s no longer lists "
                                "it" % (function, o, label))
        if attr == BRANCH_TARGETS:
            continue
        # a copy is listed where its original is
        for i, o in sorted(copies.items()):
            if o in before_at and i * INSTR_BYTES not in after_at:
                problems.append("%s: the copy at %#x of the row at %#x is not listed in %s, which "
                                "lists the original" % (function, i * INSTR_BYTES, o, label))

    # a jump table's targets follow their rows
    for off, records_now in sorted(atargets.items()):
        o = rows[off // INSTR_BYTES] if off % INSTR_BYTES == 0 and off < len(after_text) else None
        if o is None or o not in btargets:
            continue                    # a new branch: its targets are the edit's own
        want = []
        for targets in btargets[o]:
            moved_to = [origin_row.get(t) for t in targets]
            if None in moved_to:
                problems.append("%s: the indirect branch at %#x (from %#x) keeps a jump-table target "
                                "the edit deleted" % (function, off, o))
                break
            want.append([k * INSTR_BYTES for k in moved_to])
        else:
            if sorted(want) != sorted(records_now):
                problems.append("%s: EIATTR_INDIRECT_BRANCH_TARGETS's targets for the branch at %#x "
                                "(from %#x) did not follow their rows" % (function, off, o))

    bi, ai = sorted(need_before), sorted(need_after)
    got = kinds([bw[k] for k in bi] + [aw[k] for k in ai]) if bi or ai else []
    was_op = dict(zip(bi, got[:len(bi)]))
    now_op = dict(zip(ai, got[len(bi):]))

    for attr, i, old in checks:
        label = name(attr)
        now = now_op.get(i)
        if old is None:
            if _carries_words(attr, bmasks is not None):
                problems.append("%s: the new row at %#x is listed in %s, whose entries carry "
                                "words about their instruction that the edit cannot know"
                                % (function, i * INSTR_BYTES, label))
            elif now is None or now not in {was_op.get(b.offset // INSTR_BYTES) for b in btab.get(attr, [])}:
                problems.append("%s: the new row at %#x (%s) is listed in %s, which lists no such "
                                "instruction in the input" % (function, i * INSTR_BYTES, now or "?", label))
            continue
        was = was_op.get(old.offset // INSTR_BYTES)
        if now is None or was is None or now != was:
            problems.append(
                "%s: the row at %#x (from %#x) is listed in %s as %s, but now holds %s, so the "
                "table would name an instruction that is no longer there; keep a %s in that row, "
                "or delete the row"
                % (function, i * INSTR_BYTES, old.offset, label, was or "an instruction",
                   now or "a word nvdisasm cannot read", was or "it"))
        elif _carries_words(attr, bmasks is not None) and not (
                texts is not None and _re_aimed_word(texts, bw[old.offset // INSTR_BYTES], aw[i],
                                                     old.offset, i * INSTR_BYTES, origin_row)):
            problems.append(
                "%s: the row at %#x (from %#x) is listed in %s with words that describe the "
                "instruction, and the edit changed the instruction, so those words may no longer "
                "hold; change only its control bits, or delete the row"
                % (function, i * INSTR_BYTES, old.offset, label))

    # every EXIT is listed, and every listed row is an EXIT
    exits_listed = {e.offset for e in atab.get(EXIT, [])}
    for i in sorted(changed):
        now = now_op.get(i)
        if now is None:
            problems.append("%s: nvdisasm cannot read the changed row at %#x, so whether it is an "
                            "EXIT cannot be judged" % (function, i * INSTR_BYTES))
            continue
        is_exit = is_exit_kind(now)
        if is_exit and i * INSTR_BYTES not in exits_listed:
            problems.append("%s: the row at %#x is an EXIT that EIATTR_EXIT_INSTR_OFFSETS does not "
                            "list" % (function, i * INSTR_BYTES))
        elif not is_exit and i * INSTR_BYTES in exits_listed:
            problems.append("%s: EIATTR_EXIT_INSTR_OFFSETS lists %#x, which now holds %s"
                            % (function, i * INSTR_BYTES, now))

    # one mask word per cooperative-group entry, each with its own instruction
    if bmasks is not None:
        bcoop, acoop = btab.get(COOP_GROUP, []), atab.get(COOP_GROUP, [])
        want = None
        if len(bmasks) == len(bcoop):
            # an offset listed twice: each kept entry keeps its own word, in order, and a copy takes
            # the first entry's word, as cuda-edit does
            at_offset: Dict[int, List[int]] = {}
            for n, e in enumerate(bcoop):
                at_offset.setdefault(e.offset, []).append(n)
            seen: Dict[int, int] = {}
            want = []
            for k in (e.offset // INSTR_BYTES for e in acoop):
                kept = rows[k] if k < len(rows) else None
                if kept is not None:
                    j = seen.get(kept, 0)
                    seen[kept] = j + 1
                    ns = at_offset.get(kept, [])
                    n = ns[j] if j < len(ns) else None
                else:
                    n = at_offset.get(copies.get(k), [None])[0] if k < len(rows) else None
                if n is None:
                    want = None
                    break
                want.append(bmasks[n])
        elif [rows[e.offset // INSTR_BYTES] for e in acoop] == [e.offset for e in bcoop]:
            want = bmasks           # unpaired in the input: only an unchanged list keeps them
        if want is None or amasks != want:
            if len(amasks or ()) == len(acoop):
                problems.append("%s: EIATTR_COOP_GROUP_MASK_REGIDS no longer holds each "
                                "cooperative-group instruction's own word" % function)
            else:
                problems.append(
                    "%s: EIATTR_COOP_GROUP_MASK_REGIDS has %d words for the %d entries of "
                    "EIATTR_COOP_GROUP_INSTR_OFFSETS, which no longer pair one word with each "
                    "cooperative-group instruction" % (function, len(amasks or ()), len(acoop)))
    return problems


def functions(cubin: bytes) -> Dict[str, tuple]:
    """``{function: (code, info)}`` of a cubin's bytes, for each function whose code is one
    ``.text.<function>`` section; ``info`` is b"" when it has no ``.nv.info.<function>``. Raises
    ValueError for bytes that are no ELF64 cubin, or a section that does not lie inside them."""
    secs = elf_sections.sections(cubin, named=True)
    out: Dict[str, list] = {}
    for s in secs:
        for prefix, k in ((".text.", 0), (".nv.info.", 1)):
            if s.name.startswith(prefix):
                if s.offset + s.size > len(cubin):
                    raise ValueError("section %s does not lie inside the cubin" % s.name)
                slot = out.setdefault(s.name[len(prefix):], [None, None])
                if slot[k] is not None:
                    raise ValueError("two %s sections" % s.name)
                slot[k] = bytes(cubin[s.offset:s.offset + s.size])
    return {f: (code, info or b"") for f, (code, info) in out.items() if code is not None}


#: SHT_RELA, SHT_REL and SHT_RELR, and NVIDIA's own: the type of `.nv.resolvedrela.text.<f>` and
#: the Mercury RELA
_RELOCATION_TYPES = frozenset((4, 9, 19, 0x70000003, 0x70000082))
#: what a relocation section is called, NVIDIA's own kinds included (`.nv.resolvedrela.text.<f>`)
_RELOCATION_NAMES = (".rel", ".nv.rel", ".nv.resolvedrel", ".nv.merc.rel")
#: the cubin's table of what each relocation type does (two 8-byte entries in a small sm_89
#: cubin): it has no symbol table and no target (``sh_link`` and ``sh_info`` 0) and patches nothing
_RELOCATION_ACTIONS = (".nv.rel.action", 0x7000000b)       # its name and its type


def relocated(cubin: bytes) -> Optional[set]:
    """The functions whose code a relocation patches, so that a word of theirs may hold a
    placeholder or an addend where a target would be. A relocation section is one by its type or by
    its name (an empty one aside, and the table of relocation actions), and it patches the section
    its ``sh_info`` names: each ``.text.<function>`` named so is in the set, and so is each that
    such a section's own name ends in (a Mercury one aside, which is named for the
    ``.nv.capmerc.text.<function>`` it patches). None when a relocation section's ``sh_info`` names
    no section of the cubin (index 0 included), because it may then patch any function. Raises
    ValueError as :func:`functions` does."""
    secs = elf_sections.sections(cubin, named=True)
    out = set()
    for s in secs:
        if not s.size or (s.type not in _RELOCATION_TYPES and not s.name.startswith(_RELOCATION_NAMES)):
            continue
        if (s.name, s.type) == _RELOCATION_ACTIONS and not s.link and not s.info:
            continue
        if not 0 < s.info < len(secs):
            return None
        target = secs[s.info].name
        if target.startswith(".text."):
            out.add(target[len(".text."):])
        if ".text." in s.name and not s.name.startswith(".nv.merc."):
            out.add(s.name.split(".text.", 1)[1])
    return out


def nvdisasm_texts(arch: str) -> Decoder:
    """nvdisasm's whole text of each word, read at offset 0, through rsi_core.nvdisasm.words (its
    answers kept in the shared store); None for a word nvdisasm cannot read."""
    def decode(words: List[int]) -> List[Optional[str]]:
        from . import nvdisasm as _nvd      # on the first decode: most edits decode nothing
        return _nvd.words(words, arch) if words else []
    return decode


def nvdisasm_kinds(arch: str) -> Decoder:
    """A decoder for :func:`check_function`: the :func:`kind` of each of :func:`nvdisasm_texts`."""
    texts = nvdisasm_texts(arch)

    def decode(words: List[int]) -> List[Optional[str]]:
        return [None if t is None else kind(t) for t in texts(words)]
    return decode


def cubin_arch(cubin: bytes) -> Optional[str]:
    """``sm_<n>`` with the ``a`` suffix from sm_90 on, from the ELF header, for nvdisasm; None for
    bytes that are no CUDA ELF64. The SM sits in e_flags byte 1 of a cubin with OS/ABI 0x41 (ELF ABI
    version 8, CUDA 13), and in byte 0 of one with OS/ABI 0x33 (version 7, older toolkits)."""
    head = bytes(cubin[:0x34])
    if len(head) < 0x34 or head[:4] != b"\x7fELF" or head[4] != 2:
        return None
    sm = head[0x30] if head[7] == 0x33 else head[0x31]
    if not sm:
        return None
    return "sm_%d%s" % (sm, "a" if sm >= 90 else "")


def _map_int(token: str) -> Optional[int]:
    """A .map number as cuda-edit reads one (toolchain/map_file.rs parse_u32): hex after
    ``0x``, else decimal, leading zeroes and all."""
    try:
        return int(token[2:], 16) if token.startswith("0x") else int(token, 10)
    except ValueError:
        return None


def _map_row_lines(text: str):
    """``(input offset, or None for a new row; the line's other tokens)`` for each instruction line
    of a cuda-edit ``.map`` (its grammar is cudaparsers/src/toolchain/map_file.rs). Header lines
    (``regcount 64``, ``jtcopy ...``) and ``#`` comments name no row."""
    for raw in text.splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        head, *rest = line.split()
        if head == "new":
            yield None, rest
        elif _map_int(head) is not None:
            yield _map_int(head), rest
        # else a header


def map_rows(text: str) -> List[Optional[int]]:
    """The row map of a cuda-edit ``.map``: for each instruction line, the input offset it names,
    or None for a ``new`` row."""
    return [origin for origin, _rest in _map_row_lines(text)]


def map_copies(text: str) -> Dict[int, int]:
    """``{row: input offset}`` of the ``new`` rows of a cuda-edit ``.map`` that name the row they
    copy verbatim (``new ... COPYOF=0x1d0``). Raises ValueError for a COPYOF that is no number or not
    16-byte aligned, as cuda-edit does; whether it lies in the input body is check_function's to
    judge, which knows the body."""
    out: Dict[int, int] = {}
    for row, (origin, rest) in enumerate(_map_row_lines(text)):
        for token in rest if origin is None else ():
            if token.startswith("COPYOF="):
                of = _map_int(token[len("COPYOF="):])
                if of is None or of % INSTR_BYTES:
                    raise ValueError("row %d names a copy badly: %r" % (row, token))
                out[row] = of
    return out


def check_alone(function: str, code: bytes, info: bytes, kinds: Decoder) -> List[str]:
    """The tables of a function that no edit produced (a whole replacement cubin), judged by its own
    code: every entry sits on an instruction, EIATTR_EXIT_INSTR_OFFSETS lists exactly the EXITs, and
    EIATTR_COOP_GROUP_MASK_REGIDS holds one word per cooperative-group entry. The other tables list
    only some instructions of a kind, so nothing but the compiler that wrote them can say more."""
    try:
        recs = records(info)
        tab, msk = tables(recs), masks(recs)
    except ValueError as exc:
        return ["%s: its .nv.info section cannot be read (%s), so whether its tables hold cannot "
                "be judged" % (function, exc)]
    problems = ["%s: %s lists offset %#x, which is %s" % (
        function, name(abs(attr)) + (" (a target)" if attr < 0 else ""), e.offset,
        "past the code" if e.offset >= len(code) else "not on an instruction")
        for attr, entries in sorted(tab.items(), key=lambda kv: abs(kv[0])) for e in entries
        if e.offset % INSTR_BYTES or e.offset >= len(code)]
    ops = kinds(code_words(code))
    if None in ops:
        problems.append("%s: nvdisasm cannot read the row at %#x, so whether it is an EXIT cannot "
                        "be judged" % (function, ops.index(None) * INSTR_BYTES))
    exits = {i * INSTR_BYTES for i, op in enumerate(ops) if is_exit_kind(op)}
    listed = {e.offset for e in tab.get(EXIT, [])}
    for off in sorted(exits - listed):
        problems.append("%s: the row at %#x is an EXIT that EIATTR_EXIT_INSTR_OFFSETS does not list"
                        % (function, off))
    for off in sorted(listed - exits):
        if off % INSTR_BYTES == 0 and off < len(code):
            problems.append("%s: EIATTR_EXIT_INSTR_OFFSETS lists %#x, which holds %s"
                            % (function, off, ops[off // INSTR_BYTES]))
    if msk is not None and len(msk) != len(tab.get(COOP_GROUP, [])):
        problems.append("%s: EIATTR_COOP_GROUP_MASK_REGIDS has %d words for the %d entries of "
                        "EIATTR_COOP_GROUP_INSTR_OFFSETS" % (function, len(msk), len(tab.get(COOP_GROUP, []))))
    return problems


def _decoder_for(cubin: bytes, kinds: Optional[Decoder]) -> Optional[Decoder]:
    if kinds is not None:
        return kinds
    arch = cubin_arch(cubin)
    return nvdisasm_kinds(arch) if arch else None


def _inherited_problems(function: str, bcode: bytes, code: bytes, binfo: bytes, info: bytes,
                        kinds: Decoder) -> List[str]:
    """What a replacement function gets wrong in the tables it carries over from the input unchanged:
    each offset such a table lists must still hold the input's instruction kind there and, for an
    entry with words about its instruction, the input's instruction; a table no edit can read must
    not sit over changed code. (The EXIT table is check_alone's, exactly.)"""
    try:
        brecs, arecs = records(binfo), records(info)
        btab, atab, amasks = tables(brecs), tables(arecs), masks(arecs)
    except ValueError:
        return []                       # check_alone names it
    bw, aw = code_words(bcode), code_words(code)
    code_changed = len(bw) != len(aw) or any(_body(x) != _body(y) for x, y in zip(bw, aw))
    if not code_changed:
        return []
    carried = [r for r in unreadable(arecs) if r in brecs]
    if carried:
        return ["%s: its .nv.info carries %s over from the input, which may list code offsets, and "
                "the replacement changed the code" % (function, name(carried[0].attr))]
    changed = sorted({(attr, e.offset // INSTR_BYTES) for attr, entries in atab.items()
                      if attr > 0 and attr != EXIT and btab.get(attr) == entries for e in entries
                      if e.offset % INSTR_BYTES == 0 and e.offset // INSTR_BYTES < min(len(bw), len(aw))
                      and _body(bw[e.offset // INSTR_BYTES]) != _body(aw[e.offset // INSTR_BYTES])})
    if not changed:
        return []
    ks = sorted({k for _attr, k in changed})
    got = kinds([bw[k] for k in ks] + [aw[k] for k in ks])
    was, now = dict(zip(ks, got[:len(ks)])), dict(zip(ks, got[len(ks):]))
    problems = []
    for attr, k in changed:
        if was[k] is None or now[k] != was[k]:
            problems.append("%s: %s lists %#x, as the input did when it held %s there, but the "
                            "replacement holds %s" % (function, name(attr), k * INSTR_BYTES,
                                                      was[k] or "a word nvdisasm cannot read", now[k] or "a word nvdisasm cannot read"))
        elif _carries_words(attr, amasks is not None):
            problems.append("%s: %s lists %#x with the input's words about the instruction there, "
                            "but the replacement changed that instruction" % (function, name(attr), k * INSTR_BYTES))
    return problems


def check_replacement(before: bytes, after: bytes, kinds: Optional[Decoder] = None) -> List[str]:
    """The tables of ``after``, a whole cubin that replaces ``before`` (``install-cubin``), with no
    row map. Each changed function is judged by its own code (:func:`check_alone`), and every table
    it carries over from the input unchanged must still name what it named there
    (:func:`_inherited_problems`): a hand splice keeps the tables it inherited, whatever else in
    the .nv.info it changed."""
    try:
        bfun, afun = functions(before), functions(after)
    except ValueError as exc:
        return ["the cubin's sections cannot be read (%s), so its tables cannot be judged" % exc]
    kinds = _decoder_for(after, kinds)
    if kinds is None:
        return ["the replacement is no CUDA ELF64 cubin, so its tables cannot be judged"]
    problems: List[str] = []
    for function, (code, info) in sorted(afun.items()):
        bcode, binfo = bfun.get(function, (None, None))
        if (code, info) == (bcode, binfo):
            continue
        try:
            problems += check_alone(function, code, info, kinds)
            if bcode is not None:
                problems += _inherited_problems(function, bcode, code, binfo, info, kinds)
        except Exception as exc:     # noqa: BLE001 - a check that cannot run refuses
            problems.append("%s: the table check could not run (%s: %s)"
                            % (function, type(exc).__name__, exc))
    return problems


def _lazy_decoder(after: bytes, kinds: Optional[Decoder]) -> Decoder:
    """``kinds``, or nvdisasm for ``after``'s arch, made on the first decode: an edit of control bits
    alone decodes nothing, so it needs no arch. A decode the cubin's header cannot place raises,
    and the check reports that it could not run."""
    made: List[Decoder] = []

    def decode(words):
        if not made:
            got = _decoder_for(after, kinds)
            if got is None:
                raise ValueError("the output is no CUDA ELF64 cubin whose SM nvdisasm can read")
            made.append(got)
        return made[0](words)
    return decode


def check_cubin(before: bytes, after: bytes, rows_of: Optional[Dict[str, Sequence[Optional[int]]]] = None,
                kinds: Optional[Decoder] = None,
                copies_of: Optional[Dict[str, Dict[int, int]]] = None) -> List[str]:
    """:func:`check_function` for every function of ``after`` whose code or ``.nv.info`` differs
    from ``before``. ``rows_of`` maps a function to its row map; a function without one keeps every
    row in its place, which only an edit of the same length can. ``copies_of`` maps a function to
    its ``copies``. With no ``kinds`` given, nvdisasm reads the words, and their whole texts too
    (check_function's ``texts``). Raises nothing: what cannot be judged is a problem too."""
    try:
        bfun, afun = functions(before), functions(after)
        patched = [relocated(before), relocated(after)]
    except ValueError as exc:
        return ["the cubin's sections cannot be read (%s), so its tables cannot be judged" % exc]
    arch = cubin_arch(after) if kinds is None else None
    # no row of a function that a relocation patches is re-aimed (None: any function may be one)
    texts = nvdisasm_texts(arch) if arch and None not in patched else None
    patched = set().union(*(p or () for p in patched))
    decoder = None
    problems: List[str] = []
    for function, (code, info) in sorted(afun.items()):
        if function not in bfun:
            problems.append("%s: the edit added a function, whose tables nothing checks" % function)
            continue
        bcode, binfo = bfun[function]
        if (code, info) == (bcode, binfo):
            continue
        if not binfo and not info:
            continue                    # no .nv.info section on either side: no table to leave wrong
        if decoder is None:
            decoder = _lazy_decoder(after, kinds)
        rows = (rows_of or {}).get(function)
        if rows is None:
            if len(code) != len(bcode):
                problems.append("%s: the code changed length with no row map to judge its tables "
                                "by" % function)
                continue
            rows = [i * INSTR_BYTES for i in range(len(code) // INSTR_BYTES)]
        try:
            problems += check_function(function, bcode, code, binfo, info, rows, decoder,
                                       copies=(copies_of or {}).get(function),
                                       texts=None if function in patched else texts)
        except Exception as exc:     # noqa: BLE001 - a check that cannot run refuses
            problems.append("%s: the table check could not run (%s: %s)"
                            % (function, type(exc).__name__, exc))
    for function in sorted(set(bfun) - set(afun)):
        problems.append("%s: the edit removed a function" % function)
    return problems
