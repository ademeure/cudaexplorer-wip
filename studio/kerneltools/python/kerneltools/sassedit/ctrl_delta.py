"""Two cubins that differ only in the scheduling bits of some instruction words: the stall, yield,
barrier and wait fields (rsi_core.ctrl.SCHED_MASK, bits 105..121), not the reuse flags, which
nvdisasm prints. Every other byte is the same, so what nvdisasm said about one cubin as a whole
holds for the other once its word mode reads each changed word as legal and as the instruction
the old word was (:func:`_reads_alike`), and its listings are the other's with each changed word's
high half in its place (:func:`render`). An inline SASS edit that only moves stall counts makes such
a pair with the build before it, and the oracle gate then renders the whole-cubin pass's listing
from the other cubin's instead of running it (edit_cli.oracle_gate, :func:`judge`), from word
readings the door's store already holds, so the shortcut never runs nvdisasm. The door keeps that
listing as it keeps a run, so a later gate or cross-check over the bytes reads it as on main.

An edit that changes an instruction makes a pair whose bytes differ only inside .text words, in
any bits. The whole-cubin pass reads context around those words that word mode cannot see, so a
changed word goes to the whole pass when anything else names it: a relocation of its section,
which nvdisasm applies as it lists the word, or a value of its kernel's .nv.info section (EXIT and
other offset lists, annotations, indirect branch targets), or when it reads as PC-relative before
or after, since its target is a place in the cubin (:func:`_named`, :func:`_reads_alike`). Every
other changed word is judged as a stall-only one is, by word mode's verdict that it is legal, read
from the store or, since the assembler reads only some of the words it writes, by a word-mode
call on a fork-server decoder already up that writes nothing to the store (:func:`accepts`). Such
a variant is accepted by its words, with no listing made, so the gate keeps its bytes and judges
its next variants against them, but has no listing a stall-only variant of it could be rendered
from: that variant runs its pass.
tests/sassedit/test_ctrl_delta.py checks these claims against nvdisasm's whole-cubin pass over real
cubins of every arch, refused encodings included, and shows relocated words that word mode reads
as legal and the whole pass refuses; KernelScope's tests/test_ctrl_listing.py checks renderings
byte for byte against nvdisasm's own listings."""
from __future__ import annotations

import hashlib
import os
import re
import struct
import threading
import time

from rsi_core import ctrl as _ctrl
from rsi_core import forksafe
from rsi_core import nvdisasm as nvd

from rsi_core.elf_sections import iter_sections

# The SCHED bits of a 16-byte little-endian word, by byte: bits 105..111 are byte 13 but its bit 0,
# 112..119 are byte 14, 120..121 are the low two bits of byte 15 (reuse and above stay).
_KEEP = {13: 0x01, 14: 0x00, 15: 0xFC}
_CLEAR = {i: bytes(b & keep for b in range(256)) for i, keep in _KEEP.items()}
assert sum((0xFF & ~keep) << (8 * i) for i, keep in _KEEP.items()) == _ctrl.SCHED_MASK

_SHT_PROGBITS, _SHT_RELA, _SHT_NOBITS, _SHT_REL = 1, 4, 8, 9
_EIFMT_SVAL = 0x04          # an .nv.info record with a u16 size and that many bytes of value
# An instruction variant's word-mode call takes 5-20 ms on a decoder already up, so past a second
# the whole pass judges, and a call that ran out its time stops this process's word calls for a
# minute: a decoder that is up but not answering cost 20 s an edit. The minute's end is the
# session's (Session.words_stuck_until), as the family keeps no module state.
_WORDS_TIMEOUT_S = 1.0
_STUCK_S = 60.0
# The low 12 bits of a word are its instruction's opcode. The session keeps (binary, arch, opcode)
# of each word word mode read as PC-relative under the nvdisasm file :func:`fence` read as
# ``binary`` (Session.pc_relative_ops), so a changed word with one of them goes to the whole pass
# with no word call, which a branch edit then made before its pass anyway. A word caught by
# chance, or a reading by a binary swapped during the call and put back, only sends a word to the
# whole pass: never an accept.
_OP_BITS = 0xFFF
_TRIES = 2                  # the gated cubins an instruction variant is compared with (accepts)
_TARGET_RE = re.compile(r"^\s*\.target\s+(sm_\w+)\s*$", re.M)
_ARCH_RE = re.compile(r"sm_(\d+)[a-z]?$")
_SECTION_RE = re.compile(r"^\s*\.section\s+([^,\s]+)")
_ROW_ADDR_RE = re.compile(r"^\s*/\*([0-9a-f]+)\*/")

# The gate keeps a cubin for its variants only up to the size KernelScope renders listings for
# (nvtools._DERIVE_MAX_CUBIN_BYTES), and a session at most _KEEP_TOTAL bytes of them, the oldest key
# going first. Each key keeps its two newest cubins: a variant's listings render from the one before.
# A cubin is kept with no key at first, since the door may have answered its gate from its memo,
# which costs main nothing more, and the next sibling search of its length keys it (_key_kept).
_KEEP_MAX = 1 << 20
_KEEP_TOTAL = 8 << 20
_PER_KEY = 2
# A variant renders from its sibling only while at most _PAIRS_MAX words changed. Finding and
# reading the changed words costs about 1.2 us a word, all of it lost when the store lacks the
# readings and the pass runs anyway (60 ms for 50,032 words of an 803,696-byte
# cubin), while an inline SASS edit changes a few words; past the bound the scan stops.
_PAIRS_MAX = 1024
# Fresh, not held across the fork: the thread that forks may be its holder, and holding it would wait
# while rsi_core.nvdisasm's own hook waits for its store lock. What it guards is single dict and list
# operations, each whole when the child is made, so the worst a child can see is the byte bound not yet
# enforced, which its next _keep enforces.
_LOCK = forksafe.fresh(threading.Lock())


def _sections(data: bytes):
    """``(texts, ranges)``: ``[(name, offset, size)]`` of every ``.text.*`` PROGBITS section, each a
    whole number of words, and ``[(offset, end)]`` of every byte range the image names (its header,
    the section and program header tables, every section with file bytes, the .text ones included);
    None when an ELF64 little-endian image does not read so, a section's name included, or when two
    .text sections share a name, which old ELFs do: nvdisasm lists the second as ``<name>__1``, so a
    rendering that finds rows by section name (:func:`swap_high_halves`) would put a word's new high
    half in the other section's row, and such a cubin always takes the whole pass. None too when a
    .text section has an address (sh_addr): nvdisasm prints each row at that address plus the word's
    offset, and a rendering that finds rows by offset put the new high half in the row of an identical
    word sh_addr bytes earlier, a listing that differs from nvdisasm's."""
    if len(data) < 64 or data[:4] != b"\x7fELF" or data[4] != 2 or data[5] != 1:
        return None
    phoff, shoff = struct.unpack_from("<QQ", data, 0x20)
    phentsize, phnum, shentsize, shnum = struct.unpack_from("<HHHH", data, 0x36)
    ranges = [(0, 64), (shoff, shoff + shnum * shentsize)]
    if phnum:
        ranges.append((phoff, phoff + phnum * phentsize))
    texts, seen = [], 0
    for name, base, off, size in iter_sections(data):
        seen += 1
        typ = struct.unpack_from("<I", data, base + 4)[0]
        if typ != _SHT_NOBITS and size:
            if off + size > len(data):
                return None
            ranges.append((off, off + size))
        if name.startswith(".text.") and typ == _SHT_PROGBITS:
            if off % 16 or size % 16 or struct.unpack_from("<Q", data, base + 16)[0]:
                return None
            texts.append((name, off, size))
    if len({t[0] for t in texts}) != len(texts):
        return None
    # iter_sections skips a section whose name it cannot read: its bytes would be no range here
    return (texts, ranges) if shnum and seen == shnum else None


def _parse(data: bytes):
    """``(key, texts, ranges)``: :func:`key` and _sections' two lists, from one read of the image;
    None when ``data`` is no image with .text sections."""
    got = _sections(data)
    if not got or not got[0]:
        return None
    texts, ranges = got
    buf = bytearray(data)
    for _name, off, size in texts:
        for i, table in _CLEAR.items():
            at = slice(off + i, off + size, 16)
            buf[at] = buf[at].translate(table)
    return hashlib.sha256(buf).hexdigest(), texts, ranges


def key(data: bytes) -> str | None:
    """The sha256 of ``data`` with the SCHED bits of every .text word cleared, or None when ``data``
    is no such image: two cubins with one key differ in those bits alone."""
    got = _parse(data)
    return None if got is None else got[0]


def _changed(old: bytes, new: bytes, texts, ranges, sched_only: bool = True):
    """``[(section, offset in it, old word, new word)]`` for each word where ``new`` differs from
    ``old``, two images that share a key (:func:`key`), ``new`` read into ``texts`` and ``ranges``
    (:func:`_sections`); None when a changed word differs in more than its SCHED bits, or shares its
    bytes with anything else the image names (a symbol, another section, a header table), whose
    meaning its scheduling bits would then change too, or when more than _PAIRS_MAX words
    changed. With ``sched_only`` False, of two images whose bytes differ only inside .text words
    (:func:`_same_frame`), in any bits."""
    out = []
    for name, off, size in texts:
        a, b = old[off:off + size], new[off:off + size]
        if a == b:
            continue
        for c in range(0, size, 4096):          # whole pages compare in C; words only inside a changed one
            if a[c:c + 4096] == b[c:c + 4096]:
                continue
            for w in range(c, min(c + 4096, size), 16):
                if a[w:w + 16] != b[w:w + 16]:
                    ow, nw = int.from_bytes(a[w:w + 16], "little"), int.from_bytes(b[w:w + 16], "little")
                    if sched_only and (ow ^ nw) & ~_ctrl.SCHED_MASK:
                        return None             # the keys agree, so only a hash collision lands here
                    at = off + w
                    if sum(lo < at + 16 and at < hi for lo, hi in ranges) != 1:
                        return None             # its own section is the one range that may hold it
                    out.append((name, w, ow, nw))
                    if len(out) > _PAIRS_MAX:
                        return None
    return out


def _same_frame(old: bytes, new: bytes, texts) -> bool:
    """Whether ``old`` holds ``new``'s bytes everywhere outside ``new``'s .text sections (``texts``),
    its section table included, so the two differ at most inside those sections' words."""
    if len(old) != len(new):
        return False
    at = 0
    for _name, off, size in sorted(texts, key=lambda t: t[1]):
        if old[at:off] != new[at:off]:
            return False
        at = max(at, off + size)
    return old[at:] == new[at:]


def _named(data: bytes) -> frozenset | None:
    """``{(.text section, word offset)}`` of every word something else in the image names, which
    the whole-cubin pass reads with it and word mode cannot see: a relocation of that section, which
    nvdisasm applies to the word as it lists it (it refuses some relocated words that word mode reads
    as legal), and a 4-byte value of an EIFMT_SVAL record of the kernel's .nv.info section read as an
    offset (the EXIT, S2RCTAID, coop group and annotation offset lists, indirect branch targets).
    That net is wider than the attributes that hold offsets, so a word caught by chance only goes to
    the whole pass. ``data`` is an image _sections reads, every section name readable. None when a
    relocation section's entry size is not its type's own (24 for RELA, 16 for REL, or 0): nvdisasm reads
    the entries at that size whatever the header says, so a stride taken from it would miss the words they
    name (a false accept with entsize 32 and 48)."""
    secs = list(iter_sections(data))
    out = set()
    for name, base, off, size in secs:
        typ, info = (struct.unpack_from("<I", data, base + at)[0] for at in (4, 44))
        if typ in (_SHT_REL, _SHT_RELA):
            ent = struct.unpack_from("<Q", data, base + 56)[0]
            if ent not in (0, 24 if typ == _SHT_RELA else 16):
                return None
        if typ in (_SHT_REL, _SHT_RELA) and info < len(secs) and secs[info][0].startswith(".text."):
            ent = struct.unpack_from("<Q", data, base + 56)[0] or (24 if typ == _SHT_RELA else 16)
            for at in range(off, off + size - ent + 1, ent):
                r_off = struct.unpack_from("<Q", data, at)[0]
                out.update((secs[info][0], w - w % 16) for w in (r_off, r_off + 7))
        elif name.startswith(".nv.info."):
            text, at, end = ".text." + name[len(".nv.info."):], off, min(off + size, len(data))
            while at + 4 <= end:
                if data[at] != _EIFMT_SVAL:
                    at += 4                     # the other formats hold their value in these 4 bytes
                    continue
                n = struct.unpack_from("<H", data, at + 2)[0]
                body = data[at + 4:min(at + 4 + n, end)]
                values = struct.iter_unpack("<I", body[:len(body) // 4 * 4])
                out.update((text, v - v % 16) for (v,) in values)
                at += 4 + n
    return frozenset(out)


def _reads_alike(pairs, arch: str, named=frozenset(), binary=None) -> bool | None:
    """nvdisasm's word mode reads every new word of ``pairs`` as legal, and a word that changed in
    scheduling bits alone as the same instruction as its old word. A word that changed in other bits
    is False when ``named`` holds it (:func:`_named`) or it reads as PC-relative before or after,
    whose target the whole pass reads in the cubin's layout. The readings come from the door's
    store, which holds offset-0 readings and is read without a write. When it does not hold every
    word, a variant with a changed instruction (none other) gets its readings from one word-mode call
    (rsi_core.nvdisasm.words_once), since the assembler reads only some words it writes: one --binary
    call on a fork-server decoder already up, which takes a free nvdisasm slot or none, writes
    nothing, and reads any word illegal or unprinted as no answer, so a refusal costs no second run
    and nothing waits. It reads each word at its place in the call, so a word that changed in
    scheduling bits alone and reads as PC-relative is not alike there (two such readings name two
    targets, alike or not). A call that gives no answer is None, not False, so the gate makes no
    other (:func:`accepts`): a word refused or unprinted, no decoder up, no free slot, or a failed
    read, an OSError included (the call's temp file). The caller then runs its whole-cubin pass,
    which reports a refusal or failure of its own. An arch before sm_70 is False, since its code is
    not one 128-bit word per instruction (its scheduling lives in words of its own). ``binary``,
    the nvdisasm's :func:`fence` reading, keys the opcodes read as PC-relative
    (Session.pc_relative_ops); None learns and skips nothing."""
    m = _ARCH_RE.match(arch or "")
    if not pairs or m is None or int(m.group(1)) < 70:
        return False
    moved = [p for p in pairs if (p[2] ^ p[3]) & ~_ctrl.SCHED_MASK]
    if any((p[0], p[1]) in named for p in moved):
        return False
    ics = [p[2] for p in pairs] + [p[3] for p in pairs]
    pc_ops = _session().pc_relative_ops
    called = False
    try:
        texts = nvd.words(ics, arch, held_only=True)
        if texts is None and moved:
            if binary is not None and any((binary, arch, w & _OP_BITS) in pc_ops
                                          for p in moved for w in p[2:]):
                return False                    # an opcode read as PC-relative here before
            called = True
            texts = _words_once(ics, arch)
    except (nvd.Error, nvd.Unavailable, OSError):
        texts = None
    for w, t in zip(ics, texts or ()) if binary is not None else ():
        if t is not None and nvd.is_pc_relative(t):
            pc_ops.add((binary, arch, w & _OP_BITS))
    for (_sec, _off, ow, nw), ot, nt in zip(pairs, texts or (), (texts or ())[len(pairs):]):
        if ot is None or nt is None:
            break
        if not (ow ^ nw) & ~_ctrl.SCHED_MASK:
            if ot != nt or (called and nvd.is_pc_relative(ot)):
                break
        elif nvd.is_pc_relative(ot) or nvd.is_pc_relative(nt):
            break
    else:
        if texts is not None:
            return True
    return None if called and texts is None else False


def _words_once(ics, arch, raw=False):
    """rsi_core.nvdisasm.words_once under _WORDS_TIMEOUT_S, or None with no call while a call that
    ran out its time in this session is less than _STUCK_S old. ``raw`` is words_once's."""
    session = _session()
    if time.monotonic() < session.words_stuck_until:
        return None
    began = time.monotonic()
    texts = None
    try:
        texts = nvd.words_once(ics, arch, timeout=_WORDS_TIMEOUT_S, raw=raw)
        return texts
    finally:
        if texts is None and time.monotonic() - began >= _WORDS_TIMEOUT_S * 0.9:
            session.words_stuck_until = time.monotonic() + _STUCK_S


def _target(listing: str) -> str | None:
    """The ``.target`` a whole-cubin listing names (``sm_120a``): the arch word mode reads with."""
    m = _TARGET_RE.search(listing or "", 0, 4096)
    return m.group(1) if m else None


def fence():
    """``(tag, stat key)`` of the nvdisasm in use now, as the door reads it to decide whether to keep
    an answer (rsi_core.nvdisasm.identity_key), or None. The gate reads it before and after what it
    relies on (:func:`accepts`, edit_cli.oracle_gate), so a binary replaced meanwhile, even by one
    that puts the same bytes back, accepts and keeps nothing, exactly where the door would keep
    nothing such a run made. A symlink on the way switched away and back moves the
    key too."""
    try:
        return nvd.identity_key()
    except nvd.Unavailable:
        return None


def replaced(before, after) -> bool:
    """Whether the nvdisasm :func:`fence` read as ``after`` is another file or other bytes than the
    one it read as ``before``: its tag, device, inode, size or mtime moved, or a symlink on the way
    to it was switched (the key's entries after the binary's own five). A change of the
    binary's ctime alone (a chmod, a hard link made or removed) is not a replacement, so the gate
    keeps nothing then, as the door does, but its verdict stands (such a change during a
    pass refused the gate)."""
    return before[0] != after[0] or before[1][:4] != after[1][:4] or before[1][5:] != after[1][5:]


def _session():
    from kerneltools.sassedit import session as _sessions
    return _sessions.current()


def _gated():
    return _session().gated


def _keeps(data: bytes, ruler: str | None) -> bool:
    """Whether the gate keeps ``data`` judged by the nvdisasm whose tag is ``ruler``: a known binary,
    bytes no bigger than _KEEP_MAX, and a door that keeps listings (rsi_core.nvdisasm.cache_on), so
    $NVDISASM_CACHE=0 still makes every gate a whole-cubin pass."""
    return ruler is not None and len(data) <= _KEEP_MAX and nvd.cache_on()


def _sibling(data: bytes, ruler: str | None):
    """``(bytes, arch, words)``: the newest other cubin this session's gate accepted under ``data``'s
    key (:func:`key`) and the nvdisasm whose tag is ``ruler``, from which ``data`` differs only in
    scheduling bits, in at most _PAIRS_MAX words, every changed word read from the store as legal and
    as the instruction it was (:func:`_reads_alike`) and none with stall 0 before or after: nvdisasm
    spells a row whose stall and wait mask are both 0 without the space before its ";", which word
    mode does not show, so that row's listing would not render (:func:`render`). None when there is
    none, and at once when the gate keeps no cubin of its length, which every sibling shares, so
    most bytes are never parsed here. The caller has checked the binary and the size (render,
    judge)."""
    gated = _gated()
    if not gated:
        return None
    with _LOCK:
        if not any(len(r[0]) == len(data) for rows in gated.values() for r in rows):
            return None
    got = _parse(data)
    if got is None:
        return None
    k, texts, ranges = got
    _key_kept(len(data))
    with _LOCK:
        rows = [(b, arch) for b, arch, r in gated.get(k, ()) if r == ruler]
    for old, arch in rows:
        if old == data:
            continue
        pairs = _changed(old, data, texts, ranges)
        if pairs and not any(_ctrl.get(w, "stall") == 0 for p in pairs for w in p[2:]) \
                and _reads_alike(pairs, arch):
            return old, arch, pairs
    return None


def render(data: bytes, ruler: str | None, listing, hexed: bool) -> str | None:
    """A listing of ``data`` made from the same pass's listing of its sibling (_sibling), the newest
    other cubin this session's gate accepted under the nvdisasm whose tag is ``ruler`` that
    ``data`` differs from in scheduling bits alone: ``listing(other)``, that cubin's listing as held
    for that binary or None, with each changed word's high half in its place when ``hexed`` (a -hex
    pass, :func:`swap_high_halves`). None when the gate keeps nothing for ``data`` (_keeps), when
    there is no sibling, ``listing`` holds none, or a changed word's row is not found once with its
    old word. It runs nothing and writes nothing. Its callers are door producers
    (rsi_core.nvdisasm.disasm make=), and the door reads the binary again after one, so a binary
    replaced while the words were read answers nothing."""
    data = bytes(data)
    return _render(data, ruler, listing, hexed) if _keeps(data, ruler) else None


def _render(data: bytes, ruler: str | None, listing, hexed: bool) -> str | None:
    got = _sibling(data, ruler)
    if got is None:
        return None
    other, _arch, pairs = got
    text = listing(other)
    if text is not None and hexed:
        text = swap_high_halves(text, pairs)
    return text or None


def swap_high_halves(text: str, pairs) -> str | None:
    """``text``, a -hex listing of the old words of ``pairs`` ([(section, offset, old, new)]), with
    each one's high-half comment holding its new word's; None unless every pair's row is found once
    with exactly its old word's halves."""
    want = {(sec, off): (old, new) for sec, off, old, new in pairs}
    lines = text.split("\n")
    sec, done = None, set()
    for i, ln in enumerate(lines):
        m = _SECTION_RE.match(ln)
        if m:
            sec = m.group(1) if m.group(1).startswith(".text.") else None
            continue
        if sec is None or (m := _ROW_ADDR_RE.match(ln)) is None:
            continue
        at = (sec, int(m.group(1), 16))
        if at not in want:
            continue
        old, new = want[at]
        lo, hi = "/* 0x%016x */" % (old & (1 << 64) - 1), "/* 0x%016x */" % (old >> 64)
        if at in done or not ln.rstrip().endswith(lo) or i + 1 >= len(lines) \
                or lines[i + 1].strip() != hi:
            return None
        lines[i + 1] = lines[i + 1].replace(hi, "/* 0x%016x */" % (new >> 64))
        done.add(at)
    return "\n".join(lines) if len(done) == len(want) else None


def render_variant(data: bytes, ruler: str | None, listing) -> str | None:
    """A -hex listing of ``data`` made from the same pass's listing of bytes this session's gate kept
    under the nvdisasm whose tag is ``ruler``, when ``data`` is an instruction variant of them that the
    gate accepts by its words (:func:`accepts`' rule): the same frame (:func:`_same_frame`), only .text
    words changed, none of them named (:func:`_named`), PC-relative or with stall 0 before or after (as
    :func:`_sibling`), and one word-mode call reading every old and new word as legal and each word
    that changed in scheduling bits alone as the instruction it was. Each changed row then holds its
    new word's halves, and a word whose instruction changed holds the text word mode printed for it,
    placed where nvdisasm's own formatter put the old word's (:func:`_place`). ``listing(other)`` is
    that cubin's listing as held for that binary, or None. None when nothing renders, which costs one
    word-mode call at most. KernelScope's oracle gate only compares a rendering with nvdisasm's own pass
    over the same bytes, which decides (nvtools_disasm._render_variant), so a rendering is never kept
    anywhere. It writes nothing."""
    data = bytes(data)
    if not _keeps(data, ruler):
        return None
    gated = _gated()
    with _LOCK:             # newest first, as accepts tries them
        rows = [(b, arch) for rs in reversed(gated.values()) for b, arch, r in rs
                if r == ruler and len(b) == len(data) and b != data]
    got = _sections(data) if rows else None
    if not got or not got[0]:
        return None
    texts, ranges = got
    tried, named = 0, None
    for old, arch in rows:
        if tried == _TRIES:
            break
        if not _same_frame(old, data, texts):
            continue
        pairs = _changed(old, data, texts, ranges, sched_only=False)
        if not pairs:
            continue
        tried += 1
        moved = [p for p in pairs if (p[2] ^ p[3]) & ~_ctrl.SCHED_MASK]
        if not moved:
            return None                         # a stall-only variant: render's own
        if any(_ctrl.get(w, "stall") == 0 for p in pairs for w in p[2:]):
            return None
        named = _named(data) if named is None else named
        if named is None or any((p[0], p[1]) in named for p in moved):
            return None
        text = listing(old)
        if text is None:
            continue
        try:
            got = _words_once([p[2] for p in pairs] + [p[3] for p in pairs], arch, raw=True)
        except (nvd.Error, nvd.Unavailable, OSError):
            got = None
        if got is None:
            return None                         # a word refused or no answer: no second call
        readings = list(zip(got, got[len(pairs):]))
        for (_sec, _off, ow, nw), (old_row, new_row) in zip(pairs, readings):
            if nvd.is_pc_relative(old_row[1]) or nvd.is_pc_relative(new_row[1]):
                return None
            if not (ow ^ nw) & ~_ctrl.SCHED_MASK and old_row[1] != new_row[1]:
                return None
        return _place(text, pairs, readings)
    return None


# A -hex listing's instruction row: its address, the text up to its ";" and the low half's comment,
# which stands in one column for the whole listing (the high half's comment is the next line).
_ROW_RE = re.compile(r"^(\s*/\*([0-9a-f]+)\*/)(\s+)(.*?;)(\s+)(/\* 0x([0-9a-f]{16}) \*/)$")
_LOW = (1 << 64) - 1


def _place(text: str, pairs, readings) -> str | None:
    """``text``, a -hex listing of the old words of ``pairs`` ([(section, offset, old, new)]), with each
    pair's row holding its new word: the new text where nvdisasm's formatter put the old one, shifted
    by however far word mode moved the new text from the old (``readings``, each pair's old and new
    ``(column, row)`` from one word-mode call), and both new halves. None unless every pair's row is
    found once with its old word's halves and word mode's old row as its text, every row's hex comment
    stands in one column, and no changed row, old or new, is as wide as the widest other row, since
    nvdisasm moves that column with the widest row (:func:`_width`)."""
    lines = text.split("\n")
    want = {(sec, off): i for i, (sec, off, _old, _new) in enumerate(pairs)}
    sec, found, longest, col = None, {}, 0, None
    for i, ln in enumerate(lines):
        m = _SECTION_RE.match(ln)
        if m:
            sec = m.group(1) if m.group(1).startswith(".text.") else None
            continue
        m = _ROW_RE.match(ln)
        if m is None:
            continue
        at_col = len(ln) - len(m.group(6))
        if col is None:
            col = at_col
        elif at_col != col:
            return None
        at = (sec, int(m.group(2), 16))
        if sec is not None and at in want:
            if at in found:
                return None
            found[at] = (i, m)
        else:
            longest = max(longest, _width(len(m.group(1)) + len(m.group(3)), m.group(4)))
    if len(found) != len(want):
        return None
    for at, (i, m) in found.items():
        _sec, _off, ow, nw = pairs[want[at]]
        (old_col, old_row), (new_col, new_row) = readings[want[at]]
        high = "/* 0x%016x */" % (ow >> 64)
        if int(m.group(7), 16) != ow & _LOW or i + 1 >= len(lines) or lines[i + 1].strip() != high \
                or old_row != m.group(4):
            return None
        lead = len(m.group(1))
        start = lead + len(m.group(3)) - old_col + new_col
        head = m.group(1) + " " * (start - lead) + new_row
        if start <= lead or _width(start, new_row) >= longest or _width(lead + len(m.group(3)), m.group(4)) >= longest:
            return None
        lines[i] = head + " " * (col - len(head)) + "/* 0x%016x */" % (nw & _LOW)
        lines[i + 1] = lines[i + 1].replace(high, "/* 0x%016x */" % (nw >> 64))
    return "\n".join(lines)


def warm_words(data: bytes, listing: str) -> None:
    """Start the fork-server decoder that :func:`render_variant`'s word call needs up, for the arch
    ``listing`` names, with one uncached word-mode call over ``data``'s first instruction word: a decoder
    that is up answers it in a few ms, and one that is not starts now, so the next variant renders instead
    of waiting for its whole pass. Nothing runs where no fork server is built (a Mac, whose nvdisasm runs
    remotely) or where the door keeps nothing (a guest's request), whose variants never render. The
    caller runs it off its own path."""
    folder = nvd.forkserver_dir()
    arch, got = _target(listing), _sections(bytes(data))
    if (arch is None or not got or not got[0] or not nvd.cache_on() or folder is None
            or not os.path.isfile(os.path.join(folder, "nvfs.so"))):
        return
    off = got[0][0][1]
    try:
        nvd.words([bytes(data[off:off + 16])], arch, cache=False, timeout=30)
    except (nvd.Error, nvd.Unavailable, OSError):
        pass


def _width(start: int, text: str) -> int:
    """How wide nvdisasm counts a row whose ``text`` starts at column ``start`` when it places the hex
    column: its length plus its predicate's again. A sm_89 row of 78 characters whose predicate is
    "@!P1 " moved the column past one of 80 (variant_sweep.py), so a predicate counts twice."""
    return start + len(text) + (len(text.split(" ", 1)[0]) + 1 if text.startswith("@") else 0)


def _find(gated, data: bytes):
    """``(key, row)`` of ``data`` among this session's kept cubins, or ``(None, None)`` (call
    under _LOCK)."""
    for k, rows in gated.items():
        for r in rows:
            if r[0] == data:
                return k, r
    return None, None


def _keep(data: bytes, arch: str | None, ruler: str | None, admit: bool) -> None:
    """Keep accepted ``data``, judged by the nvdisasm whose tag is ``ruler``, first among this
    session's kept cubins: under its key when it is kept already, else with none, which the next
    sibling search of its length gives it (_key_kept), so a gate the door's memo answered parses
    nothing. It keeps nothing unless ``admit`` says the door kept listings for the gate's call
    (rsi_core.nvdisasm.kept_listing, the door's own cache_on at that call), and finds and files the
    bytes under one lock, so a request that keeps nothing never has its bytes held."""
    if arch is None or not admit:
        return
    gated = _gated()
    with _LOCK:
        k, row = _find(gated, data)
        rows = [r for r in gated.get(k, ()) if r is not row]
        gated[k] = [(data, arch, ruler)] + (rows if k is None else rows[:_PER_KEY - 1])
        gated.move_to_end(k)
        total = sum(len(r[0]) for rows in gated.values() for r in rows)
        while total > _KEEP_TOTAL:                  # the oldest key first, then the oldest bytes
            oldest = next(iter(gated))
            if len(gated) > 1:
                total -= sum(len(r[0]) for r in gated.pop(oldest))
            elif len(gated[oldest]) > 1:
                total -= len(gated[oldest].pop()[0])
            else:
                break


def _key_kept(n: int) -> None:
    """File each kept cubin of length ``n`` that _keep left with no key under its key
    (:func:`key`), first among that key's cubins unless that key took a newer cubin since, which
    keep their two newest: a sibling search of that length looks them up by key. The key then
    stands where the unkeyed cubins stood in the order of keys, newest last, so a later gate tries
    those bytes as new as they are (:func:`accepts`). The parse runs outside the lock."""
    gated = _gated()
    with _LOCK:
        todo = [r for r in gated.get(None, ()) if len(r[0]) == n]
    if not todo:
        return
    keyed = [(key(r[0]), r) for r in reversed(todo)]    # oldest first, so the newest ends up first
    with _LOCK:
        left = gated.get(None, [])
        order = list(gated)
        at = order.index(None) if None in order else len(order)
        moved = []
        for k, r in keyed:
            if r in left:                               # still kept: no other search filed it
                left.remove(r)
                if k is None:
                    continue
                rows = [x for x in gated.get(k, ()) if x[0] != r[0]]
                if k in order[at + 1:]:                 # its newest row came after r: r goes second
                    gated[k] = (rows[:1] + [r] + rows[1:])[:_PER_KEY]
                else:                                   # r is its newest row, and the key as new as r
                    gated[k] = [r] + rows[:_PER_KEY - 1]
                    moved.append(k)
        if not left:
            gated.pop(None, None)
        # a key r was filed under takes the unkeyed rows' place in the order, so its accepted bytes
        # stay as new as they are (filed behind an older key, they were tried after it)
        moved = list(dict.fromkeys(moved))
        later = [k for k in order[at + 1:] if k not in moved and k in gated]
        for k in moved + later:
            gated.move_to_end(k)


def accepts(data: bytes, binary) -> bool:
    """Whether the oracle gate accepts ``data`` with no whole-cubin pass, under the nvdisasm that
    ``binary`` names (:func:`fence`, which the caller read first and this reads again last, so a
    binary replaced meanwhile accepts nothing): bytes the gate accepted under that binary, or an
    instruction variant of them (:func:`_accepted`). ``data`` then stays first among the gate's
    kept bytes. The caller asks only for bytes :func:`judge` gave a producer for, which the gate
    keeps (_keeps), so a gate asks that once. Bytes of a length the gate keeps none of answer False
    at once, with nothing parsed or hashed, and so do stall-only variants, which the door's
    producer renders once the door has missed, so the door answers what it holds as on main."""
    data = bytes(data)
    ruler = binary[0] if binary else None
    gated = _gated()
    with _LOCK:             # newest first: the dict's last key is the newest, each key's first row
        rows = [(b, arch) for rs in reversed(gated.values()) for b, arch, r in rs
                if r == ruler and len(b) == len(data)]
    arch = _accepted(data, rows, ruler, binary) if rows else None
    if arch is None or fence() != binary:
        return False
    # rows exist only where the door kept listings (judge), but a request that keeps nothing may
    # reach this session's rows (a text edit's trial apply), and its bytes are never held
    _keep(data, arch, ruler, not nvd.serve_mode.keep_nothing())
    return True


def _accepted(data: bytes, rows, ruler: str, binary=None) -> str | None:
    """The arch ``data`` is accepted under, from ``rows`` (``[(bytes, arch)]``, the gate's kept
    bytes of its length under the nvdisasm whose tag is ``ruler``, newest first): the arch of
    ``data`` itself among any of them, so an undo to an older variant reads nothing (it ran
    the whole pass when two newer variants came first), or of the first of the newest _TRIES that ``data``
    shares its bytes with outside its .text words (:func:`_same_frame`) whose changed words all
    read as legal and none named or PC-relative (:func:`_reads_alike`). The second is tried when
    the first is not alike, which meets an edit made on the cubin before the newest, such as the
    build after an edit of a branch or of a named word, but not after a word-mode call that gave no
    answer, so a refused word or a decoder that is not up costs one call at most. None when there
    is none, when one of them differs from ``data`` in scheduling bits alone (a stall-only variant,
    which the door's producer renders, :func:`judge`), and when the door holds ``data``'s
    whole-cubin listing, which then answers the pass at once."""
    got = _sections(data)
    if not got or not got[0]:
        return None
    texts, ranges = got
    for old, arch in rows:          # bytes accepted already, however old (an undo): no word read
        if old == data:
            return arch
    near = []
    for old, arch in rows:
        if not _same_frame(old, data, texts):
            continue
        pairs = _changed(old, data, texts, ranges, sched_only=False)
        if pairs is None:
            continue
        if not any((p[2] ^ p[3]) & ~_ctrl.SCHED_MASK for p in pairs):
            return None
        near.append((old, arch, pairs))
        if len(near) == _TRIES:
            break
    if not near or nvd.stored(data, "-g", "-hex", tag=ruler, touch=False) is not None:
        return None
    named = _named(data)
    if named is None:                           # relocations this cannot read as nvdisasm does
        return None
    for old, arch, pairs in near:
        alike = _reads_alike(pairs, arch, named, binary)
        if alike:
            return arch
        if alike is None:                       # a word-mode call gave no answer: no second one
            return None
    return None


def _from_inline(data: bytes, ruler: str) -> str | None:
    """The -g -hex listing of ``data`` derived from its -gi -hex listing as the door holds it for
    the nvdisasm whose tag is ``ruler`` (rsi_core.nvdisasm.plain_of_inline), or None. An instruction
    variant accepted by its words has no -g -hex listing, but a KernelScope version snapshot runs
    -gi -hex over it, so a later gate in another process, or after an undo, reads that instead of
    running its pass, as main's read the pass its gate stored. A listing with nvdisasm's
    error lines is not derived."""
    held = nvd.stored(data, "-gi", "-hex", tag=ruler, touch=False)
    if held is None or "nvdisasm error" in held:
        return None
    return nvd.plain_of_inline(held)


#: the passes a caller's clean listing (edit_cli.gate_listing) may be, KernelScope's -gi -hex first
_LISTED_FLAGS = (("-gi", "-hex"), ("-g", "-hex"))


def keep_listed(data: bytes) -> None:
    """Keep ``data``, which the oracle gate accepted on its caller's clean listing inside
    edit_cli.gate_listing (KernelScope's version snapshot pass), for its variants as the gate keeps
    bytes its own pass accepted (:func:`judge`'s ``keep``): under the nvdisasm in use, with the arch
    that listing names, as the door holds it for that binary. So a stall-only variant of them renders
    its listings and an instruction variant is judged by its words, as when the gate ran its own pass
   . It runs nothing. It keeps nothing when the door holds no clean listing of ``data`` for
    the binary in use (one replaced since, $NVDISASM_CACHE=0, a request that keeps nothing), when
    the caller's door call kept no listing (rsi_core.nvdisasm.kept_listing), or for bytes over
    _KEEP_MAX."""
    if not nvd.kept_listing():
        return                  # read no binary where the door kept nothing, as main's gate
    data = bytes(data)
    binary = fence()
    _make, keep = judge(data, binary[0] if binary else None)
    if keep is None:
        return
    for flags in _LISTED_FLAGS:
        held = nvd.stored(data, *flags, tag=binary[0], touch=False)
        if held is not None:
            if "nvdisasm error" not in held:
                keep(held)
            return


def judge(data: bytes, ruler: str | None):
    """``(make, keep)`` for the oracle gate over ``data``, under the nvdisasm whose tag the gate
    read, ``ruler``; ``(None, None)`` for an unknown binary or bytes over _KEEP_MAX, whose gate is
    then main's. The caller asks the door for the whole-cubin pass with ``make`` as its producer,
    which the door calls only where the call keeps listings, and only when neither its memos nor
    its store hold that one, so a gate the door answers reads and parses nothing here, as on main.
    ``make`` renders the listing when ``data`` differs only in scheduling bits from bytes this gate
    accepted under that binary, from their listing as the door holds it (:func:`render`), so
    nothing runs, and the door keeps the rendering as it keeps a run: main's gate stored its pass
    there, so a later gate or cross-check over the bytes reads it as on main. With no rendering the
    pass runs, as on main. The door reads the binary after its producer, and the caller reads it
    last, once the pass is in, so ``keep(listing)``, which keeps ``data`` for its stall-only
    variants, is called only while that binary is still the one in use, right after the door's
    call: it keeps new bytes only where that call kept listings (rsi_core.nvdisasm.kept_listing),
    so the gate never asks cache_on itself, which resolves four store paths in a serve owner's
    scope (0.05 to 0.11 ms over main's memo hit). Where the door keeps no
    listing ($NVDISASM_CACHE=0, a request that keeps nothing), ``keep`` keeps no bytes, so ``make``
    finds no sibling and every gate is a whole pass."""
    data = bytes(data)
    if ruler is None or len(data) > _KEEP_MAX:
        return None, None

    def make(made_by: str, digest: bytes) -> str | None:
        if made_by != ruler:
            return None                     # another binary's key
        text = _from_inline(data, ruler)
        if text is None:
            text = _render(data, ruler, lambda other: nvd.stored(other, "-g", "-hex", tag=ruler,
                                                                 touch=False), hexed=True)
        # hashed last, so bytes with no rendering hash once, in the door
        return text if text is not None and hashlib.sha256(data).digest() == digest else None

    def keep(listing: str) -> None:
        _keep(data, _target(listing), ruler, nvd.kept_listing())
    return make, keep


__all__ = ["fence", "replaced", "render", "render_variant", "warm_words", "swap_high_halves",
           "accepts", "judge", "keep_listed"]
