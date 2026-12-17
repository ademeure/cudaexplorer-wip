"""Arches whose schedule-changing edits are suspended, and the one check every cubin writer
runs: a changed control field (bits 105-127) or row count refuses on such an arch. sass_sched
re-exports these and adds the grant that api-check limits to declared callers."""
from __future__ import annotations

import re
import struct

from rsi_core.arches import canonical_arch
from rsi_core.distribution import CUDA_ONLY_SMS, advanced_refusal

__all__ = ["SUSPENDED_EDIT_ARCHS", "SuspendedEditError", "normalize_arch",
           "edit_suspended", "suspension_message", "cubin_sm", "cuda_only_note", "cuinfo_sm", "tkinfo_sms",
           "ptxas_target", "text_sections", "refuse_if_changed", "refuse_changed_words", "refuse_changed_cubin"]

#: arch -> the known-issue code that suspends it, which the refusal message prints
SUSPENDED_EDIT_ARCHS = {
    # sm_75: low-rate fp64 like sm_89 / sm_80, and no silicon fuzz yet (Modal
    # has no T4): suspended pending its own.  sm_89 and sm_80 are lifted: on
    # the fp64 fix, the L4 and A100 conservative
    # fuzzes are 0/300 wrong each and every earlier wrong kernel is
    # clean.
    "sm_75": "KI-327",
}

#: the control field is the high word's bits 41-63
_CTRL_SHIFT = 41


class SuspendedEditError(RuntimeError):
    """A RuntimeError, not a ValueError: tier ladders that catch ValueError must not try the next
    tier."""


def normalize_arch(arch):
    """Any spelling: ``"sm_89"``, ``"SM89"``, ``89``, ``"89"``, ``"compute_89"`` -> ``"sm_89"``;
    None for anything else."""
    if isinstance(arch, bool):
        return None
    if isinstance(arch, int):
        arch = "sm_%d" % arch
    if not isinstance(arch, str):
        return None
    s = arch.strip()
    if s.isdigit():
        s = "sm_" + s
    elif s.lower().startswith("compute_"):
        s = "sm_" + s[len("compute_"):]
    return canonical_arch(s, alias=True)


def edit_suspended(arch) -> bool:
    """True when schedule-changing edits on ``arch`` (any spelling) refuse."""
    return normalize_arch(arch) in SUSPENDED_EDIT_ARCHS


def suspension_message(arch) -> str:
    a = normalize_arch(arch) or arch
    code = SUSPENDED_EDIT_ARCHS.get(a)
    reason = f" ({code})" if code else ""
    return (f"{a} schedule edits are suspended{reason}. Changes to control bits "
            "or instruction count still need hardware validation on this architecture.")


def _word(w):
    return (int(w, 16) if isinstance(w, str) else int(w)) >> _CTRL_SHIFT


def refuse_if_changed(refusal, before, after, what="edit"):
    """Raise SuspendedEditError when the control fields of ``after`` differ from ``before`` or the
    counts differ; ``refusal`` None passes everything."""
    if refusal is None:
        return
    b = [_word(w) for w in before]
    a = [_word(w) for w in after]
    if a == b:
        return
    n = sum(x != y for x, y in zip(a, b)) + abs(len(a) - len(b))
    raise SuspendedEditError("%s (%s would change %d control word(s))"
                             % (refusal, what, n))


def refuse_changed_words(arch, before, after, what="edit", *, allow=False):
    """refuse_if_changed on arch's high words; ``allow`` is the analysis/ harness's grant."""
    if why := advanced_refusal(arch):
        raise SuspendedEditError(why)
    if allow or not edit_suspended(arch):
        return
    refuse_if_changed(suspension_message(arch), before, after, what)


def cubin_sm(data):
    """The SM of an ELF64 CUDA cubin (``e_flags`` byte 0 for ABI 1..7, byte 1 for ABI 8+/0), else None.
    A CUDA-only target that the toolchain's notes record wins over the header (cuda_only_note)."""
    head = bytes(data[:0x34])
    if len(head) < 0x34 or head[:4] != b"\x7fELF" or head[4] != 2:
        return None
    if noted := cuda_only_note(data):
        return noted
    off = 0x30 if 1 <= head[8] <= 7 else 0x31
    return head[off] or None


def cuda_only_note(data):
    """The CUDA-only target a cubin's notes say it was built for, else None. It outranks the ELF
    header, so changing the header does not lift that target's limits.

    The target is the SM that ptxas was told to build for, which ``.note.nv.tkinfo`` records in its
    command line. ``.note.nv.cuinfo`` records only the virtual (PTX) SM, which differs for code built
    from older PTX (compute_107 compiled for sm_120 is sm_120 code), so it decides only when no
    tkinfo note names a target."""
    if not CUDA_ONLY_SMS:
        return None
    return next((sm for sm in tkinfo_sms(data) or [cuinfo_sm(data)] if sm in CUDA_ONLY_SMS), None)


_NVIDIA = b"NVIDIA Corp\0"
_CUINFO = (b".note.nv.cuinfo\0", 1000)
_TKINFO = (b".note.nv.tkinfo\0", 2000)
_NO_BYTES = (0, 8)          # SHT_NULL and SHT_NOBITS sections hold no bytes
#: an SM as ptxas's -arch spells it: sm_120, sm_120a, sm_120f
_PTXAS_SM = re.compile(rb"sm_(\d{2,3})[af]?")


def _nvidia_notes(data, which):
    """The descriptions of NVIDIA's notes of one kind (``_CUINFO`` or ``_TKINFO``) in an ELF64 image,
    from every section of that name. A section that holds no bytes (SHT_NULL, SHT_NOBITS) or runs past
    the image is skipped, and a table or note that does not read ends the walk quietly."""
    section, kind = which
    try:
        data = memoryview(data).cast("B")
        shoff, = struct.unpack_from("<Q", data, 0x28)
        shentsize, shnum, shstrndx = struct.unpack_from("<HHH", data, 0x3a)
        if shentsize < 64 or shstrndx >= shnum:
            return
        stroff, = struct.unpack_from("<Q", data, shoff + shstrndx * shentsize + 24)
        for i in range(shnum):
            at = shoff + i * shentsize
            name, = struct.unpack_from("<I", data, at)
            if bytes(data[stroff + name:stroff + name + len(section)]) != section:
                continue
            kind_of_section, = struct.unpack_from("<I", data, at + 4)
            off, size = struct.unpack_from("<QQ", data, at + 24)
            end = off + size
            if kind_of_section in _NO_BYTES or end > len(data):
                continue
            while off + 12 <= end:
                namesz, descsz, note_kind = struct.unpack_from("<III", data, off)
                desc = off + 12 + ((namesz + 3) & ~3)
                if desc + descsz > end:
                    break
                if note_kind == kind and bytes(data[off + 12:off + 12 + namesz]) == _NVIDIA:
                    yield bytes(data[desc:desc + descsz])
                off = desc + ((descsz + 3) & ~3)
    except (struct.error, OverflowError, ValueError, TypeError, BufferError):
        return


def cuinfo_sm(data):
    """The virtual SM that an ELF64 cubin's ``.note.nv.cuinfo`` records: NVIDIA's note of type 1000,
    whose description holds the SM as a u16 at byte 2. Every note is read, and a CUDA-only SM in any
    of them wins over the others. None when no such note reads."""
    sms = [struct.unpack_from("<H", desc, 2)[0] for desc in _nvidia_notes(data, _CUINFO) if len(desc) >= 4]
    return next((sm for sm in sms if sm in CUDA_ONLY_SMS), next((sm for sm in sms if sm), None))


def tkinfo_sms(data):
    """The SMs that ptxas was told to build for, one per ``.note.nv.tkinfo`` note (NVIDIA's note of
    type 2000) whose options name one (ptxas_target)."""
    return [sm for desc in _nvidia_notes(data, _TKINFO) if (sm := ptxas_target(desc)) is not None]


def ptxas_target(desc):
    """The SM that a tkinfo description's options give ptxas, else None. The description is six u32
    fields and then NUL-terminated strings; the sixth field is the options string's offset into
    them. The last ``-arch`` or ``--gpu-name`` option counts (``-arch sm_120a`` or ``-arch=sm_120a``),
    and a value that is not an SM as ptxas spells it names no target."""
    desc = bytes(desc)
    if len(desc) < 24:
        return None
    at = 24 + struct.unpack_from("<I", desc, 20)[0]
    end = desc.find(b"\0", at)
    if end < 0:
        return None
    words, value = desc[at:end].split(), None
    for i, word in enumerate(words):
        name, eq, given = word.partition(b"=")
        if name in (b"-arch", b"--gpu-name"):
            value = given if eq else (words[i + 1] if i + 1 < len(words) else b"")
    named = _PTXAS_SM.fullmatch(value or b"")
    return int(named[1]) if named else None


def text_sections(data):
    """``{".text.<name>": bytes}`` of an ELF64 little-endian image; raises ValueError when the
    section table does not read."""
    data = bytes(data)
    if len(data) < 64 or data[:4] != b"\x7fELF" or data[4] != 2:
        raise ValueError("not an ELF64 image")
    shoff, = struct.unpack_from("<Q", data, 0x28)
    shentsize, shnum, shstrndx = struct.unpack_from("<HHH", data, 0x3a)
    if shentsize < 64 or shoff + shnum * shentsize > len(data) or shstrndx >= shnum:
        raise ValueError("the section table does not fit the image")

    def sh(i):
        b = shoff + i * shentsize
        name, typ = struct.unpack_from("<II", data, b)
        off, size = struct.unpack_from("<QQ", data, b + 24)
        return name, typ, off, size
    _n, _t, stroff, _s = sh(shstrndx)
    out = {}
    for i in range(shnum):
        name, typ, off, size = sh(i)
        end = data.find(b"\0", stroff + name)
        if end < 0:
            raise ValueError("unterminated section name in ELF string table")
        nm = data[stroff + name:end].decode("latin-1")
        if nm.startswith(".text."):
            if typ == 8:            # NOBITS
                out[nm] = b""
            elif off + size > len(data):
                raise ValueError("section %s runs past the image" % nm)
            else:
                out[nm] = data[off:off + size]
    return out


def _his_of(text):
    return [int.from_bytes(text[i + 8:i + 16], "little")
            for i in range(0, len(text) - len(text) % 16, 16)]


def refuse_changed_cubin(base, out, what="write", *, allow=False):
    """Raise when out is a cubin of a suspended arch whose control fields, row counts or kernel set
    differ from base (or there is no base)."""
    sm = cubin_sm(out)
    if why := advanced_refusal(sm, cubin_sm(base) if base is not None else None):
        if base != out:
            raise SuspendedEditError(why)
        return
    if sm is None or allow or not edit_suspended(sm):
        return
    refusal = suspension_message(sm)
    if base is None:
        raise SuspendedEditError("%s (%s has no input to compare with)" % (refusal, what))
    try:
        b, o = text_sections(base), text_sections(out)
    except ValueError as e:
        raise SuspendedEditError("%s (%s: %s)" % (refusal, what, e)) from None
    for name in sorted(set(b) | set(o)):
        if name not in b or name not in o:
            raise SuspendedEditError("%s (%s adds or removes %s)" % (refusal, what, name))
        if b[name] != o[name]:
            refuse_if_changed(refusal, _his_of(b[name]), _his_of(o[name]),
                              "%s of %s" % (what, name))
