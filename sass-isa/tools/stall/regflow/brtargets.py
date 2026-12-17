#!/usr/bin/env python3
"""regflow.brtargets: compiler-proven indirect-branch targets (BRX/JMX).

An indirect transfer refuses its whole function (`cfg_unresolved`), but
ptxas records the targets: each `.nv.info.<fn>` section's
EIATTR_INDIRECT_BRANCH_TARGETS maps every indirect branch's byte offset to
its complete target list. Completeness or refusal: a function resolves only
when every site has a record at its exact offset and every target lands on
an instruction of the same function (`resolve_indices`); anything else keeps
the refusal, never a partial CFG. A map of None marks a malformed record
(must refuse), unlike a missing record.

Functions associate by sh_info linkage to their `.text.<fn>` section, not by
name. `Program._resolve_branch_targets` and `liveness.apply_brx_overlay`
consume the maps.
"""

import struct

# ELF64 layout constants
_EI_CLASS64 = 2
_EI_DATA_LE = 1
_SHT_NOBITS = 8

# .nv.info record framing: {u8 fmt, u8 attr, u16 val}; EIFMT_SVAL carries val body bytes
_EIFMT_NVAL = 0x01
_EIFMT_BVAL = 0x02
_EIFMT_HVAL = 0x03
_EIFMT_SVAL = 0x04
_EIATTR_INDIRECT_BRANCH_TARGETS = 0x34

# per entry: u64 branch_offset, u32 n_targets, u32 target_offset[n_targets];
# junk high offset bits match no instruction, which refuses the function
_ENTRY_HEAD = struct.Struct("<QI")


class CubinTargets:
    """Per-cubin indirect-branch-target metadata.

    funcs: {text_section_suffix: {branch_off: (target_off, ...)} | None}, None
    for a malformed record. n_text: `.text.*` sections in the cubin; a
    flattened multi-section Program has ambiguous offsets.
    """

    __slots__ = ("funcs", "n_text")

    def __init__(self, funcs, n_text):
        self.funcs = funcs
        self.n_text = n_text


def _parse_attr_body(body, ordered=False):
    """An SVAL body -> {off: (tgts...)}, or None on any irregularity. ``ordered``
    keeps record order and duplicates; else sorted and deduplicated."""
    out = {}
    q = 0
    n = len(body)
    while q < n:
        if q + _ENTRY_HEAD.size > n:
            return None
        boff, cnt = _ENTRY_HEAD.unpack_from(body, q)
        q += _ENTRY_HEAD.size
        if cnt == 0 or q + 4 * cnt > n:
            return None  # no proven targets / truncated
        tgts = struct.unpack_from("<%dI" % cnt, body, q)
        q += 4 * cnt
        if boff in out:
            return None  # duplicate record for one site
        out[boff] = tuple(tgts) if ordered else tuple(sorted(set(tgts)))
    return out


def _parse_nv_info_section(sec, ordered=False):
    """One .nv.info.<fn> section -> {off: (tgts...)}, or None when the walk is malformed."""
    out = {}
    p = 0
    n = len(sec)
    while p + 4 <= n:
        fmt, attr = sec[p], sec[p + 1]
        val = struct.unpack_from("<H", sec, p + 2)[0]
        if fmt == _EIFMT_SVAL:
            if p + 4 + val > n:
                return None
            body = sec[p + 4:p + 4 + val]
            p += 4 + val
        elif fmt in (_EIFMT_NVAL, _EIFMT_BVAL, _EIFMT_HVAL):
            p += 4
        else:
            return None  # unknown framing
        if attr == _EIATTR_INDIRECT_BRANCH_TARGETS:
            if fmt != _EIFMT_SVAL:
                return None
            ent = _parse_attr_body(body, ordered)
            if ent is None:
                return None
            for k, v in ent.items():
                if k in out:
                    return None  # duplicate across attributes
                out[k] = v
    if p != n:
        return None  # trailing bytes: framing desync
    return out


def _elf_sections(data):
    """[(name, sh_type, sh_offset, sh_size, sh_info)] of an ELF64LE image, or
    [] when unparsable: the one section walk every caller here shares."""
    if (len(data) < 0x40 or data[:4] != b"\x7fELF"
            or data[4] != _EI_CLASS64 or data[5] != _EI_DATA_LE):
        return []
    try:
        e_shoff, = struct.unpack_from("<Q", data, 0x28)
        e_shentsize, e_shnum, e_shstrndx = struct.unpack_from(
            "<HHH", data, 0x3a)
        if (e_shentsize < 0x40 or e_shnum == 0 or e_shstrndx >= e_shnum
                or e_shoff + e_shnum * e_shentsize > len(data)):
            return []
        sbase = e_shoff + e_shstrndx * e_shentsize
        str_off, str_size = struct.unpack_from("<QQ", data, sbase + 0x18)
        strtab = data[str_off:str_off + str_size]
        out = []
        for i in range(e_shnum):
            b = e_shoff + i * e_shentsize
            nmo, typ = struct.unpack_from("<II", data, b)
            off, size = struct.unpack_from("<QQ", data, b + 0x18)
            info, = struct.unpack_from("<I", data, b + 0x2c)
            if nmo < len(strtab):
                end = strtab.find(b"\0", nmo)
                nm = strtab[nmo:end if end >= 0 else None].decode(
                    "utf-8", "replace")
            else:
                nm = ""
            out.append((nm, typ, off, size, info))
        return out
    except (struct.error, ValueError, OverflowError):
        return []


def load_indirect_targets(path):
    """Parse one cubin -> CubinTargets; never raises (unreadable means no annotations)."""
    try:
        with open(path, "rb") as f:
            data = f.read()
    except OSError:
        return CubinTargets({}, 0)
    return load_indirect_targets_bytes(data)


def load_indirect_targets_bytes(data, ordered=False):
    """``load_indirect_targets`` over an in-memory cubin. ``ordered=True`` keeps
    each site's targets in record order, the order ptxas lays the jump table
    out in, which ktime's identity gate and cuda-edit read."""
    data = bytes(data)
    secs = _elf_sections(data)
    if not secs:
        return CubinTargets({}, 0)
    names = [s[0] for s in secs]
    n_text = sum(1 for nm in names if nm.startswith(".text."))
    funcs = {}
    for nm, typ, off, size, info in secs:
        if not nm.startswith(".nv.info."):
            continue
        if not (0 < info < len(secs)):
            continue  # unlinked: no association possible
        tname = names[info]
        if not tname.startswith(".text."):
            continue
        key = tname[len(".text."):]
        # associate first: an unreadable body linked to a function must poison
        # it, or a well-formed sibling section for the key would resolve
        if typ == _SHT_NOBITS or off + size > len(data):
            parsed = None
        else:
            parsed = _parse_nv_info_section(data[off:off + size], ordered)
        if key in funcs:
            # two info sections claim one function: trust neither
            funcs[key] = None
        else:
            funcs[key] = parsed
    return CubinTargets(funcs, n_text)
