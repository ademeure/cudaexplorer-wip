"""Package checked SASS lines for the viewer's cubin download."""

import struct

STO_CUDA_ENTRY = 0x10

FALLBACK_EFLAGS = {
    "sm_75": 0x6004B04, "sm_80": 0x6005004, "sm_89": 0x6005904, "sm_90a": 0x6005A04,
    "sm_100a": 0x6006402, "sm_103a": 0x6006702, "sm_120a": 0x6007802,
}

class DonorMeta:
    """e_flags + note sections + EXIT encoding extracted from a donor."""

    def __init__(self, e_flags, notes, exit_ic):
        self.e_flags = e_flags
        self.notes = notes  # {name: (sh_type, bytes)}
        self.exit_ic = exit_ic  # int | None

def wrap_ics(ics, meta, kernel="kfun"):
    """Wrap 128-bit encodings, already ending on the arch's EXIT, into a minimal cubin."""
    text = b"".join(int(ic).to_bytes(16, "little") for ic in ics)
    names = [".shstrtab", ".strtab", ".symtab"] + list(meta.notes) + [
        f".text.{kernel}"]
    shstr = b"\0" + b"\0".join(n.encode() for n in names) + b"\0"
    nmoff, o = {}, 1
    for n in names:
        nmoff[n] = o
        o += len(n) + 1
    text_idx = 4 + len(meta.notes)

    def sym(name, info, other, shndx, val, sz):
        return struct.pack("<IBBHQQ", name, info, other, shndx, val, sz)

    # a named SECTION symbol makes nvdisasm print the label liferange keys on
    strtab = b"\0" + kernel.encode() + b"\0" + f".text.{kernel}".encode() + b"\0"
    sect_nm = 2 + len(kernel)
    symtab = (sym(0, 0, 0, 0, 0, 0)
              + sym(sect_nm, 3, 0, text_idx, 0, 0)  # SECTION
              + sym(1, 0x12, STO_CUDA_ENTRY, text_idx, 0, len(text)))  # FUNC
    off, chunks = 64, []
    shs = [(0, 0, 0, 0, 0, 0, 0, 0, 0, 0)]

    def add(name, typ, flags, data, link=0, info=0, alignv=1, entsize=0):
        nonlocal off
        pad = (alignv - off % alignv) % alignv
        chunks.append(b"\0" * pad + data)
        o = off + pad
        off = o + len(data)
        shs.append((nmoff[name], typ, flags, 0, o, len(data),
                    link, info, alignv, entsize))

    add(".shstrtab", 3, 0, shstr)
    add(".strtab", 3, 0, strtab)
    add(".symtab", 2, 0, symtab, link=2, info=2, alignv=8, entsize=24)
    for nm, (typ, data) in meta.notes.items():
        add(nm, typ, 0, data, alignv=4)
    add(f".text.{kernel}", 1, 0x6, text, link=3, info=2, alignv=128)
    pad = (8 - off % 8) % 8
    shoff = off + pad
    ehdr = struct.pack(
        "<4sBBBBB7xHHIQQQIHHHHHH", b"\x7fELF", 2, 1, 1, 65, 8,
        2, 190, 1, 0, 0, shoff, meta.e_flags, 64, 0, 0, 64, len(shs), 1)
    return (ehdr + b"".join(chunks) + b"\0" * pad
            + b"".join(struct.pack("<IIQQQQIIQQ", *s) for s in shs))
