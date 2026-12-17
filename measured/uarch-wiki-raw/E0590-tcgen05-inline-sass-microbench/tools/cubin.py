"""Tiny ELF64 helper for cubins: text sections, instruction words, patching."""
import struct

class Cubin:
    def __init__(self, data):
        self.data = bytearray(data)
        d = self.data
        assert d[:4] == b'\x7fELF'
        self.e_shoff = struct.unpack_from('<Q', d, 0x28)[0]
        self.e_shentsize, self.e_shnum, self.e_shstrndx = struct.unpack_from('<HHH', d, 0x3A)
        self.sections = []
        for i in range(self.e_shnum):
            off = self.e_shoff + i * self.e_shentsize
            name, typ, flags, addr, offset, size, link, info, align, entsize = struct.unpack_from('<IIQQQQIIQQ', d, off)
            self.sections.append(dict(idx=i, name_off=name, type=typ, flags=flags, offset=offset, size=size, link=link, info=info))
        strtab = self.sections[self.e_shstrndx]
        for s in self.sections:
            o = strtab['offset'] + s['name_off']
            s['name'] = d[o:d.index(b'\0', o)].decode()

    def text(self, kernel):
        for s in self.sections:
            if s['name'] == '.text.' + kernel:
                return s
        raise KeyError(kernel)

    def words(self, kernel):
        s = self.text(kernel)
        out = []
        for i in range(s['size'] // 16):
            lo, hi = struct.unpack_from('<QQ', self.data, s['offset'] + 16 * i)
            out.append((lo, hi))
        return out

    def set_word(self, kernel, idx, lo, hi):
        s = self.text(kernel)
        struct.pack_into('<QQ', self.data, s['offset'] + 16 * idx, lo, hi)

def w128(lo, hi):
    return lo | (hi << 64)

def split128(v):
    return v & ((1 << 64) - 1), v >> 64
