"""regcount.py <cubin> : per-kernel register count from .text.<k> sh_info>>24 and EIATTR in .nv.info.<k> (cross-check)"""
import sys, struct, json
sys.path.insert(0, '<scratch>/mcp')
from cubin import Cubin
c = Cubin(open(sys.argv[1], 'rb').read())
out = {}
for s in c.sections:
    if s['name'].startswith('.text.'):
        k = s['name'][6:]
        out[k] = dict(regs_shinfo=s['info'] >> 24, text_bytes=s['size'])
# .nv.info.<k>: records (fmt u8, attr u8, size u16, payload); EIATTR_REGCOUNT = 0x2f payload (u32 sym, u32 regs) in global .nv.info
for s in c.sections:
    if s['name'] == '.nv.info' or s['name'].startswith('.nv.info.'):
        d = c.data[s['offset']:s['offset'] + s['size']]; i = 0
        while i + 4 <= len(d):
            fmt, attr = d[i], d[i + 1]
            if fmt == 0x04:
                sz = struct.unpack_from('<H', d, i + 2)[0]; pay = d[i + 4:i + 4 + sz]; i += 4 + sz
            elif fmt == 0x03: pay = d[i + 2:i + 4]; i += 4
            else: pay = b''; i += 2 if fmt == 0x01 else 4
            if attr == 0x2f and len(pay) >= 8:
                sym, regs = struct.unpack_from('<II', pay, 0)
                out.setdefault('_regcount_by_sym', {})[sym] = regs
# symtab: map symbol index -> name
st = [x for x in c.sections if x['type'] == 2][0]; strs = c.sections[st['link']]
names = {}
for j in range(st['size'] // 24):
    nm, info, other, shndx, val, size = struct.unpack_from('<IBBHQQ', c.data, st['offset'] + 24 * j)
    o = strs['offset'] + nm; names[j] = c.data[o:c.data.index(b'\0', o)].decode()
for sym, r in out.get('_regcount_by_sym', {}).items():
    if names.get(sym) in out: out[names[sym]]['regs'] = r
if len(sys.argv) > 2: json.dump(out, open(sys.argv[2], 'w'), indent=1)
for k, v in out.items():
    if not k.startswith('_'): print(k, v)

