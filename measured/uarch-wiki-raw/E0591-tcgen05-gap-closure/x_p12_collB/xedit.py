"""xedit.py (p12_collB): binary edits of the patched cubins of tc5x_masks_1 (msk), tc5x_masks_2 (mt_<slot>) and tc5_mma_all
(mma_<form>), all built in E0589 (no new KernelScope build). Every edit sets fields of a UTC*MMA word:
  mask UR index [48:56) (None -> 0xff = no operand), modifier bits (81 B_KEEP, 82 B_REUSE, 83 .WS, 84 A_KEEP, 86 A_REUSE),
  B buffer [79:81). Verified by re-disassembly (KernelBox sass_analyze, CPU only).
Outputs: cub/<variant>.cubin and edit_report_<variant>.json."""
import sys, json, base64, os, re
sys.path.insert(0, '<scratch>/mcp')
sys.path.insert(0, '<scratch>/tc5/x_p12_collB')
from kbrun import call
from cubin import Cubin, w128, split128
HERE = os.path.dirname(os.path.abspath(__file__))
BK, BR, WS, AK, AR = 81, 82, 83, 84, 86

def analyze(data, kern):
    d = call('kbox', 'sass_analyze', {'cubin_b64': base64.b64encode(data).decode(), 'max_rows': 8192, 'kernel': kern})
    return d['rows']

def set_fields(v, mask_ur, bits, buf, clear_mods=True):
    """mask_ur: absolute UR number or None (0xff); bits: modifier bits to set; buf: 0..3. clear_mods: first clear the collector
    bits 81/82/84/86 + buf (bit 83 .WS of the base word is kept; add WS to bits to set it)."""
    if clear_mods:
        for b in (BK, BR, AK, AR): v &= ~(1 << b)
        v &= ~(3 << 79)
    v = (v & ~(0xff << 48)) | (((0xff if mask_ur is None else mask_ur) & 0xff) << 48)
    for b in bits: v |= 1 << b
    return v | ((buf & 3) << 79)

def mma_rows(rows):
    return [r['idx'] for r in rows if re.search(r'UTC[HIQO]MMA', r['disasm'])]

def tagged_blocks(rows, tagpat):
    """[(tag, [rows of block])] for blocks starting at 'UMOV URx, 0x<tagpat>..'"""
    by = {r['idx']: r['disasm'] for r in rows}
    tags = [(r['idx'], int(re.search(r'0x' + tagpat + r'([0-9a-f]+)', r['disasm']).group(1), 16)) for r in rows
            if 'UMOV' in r['disasm'] and re.search(r'0x' + tagpat + r'[0-9a-f]+\b', r['disasm'])]
    idxs = [t[0] for t in tags] + [10 ** 9]
    out = []
    for k, (ti, tag) in enumerate(tags):
        out.append((tag, [(i, by[i]) for i in sorted(by) if ti < i < idxs[k + 1]]))
    return out

def octet_base(blk):
    dests = [int(re.search(r'R2UR UR(\d+)', t).group(1)) for i, t in blk if 'R2UR' in t][:8]
    base = min(dests)
    return base, sorted(dests) == list(range(base, base + 8))

def save(name, data, report):
    os.makedirs(os.path.join(HERE, 'cub'), exist_ok=True)
    open(os.path.join(HERE, 'cub', name + '.cubin'), 'wb').write(data)
    json.dump(report, open(os.path.join(HERE, f'edit_report_{name}.json'), 'w'), indent=1)
