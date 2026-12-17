"""msk_edit.py <artifact> : fetch the patched cubin of <artifact> (function msk), locate every tagged block (UMOV URx, 0x7a0NN),
its mask octet (the 8 R2URs right after the tag) and its UTC*MMA word(s), apply the slot's binary edits (mask UR into bits
[48:56), modifier bits, BUFFER index into [79:81)), write cub/<artifact>_edit.cubin and verify by re-disassembly.
Writes <artifact>_edit_report.json."""
import sys, json, base64, os, re
sys.path.insert(0, '<scratch>/mcp')
sys.path.insert(0, '<scratch>/tc5/x_masks')
from kbrun import call, get_patched_cubin
from cubin import Cubin, w128, split128
import gen_msk as G

def analyze(data, kern='msk'):
    d = call('kbox', 'sass_analyze', {'cubin_b64': base64.b64encode(data).decode(), 'max_rows': 8192, 'kernel': kern})
    return d['rows']

def edit_word(v, spec, base):
    name, basef, mask, bits, buf = spec
    if mask is not None:
        v = (v & ~(0xff << 48)) | (((base + mask) & 0xff) << 48)
    for b in bits: v |= 1 << b
    v = (v & ~(3 << 79)) | ((buf & 3) << 79)
    return v

def main(name, func='msk'):
    os.makedirs('cub', exist_ok=True)
    P = json.load(open(name + '.patches.json'))['all']
    cb64, sha = get_patched_cubin(name, func, P['patch_id'], P['sha'])
    data = base64.b64decode(cb64)
    open(f'cub/{name}.cubin', 'wb').write(data)
    rows = analyze(data, func)
    c = Cubin(data)
    W = c.words(func)
    tags = []   # (row idx, tag)
    for r in rows:
        m = re.match(r'UMOV (UR\d+), 0x7a(\w+)$', r['disasm'].strip().split('}')[-1].strip()) or re.search(r'UMOV (UR\d+), 0x7a0([0-9a-f]+)\b', r['disasm'])
        if m and 'UMOV' in r['disasm'] and '0x7a0' in r['disasm']:
            tag = int(re.search(r'0x7a0([0-9a-f]+)', r['disasm']).group(1), 16)
            tags.append((r['idx'], tag))
    report = []
    idxs = [t[0] for t in tags] + [10 ** 9]
    byidx = {r['idx']: r['disasm'] for r in rows}
    for k, (ti, tag) in enumerate(tags):
        nxt = idxs[k + 1]
        blk = [(i, byidx[i]) for i in sorted(byidx) if ti < i < nxt]
        r2 = [(i, t) for i, t in blk if 'R2UR' in t][:8]
        dests = [int(re.search(r'R2UR UR(\d+)', t).group(1)) for i, t in r2]
        base = min(dests)
        octet_ok = sorted(dests) == list(range(base, base + 8))
        mmas = [i for i, t in blk if re.search(r'UTC[HIQO]MMA', t)]
        # other writers of the octet between the R2URs and the last MMA (would clobber the mask)
        last_r2 = max(i for i, _ in r2)
        clob = [t for i, t in blk if last_r2 < i < (mmas[-1] if mmas else last_r2) and re.search(r'\b(UMOV|R2UR|UIADD3|ULOP3|USHF|UISETP|ULDC|LDCU)\b', t)
                and any(re.search(r'(?<![\w])UR%d\b' % u, t.split(',')[0]) for u in range(base, base + 8))]
        if tag >= 100:
            p = G.PAIRS[tag - 100]; specs = [G.V[G.VID[p[1]]], G.V[G.VID[p[2]]]]; sname = p[0]
        else:
            specs = [G.V[tag]]; sname = G.V[tag][0]
        assert len(mmas) == len(specs), (sname, mmas)
        for i, spec in zip(mmas, specs):
            lo, hi = W[i]
            v = w128(lo, hi)
            nv = edit_word(v, spec, base)
            c.set_word(func, i, *split128(nv))
        report.append(dict(tag=tag, slot=sname, mma_rows=mmas, octet_base=base, octet_ok=octet_ok, clobber=clob))
    out = bytes(c.data)
    open(f'cub/{name}_edit.cubin', 'wb').write(out)
    rows2 = analyze(out, func)
    by2 = {r['idx']: r['disasm'] for r in rows2}
    for rep in report:
        rep['before'] = [byidx[i] for i in rep['mma_rows']]
        rep['after'] = [by2[i] for i in rep['mma_rows']]
    json.dump(dict(name=name, sha=sha, patch=P, report=report), open(f'{name}_edit_report.json', 'w'), indent=1)
    for rep in report:
        print(rep['tag'], rep['slot'], 'octet', rep['octet_base'], rep['octet_ok'], 'clob', rep['clobber'])
        for a in rep['after']: print('    ', a)

if __name__ == '__main__':
    main(sys.argv[1], *(sys.argv[2:3]))
