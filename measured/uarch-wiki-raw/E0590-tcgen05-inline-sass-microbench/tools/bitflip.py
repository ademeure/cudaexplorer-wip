#!/usr/bin/env python3
"""bitflip.py <donor.cubin> <kernel> <row> [--bits 0-127] [--base HEX128] [--json out]
For each bit, a variant of the row's 128-bit word with that bit flipped is disassembled
(nvdisasm via KernelBox sass_analyze). Illegal encodings make nvdisasm fail; their addresses
are parsed from the error and they are retried as 'ILLEGAL'."""
import sys, os, json, base64, subprocess, argparse, re
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cubin import Cubin, w128, split128
HERE = os.path.dirname(os.path.abspath(__file__))

def rng(s):
    out = []
    for part in s.split(','):
        if '-' in part:
            x, y = part.split('-'); out += list(range(int(x), int(y) + 1))
        else: out.append(int(part))
    return out

def analyze(data, kernel):
    args = {"cubin_b64": base64.b64encode(bytes(data)).decode(), "max_rows": 4096, "kernel": kernel}
    p = subprocess.run([sys.executable, os.path.join(HERE, 'mcpc.py'), 'kbox', 'call', 'sass_analyze', json.dumps(args)], capture_output=True, text=True)
    try:
        d = json.loads(p.stdout)
        if 'rows' in d: return d, None
        return None, json.dumps(d)
    except Exception:
        return None, p.stdout + p.stderr

def disasm_words(cub_bytes, kernel, words, slot0=1):
    """words: list of 128-bit ints. Returns list of (text, control) or ('ILLEGAL', None)."""
    c = Cubin(cub_bytes)
    nslots = len(c.words(kernel))
    filler = w128(*c.words(kernel)[0])
    res = [None] * len(words)
    pending = list(range(len(words)))
    illegal = set()
    for attempt in range(200):
        cc = Cubin(cub_bytes)
        live = [i for i in pending if i not in illegal]
        for k, i in enumerate(live):
            cc.set_word(kernel, slot0 + k, *split128(words[i]))
        d, err = analyze(cc.data, kernel)
        if d is not None:
            rows = {r['idx']: r for r in d['rows']}
            for k, i in enumerate(live):
                r = rows.get(slot0 + k, {})
                res[i] = (r.get('disasm', '<missing>'), r.get('control'))
            for i in illegal: res[i] = ('ILLEGAL', None)
            return res
        addrs = [int(x, 16) for x in re.findall(r'at address (0x[0-9a-fA-F]+)', err)]
        bad = []
        for ad in addrs:
            k = ad // 16 - slot0
            if 0 <= k < len(live): bad.append(live[k])
        if not bad:
            # cannot attribute: bisect
            if len(live) == 1:
                illegal.add(live[0]); continue
            h = len(live) // 2
            r1 = disasm_words(cub_bytes, kernel, [words[i] for i in live[:h]], slot0)
            r2 = disasm_words(cub_bytes, kernel, [words[i] for i in live[h:]], slot0)
            for i, r in zip(live, r1 + r2): res[i] = r
            for i in illegal: res[i] = ('ILLEGAL', None)
            return res
        illegal.update(bad)
    raise RuntimeError('too many attempts')

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('cubin'); ap.add_argument('kernel'); ap.add_argument('row', type=int)
    ap.add_argument('--bits', default='0-127'); ap.add_argument('--base', default=None)
    ap.add_argument('--json', default=None); ap.add_argument('--chunk', type=int, default=16)
    a = ap.parse_args()
    data = open(a.cubin, 'rb').read()
    ws = Cubin(data).words(a.kernel)
    base = int(a.base, 16) if a.base else w128(*ws[a.row])
    bits = rng(a.bits)
    chunks = [bits[i:i + a.chunk] for i in range(0, len(bits), a.chunk)]
    def job(ch):
        return disasm_words(data, a.kernel, [base] + [base ^ (1 << b) for b in ch])
    with ThreadPoolExecutor(8) as ex:
        outs = list(ex.map(job, chunks))
    basetxt, basectl = outs[0][0]
    print(f"base {base:032x} {basectl} {basetxt}")
    res = []
    for ch, out in zip(chunks, outs):
        for b, (t, ctl) in zip(ch, out[1:]):
            res.append(dict(bit=b, text=t, control=ctl))
            mark = '' if (t == basetxt and ctl == basectl) else ('CTL ' if t == basetxt else '*** ')
            print(f"bit {b:3d} {mark}{ctl} {t}")
    if a.json:
        json.dump(dict(base=f"{base:032x}", base_text=basetxt, base_control=basectl, flips=res), open(a.json, 'w'), indent=1)
