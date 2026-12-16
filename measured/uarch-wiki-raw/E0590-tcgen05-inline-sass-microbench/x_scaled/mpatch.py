"""mpatch: locate UTC*MMA words in a cubin kernel and set the scale_d imm (bits 75..78) / .ASHIFT (bit 74) / acc pred."""
import sys, base64, json
sys.path.insert(0, '<scratch>/mcp')
from cubin import Cubin, w128, split128

def mma_list(c, kernel):
    out = []
    for i, (lo, hi) in enumerate(c.words(kernel)):
        v = w128(lo, hi)
        if (v & 0x1ff) == 0x1ea:
            out.append((i, v))
    return out

def fields(v):
    return dict(form=(v >> 9) & 7, ashift=(v >> 74) & 1, imm=(v >> 75) & 0xf, ws=(v >> 83) & 1, kind=(v >> 72) & 3,
                o=(v >> 63) & 1, acc_p=(v >> 87) & 7, acc_neg=(v >> 90) & 1, sfur=(v >> 48) & 0xff)

def set_bits(v, imm=None, ashift=None, acc=None):
    if imm is not None: v = (v & ~(0xf << 75)) | ((imm & 0xf) << 75)
    if ashift is not None: v = (v & ~(1 << 74)) | ((ashift & 1) << 74)
    if acc is not None:   # acc = 'UPT' or '!UPT'
        v = (v & ~(0xf << 87)) | (7 << 87) | ((1 if acc == '!UPT' else 0) << 90)
    return v

def patched(data, kernel, rule):
    """rule(k, idx, v, f) -> dict(imm=?, ashift=?) or None; k = ordinal among MMAs in the kernel. returns new bytes, list of edits."""
    c = Cubin(data)
    edits = []
    for k, (i, v) in enumerate(mma_list(c, kernel)):
        r = rule(k, i, v, fields(v))
        if not r: continue
        nv = set_bits(v, **r)
        if nv != v:
            c.set_word(kernel, i, *split128(nv)); edits.append((k, i, r))
    return bytes(c.data), edits
