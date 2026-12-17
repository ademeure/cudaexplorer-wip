"""Independent model of dense tcgen05 float numerics (reviewer's own implementation; does not import n2lib)."""
import math
FM = {  # fmt: (ebits, mbits, bias, nan_rule)
    'bf16': (8, 7, 127, 'ieee'), 'f16': (5, 10, 15, 'ieee'), 'f32': (8, 23, 127, 'ieee'),
    'e5m2': (5, 2, 15, 'ieee'), 'e4m3': (4, 3, 7, 'fn'), 'e3m4': (3, 4, 3, 'fn'),
    'e2m3': (2, 3, 1, 'none'), 'e3m2': (3, 2, 3, 'none'), 'e2m1': (2, 1, 1, 'none')}

def dec(code, fmt, tf32='trunc', fp8nan=True):
    """-> ('n', s, M, q, E) value (-1)^s M 2^q, E = anchor exponent (1-bias for subnormal/zero); ('i', s); ('x',) NaN."""
    code = int(code)
    if fmt == 'tf32':
        code &= 0xffffffff
        if tf32 == 'trunc': code &= 0xffffe000
        elif tf32 == 'rne':
            low = code & 0x1fff; b = code >> 13
            if low > 0x1000 or (low == 0x1000 and (b & 1)): b += 1
            code = (b << 13) & 0xffffffff
        s = code >> 31; e = (code >> 23) & 0xff; m = code & 0x7fffff
        if e == 255: return ('x',) if m else ('i', s)
        mb = 23 if tf32 == 'full' else 10
        if mb == 10: m >>= 13
        if e == 0: return ('n', s, m, -126 - mb, -126)
        return ('n', s, m | (1 << mb), e - 127 - mb, e - 127)
    eb, mb, bias, rule = FM[fmt]
    s = (code >> (eb + mb)) & 1; e = (code >> mb) & ((1 << eb) - 1); m = code & ((1 << mb) - 1)
    emaxf = (1 << eb) - 1
    if rule == 'ieee' and e == emaxf: return ('x',) if m else ('i', s)
    if rule == 'fn' and fp8nan and e == emaxf and m == (1 << mb) - 1: return ('x',)
    if e == 0: return ('n', s, m, 1 - bias - mb, 1 - bias)
    return ('n', s, m | (1 << mb), e - bias - mb, e - bias)

def to_bits(S, g, ofmt, rmode, ovf='inf'):
    """value S*2^g (python int S) -> bits of f32/f16; zero -> +0."""
    eb, mb, bias, _ = FM[ofmt]
    if S == 0: return 0
    s = 1 if S < 0 else 0; A = -S if S < 0 else S
    e = A.bit_length() - 1 + g
    emin = 1 - bias
    quantum = (e - mb) if e >= emin else (emin - mb)
    sh = quantum - g
    if sh <= 0:
        m = A << (-sh); rem = 0; half = 0
    else:
        m = A >> sh; rem = A - (m << sh); half = 1 << (sh - 1)
    if rmode == 'rne':
        if rem > half or (rem == half and rem and (m & 1)): m += 1
    elif rmode == 'away':
        if sh > 0 and rem >= half: m += 1
    if m == 0: return 0
    if m >> (mb + 1): m >>= 1; quantum += 1
    if m >> mb: E = quantum + mb + bias
    else: E = 0
    maxE = (1 << eb) - 2
    if E > maxE:
        if ovf == 'inf': return (s << (eb + mb)) | (((1 << eb) - 1) << mb)
        return (s << (eb + mb)) | (maxE << mb) | ((1 << mb) - 1)
    return (s << (eb + mb)) | (E << mb) | (m & ((1 << mb) - 1))

def trunc_to(v, q, g, mode):
    """term v*2^q onto grid 2^g (q<g): returns integer multiple of 2^g."""
    sh = g - q; a = -v if v < 0 else v
    if mode == 'rz': t = a >> sh
    elif mode == 'rne':
        t = a >> sh; rem = a - (t << sh); h = 1 << (sh - 1)
        if rem > h or (rem == h and (t & 1)): t += 1
    elif mode == 'floor':
        t = a >> sh
        if v < 0 and (t << sh) != a: t += 1
    return -t if v < 0 else t

LAW = dict(F=25, xmin=-133, zero='excl', sub='den', csub='den', c_mode='rz', c_anchor=True, term='rz', ofmt='f32', rmode='rz',
           ovf='inf', cfmt='f32', tf32='trunc', ftz_out=False, neg0=False, fp8nan=True, nan_f32=0x7fffffff, nan_f16=0x7fff)

def cell(arow, brow, cbits, afmt, bfmt, P):
    """P: law dict. returns output bits (f32 bits, or f16 bits in low half)."""
    terms = []; X = None; nan = False; infs = set()
    for a, b in zip(arow, brow):
        da = dec(a, afmt, P['tf32'], P['fp8nan']); db = dec(b, bfmt, P['tf32'], P['fp8nan'])
        if da[0] == 'x' or db[0] == 'x': nan = True; continue
        if da[0] == 'i' or db[0] == 'i':
            o = db if da[0] == 'i' else da
            if o[0] == 'n' and o[2] == 0: nan = True
            else: infs.add(da[1] ^ db[1])
            continue
        sgn = da[1] ^ db[1]
        if da[2] == 0 or db[2] == 0:
            if P['zero'] != 'excl':
                off = 0 if P['zero'] == 'den' else -1
                ea = da[4] + (0 if da[2] else off); eb_ = db[4] + (0 if db[2] else off)
                X = ea + eb_ if X is None else max(X, ea + eb_)
            continue
        def an(d):
            if P['sub'] == 'act': return d[2].bit_length() - 1 + d[3]
            return d[4]
        e = an(da) + an(db)
        X = e if X is None else max(X, e)
        terms.append(((-1 if sgn else 1) * da[2] * db[2], da[3] + db[3]))
    f16o = P['ofmt'] == 'f16'
    nanout = P['nan_f16'] if f16o else P['nan_f32']
    ct = None
    if cbits is not None:
        if P['cfmt'] == 'f16':
            dc = dec(int(cbits) & 0xffff, 'f16')
        else:
            dc = dec(int(cbits) & 0xffffffff, 'f32')
        if dc[0] == 'x': nan = True
        elif dc[0] == 'i': infs.add(dc[1])
        elif dc[2] != 0:
            ct = ((-1 if dc[1] else 1) * dc[2], dc[3])
            if P['c_anchor']:
                ec = dc[4]
                if P['csub'] == 'act' and dc[2].bit_length() - 1 + dc[3] < dc[4]: ec = dc[2].bit_length() - 1 + dc[3]
                X = ec if X is None else max(X, ec)
    if nan or len(infs) > 1: return nanout
    if infs:
        s = infs.pop()
        if f16o: return 0xfc00 if s else 0x7c00
        return 0xff800000 if s else 0x7f800000
    if not terms and ct is None:
        return 0
    if X is None: X = -10 ** 6
    if P['xmin'] is not None: X = max(X, P['xmin'])
    g = X - P['F']
    S = 0; lo = g
    vals = []
    for v, q in terms:
        if q >= g: vals.append((v, q))
        else: vals.append((trunc_to(v, q, g, P['term']), g))
    if ct is not None:
        v, q = ct
        if q >= g or P['c_mode'] == 'exact': vals.append((v, q))
        else: vals.append((trunc_to(v, q, g, P['c_mode']), g))
    q0 = min(q for _, q in vals)
    S = sum(v << (q - q0) for v, q in vals)
    r = to_bits(S, q0, P['ofmt'], P['rmode'], P['ovf'])
    if P['ftz_out'] and r and ((r >> (23 if not f16o else 10)) & (0xff if not f16o else 0x1f)) == 0: r = 0
    return r

def law_for(idesc):
    cf = (idesc >> 4) & 3
    P = dict(LAW)
    if cf == 0: P.update(ofmt='f16', rmode='rne', cfmt='f16')
    return P
