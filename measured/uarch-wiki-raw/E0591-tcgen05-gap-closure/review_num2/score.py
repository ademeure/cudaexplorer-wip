import sys, json, pickle, functools, time
sys.path.insert(0, '/tmp/review2_num2')
import numpy as np
import mylaw
mylaw.dec = functools.lru_cache(maxsize=None)(mylaw.dec)
from mylaw import cell, law_for, LAW
SB = {'tf32': 31, 'bf16': 15, 'f16': 15, 'e4m3': 7, 'e5m2': 7, 'e3m4': 7, 'e2m3': 5, 'e3m2': 5, 'e2m1': 3}

def predict(c, P, A=None, B=None, use_C=True):
    A = np.asarray(c['A'] if A is None else A, np.int64); B = np.asarray(c['B'] if B is None else B, np.int64)
    idesc = c['idesc']
    if (idesc >> 13) & 1: A = A ^ (1 << SB[c['afmt']])
    if (idesc >> 14) & 1: B = B ^ (1 << SB[c['bfmt']])
    C = c['C'] if (c['mode'] == 1 and use_C) else None
    Al = [tuple(int(x) for x in r) for r in A]; Bl = [tuple(int(x) for x in r) for r in B]
    out = np.zeros((128, 64), np.uint32)
    for m in range(128):
        for n in range(64):
            out[m, n] = cell(Al[m], Bl[n], None if C is None else int(C[m, n]), c['afmt'], c['bfmt'], P)
    return out

def P_(c, **kw):
    P = law_for(c['idesc']); P.update(kw); return P
