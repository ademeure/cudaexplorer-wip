"""variants: build binary-edited copies of a patched cubin (all kernels) and check them with sass_analyze."""
import sys, json, base64, os
sys.path.insert(0, '<scratch>/mcp')
sys.path.insert(0, '<scratch>/tc5/x_scaled')
from kbrun import call
from mpatch import *

def kernels(data):
    c = Cubin(data)
    return [s['name'][6:] for s in c.sections if s['name'].startswith('.text.')]

def variant(data, rule, only=None):
    out, allE = data, {}
    for k in kernels(data):
        if only and k not in only: continue
        out, e = patched(out, k, rule)
        allE[k] = e
    return out, allE

def disasm_mma(data, kernel):
    """[(word idx, disasm text, control)] for the MMA rows of kernel."""
    an = call('kbox', 'sass_analyze', {'cubin_b64': base64.b64encode(data).decode(), 'kernel': kernel, 'max_rows': 4096})
    rows = an.get('rows')
    if rows is None: return ('ERR', json.dumps(an)[:600])
    c = Cubin(data)
    idx = [i for i, _ in mma_list(c, kernel)]
    return [(i, rows[i]['disasm'], rows[i].get('control')) for i in idx]
