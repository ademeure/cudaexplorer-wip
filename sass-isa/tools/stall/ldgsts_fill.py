'Require the shared store separator on paths into LDGSTS.'

import re

from rsi_core.sass_memory import LDGSTS_FILL_ARCHES, LDGSTS_SMEM_STORES, ldgsts_fill_applies
from stall_rows import _never_runs
from stall_paths import running_preds

#: the verify_kernel record kind, api.Hazard kind and fill_partial infeasibility rule
LDGSTS_FILL = "ldgsts-fill"

_FILLER_RE = re.compile(r"^\s*@!PT\s+LDS\s+RZ\s*,\s*\[\s*RZ\s*\]\s*(;.*)?$")
_GUARD_RE = re.compile(r"^\s*@(!?)(U?P(?:T|\d+))\s+")


def ldgsts_filler(text):
    return bool(_FILLER_RE.match(text or ""))


def ldgsts_root(text):
    """The opcode root of a row, its guard dropped; a control row that never transfers
    reads NOP (`CALL.REL !PT` is no store)."""
    from analyze_deps import dead_transfer
    t = _GUARD_RE.sub("", text or "", count=1).strip()
    root = t.split(None, 1)[0].split(".", 1)[0] if t else ""
    return "NOP" if dead_transfer(root, text) else root


def ldgsts_fill_violations(arch, texts, addrs=None, metas=None, force=False):
    """The LDGSTS rows a shared store reaches with no filler between: ``[(ldgsts row,
    lowest store row)]``.  A forward dataflow over the stall walks' control flow; a store
    marks the path, a filler clears it.  Guards are ignored: a guard proves nothing about
    another lane's store."""
    if not (force or ldgsts_fill_applies(arch)) or \
            not any("LDGSTS" in (t or "") for t in texts):
        return []
    n = len(texts)
    if addrs is None:
        addrs = [16 * i for i in range(n)]
    if metas is None:
        from analyze_deps import classify_cached
        metas = []
        for t in texts:
            try:
                metas.append(classify_cached(t))
            except Exception:           # a guessed row (GuessedRWError)
                r = ldgsts_root(t)      # its root is all the CFG reads
                metas.append(((), (), r, r, False))
    never = [_never_runs(t) for t in texts]
    preds, calls = running_preds(metas, texts, addrs)
    callee = {k for k, _f in calls}
    store = [not never[k] and ldgsts_root(texts[k]) in LDGSTS_SMEM_STORES
             and not (k in callee and ldgsts_root(texts[k]) == "CALL")
             for k in range(n)]
    fill = [ldgsts_filler(t) for t in texts]
    din = [None] * n                    # a store reaching row k's issue
    out = [None] * n
    changed = True
    while changed:
        changed = False
        for k in range(n):
            din[k] = v = min((out[p] for p in preds[k] if out[p] is not None), default=None)
            o = k if store[k] else (None if fill[k] else v)
            if o != out[k]:
                out[k] = o
                changed = True
    return [(j, din[j]) for j in range(n)
            if din[j] is not None and not never[j]
            and ldgsts_root(texts[j]) == "LDGSTS"]


def ldgsts_fill_records(arch, texts, addrs, full_sig=None, metas=None):
    recs = []
    for j, k in ldgsts_fill_violations(arch, texts, addrs, metas):
        sig = full_sig[j] if full_sig is not None else \
            _GUARD_RE.sub("", texts[j], count=1).split(None, 1)[0]
        st = (_GUARD_RE.sub("", texts[k], count=1).split(None, 1) or ["?"])[0] + "@%#x" % addrs[k]
        recs.append((LDGSTS_FILL, addrs[j], st, sig, "", 0, 1))
    return recs
