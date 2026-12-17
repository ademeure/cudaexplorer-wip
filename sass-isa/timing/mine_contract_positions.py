"""Read fixed-latency spacings."""

from __future__ import annotations

import os

HERE = os.path.dirname(os.path.abspath(__file__))

OUT = os.path.join(HERE, "contract_positions.json")

_JUMPS = frozenset({"BRA", "JMP"})

_ENDS = frozenset({"EXIT", "RET", "KILL", "BRX", "BRXU", "JMX"})

_TRANSFERS = frozenset({"CALL", "RET"})

def _conditional(text, root):
    """The row may not transfer (verify_barriers.may_fall_through: a guard, a
    predicate operand, a branch's .DIV / .CONV)."""
    from verify_barriers import may_fall_through
    return may_fall_through(text.split(";", 1)[0].strip(), root)

def _blocks(texts, metas, addrs, A, M):
    n = len(texts)
    a2i = {a: i for i, a in enumerate(addrs)}
    leaders = set(A.block_leaders(texts, metas, addrs)) | {0}
    starts = sorted(x for x in leaders if 0 <= x < n)
    bid = {}
    blocks = []
    for k, st in enumerate(starts):
        en = (starts[k + 1] if k + 1 < len(starts) else n) - 1
        bid[st] = k
        blocks.append((st, en))
    succ = []
    for st, en in blocks:
        root = metas[en][3]
        cond = _conditional(texts[en], root)
        out = []
        if root in _JUMPS:
            m = A.BRANCH_TGT_RE.search(texts[en])
            t = a2i.get(int(m.group(1), 16)) if m else None
            if t is not None and t in bid:
                out.append(bid[t])
            if cond and en + 1 < n:
                out.append(bid[en + 1])
        elif root in _ENDS:
            if cond and en + 1 < n:
                out.append(bid[en + 1])
        elif en + 1 < n:
            out.append(bid[en + 1])
        succ.append(out)
    return blocks, succ

_RES = {}

def _fixed(fs, arch="sm_120a"):
    """A fixed-latency result by the law (resolve.py's ``fixed``); LDS / SHFL /
    MUFU / LDSM / I2F are not, whatever their scoreboard bits say."""
    hit = _RES.get(fs)
    if hit is None:
        R = _RES.get("__resolve__")
        if R is None:
            import importlib.util
            spec = importlib.util.spec_from_file_location("_contract_mine_resolve", os.path.join(HERE, "resolve.py"))
            R = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(R)
            _RES["__resolve__"] = R
        try:
            hit = bool(R.resolve(arch, fs).get("fixed"))
        except Exception:
            hit = False
        _RES[fs] = hit
    return hit

def _guard(text, M):
    g = M.GUARD_TXT_RE.match(text)
    if g is None or g.group(3) == "T":
        return None
    return (g.group(1) == "!", g.group(2) + g.group(3))

_ALL_PRED = frozenset(["P%d" % k for k in range(7)] + ["UP%d" % k for k in range(7)])

def _top2(xs, bases):
    """The two values a later read can need: the two largest clock bases or two
    smallest distances (the walk counts only 0 < d, so a zero needs a runner-up)."""
    u = sorted(set(xs), reverse=bases)
    return tuple(u[:2])

def _merge(items):
    """{key: bases} merging colliding keys with _top2, so a merge never raises a
    spacing and stays bounded."""
    out = {}
    for k, bs in items:
        out[k] = _top2(out.get(k, ()) + tuple(bs), True)
    return out

def predicate_writes(texts, metas, A):
    """Per row, the predicates it may write: its refined writes, or _ALL_PRED
    when sass_rw guessed or could not read a bank move (fail closed). Twin of
    verify_barriers.pred_writes (KNOWN_DEFECTS D63)."""
    refined = A.refine_metas(texts, metas)
    out = []
    for t, m in zip(texts, refined):
        if _unclassified(t):
            out.append(_ALL_PRED)
            continue
        out.append(frozenset(r for r in m[1] if r in _ALL_PRED) or None)
    return out

def read_spacings(texts, metas, fsigs, ctrls, addrs, A, M, fixed=None, cfg=None):
    """mine_kernel's walk on its own: ``{(writer, read, register): (spacing,
    kind)}``, each RAW read of a fixed-latency result at its smallest spacing
    over the CFG paths; ``kind`` is the register kind or P.G / P.D. ``fixed[i]``
    overrides which rows are fixed-latency writers; ``cfg`` receives blocks,
    succ, ends and guards. verify_schedule's contract guard runs the same walk."""
    n = len(texts)
    if n == 0:
        return {}
    blks, succ = _blocks(texts, metas, addrs, A, M)
    if cfg is not None:
        cfg["blocks"], cfg["succ"] = blks, succ
    preds = [[] for _ in blks]
    for b, ss in enumerate(succ):
        for t in ss:
            preds[t].append(b)
    guards = [_guard(t, M) for t in texts]
    # a BAR / CALL / RET ends a path only when it runs, and a CALL / RET that may
    # not transfer falls through
    from verify_barriers import guard_of
    ends = [(m[4] or m[3] in ("CALL", "BAR"))
            and not (_conditional(t, m[3]) if m[3] in _TRANSFERS else guard_of(t))
            for m, t in zip(metas, texts)]
    if cfg is not None:
        cfg["ends"], cfg["guards"] = ends, guards
    pwrites = predicate_writes(texts, metas, A)
    from rsi_core.sass_text import never_runs
    never = [never_runs(t) for t in texts]
    if fixed is None:
        fixed = [ct[2] == 7 and _fixed(fs) for ct, fs in zip(ctrls, fsigs)]
    maxd = M.MAX_D

    def run(b, IN, record):
        """Walk block b from IN ({reg: {(writer, shadows): dists}}) and return OUT.
        shadows: (guard, scoreboard) of guarded writers passed since the writer;
        dists are _top2 so merges never raise a spacing."""
        st, en = blks[b]
        S = {r: {k: tuple(-d for d in ds) for k, ds in ws.items()} for r, ws in IN.items()}
        c = 0
        for i in range(st, en + 1):
            reads, writes, _sk, root, barrier = metas[i]
            ct = ctrls[i]
            if record is not None and not never[i]:     # a row that never runs reads nothing
                guard = M.UNSET
                cg = guards[i]
                for r in reads:
                    ws = S.get(r)
                    if not ws:
                        continue
                    kd = A.kind_of(r)
                    if kd in ("P", "UP"):
                        if guard is M.UNSET:
                            guard = M.guard_reg_of(texts[i])
                        kd += ".G" if r == guard else ".D"
                    for (w, sh), bases in ws.items():
                        if any((cg is not None and g == cg) or (sb is not None and (ct[4] >> sb) & 1)
                               for g, sb in sh):
                            continue
                        for base in bases:
                            d = c - base
                            if not 0 < d <= maxd:
                                continue
                            k = (w, i, r)
                            prev = record.get(k)
                            if prev is None or d < prev[0]:
                                record[k] = (d, kd)
            if ends[i]:
                S = {}
            if never[i]:
                c += ct[0]
                continue
            g = guards[i]
            for r in writes:
                if g is None:
                    S[r] = {}
                elif r in S:
                    shadow = (g, ct[2] if ct[2] != 7 else None)
                    S[r] = _merge(((w, sh | {shadow}), bases) for (w, sh), bases in S[r].items())
                if fixed[i]:
                    ws = S.setdefault(r, {})
                    ws[(i, frozenset())] = _top2(ws.get((i, frozenset()), ()) + (c,), True)
            pw = pwrites[i]
            if pw:
                # writing a shadow's guard predicate drops that shadow (all of them
                # for uncertain predicate writes); collided keys merge
                for r in list(S):
                    ws = S[r]
                    if not any(pw is _ALL_PRED or s_[0][1] in pw for _w, sh in ws for s_ in sh):
                        continue
                    S[r] = _merge(((w, frozenset(s_ for s_ in sh if not (pw is _ALL_PRED or s_[0][1] in pw))),
                                   bases) for (w, sh), bases in ws.items())
            c += ct[0]
        out = {}
        for r, ws in S.items():
            o = {}
            for k, bases in ws.items():
                ds = tuple(sorted(c - x for x in bases if c - x <= maxd))
                if ds:
                    o[k] = ds
            if o:
                out[r] = o
        return out

    OUT = [None] * len(blks)
    if all(t > b for b, targets in enumerate(succ) for t in targets):
        # With only forward edges, every predecessor is final before this
        # block runs. Earn its records on that same pass instead of walking
        # every block once to settle it and again to record its reads.
        records = {}
        for b in range(len(blks)):
            incoming = {}
            for p in preds[b]:
                for reg, writers in OUT[p].items():
                    target = incoming.setdefault(reg, {})
                    for key, distances in writers.items():
                        target[key] = _top2(target.get(key, ()) + distances, False)
            OUT[b] = run(b, incoming, records)
        return records
    INs = [{} for _ in blks]
    work = list(range(len(blks)))
    queued = set(work)
    guard_iters = 0
    while work and guard_iters < 50 * len(blks) + 1000:
        guard_iters += 1
        b = work.pop(0)
        queued.discard(b)
        IN = {}
        for p in preds[b]:
            for r, ws in (OUT[p] or {}).items():
                t = IN.setdefault(r, {})
                for k, ds in ws.items():
                    t[k] = _top2(t.get(k, ()) + ds, False)
        INs[b] = IN
        o = run(b, IN, None)
        if o != OUT[b]:
            OUT[b] = o
            for t in succ[b]:
                if t not in queued:
                    work.append(t)
                    queued.add(t)
    rec = {}
    for b in range(len(blks)):
        run(b, INs[b], rec)
    return rec

_UNCLASSIFIED: dict = {}

def _unclassified(text):
    """sass_rw guessed the row's operands or marks it unknown."""
    hit = _UNCLASSIFIED.get(text)
    if hit is None:
        import sass_rw
        rw = sass_rw.classify(text, allow_guess=True)
        if len(_UNCLASSIFIED) > 1_000_000:
            _UNCLASSIFIED.clear()
        hit = _UNCLASSIFIED[text] = bool(rw.unknown) or rw.tier == "guess"
    return hit
