"""Predict yield bits using the selected scheduler model."""

import os

import re

import input_identity

from rsi_core import paths as rsi_paths

DEFAULT_MODEL = os.path.join(rsi_paths.sched_data_dir(), "yield_tables_v1.pkl")

_PRED = re.compile(r"^@!?U?P[T0-9]+\s+")

ALWAYS_Y1 = {"CALL", "BSYNC", "NANOSLEEP", "DMMA", "UTCQMMA", "ATOM",
             "ATOMG", "ATOMS", "REDG", "REDUX", "CCTL", "UTMACCTL",
             "ARRIVES", "QSPC", "QMMA", "STAS", "BRX", "BRXU", "MATCH",
             "PREEXIT", "UTMAPF", "UCGABAR_ARV", "BMOV", "B2R", "BREV",
             "MOVM", "UTCCP", "UGETNEXTWORKID", "UVIRTCOUNT",
             "OMMA", "UTCOMMA", "FCHK", "CGAERRBAR"}

ALWAYS_Y0 = {"ERRBAR", "RPCMOV"}

_MMA = {"HMMA", "DMMA", "QMMA", "IMMA", "BMMA", "UTCHMMA", "UTCQMMA",
        "UTCIMMA", "OMMA", "HGMMA", "QGMMA"}

_MEM = {"LDG", "STG", "LDS", "STS", "LD", "ST", "LDL", "STL", "LDSM",
        "STSM", "LDGSTS", "ATOM", "ATOMS", "ATOMG", "RED", "LDTM", "STTM",
        "LDC", "LDCU", "ULDC", "TLD", "TEX"}

_BRANCH = {"BRA", "EXIT", "RET", "JMP", "CALL", "BSSY", "BSYNC", "BREAK",
           "KILL", "BPT"}

_SYNC = {"BAR", "DEPBAR", "WARPSYNC", "YIELD", "NANOSLEEP", "MEMBAR",
         "ERRBAR", "CGAERRBAR", "SYNCS", "LDGDEPBAR", "ELECT"}

def lroot(text):
    return _PRED.sub("", text).split(" ", 1)[0].split(".", 1)[0]

def rclass(rt):
    if rt in _MMA:
        return "mma"
    if rt in _MEM:
        return "mem"
    if rt in _BRANCH:
        return "br"
    if rt in _SYNC:
        return "sync"
    return "alu"

def hard_rule(root, stall, reuse):
    """Encoding invariants, then deterministic opcodes (DMMA at stall>=12 is y=0)."""
    if stall == 0:
        return 0
    if stall >= 12:
        return 0
    if reuse:
        return 1
    if root in ALWAYS_Y1:
        return 1
    if root in ALWAYS_Y0:
        return 0
    if stall == 1:
        return 1
    return None

def reuse_field(root, hi):
    """Operand-reuse nibble (ctrl bits 58-61); 0 for DEPBAR.

    On DEPBAR the field is not reuse: ptxas sometimes mirrors the SB index
    there, and nvdisasm ignores it. Reading it as reuse would force y=1 on
    NVIDIA's bimodal DEPBAR sites, and it rides verbatim because rewriting it
    can leave the legal encoding space."""
    return 0 if root == "DEPBAR" else (hi >> 58) & 0xF

def consumer_dist_bucket(i, metas, end):
    wrs = metas[i][1]
    if wrs:
        ws = set(wrs)
        for j in range(i + 1, min(i + 9, end)):
            if ws & set(metas[j][0]):
                d = j - i
                return d if d <= 3 else 4
    return 9

def _yreason_hard(root, st, ru):
    """(rule, note) for hard_rule's decision, in its order; None for the mined path."""
    if st == 0:
        return "yld:invariant", "stall==0 => y=0 (encoding invariant)"
    if st >= 12:
        return ("yld:invariant", "stall>=12 => y=0 (encoding invariant; too "
                "long to keep issuing)")
    if ru:
        return ("yld:invariant",
                "operand-reuse flag set => y=1 (encoding invariant)")
    if root in ALWAYS_Y1:
        return "yld:opcode", "%s always keeps issuing => y=1" % root
    if root in ALWAYS_Y0:
        return "yld:opcode", "%s never keeps issuing => y=0" % root
    if st == 1:
        return "yld:heuristic", "stall==1 => y=1 (issue-pair heuristic)"
    return None

YIELD_RULES = {
    "mined": None,
    "nv_pace": {"threshold": 10, "reset_stall": 5, "stalls": (2,)},


    "yl_pace": {"threshold": 10, "reset_stall": 3, "stalls": (2,),
                "dep": "none", "bar_guard": 7},
}

def _first_touch(metas):
    """Per row: the first later row reading or overwriting one of its
    destinations, else None (barriers._generate_v1's linear first toucher)."""
    from sass_sched.barriers import is_dest
    out = [None] * len(metas)
    nxt = {}
    for i in range(len(metas) - 1, -1, -1):
        reads, writes = metas[i][0], metas[i][1]
        out[i] = min((nxt[d] for d in writes if is_dest(d) and d in nxt),
                     default=None)
        for r in reads:
            nxt[r] = i
        for d in writes:
            nxt[d] = i
    return out

def _setters(texts, metas, arch):
    """Per row: would the barrier generator allocate a write scoreboard?

    The linear test can disagree with the CFG engine on an LDC whose toucher
    is across a back edge, a CALL/RET or a jumped-over branch. Only a pacing
    yield bit moves then, never a hazard. The input words are never read."""
    from analyze_deps import refine_metas
    from sass_sched.barriers import sets_write_barrier
    rm = refine_metas(texts, metas)
    first = _first_touch(rm)
    return [bool(sets_write_barrier(i, texts[i], rm[i], arch, first[i]))
            for i in range(len(texts))]

def _active_rule(rule):
    if rule is None:
        rule = "mined"
    if rule not in YIELD_RULES:
        raise ValueError("unknown yield rule %r (want one of %s)"
                         % (rule, ", ".join(sorted(YIELD_RULES))))
    return rule

def predict_yields(texts, his, stalls, metas, model=None, rule=None, arch=None,
                   setters=None):
    """Predict bit 45 for every instruction from predicted stalls and context.

    ``rule`` names a YIELD_RULES entry (None: "mined"). A pacing rule needs
    ``arch`` (the barrier generator's setters) or explicit per-row ``setters``.
    With reasons on, each decision is logged where it is made."""
    if model is None:
        model = _load_model()
    n = len(texts)
    rts = [lroot(t) for t in texts]
    end = n
    while end > 0 and rts[end - 1] == "NOP":
        end -= 1
    try:
        import predict_stall as _predictor
        _ps = _predictor._call_state()
        _rsn = _ps.REASONS
    except Exception:
        _ps, _rsn = None, False
    if _rsn:
        _ps.REASON_LOG.reset_yld(n)  # last predict_yields call wins
    pace = YIELD_RULES[_active_rule(rule)]
    setter = None
    if pace:
        if setters is not None:
            setter = [bool(x) for x in setters]
            if len(setter) != n:
                raise ValueError("setters: %d rows for %d texts"
                                 % (len(setter), n))
        elif arch is not None:
            setter = _setters(texts, metas, arch)
        else:
            raise ValueError("yield rule %r needs an arch" % rule)
    cyc = 0  # stall cycles since a switch point
    out = [0] * n  # trailing padding NOPs: y=0 (invariant)
    for i in range(n):
        if i >= end:
            if _rsn:
                _ps.REASON_LOG.yadd(i, "yld:pad", 0,
                                    note="trailing NOP padding => y=0 "
                                         "(encoding invariant)")
            continue
        if pace:
            p = _pace_decide(i, rts, his, stalls, metas, model, end, _ps,
                             _rsn, pace, setter, cyc)
            out[i] = p
            if p == 0 or (stalls[i] >= pace["reset_stall"]
                          and not setter[i]):
                cyc = 0
            else:
                cyc += stalls[i]
            continue
        out[i] = _decide(i, rts, his, stalls, metas, model, end, _ps, _rsn)
    return out

def _pace_decide(i, rts, his, stalls, metas, model, end, _ps, _rsn, pace,
                 setter, cyc):
    """The pacing law on an eligible row, else the mined decision."""
    st = stalls[i]
    if st in pace["stalls"] and rclass(rts[i]) == "alu" and not setter[i] \
            and hard_rule(rts[i], st, reuse_field(rts[i], his[i])) is None:
        p = 0 if cyc >= pace["threshold"] else 1
        guard = pace.get("bar_guard", 0)
        if p == 0 and guard and any(
                rts[j] == "BAR" for j in range(i + 1, min(end, i + 1 + guard))):
            if _rsn:
                _ps.REASON_LOG.yadd(
                    i, "yld:pace-bar", 1, cause={"stall": st, "cycles": cyc},
                    note=("pacing law due (%d cycles) but a BAR is within %d "
                          "rows: a yield there delays the barrier => y=1"
                          % (cyc, guard)))
            return 1
        if _rsn:
            _ps.REASON_LOG.yadd(
                i, "yld:pace", p, cause={"stall": st, "cycles": cyc},
                note=("NVIDIA's pacing law: %d stall cycles since the last "
                      "switch point %s the %d-cycle threshold => y=%d"
                      % (cyc, ">=" if p == 0 else "<", pace["threshold"], p)))
        return p
    if pace.get("dep", "mined") == "none" and \
            hard_rule(rts[i], st, reuse_field(rts[i], his[i])) is None:
        if _rsn:
            _ps.REASON_LOG.yadd(
                i, "yld:nodep", 1, cause={"stall": st, "cycles": cyc},
                note=("no dependency-wait yield (rule dep=none): a free row "
                      "the pacing law does not pick keeps issuing => y=1"))
        return 1
    return _decide(i, rts, his, stalls, metas, model, end, _ps, _rsn)

def _decide(i, rts, his, stalls, metas, model, end, _ps, _rsn):
    """One row of the "mined" decision list."""
    ru = reuse_field(rts[i], his[i])
    wt = 1 if (his[i] >> 52) & 0x3F else 0
    st = stalls[i]
    p = hard_rule(rts[i], st, ru)
    if p is not None:
        if _rsn:
            rule, note = _yreason_hard(rts[i], st, ru)
            _ps.REASON_LOG.yadd(i, rule, p,
                                cause={"stall": st, "reuse": int(bool(ru))},
                                note=note)
        return p
    if i + 1 < end:
        nc = rclass(rts[i + 1])
        nwt = 1 if (his[i + 1] >> 52) & 0x3F else 0
    else:
        nc, nwt = "END", 0
    distb = consumer_dist_bucket(i, metas, end)
    rt = rts[i]
    p = None
    rnote = None
    for lev, key in (("E", (rt, st, wt, nc, nwt, distb)),
                     ("D", (rt, st, wt, nc, nwt)),
                     ("C", (rt, st, wt))):
        c = model[lev].get(key)
        if c and c[0] + c[1] >= 30 and c[0] != c[1]:
            p = 1 if c[1] > c[0] else 0
            if _rsn:
                if lev == "E":
                    ctx = ("%s, stall=%d, wait=%d, next=%s, next-wait=%d, "
                           "consumer-dist=%s" % (rt, st, wt, nc, nwt, distb))
                elif lev == "D":
                    ctx = ("%s, stall=%d, wait=%d, next=%s, next-wait=%d"
                           % (rt, st, wt, nc, nwt))
                else:
                    ctx = "%s, stall=%d, wait=%d" % (rt, st, wt)
                tot = c[0] + c[1]
                rnote = ("NVIDIA emitted y=%d in %d/%d (%d%%) of {%s} sites "
                         "[learned, context level %s]"
                         % (p, max(c), tot, round(100 * max(c) / tot),
                            ctx, lev))
            break
    if p is None:
        c = model["B"].get((st, wt))
        p = (1 if c[1] >= c[0] else 0) if c else 1
        if _rsn:
            if c:
                tot = c[0] + c[1]
                rnote = ("NVIDIA emitted y=%d in %d/%d (%d%%) of {stall=%d, "
                         "wait=%d} sites [learned, coarse fallback]"
                         % (p, max(c), tot, round(100 * max(c) / max(tot, 1)),
                            st, wt))
            else:
                rnote = "no corpus evidence for this context => default y=1"
    if _rsn:
        _ps.REASON_LOG.yadd(i, "yld:mined", p,
                            cause={"stall": st, "reuse": int(bool(ru))},
                            note=rnote)
    return p

_MODELS = {}  # (path, sha256 of the bytes read) -> model

def _load_model(path=DEFAULT_MODEL):
    """The yield tables at ``path``, read once per file version (a rewrite in place misses)."""
    return input_identity.cached_pickle(_MODELS, path)
