"""Law windows: producers whose consumers need a fixed spacing (IMMA, DMMA and legacy
HMMA operands), and the records that check it."""

import heapq
import re

import silicon_rules
from analyze_deps import BRANCH_TGT_RE, kind_of as _kind, roles_cached
from mine_floors_strict import guard_only_reg, guard_reg_of
from stall_laws import (
    dmma_dop_floor, DOPS, _fixed_fp64_law, mma_acc_contract, MMA_ACC_CONTRACT, raise_to,
    sb_law_pdest, sb_raw_law, sb_waw_law)
from stall_rows import _canon_arch, _never_runs, reachable, unheld_mma_roots

#: law_window_records' kinds: a RAW / WAW law window
#: the stalls do not carry
LAW_WINDOW = "raw-law"
LAW_WINDOW_WAW = "waw-law"


def law_producer_rows(arch, metas, texts=None):
    """The rows whose RAW or WAW windows carry a law.  With ``texts``, a row that never runs
    (an `@!PT` guard) opens no window, as in every other walk."""
    from sass_sched.barriers import raw_law_producer, waw_law_producer
    sat = unheld_mma_roots(arch)
    acc = MMA_ACC_CONTRACT.get(_canon_arch(arch)) or {}
    acc_roots = {k.split(".", 1)[0] for k in acc}
    return [p for p, m in enumerate(metas)
            if (raw_law_producer(arch, m[3]) or m[3] in sat
                or waw_law_producer(arch, m[3]) or m[3] in acc_roots)
            and not (texts is not None and _never_runs(texts[p]))]











DMMA_OPERAND_LAW = {"sm_100a": {"8x8x4": {"D0h0": (7, 0), "D1h1": (6, 2),
                                          "D2h1": (5, 0)}}}
#: Every unmeasured role or shape
DMMA_OPERAND_FLOOR = 7
DMMA_LAW_RULE = "dmma_operand"






HMMA_LAW_RULE = "hmma_operand"
#: sm_103a's IMMA operand law as a class, a fixed-latency result read by any IMMA operand
#: (the `imma_operand` class rule's cycles, 7)
IMMA_LAW_RULE = "imma_operand"
_LAW_RULES = {}
_CONSUMER_RULES = {}


def _law_rule(arch, name):
    """``(producer roots, cycles)`` of the silicon_rules class rule ``name`` on ``arch``;
    ``(frozenset(), None)`` when the arch has no such rule."""
    a = _canon_arch(arch)
    d = silicon_rules.data()
    got = _LAW_RULES.get((a, name))
    if got is not None and got[0] is d:
        return got[1]
    out = (frozenset(), None)
    for r in (d.get("raw_class_floors", {}).get(a) or ()):
        if isinstance(r, dict) and r.get("name") == name:
            out = (frozenset(r.get("producers") or ()), r.get("cycles"))
    _LAW_RULES[(a, name)] = (d, out)
    return out


def _dmma_law_producers(arch):
    return _law_rule(arch, DMMA_LAW_RULE)[0]


def _consumer_rules(arch):
    """Every class rule of ``arch`` keyed by its consumer roots that times a register read
    (silicon_rules' ``raw_class_floors`` rows that list ``consumers`` and the R kind):
    ``((producer roots, consumer roots, cycles, register kinds), ...)``.  The gate holds each
    one, so no rule needs listing here: sm_103a's `dmma_operand` and sm_120a's `mma_operand`
    reached the walks but not this gate.  A predicate read (P, UP: a branch's or a guard's)
    is the guard law's, which pads it on every path (guard_law)."""
    a = _canon_arch(arch)
    d = silicon_rules.data()
    got = _CONSUMER_RULES.get(a)
    if got is not None and got[0] is d:
        return got[1]
    out = tuple((frozenset(r.get("producers") or ()), frozenset(r["consumers"]), r["cycles"],
                 frozenset(r.get("kinds") or ()))
                for r in (d.get("raw_class_floors", {}).get(a) or ())
                if isinstance(r, dict) and r.get("consumers") and isinstance(r.get("cycles"), int)
                and "R" in (r.get("kinds") or ()))
    _CONSUMER_RULES[a] = (d, out)
    return out


def consumer_rule_law(arch, psig, csig, kind, crole=None, pdest=None, cycles=None):
    """The RAW law of a ``psig`` result read as a ``kind`` register by ``csig``: the largest
    cycles of the consumer-keyed class rules that name both roots and the kind, raised to the
    pair's other laws for an R read, or None.  ``cycles`` replaces a rule's value for a legacy
    HMMA reader, where hardware mode timed the very source register
    (hardware_timing.HardwareTiming.operand_law)."""
    proot = (psig or "").split(".", 1)[0]
    croot = (csig or "").split(".", 1)[0]
    v = None
    for prods, cons, cyc, kinds in _consumer_rules(arch):
        if croot in cons and proot in prods and kind in kinds:
            c = cycles if isinstance(cycles, int) and croot == "HMMA" else cyc
            v = c if v is None or c > v else v
    if v is None or kind != "R":
        return v
    laws = _pair_laws(_canon_arch(arch), psig, csig, crole, pdest)
    return max([v] + [w for w in laws if isinstance(w, int)])


def _pair_laws(a, psig, csig, crole, pdest):
    """The pair's other RAW laws an operand law is raised to."""
    return ((silicon_rules.raw_evidence(a, psig, csig, "R") or {}).get("cycles"),
            silicon_rules.position_floor(a, psig, csig, "R", (pdest or "d-1h0", crole)),
            _fixed_fp64_law(a, psig, "R", csig, "raw"),
            dmma_dop_floor(a, psig, csig, "R"))


def _dmma_operand_base(ctext, role):
    """The base register number of the DMMA operand ``role`` names in ``ctext``, or
    None."""
    m = re.match(r"D(\d+)h", str(role))
    if not ctext or not m:
        return None
    body = re.sub(r"^@!?U?P[T0-6]\s+", "", ctext.split(";", 1)[0].strip())
    ops = [o.strip() for o in body.split(None, 1)[1].split(",")] \
        if len(body.split(None, 1)) > 1 else []
    k = int(m.group(1)) + 1
    r = re.match(r"R(\d+)\b", ops[k]) if k < len(ops) else None
    return int(r.group(1)) if r else None


def dmma_operand_law(arch, psig, csig, crole, pdest=None, ctext=None):
    """The RAW law of a fixed-latency ``psig`` result read by DMMA ``csig`` at
    ``crole``, or None.  An unmeasured role, shape or base alignment takes
    DMMA_OPERAND_FLOOR.  Raise-only over the pair's other laws."""
    a = _canon_arch(arch)
    tab = DMMA_OPERAND_LAW.get(a)
    if tab is None or (csig or "").split(".", 1)[0] != "DMMA":
        return None
    if (psig or "").split(".", 1)[0] not in _dmma_law_producers(arch):
        return None
    shape = tab.get(((csig or "").split(".") + [""])[1]) or {}

    def point(u):
        hit = shape.get(str(u))
        if hit is None:
            return DMMA_OPERAND_FLOOR
        base = _dmma_operand_base(ctext, u)
        return hit[0] if base is not None and base % 4 == hit[1] \
            else DMMA_OPERAND_FLOOR
    v = max(point(u) for u in (getattr(crole, "units", None) or [crole]))
    laws = _pair_laws(a, psig, csig, crole, pdest)
    return max([v] + [w for w in laws if isinstance(w, int)])


def _operand_rule_law(arch, root, rule, psig, csig, crole, pdest, cycles=None):
    """The RAW law of a fixed-latency ``psig`` result read by a ``root`` (warp-MMA) ``csig``
    operand under the class rule ``rule``, raised to the pair's other laws, or None."""
    if (csig or "").split(".", 1)[0] != root:
        return None
    prods, v = _law_rule(arch, rule)
    if not isinstance(v, int) or (psig or "").split(".", 1)[0] not in prods:
        return None
    if isinstance(cycles, int):
        v = cycles
    laws = _pair_laws(_canon_arch(arch), psig, csig, crole, pdest)
    return max([v] + [w for w in laws if isinstance(w, int)])


def hmma_operand_law(arch, psig, csig, crole=None, pdest=None, cycles=None):
    """The RAW law of a fixed-latency ``psig`` result read by a legacy HMMA ``csig``
    operand (any spelling, any operand: A, B, C or a sparse form's metadata), or None:
    the `hmma_operand` class rule's cycles, raised to the pair's other laws. ``cycles``
    replaces the class rule's value where hardware mode timed the very source register
    (hardware_timing.HardwareTiming.operand_law)."""
    return _operand_rule_law(arch, "HMMA", HMMA_LAW_RULE, psig, csig, crole, pdest, cycles)


def imma_operand_law(arch, psig, csig, crole=None, pdest=None):
    """The RAW law of a fixed-latency ``psig`` result read by an IMMA
    ``csig`` operand (any spelling, any operand), or None: the `imma_operand` class rule's
    cycles (sm_103a), raised to the pair's other laws."""
    return _operand_rule_law(arch, "IMMA", IMMA_LAW_RULE, psig, csig, crole, pdest)


def law_consumer_rows(arch, metas):
    """The rows whose RAW windows into them carry a reader-keyed law: a DMMA under
    DMMA_OPERAND_LAW, and a consumer of every class rule one of ``metas``' rows
    produces for."""
    roots = {m[3] for m in metas}
    cons = {"DMMA"} if DMMA_OPERAND_LAW.get(_canon_arch(arch)) else set()
    for prods, cs, _cyc, _kinds in _consumer_rules(arch):
        if not prods.isdisjoint(roots):
            cons |= cs
    if not cons:
        return []
    return [c for c, m in enumerate(metas) if m[3] in cons]


def has_law_windows(arch, metas):
    return bool(law_producer_rows(arch, metas) or law_consumer_rows(arch, metas))


#: control rows past which the verifier's records see no reader
_LAW_OPAQUE_ROOTS = frozenset(("CALL", "RET", "BPT", "BRX", "BRXU", "JMX",
                               "JMXU"))


def _law_bound(arch, p, texts, metas, wrtdb, fsig):
    """The largest law a window from producer row ``p`` may carry over every register it
    writes and every consumer class (fail closed), or None."""
    from sass_sched.barriers import raw_law_producer, waw_law_producer
    root = metas[p][3]
    sat = root in unheld_mma_roots(arch)
    vals = []   # None where a law has no answer, dropped at the end
    for r in metas[p][1]:
        if r in ("RZ", "PT", "URZ", "UPT"):
            continue
        kd = _kind(r)
        pd = sb_law_pdest(texts[p], r)
        if raw_law_producer(arch, root):
            for cs in ("", fsig[p]):
                for kr in ((kd,) if kd not in ("P", "UP") else (kd + ".G", kd + ".D")):
                    for bf in (False, True):
                        vals.append(sb_raw_law(arch, fsig[p], cs, kr, pd, bf))
        if sat:
            vals.extend(_unheld_law_vals(arch, metas[p][2], kd, fsig[p]))
        if waw_law_producer(arch, root):
            vals.append(sb_waw_law(arch, fsig[p], "MOV", kd))
        vals.append(mma_acc_contract(arch, fsig[p], fsig[p], kd, None))
    # the per-pair answers miss the position tiers (sm_120a IMMA 26 binds only at a
    # known position): the root's arch-wide max (0: none) bounds them all
    vals.append(_arch_max_law(arch, root) or None)
    return max((v for v in vals if v is not None), default=None)


_ARCH_MAX_LAW = {}
_UNHELD_LAW_VALS = {}


def _unheld_law_vals(arch, psig, kd, pfs):
    """silicon_rules' RAW laws from an unheld warp-MMA producer of class ``psig`` toward the
    usual consumer classes and its own, and its WAW floors over them: the same for every row of
    that producer, so they are asked once per table read.  Every HMMA row is a law producer,
    and asking eight lookups for each of its registers on every row made a
    500-HMMA kernel's opaque-row check about 6 times slower."""
    d = silicon_rules.data()
    key = (_canon_arch(arch), psig, kd, pfs)
    got = _UNHELD_LAW_VALS.get(key)
    if got is not None and got[0] is d:
        return got[1]
    vals = []
    for cs in ("IADD3", "STS.64", "MOV", psig):
        vals.append(silicon_rules.raw_law(arch, psig, cs, kd, None, pfs))
        vals.append(silicon_rules.waw_floor(arch, psig, cs, kd))
    _UNHELD_LAW_VALS[key] = (d, tuple(vals))
    return tuple(vals)


def _arch_max_law(arch, root):
    """The largest cycles any law table of ``arch`` gives a ``root`` producer, else 0."""
    a = _canon_arch(arch)
    d = silicon_rules.data()
    got = _ARCH_MAX_LAW.get((a, root))
    if got is not None and got[0] is d:
        return got[1]

    m = 0
    mma_class = root in silicon_rules.MMA_CLASS_ROOTS
    for sec in ("raw_floors", "position_floors", "position_family_floors",
                "raw_prod_floors", "waw_floors"):
        for k, e in (d.get(sec, {}).get(a) or {}).items():
            # a raw_prod_floors form-class row ('MMA:m16k32') names every warp-MMA root
            own = k.split("|", 1)[0].split(".", 1)[0] == root or (
                mma_class and sec == "raw_prod_floors" and k.startswith("MMA:"))
            if own and isinstance(e, dict) and isinstance(e.get("cycles"), int):
                m = max([m, e["cycles"]] + [v for v in (e.get("consumer_pipe_cycles") or {}).values()
                                            if isinstance(v, int)])
    for pc, row in (d.get("sb_raw_floors", {}).get(a) or {}).items():
        if pc == root or (pc == "DOP" and root in DOPS):
            for k, v in row.items():
                if k.startswith("_"):
                    continue
                vs = v.values() if isinstance(v, dict) else (v,)
                m = max([m] + [x for x in vs if isinstance(x, int)])
    for form, v in (MMA_ACC_CONTRACT.get(a) or {}).items():
        if form.split(".", 1)[0] == root:
            m = max(m, v)
    _ARCH_MAX_LAW[(a, root)] = (d, m)
    return m


def _law_opaque_records(arch, texts, metas, stalls, ctrls, fsig, addrs, rows):
    """verify_kernel sees no reader past a row whose successors are not in the rows, so
    a law window still open there is refused at the largest law it may carry.  An
    overwrite on the way is ignored (a false refusal at worst)."""
    from sass_sched.cfg import build_cfg
    n = len(texts)
    try:
        cfg = build_cfg(texts, addrs, metas)
    except Exception:       # noqa: BLE001 - no CFG: every transfer is opaque
        cfg = None
    a2i = {a: i for i, a in enumerate(addrs)}
    wrtdb = [c[2] for c in ctrls]

    def _succ(i):
        if cfg is None:
            return [i + 1] if i + 1 < n else []
        return _row_succ(cfg, i)

    try:
        from sass_sched.cfg import unknown_transfers
        unk = set(unknown_transfers(texts, addrs, metas, cfg).rows) if cfg is not None \
            else None
    except Exception:       # noqa: BLE001 - unknown: every transfer row is opaque
        unk = None

    def _opaque(i):
        root = metas[i][3]
        # an unknown transfer; with no CFG, every sync row is one
        unknown = i in unk if unk is not None else root in ("BSYNC", "WARPSYNC", "ENDCOLLECTIVE")
        if root in _LAW_OPAQUE_ROOTS or unknown:
            return True
        if root in ("BRA", "JMP"):
            m = BRANCH_TGT_RE.search(texts[i])
            if not m:
                return True
            try:
                return a2i.get(int(m.group(1), 16)) is None
            except ValueError:
                return True
        return False

    out = []
    for p in rows:
        bound = _law_bound(arch, p, texts, metas, wrtdb, fsig)
        if bound is None:
            continue
        dist = {}
        heap = [(stalls[p], q) for q in _succ(p)]
        heapq.heapify(heap)
        while heap:
            d, i = heapq.heappop(heap)
            if d >= bound or dist.get(i, bound) <= d:
                continue
            dist[i] = d
            if not _never_runs(texts[i]) and _opaque(i):
                nxt = d + stalls[i]
                if nxt < bound:
                    out.append((LAW_WINDOW, addrs[i], fsig[p], fsig[i],
                                "", nxt, bound, p))
            for q in _succ(i):
                heapq.heappush(heap, (d + stalls[i], q))
    return out


def law_of_record(arch, rec, texts, metas, wrtdb, fsig, a2i, lowering=None):
    """The law of one verify_kernel record, or None when its window carries none: a RAW
    from a RAW-law producer, a warp-MMA with no evidenced interlock
    (stall_rows.unheld_mma_roots), into a DMMA operand or into a consumer of any
    consumer-keyed class rule (consumer_rule_law); a WAW from a
    WAW-law producer or such a warp-MMA to a non-MMA overwriter. ``lowering``: hardware
    mode's posture, whose timed HMMA source registers replace the class value
    (``operand_law``)."""
    from sass_sched.barriers import raw_law_producer, waw_law_producer
    kind = rec[0].split("-", 1)[0]
    p = rec[7] if len(rec) > 7 else None
    c = a2i.get(rec[1])
    if kind not in ("raw", "waw") or p is None or c is None or p < 0:
        return None
    r = rec[4]
    root = metas[p][3]
    sat = root in unheld_mma_roots(arch)
    kd = _kind(r)
    pd = sb_law_pdest(texts[p], r)
    law = None
    if kind == "raw":
        try:
            crole_ = roles_cached(texts[c])[1].get(r, "?-1h0")
        except Exception:           # noqa: BLE001 - unknown role
            crole_ = "?-1h0"
        # Verify keeps the MMA D -> C contract in every mode
        law = mma_acc_contract(arch, fsig[p], fsig[c], kd, (pd, crole_))
        hw = None
        if kd == "R":
            law = raise_to(law, dmma_operand_law(arch, fsig[p], fsig[c], crole_, pd, texts[c]))
            if lowering is not None and hasattr(lowering, "operand_law"):
                hw = lowering.operand_law(texts[p], texts[c], r)
        law = raise_to(law, consumer_rule_law(arch, fsig[p], fsig[c], kd, crole_, pd, cycles=hw))
        if raw_law_producer(arch, root):
            kr = kd if kd not in ("P", "UP") else kd + (
                ".G" if r == guard_reg_of(texts[c]) else ".D")
            law = raise_to(law, sb_raw_law(arch, fsig[p], fsig[c], kr, pd, wrtdb[p] == 7))
            if kr.endswith(".G") and guard_only_reg(texts[c]) != r:
                # read as guard and operand: the operand read's law too, as verify_kernel takes it
                law = raise_to(law, sb_raw_law(arch, fsig[p], fsig[c], kd + ".D", pd, wrtdb[p] == 7))
        if sat:
            law = raise_to(law, silicon_rules.raw_law(arch, metas[p][2], metas[c][2], kd,
                                                      (pd or "d-1h0", crole_), fsig[p]))
    else:
        if waw_law_producer(arch, root):
            law = sb_waw_law(arch, fsig[p], fsig[c], kd)
        if sat:
            law = raise_to(law, silicon_rules.waw_floor(arch, metas[p][2], metas[c][2], kd))
    return law


def law_window_records(arch, texts, metas, stalls, ctrls, fsig, floors,
                       addrs=None, lowering=None):
    """The windows a law fixes that the schedule leaves short, in any
    mode: verify_kernel's RAW / WAW records whose window carries a law, kept at the law,
    one per (kind, producer, row, register).  Exact mode pads only the slot before the
    reader, so a wider window ships short (sm_120a's IMMA 26 over one NOP) and the
    scheduler refuses it with this record."""
    from verify_schedule import verify_kernel
    if not has_law_windows(arch, metas):
        return []
    addrs = addrs if addrs is not None else [16 * i for i in range(len(texts))]
    a2i = {a: i for i, a in enumerate(addrs)}
    recs = verify_kernel(arch, metas, addrs, stalls, ctrls, fsig, floors, texts,
                         with_prod=True, contract_guard=False)
    wrtdb = [c[2] for c in ctrls]
    best = {}
    # keyed by the producer: a reader-keyed law bounding every fixed-latency
    # writer would refuse ptxas's own `MOV R10, 0x...` before each CALL
    for rec in _law_opaque_records(arch, texts, metas, stalls, ctrls, fsig, addrs,
                                   law_producer_rows(arch, metas, texts)):
        best[(rec[0], rec[7], rec[1], "")] = rec
    for rec in recs:
        law = law_of_record(arch, rec, texts, metas, wrtdb, fsig, a2i, lowering)
        if law is None or not rec[5] < law:
            continue
        kd = LAW_WINDOW if rec[0].startswith("raw") else LAW_WINDOW_WAW
        k = (kd, rec[7], rec[1], rec[4])
        if k not in best or rec[5] < best[k][5]:
            best[k] = (kd, rec[1], rec[2], rec[3], rec[4], rec[5], law, rec[7])
    return [best[k] for k in sorted(best, key=lambda k: (k[1], k[2], k[3], k[0]))]


def _row_succ(cfg, i):
    """Row ``i``'s successor rows over ``cfg``'s blocks."""
    b = cfg.block_of[i]
    if i + 1 < cfg.blocks[b][1]:
        return [i + 1]
    return [cfg.blocks[v][0] for v, _k in cfg.raw_succ[b]]


def law_graph(texts, addrs, metas):
    """The row graph law_window_rows walks, built once per program (800 records
    rebuilt it at ~41 ms each): ``(succ, pred, opaque)``, or None without a CFG."""
    from sass_sched.cfg import build_cfg, unknown_transfers
    n = len(texts)
    try:
        cfg = build_cfg(texts, addrs, metas)
        unk = set(unknown_transfers(texts, addrs, metas, cfg).rows)
    except Exception:       # noqa: BLE001 - no CFG: no window is the caller's own
        return None
    succ = [_row_succ(cfg, i) for i in range(n)]
    pred = [[] for _ in range(n)]
    for i in range(n):
        for j in succ[i]:
            pred[j].append(i)
    opaque = frozenset(x for x in range(n)
                       if x in unk or metas[x][3] in _LAW_OPAQUE_ROOTS)
    return succ, pred, opaque


def law_window_rows(texts, addrs, metas, p, c, stalls=None, law=None, graph=None):
    """The rows whose stalls time a short path of the window p -> c (``p == c`` is
    loop-carried): every non-final row x with d(p, x) + d1(x, c) < law, d1 over one edge
    or more, so c only when a short path runs through it.  None when no short
    path exists, or the graph is missing or opaque inside the law: the window is then
    the caller's own."""
    n = len(texts)
    if p is None or c is None or not (0 <= p < n and 0 <= c < n):
        return None
    if graph is None:
        graph = law_graph(texts, addrs, metas)
    if graph is None:
        return None
    succ, pred, opaque = graph
    if stalls is None or law is None:
        fwd = reachable(p, succ) | {p}
        if fwd & opaque:
            return None
        return sorted((fwd & reachable(c, pred)) | {p, c})

    def _dist(starts, edges, w):
        d = dict(starts)
        heap = [(t, x) for x, t in starts.items()]
        heapq.heapify(heap)
        while heap:
            t, x = heapq.heappop(heap)
            if t > d.get(x, law) or t >= law:
                continue
            for y in edges[x]:
                nt = t + w(x, y)
                if nt < law and nt < d.get(y, law):
                    d[y] = nt
                    heapq.heappush(heap, (nt, y))
        return d

    df = _dist({p: 0}, succ, lambda x, y: stalls[x])
    if any(x in opaque for x in df):
        return None             # the window may leave the rows inside its law
    db1 = _dist({x: stalls[x] for x in pred[c] if stalls[x] < law}, pred,
                lambda x, y: stalls[y])
    rows = {x for x in df if x in db1 and df[x] + db1[x] < law}
    return sorted(rows) if rows else None


def law_opaque_records(arch, texts, metas, stalls, ctrls, fsig, addrs=None):
    """The opaque-row law records alone, which every mode checks after its fill."""
    rows = law_producer_rows(arch, metas, texts)
    if not rows:
        return []
    addrs = addrs if addrs is not None else [16 * i for i in range(len(texts))]
    return _law_opaque_records(arch, texts, metas, stalls, ctrls, fsig, addrs, rows)


def read_setter_tokens(arch, texts, metas, crq):
    """Read-queue tokens for B2's read-side exception (GUARDED_RCOVER_FORMS): ``(crqr,
    crqg)``, row i's token as a read-barrier setter (``("g", token)`` for a guarded
    setter of a measured form) and its form token.  (== repair_schedule)"""
    from verify_barriers import (guard_never_runs, guard_of,
                                 guarded_rcover_forms, opcode_tok)
    forms = guarded_rcover_forms(_canon_arch(arch))
    crqg = [("g", q) if q is not None and forms and opcode_tok(t) in forms
            else None for t, q in zip(texts, crq)]
    crqr = [q if not t.lstrip().startswith("@")
            else None if guard_never_runs(guard_of(t)) else g
            for t, q, g in zip(texts, crq, crqg)]
    return crqr, crqg


def xu_order_rows(arch, texts):
    """The XU issue-order WAR cover's ``(readers, orderers)`` on ``arch``; ``(None, [])``
    when nothing can be waived."""
    from verify_barriers import opcode_tok, xu_order_pairs, xu_ordered_forms
    pairs = xu_order_pairs(_canon_arch(arch))
    if not pairs:
        return None, []
    orderers = [(i, f) for i, f in
                ((i, xu_ordered_forms(t, pairs)) for i, t in enumerate(texts)) if f]
    if not orderers:
        return None, []
    rf = frozenset().union(*pairs.values())
    return [f if f in rf else None for f in map(opcode_tok, texts)], orderers
