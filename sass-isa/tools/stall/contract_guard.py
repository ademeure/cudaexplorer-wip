"""The contract guard.  NVIDIA's contract for a fixed-latency RAW pair
(sass-isa/timing/contract.py ``pair``) is the tightest spacing NVIDIA's own words
give it; where it is STRONG (>= 30 reads) no schedule may space a read below it.
``contract_violations`` runs the miner's own walk on the schedule, so it judges
exactly the reads the contract was mined from.  The shipped floors sat below it on
80 sm_120a keys (FHADD -> FFMA mined 1 vs 4)."""

import os

from analyze_deps import kind_of as _kind, metas_key
from stall_rows import _contract_arch, _never_runs, reachable


class ContractRecord(tuple):
    """A contract guard record, marked so fill_partial's O6 can tell it from the walk's
    record of the same pair."""


class RowsRoute(tuple):
    """A record's route given as its rows."""


def route_rows(p, route, c):
    """The rows a window's path runs from producer row p up to (not including) consumer
    row c, over the route's hops; a RowsRoute's own rows."""
    if isinstance(route, RowsRoute):
        return list(route)
    hops = []
    while route is not None:
        route, hop = route
        hops.append(hop)
    rows, start = [], p
    for s, d in reversed(hops):
        rows.extend(range(start, s + 1))
        start = d
    rows.extend(range(start, c))
    return rows


_CONTRACT = {}          # (arch, rule states) -> contract.Floors, or None (no position tier)
_CONTRACT_RAW = {}      # (arch, pfs, kr, cfs, rule states) -> the STRONG value or None
_CONTRACT_ID = [None]   # the positions file's identity the caches hold


class ContractUnavailable(RuntimeError):
    """A timing file the contract guard reads is missing or unreadable.  A refusal,
    never a pass."""


def contract_refresh():
    """Drop the contract caches when contract_positions.json changed (a long-lived
    server outlives an edit of it)."""
    import input_identity
    from verify_schedule import positions_path
    from rsi_core import identity
    identity.note(positions_path())
    # the file's content key: a rewrite that keeps the size and the mtime is another
    k = input_identity.key(positions_path())
    ident = None if k[1] is None else k[1:]
    if ident != _CONTRACT_ID[0]:
        _CONTRACT.clear()
        _CONTRACT_RAW.clear()
        _CONTRACT_ID[0] = ident


def contract_forget():
    """Drop every contract cache and the file identity they were read under, so the next
    question reads the timing files again (a test that swaps them starts cold this way)."""
    _CONTRACT.clear()
    _CONTRACT_RAW.clear()
    _CONTRACT_ID[0] = None


def contract_floors(arch):
    """(contract module, the Floors of the arch's position tier), or None when the arch
    has no position rows.  ContractUnavailable when a file it needs is unreadable."""
    from verify_schedule import positions_path, timing_module
    key = (arch, _pressed_state())
    got = _CONTRACT.get(key, _CONTRACT)
    if got is not _CONTRACT:
        return got
    import json
    try:
        with open(positions_path(), encoding="utf-8") as f:
            cd = json.load(f)
        rows = (cd.get("archs") or {}).get(arch)
        pools = (cd.get("pools") or {}).get(arch)
    except (OSError, ValueError) as e:
        raise ContractUnavailable(
            "the contract guard cannot read %s (%s): ship "
            "sass-isa/timing/contract_positions.json beside tools/stall"
            % (positions_path(), e)) from None
    got = None
    if rows:
        contract = timing_module("contract")
        try:
            on, clean = (key[1] or (False, False))[:2]
            contract.check_positions(cd, arch, on, clean)
            got = (contract, contract.Floors(arch, {}, {}, {}, rows, pools, on, clean))
        except ValueError as e:
            raise ContractUnavailable("the contract guard refuses %s: %s" % (positions_path(), e)) from None
    # a local answer: a concurrent contract_refresh cannot take it away
    _CONTRACT[key] = got
    return got


def _pressed_state():
    """The contract's rule states, a cache key part; None when contract.py is not
    shipped."""
    from verify_schedule import timing_module
    try:
        C = timing_module("contract")
    except ContractUnavailable:
        return None
    on = C.pressed_rule()
    return (on, C.clean_rule(), C.law_sha() if on else None)


def contract_raw_floor(arch, pfs, kr, cfs):
    """NVIDIA's STRONG contract value for the RAW pair, or None."""
    arch = _contract_arch(arch)
    key = (arch, pfs, kr, cfs, _pressed_state())
    got = _CONTRACT_RAW.get(key, _CONTRACT_RAW)
    if got is not _CONTRACT_RAW:
        return got
    got = None
    cf = contract_floors(arch)
    if cf is not None and kr in cf[0].KINDS:
        c = cf[0].pair(arch, pfs, cfs, kind=kr, fl=cf[1])
        if c.get("strong") and c.get("value") is not None:
            got = int(c["value"])
    _CONTRACT_RAW[key] = got
    return got


def contract_violations(arch, texts, metas, full_sig, ctrls, addrs):
    """The reads a schedule spaces below NVIDIA's STRONG contract: ``[(writer, reader,
    register, spacing, contract, rows, span)]``, sorted, by the contract miner's own walk
    (mine_contract_positions.read_spacings).  ``rows``: the rows every counted path runs;
    ``span``: None for a one-block read, else every row some path can run."""
    import barrier_flow
    def key():
        return ('contract_violations', arch, tuple(texts), tuple(full_sig),
                tuple(tuple(c) for c in ctrls), tuple(addrs),
                metas_key(metas),
                _CONTRACT_ID[0], _pressed_state())
    def copy(records):
        return [(w, c, r, d, ct, list(rows), None if span is None else list(span))
                for w, c, r, d, ct, rows, span in records]
    return barrier_flow.kept(key,
        lambda: _contract_violations(arch, texts, metas, full_sig, ctrls, addrs), copy)


def _contract_violations(arch, texts, metas, full_sig, ctrls, addrs):
    from verify_schedule import timing_module
    arch = _contract_arch(arch)
    if contract_floors(arch) is None:
        return []
    import analyze_deps
    import mine_floors_strict
    mcp = timing_module("mine_contract_positions")
    cfg = {}
    # a writer that never runs writes no result (it still ends a path)
    fixed = [c[2] == 7 and not _never_runs(t) for c, t in zip(ctrls, texts)]
    sp = mcp.read_spacings(texts, metas, full_sig, ctrls, addrs, analyze_deps,
                           mine_floors_strict, fixed=fixed, cfg=cfg)
    blocks, succ = cfg.get("blocks") or [], cfg.get("succ") or []
    bix = {i: b for b, (st, en) in enumerate(blocks) for i in range(st, en + 1)}
    fwd, bwd = {}, {}

    def _reach(b, edges, memo):
        if b not in memo:
            memo[b] = reachable(b, edges)
        return memo[b]

    preds = [[] for _ in blocks]
    for b, ss in enumerate(succ):
        for t in ss:
            preds[t].append(b)
    out = []
    operand_reads = {}
    for (w, i, r), (d, kd) in sp.items():
        ct = contract_raw_floor(arch, full_sig[w], kd, full_sig[i])
        if kd.endswith(".G"):
            data = contract_raw_floor(arch, full_sig[w], kd[:-1] + "D", full_sig[i])
            if data is not None and d < data and (ct is None or ct < data):
                # The miner records one kind per physical predicate. A predicate can
                # also be read through an operand, whose own contract still applies.
                if i not in operand_reads:
                    body = mine_floors_strict.GUARD_TXT_RE.sub("", texts[i], count=1)
                    try:
                        if full_sig[i].split(".", 1)[0] in analyze_deps.BANK_MOVE_ROOTS:
                            operand_reads[i] = analyze_deps.possible_bank_reads(body)
                        else:
                            meta = analyze_deps.classify_cached(body, allow_guess=False)
                            operand_reads[i] = analyze_deps.refine_metas([body], [meta])[0][0]
                    except Exception:  # noqa: BLE001 - an unreadable operand may require the stronger floor
                        operand_reads[i] = None
                if operand_reads[i] is None or r in operand_reads[i]:
                    ct = data
        if ct is None or d >= ct:
            continue
        bw, bi = bix[w], bix[i]
        if bw == bi and w < i:
            rows, span = list(range(w, i)), None
        else:
            rows = list(range(w, blocks[bw][1] + 1)) + list(range(blocks[bi][0], i))
            # only the blocks strictly between writer and reader add whole rows
            mid = (_reach(bw, succ, fwd) & _reach(bi, preds, bwd)) - {bw, bi}
            rs = set(rows)
            for b in mid:
                rs.update(range(blocks[b][0], blocks[b][1] + 1))
            span = sorted(rs)
        out.append((w, i, r, d, ct, rows, span))
    out.sort()
    return out


def pair_contract(arch, pfs, cfs, reg=None):
    """The largest STRONG contract for ``pfs`` -> ``cfs`` read through ``reg``'s kind
    (every kind when None), or None."""
    if reg:
        kd = _kind(reg)
        kinds = (kd,) if kd in ("R", "UR") else (kd + ".G", kd + ".D")
    else:
        kinds = ("R", "UR", "P.G", "P.D", "UP.G", "UP.D")
    vals = [v for v in (contract_raw_floor(arch, pfs, k, cfs) for k in kinds)
            if v is not None]
    return max(vals) if vals else None


def contract_record_floor(arch, rec):
    """The STRONG contract a ``raw`` record's floor is, or None."""
    if rec[0] != "raw":
        return None
    kd = _kind(rec[4])
    for kr in ((kd,) if kd in ("R", "UR") else (kd + ".G", kd + ".D")):
        ct = contract_raw_floor(arch, rec[2], kr, rec[3])
        if ct is not None and ct == rec[6]:
            return ct
    return None
