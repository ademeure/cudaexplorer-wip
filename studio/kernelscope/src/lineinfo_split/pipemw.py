"""Several warps per SMSP, model v2 (sm_120a): the whole SM, its four SMSPs in one walk.

``analyze`` answers ``warps`` > 1 with :func:`multiwarp_sm` (``mw``, ``model: "v2"``); v1 (one
SMSP with a 1/4 slice of each per-SM unit) stays as ``pipemodel.multiwarp``. Ported from
``analysis/multiwarp/mwsim.py`` at 6a2a7e7b86 (identical spans at its DEFAULTS, switched-off
knobs left out); docs/PIPELINE_VIEW.md "Several warps" gives each mechanism's basis.

The 4 x p warps of one CTA leave a barrier (warp g on SMSP g % 4), each keeping the one-warp
walk's own cost of every row. Shared: each SMSP's issue port (one row a cycle; the last issuer
keeps it while its last row had yield 1, else the youngest ready warp); barrier-exit skew in
groups of four, youngest first, start(g) = round((G-1-g//4)/(G-1) x (skew_a + skew_b x P));
per-SMSP units (one op per ``busy``, steered ops by ``pipemodel.steer_pick``); per-SM units
(fp64, LSU, ADU: one FCFS server, ``share`` cycles an op, behind a per-SMSP stage); per-SMSP
queues before queued units (``q_xu``, ``q_fp64``, ``q_adu``, ``q_lsu_g``, ``q_lsu_s``,
``q_port``); the L1-miss byte port (``port_bw`` B/cycle: L1-skipping loads release ``l2_lat``
after it, global stores take max(bytes/``st_bw``, ``st_min``), merged lines no minimum, behind a
``sbuf_n`` store buffer); the L1 beside shared memory (``l1_bytes``: overflowing L1-hit loads
miss); and each SMSP's two register banks (after-reuse counts when the same warp issued the
previous row, else before-reuse counts).
"""
from __future__ import annotations

import bisect
import math
import re
from typing import Dict, List, Optional, Sequence

from .pipemodel import F_GUARD_OFF, F_INSN, F_UNREACHABLE, MW_SMSPS, steer_order, steer_pick, timing

MODEL = "v2"
#: the knobs at their shipped values (mwsim.py DEFAULTS at 6a2a7e7b86, switched-off ones absent)
DEFAULTS: Dict[str, object] = dict(
    skew_a=3.0, skew_b=0.1,                      # barrier-exit skew (the e2e harness's BAR.SYNC, stall 6)
    q_xu=3, q_fp64=3, q_adu=3, q_lsu_g=6, q_lsu_s=1, q_port=1,   # per-SMSP queue depths (0: none)
    port_bw=32.0, st_bw=32.0, st_min=8.0, st_merge=True,         # the L1-miss byte port, B / cycle
    l2_lat=365, sbuf_n=16, l1_bytes=81920, bank=True,
    bcast_share=0.0)                             # a uniform-address shared load's per-SM share cap (0: off)
#: per-arch knob values (sm_120a is DEFAULTS): the walk's parameters, several fitted on the
#: multiwarp set M, sourced in ARCH_KNOBS_SOURCE; still refused by pipemodel.MW_ARCHES until a
#: held-out set passes
_FAST = dict(port_bw=96.0, sbuf_n=32, q_adu=4, l1_bytes=212992)
#: B200/B300: a uniform-address shared load is a broadcast; LDS.128 takes 2 LSU cycles, not 4 (set W4)
_BCAST = dict(bcast_share=2.0)
ARCH_KNOBS: Dict[str, Dict[str, object]] = {
    "sm_120a": {},
    "sm_89": dict(l2_lat=282),
    "sm_90a": dict(_FAST, l2_lat=310),
    "sm_100a": dict(_FAST, l2_lat=310, **_BCAST),
    "sm_103a": dict(_FAST, l2_lat=320, **_BCAST),
}
_M = "analysis/multiwarp/results/arch_B (set M, one round per arch; the fit: README 'Other archs')"
_FAST_SRC = {
    "port_bw": "fitted on set M (m1_strong_*: LDG.E.128.STRONG.GPU at W 8-32 reads 79-99 B / cycle); "
               "the probe stream reads 121-124 B / cycle one SM (probes_<arch>.json): " + _M,
    "sbuf_n": "fitted on set M (m2_stg128_*: 32 stores of one CTA leave the SM with no stall at W 8 / 16): " + _M,
    "q_adu": "fitted on set M (m4_ldc_iadd / m4_s2ur_uiadd at W 32): " + _M,
    "l1_bytes": "inferred: 256 KB of L1 + shared memory per SM less the harness's 48 KB of shared memory "
                "(set M m1_plain_n8 at W 32, 128 KB of lines, reads L1 hits)",
    "l2_lat": "fitted on set M (m1_strong_*), within the probe's L2 chase (H100 297, B200 311, B300 300 "
              "cycles a hop, address math included): " + _M}
_BCAST_SRC = ("measured (%s, two rounds): 8 LDS.128 at a uniform address per warp read 2.0 cycles per op per SM "
              "(W 8 -> W 32 slope, cell w_lds_uni_b8), per-lane LDS.128 4.0 (w_lds_lane_b8, the law's 4), uniform 32-bit "
              "LDS 1.0 (w_lds_uni32_b8): analysis/multiwarp/results/w1law/ (summary_W_<arch>.json)")
ARCH_KNOBS_SOURCE: Dict[str, Dict[str, str]] = {
    "sm_120a": {},
    "sm_89": {"l2_lat": "the probe's L2 chase, 282 cycles a hop (probes_sm_89.json; set M m1_strong_* "
                        "reads it within 3%): " + _M,
              "_same": "port_bw 32, st_bw 32 (the probes: one SM's L1-miss read and store port), l1_bytes "
                       "(128 KB of L1 + shared, as gb202) are sm_120a's values"},
    "sm_90a": dict(_FAST_SRC),
    "sm_100a": dict(_FAST_SRC, bcast_share=_BCAST_SRC % "B200"),
    "sm_103a": dict(_FAST_SRC, bcast_share=_BCAST_SRC % "B300"),
}
_BOOL = ("st_merge", "bank")
_POS = ("port_bw", "st_bw", "sbuf_n")            # must be > 0

#: v2's held-out block-span |error| %, median / p90 at 2/4/6/8 warps per SMSP, with the e2e
#: harness's lap fence (without it the harness's own stores inflated spans above 4 warps: old_harness).
#: Source: analysis/multiwarp/results/fence/table_{N,P}.md on branch mw-model.
VALIDATION = {
    "label": "median-validated, p90 open at 6-8 warps per SMSP",
    # set P: blind for this exact model (predicted before silicon)
    "blind": {"set": "P (held out, 60 real-kernel blocks, frozen before results)",
              "W": [8, 16, 24, 32], "v2": [[2.1, 10.2], [3.6, 10.5], [4.2, 19.7], [3.9, 17.9]],
              "v1": [[4.9, 16.2], [4.2, 13.9], [3.3, 23.2], [3.2, 23.0]]},
    "set": "N (held out, 52 blocks): block span |error| %, median / p90",
    "W": [8, 16, 24, 32],
    "v2": [[2.0, 33.3], [3.7, 20.9], [5.7, 20.7], [5.5, 17.1]],
    "v1": [[5.8, 24.6], [4.4, 36.4], [5.8, 47.3], [2.2, 38.0]],
    "harness": "lap fence: DRAIN 20 and a BAR.SYNC between t1 and the lap stores",
    "old_harness": {"N": {"v2_blind": [[2.4, 23.2], [3.8, 21.1], [4.0, 49.8], [6.0, 49.3]],
                          "v2": [[2.4, 23.2], [3.8, 15.9], [3.8, 25.2], [6.0, 29.1]],
                          "v1": [[5.8, 21.2], [7.4, 36.7], [7.5, 50.2], [8.7, 50.3]]},
                    "P": {"v2": [[2.3, 12.0], [4.0, 9.1], [5.6, 20.9], [5.8, 22.4]],
                          "v1": [[5.1, 16.6], [4.6, 23.2], [7.0, 25.3], [10.9, 24.2]]}},
    "note": "v2 (this model) merges same-line stores; that was fitted post hoc on set N, so N is "
            "no longer blind for it (old_harness.N.v2_blind: the prediction without it). The median "
            "is within 6% at every warp count and its signed bias at 8 warps per SMSP is about 0 "
            "(N -2.2%, P 0.0%); the p90 is 17-21% at 6-8 warps per SMSP (above the 15% gate). N's "
            "p90 at 2 warps per SMSP (33%) comes from round-unstable cells (MATCH.ANY / a guard on "
            "unset registers). Not modelled: loops, whole kernels, guarded L1-skipping ops, one-warp "
            "law misses (MATCH / REDUX), bursts of independent S2R / SHFL / LDS issuing at once",
}

_PRED = re.compile(r"^@!?U?P[T0-9]+\s+")
_L2_LOAD = re.compile(r"\.(STRONG\.(GPU|SYS)|NA|CG|CV|MMIO|VOLATILE)\b|^LDGSTS")
_ADDR = re.compile(r"\[[^\]]*\]")
_ST_ADDR = re.compile(r"\[(.*?)(?:\+(-?)(0x[0-9a-f]+))?\]$")
_GLOBAL = ("LDG", "STG", "LD", "ST", "ATOMG", "ATOM", "RED", "REDG", "LDGSTS")
_STORES = ("STG", "ST", "RED", "REDG", "ATOMG", "ATOM")
_SHARED = ("LDS", "STS", "LDSM", "ATOMS", "STSM")
_LINE = 128                                      # bytes in an L1 / L2 line (st_merge's key)


_VREG = re.compile(r"(?<![\w.U])R\d+")


def uniform_shared(text: Optional[str]) -> bool:
    """A shared access whose address names no vector register: a broadcast."""
    a = _ADDR.findall(text or "")
    return bool(a) and not _VREG.search(a[-1])


def mem_kind(text: Optional[str]):
    """(kind, bytes): kind None, 'l1' (global load hitting L1), 'l2' (skipping L1), 'st' (global
    store or reduction) or 'sh' (shared); bytes for a coalesced warp."""
    if not text:
        return None, 0
    t = _PRED.sub("", text.strip())
    mn = t.split()[0] if t.split() else ""
    root = mn.split(".")[0]
    if root in ("LDG", "LD"):
        width = timing().load_width(mn)
    else:
        sub = set(mn.split(".")[1:])
        width = (16 if "128" in sub else 8 if "64" in sub else 2 if sub & {"U16", "S16"}
                 else 1 if sub & {"U8", "S8"} else 4)
    if root in _SHARED:
        return "sh", 32 * width
    if root not in _GLOBAL:
        return None, 0
    if root in _STORES:
        return "st", 32 * width
    if _L2_LOAD.search(mn):
        return "l2", 32 * width
    return "l1", 32 * width


def knobs_error(knobs: dict) -> Optional[str]:
    bad = sorted(set(knobs) - set(DEFAULTS))
    if bad:
        return f"multiwarp_sm: unknown knobs {bad} (known: {sorted(DEFAULTS)})"
    for k_, v in knobs.items():
        if k_ in _BOOL:
            if not isinstance(v, bool):
                return f"multiwarp_sm: {k_} must be true or false, got {v!r}"
            continue
        whole = k_.startswith("q_") or k_ == "sbuf_n"
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0 \
                or (k_ in _POS and v <= 0) or (whole and v != int(v)):
            return (f"multiwarp_sm: {k_} must be {'an integer' if whole else 'a number'} "
                    f"{'> 0' if k_ in _POS else '>= 0'}, got {v!r}")
    return None


def arch_knobs(arch: Optional[str]) -> Dict[str, object]:
    """DEFAULTS with ``arch``'s ARCH_KNOBS (None or unknown: sm_120a's)."""
    return dict(DEFAULTS, **ARCH_KNOBS.get(arch or "sm_120a", {}))


def multiwarp_sm(rep: dict, p: int, texts: Sequence[Optional[str]], arch: Optional[str] = None,
                 **knobs) -> dict:
    """``p`` warps on each SMSP run the listing (``rep``: an ``analyze`` reply with multi-warp
    columns; ``texts``: the rows' SASS). Returns ``warps``, ``span`` (first issue to the last
    warp's last row), ``window`` (fastest / median / slowest warp's own window), per row for the
    last-finishing warp its issue ``t`` and ``delay`` beyond its own gap and barriers, ``model``
    and ``validation``. ``arch`` picks knob values; ``knobs`` override them."""
    if isinstance(p, bool) or not isinstance(p, int) or p < 1:
        raise ValueError(f"multiwarp_sm: p must be an integer >= 1, got {p!r}")
    why = knobs_error(knobs)
    if why:
        raise ValueError(why)
    K = dict(arch_knobs(arch), **knobs)
    for k_ in K:
        if k_.startswith("q_") or k_ == "sbuf_n":
            K[k_] = int(K[k_])                      # 1.0 is a whole depth (list index)
    n = rep["n"]
    if len(texts) != n:
        raise ValueError(f"multiwarp_sm: {len(texts)} texts for {n} rows")
    P = MW_SMSPS * p
    fl, T = rep["flags"], rep["t"]
    rows = [i for i in range(n) if fl[i] & F_INSN and T[i] >= 0 and not fl[i] & F_UNREACHABLE]
    pos = {i: j for j, i in enumerate(rows)}
    fa = rep.get("fp64_after") or [None] * n
    rules = ((rep.get("pipe_map") or {}).get("rules")) or []
    ids = [x["id"] for x in rep["units"]]
    qdef = {"xu": K["q_xu"], "fp64": K["q_fp64"], "adu": K["q_adu"]}
    be = rep.get("be") or [-1] * n
    prog: List[dict] = []
    for i in rows:
        u, u2, b = rep["u"][i], rep["u2"][i], rep["busy"][i] or 0
        ri = rep["rule"][i]
        rl = rules[ri] if 0 <= ri < len(rules) else {}
        cand: List[str] = []
        both = False
        if u >= 0 and b > 0:
            cu = ids[u]
            ru = list(rl.get("units") or ())
            if rl.get("mode", "one") == "one" and len(ru) > 1 and cu in ru:
                cand = ru                       # a steered op: any of its sub-pipes
            else:
                cand = [cu] + ([ids[u2]] if u2 >= 0 else [])
                both = len(cand) > 1
        sm = (rl.get("scope") or "SMSP") == "SM" and bool(cand)
        share = rep["share"][i] if rep["share"][i] > 0 else b
        mk, mb = mem_kind(texts[i])
        if fl[i] & F_GUARD_OFF:
            # known not to run: own costs only, no port, release or footprint (@!PT LDG.STRONG.SYS)
            mk, mb = None, 0
        qn = {}                                 # the per-SMSP queue an op joins: (name, depth)
        for x in cand:
            if x == "lsu":
                qn[x] = (("lsu_s", K["q_lsu_s"]) if mk == "sh" else
                         ("lsu_p", K["q_port"]) if mk == "l2" else ("lsu_g", K["q_lsu_g"]))
            elif x in qdef:
                qn[x] = (x, qdef[x])
        qn = {x: v for x, v in qn.items() if v[1] > 0}      # depth 0: no queue, the unit itself
        order = steer_order(rl) if (len(cand) > 1 and not both) else None
        ar = fa[i] if fa[i] is not None and fa[i][0] in pos else None
        rd = None
        if be[i] is not None and be[i] >= 0:
            rd = ((rep["be"][i], rep["bo"][i]), (max(0, rep["be0"][i]), max(0, rep["bo0"][i])))
        prog.append(dict(rd=rd, own=rep["own"][i], wall=rep["wall"][i], wb=rep["wb"][i], rb=rep["rb"][i],
                         bw=rep["bw"][i], br=rep["br"][i], cand=cand, both=both, b=b, sm=sm,
                         share=share, y=rep["y"][i], held=bool(cand) and (sm or bool(qn)), qn=qn,
                         order=order, mk=mk, mb=mb, st_first=True,
                         ar=(pos[ar[0]], ar[1], ar[2]) if ar else None))
    if K["bcast_share"]:
        # uniform-address shared loads hold the SM's LSU at most bcast_share cycles (set W4)
        for i, r in zip(rows, prog):
            if r["mk"] == "sh" and r["sm"] and uniform_shared(texts[i]):
                r["share"] = min(r["share"], K["bcast_share"])
    if K["st_merge"]:
        # a store to a line an earlier store wrote merges: no minimum (set N n23/n25)
        seen = set()
        for i, r in zip(rows, prog):
            am = _ADDR.findall(texts[i] or "") if r["mk"] == "st" else None
            mm = _ST_ADDR.match(am[-1]) if am else None
            if mm:
                off = int(mm.group(3), 16) * (-1 if mm.group(2) else 1) if mm.group(3) else 0
                key = (mm.group(1), off // _LINE)
                r["st_first"] = key not in seen
                seen.add(key)
    lines = {}
    for i, r in zip(rows, prog):
        if r["mk"] == "l1":
            am = _ADDR.findall(texts[i] or "")
            key = am[-1] if am else i                # one address (the last [...]) = one footprint
            lines[key] = max(lines.get(key, 0), r["mb"])     # its widest access
    if K["l1_bytes"] and P * sum(lines.values()) > K["l1_bytes"]:
        # the CTA's L1-hit loads overflowing the L1 beside shared memory miss through the port
        for r in prog:
            if r["mk"] == "l1":
                r["mk"] = "l2"
                if "lsu" in r["qn"] or "lsu" in r["cand"]:
                    if K["q_port"] > 0:
                        r["qn"]["lsu"] = ("lsu_p", K["q_port"])
                    else:
                        r["qn"].pop("lsu", None)     # depth 0: the unit itself
    m = len(prog)
    out = {"model": MODEL, "warps": p}
    if not m:
        return dict(out, span=0, window={"min": 0, "median": 0, "max": 0}, t=[-1] * n, delay=[0] * n,
                    validation=VALIDATION)

    G = P // MW_SMSPS                           # groups of four warps, one per SMSP
    top = K["skew_a"] + K["skew_b"] * P
    start = [int(round((G - 1 - g // MW_SMSPS) / (G - 1) * top)) if G > 1 else 0 for g in range(P)]
    k = [0] * P
    ready = list(start)
    clear = [[0] * 6 for _ in range(P)]
    ti = [[-1] * m for _ in range(P)]
    lag = [[0] * m for _ in range(P)]
    rel = [[-1] * m for _ in range(P)]          # each warp's write release of each row (cycle)
    ownf: List[Dict[str, float]] = [dict() for _ in range(P)]
    lasty = [0] * P
    free_s: List[Dict[str, float]] = [dict() for _ in range(MW_SMSPS)]   # per-SMSP sub-pipes, stages
    free_sm: Dict[str, float] = {}              # per-SM servers
    pend: Dict[tuple, List[float]] = {}         # (smsp, queue) -> sorted unit start cycles
    port = [0.0]                                # the L1-miss byte port's next free cycle
    sbuf: List[float] = []                      # stores in the buffer: the cycle the port sent each
    issue_free = [0] * MW_SMSPS
    cur = [-1] * MW_SMSPS
    bankf = [[0, 0] for _ in range(MW_SMSPS)]   # per SMSP: the cycle the even / odd bank is free
    sbuf_n, st_bw, port_bw, st_min = K["sbuf_n"], K["st_bw"], K["port_bw"], K["st_min"]
    bank_on = K["bank"]

    def reads(g):
        r = prog[k[g]]
        return r["rd"][0] if cur[g % MW_SMSPS] == g else r["rd"][1]

    def room(s, qn, t):
        name, qd = qn
        ps = pend.get((s, name)) or ()
        live_ = len(ps) - bisect.bisect_right(ps, t)
        return t if live_ < qd else ps[len(ps) - qd]

    def alone(g, c):
        r = prog[k[g]]
        e = max(c, ready[g])
        for bi in range(6):
            if r["wall"] >> bi & 1:
                e = max(e, clear[g][bi])
        return e

    def sbuf_room(t):
        live_ = len(sbuf) - bisect.bisect_right(sbuf, t)
        return t if live_ < sbuf_n else sbuf[len(sbuf) - sbuf_n]

    def earliest(g, c):
        s = g % MW_SMSPS
        r = prog[k[g]]
        e = alone(g, c)
        cand, qn = r["cand"], r["qn"]
        if cand:
            if r["held"] and "lsu" not in qn:
                for x in cand:
                    e = max(e, ownf[g].get(x, 0))
            if r["sm"]:
                for x in cand:
                    if not (x == "lsu" and x in qn):
                        e = max(e, free_s[s].get("stage:" + x, 0))
                    if x in qn:
                        e = max(e, room(s, qn[x], e))
                    else:
                        e = max(e, free_sm.get(x, 0))
            elif r["both"]:
                for x in cand:
                    e = max(e, room(s, qn[x], e) if x in qn else free_s[s].get(x, 0))
            elif qn:
                e = max(e, min(room(s, qn[x], e) for x in cand))
            else:
                e = max(e, min(free_s[s].get(x, 0) for x in cand))
        if r["mk"] == "st":
            e = max(e, sbuf_room(e))
        if bank_on and r["rd"] is not None:
            ev, od = reads(g)
            if ev > 0:
                e = max(e, bankf[s][0])
            if od > 0:
                e = max(e, bankf[s][1])
        return e

    def issue(g, c):
        s = g % MW_SMSPS
        r = prog[k[g]]
        j = k[g]
        lag[g][j] = c - alone(g, 0)
        st_ = c
        cand = r["cand"]
        pick = cand if (r["both"] or r["sm"] or not cand) else [steer_pick(cand, free_s[s], c, r["order"])]
        for x in pick:
            t0 = c
            if r["sm"]:
                t0 = max(c, free_s[s].get("stage:" + x, 0))
                free_s[s]["stage:" + x] = t0 + r["b"]
                sx = max(t0, free_sm.get(x, 0))
                free_sm[x] = sx + r["share"]
            else:
                sx = max(c, free_s[s].get(x, 0))
                free_s[s][x] = sx + r["b"]
            if x in r["qn"]:
                qx = t0 if (r["sm"] and x == "lsu") else sx
                if r["mk"] in ("l2", "st") and x == "lsu":
                    qx = max(sx, port[0])           # the op keeps its queue slot until the port takes it
                bisect.insort(pend.setdefault((s, r["qn"][x][0]), []), qx)
            st_ = max(st_, sx)
        if r["held"]:
            for x in cand:
                ownf[g][x] = c + r["b"]
        if r["bw"] >= 0:
            rel[g][j] = st_ + r["bw"]
            if r["ar"] is not None:
                rel[g][j] = st_ + r["ar"][2]
                if rel[g][r["ar"][0]] >= 0:
                    rel[g][j] = max(rel[g][j], rel[g][r["ar"][0]] + r["ar"][1])
        if r["mk"] in ("l2", "st"):
            ps = max(st_, port[0])
            if r["mk"] == "st":
                port[0] = ps + max(r["mb"] / st_bw, st_min if r["st_first"] else 0)
                bisect.insort(sbuf, port[0])
            else:
                port[0] = ps + r["mb"] / port_bw
                if r["bw"] >= 0:
                    rel[g][j] = max(rel[g][j], ps + K["l2_lat"])
        if r["wb"] < 6 and r["bw"] >= 0:
            clear[g][r["wb"]] = max(clear[g][r["wb"]], rel[g][j])
        if r["rb"] < 6 and r["br"] >= 0:
            clear[g][r["rb"]] = max(clear[g][r["rb"]], st_ + r["br"])
        if bank_on and r["rd"] is not None:
            ev, od = reads(g)
            if ev > 0:
                bankf[s][0] = max(bankf[s][0], c) + ev
            if od > 0:
                bankf[s][1] = max(bankf[s][1], c) + od
        ti[g][j] = c
        lasty[g] = r["y"]
        k[g] += 1
        if k[g] < m:
            ready[g] = c + prog[k[g]]["own"]

    # low[g]: a lower bound on warp g's earliest issue (-1: none). Shared state only moves later,
    # so it holds until g issues or its SMSP's reuse owner changes (both reset it). An idle cycle
    # jumps to the soonest warp.
    low = [-1] * P
    c, live, rot = 0, P, 0
    while live:
        for ps in pend.values():                # an op the unit took has left its queue
            if ps and ps[0] <= c:
                del ps[:bisect.bisect_right(ps, c)]
        if sbuf and sbuf[0] <= c:
            del sbuf[:bisect.bisect_right(sbuf, c)]
        any_issue = False
        for si in range(MW_SMSPS):
            s = (si + rot) % MW_SMSPS
            if c < issue_free[s]:
                continue
            ok = []
            for g in range(s, P, MW_SMSPS):
                if k[g] < m and low[g] <= c:
                    low[g] = earliest(g, c)
                    if low[g] <= c:
                        ok.append(g)
            if not ok:
                continue
            cw = cur[s]
            w = cw if (cw in ok and lasty[cw]) else max(ok)     # greedy, then youngest
            row = rows[k[w]]
            hold = 3 if rep["opcodes"][rep["opc"][row]].startswith("IMAD.WIDE") \
                and not fl[row] & F_GUARD_OFF else 1
            issue(w, c)
            issue_free[s] = c + hold
            low[w] = -1
            if cw >= 0:
                low[cw] = -1
            cur[s] = w
            any_issue = True
            if k[w] >= m:
                live -= 1
        rot = (rot + 1) % MW_SMSPS
        if any_issue:
            c += 1
        else:
            es = [max(earliest(g, c), issue_free[g % MW_SMSPS]) for g in range(P) if k[g] < m]
            c = max(c + 1, int(math.ceil(min(es)))) if es else c + 1
    win = sorted(ti[g][m - 1] - ti[g][0] for g in range(P))
    first = min(ti[g][0] for g in range(P))
    last = max(range(P), key=lambda g: (ti[g][m - 1], sum(lag[g])))
    t_out, d_out = [-1] * n, [0] * n
    for j, i in enumerate(rows):
        t_out[i] = ti[last][j] - first
        d_out[i] = int(round(lag[last][j]))
    return dict(out, span=ti[last][m - 1] - first,
                window={"min": win[0], "median": win[(P - 1) // 2], "max": win[-1]},
                t=t_out, delay=d_out, validation=VALIDATION)
