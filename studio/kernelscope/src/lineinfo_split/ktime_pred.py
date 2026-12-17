"""The ``pred`` column of a ktime report: the pipeline model beside the measured span.

For every point whose number is a straight-line block's own cycles (a SASS block or bracket),
``pred`` is what ``sass_pipe`` (docs/PIPELINE_VIEW.md "Several warps") answers for the block's
rows run by ``p`` warps per SMSP: the median warp's window plus the last row's own stall (see
DEFINITION), with ``p`` the warps measured alive on the block's SM over four SMSPs (an upper
bound on contention). A loop body is one firing, predicted as one walk of the body.

Every input is named, and a point lacking one says why (``pred_why``): the rows come from the
measured patch's listing (``serve/listing_src.load``) proved by ``sass_identity``; the warps
alive from ``ktime_activity`` (median over the warps that timed it, /4, at least 1; a capture
without every warp refuses); the walk from ``serve/pipe_ops.op_sass_pipe`` on the rows posted
as one listing. Wait points are not modelled yet.
"""
from __future__ import annotations

import math
import re
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from . import ktime_activity as A
from .sasstext import BOUNDARY_ROOTS, base_opcode

__all__ = ["WAIT_WHY", "SMSPS", "ALIVE_BUDGET", "DEFINITION", "listing_of", "view"]

WAIT_WHY = "not modelled (wait)"
SMSPS = 4
#: most (block point, warp) pairs the alive count reads; points past it say "occupancy budget"
ALIVE_BUDGET = 2_000_000
DEFINITION = ("at p > 1 warps per SMSP: a loop body (its last row the latch) the block's span "
              "(mw.span: the p warps through it, in steady state a warp's pass takes about that "
              "long), any other block the median warp's one-shot window (mw.window.median: warps "
              "that pass once, spread out); either plus the last row's own stall (pred_span and "
              "pred_window carry both); one warp: the walk's first row's issue to its last row's "
              "issue plus its stall; the first row's own wait is in none of them")
#: how far the column itself is checked (the model's held-out checks are on harness blocks)
COLUMN_VALIDATION = ("rough: close at one warp per SMSP; at several warps per SMSP often far off, "
                     "since other CTAs' traffic on the SM, store drains and warps' start spread are "
                     "not modelled")
_SB = re.compile(r"\bSB([0-5])\b")
_SB_SET = re.compile(r"\{([^}]*)\}")
_SPAN_KINDS = ("sass_block", "bracket")
#: rows that wait on other warps or reconverge: the walk runs p independent straight lines
_SYNC = frozenset({"BAR", "BSSY", "BSYNC", "BREAK", "WARPSYNC", "NANOSLEEP"})
#: rows that leave a straight line (sasstext reads a never-transferring row as NOP)
_LEAVES = (BOUNDARY_ROOTS | frozenset({"BPT", "CALLA", "RETU", "LONGJMP", "JCAL"})) - _SYNC


def _root(text: Optional[str]) -> str:
    return base_opcode((text or "").strip()) if (text or "").strip() else ""


#: a branch whose predicate is an operand (``BRA.U !UP0, ...``): conditional, like a guard
_PRED_OPERAND = re.compile(r"^BRA(?:\.\S+)?\s+!?U?P[0-6]\s*,")


def _guarded(text: Optional[str]) -> bool:
    t = (text or "").strip()
    if t.startswith("@"):
        return not t.startswith(("@PT ", "@UPT "))
    return bool(_PRED_OPERAND.match(t))


def _int(v) -> Optional[int]:
    if isinstance(v, bool):
        return None
    if isinstance(v, int):
        return v
    if isinstance(v, str):
        try:
            return int(v, 16) if v.lower().startswith("0x") else int(v)
        except ValueError:
            return None
    return None


# the listing
def listing_of(cfg, doc: dict) -> Tuple[Optional[dict], Optional[str]]:
    """``(listing, None)`` or ``(None, why)``: the measured build's rows as the ``sass_pipe`` op
    reads them, ``{arch, ic, sass, addr, rw, regs, blocks, edges, head}`` per flow idx."""
    from .pipemodel import MW_ARCHES
    if doc.get("arch") not in MW_ARCHES:
        return None, (f"{doc.get('arch')} is outside the multi-warp model's arches "
                      f"({', '.join(MW_ARCHES)}): no silicon fit")
    if not any(p.get("kind") in _SPAN_KINDS for p in A.points_of(doc)):
        return None, "the capture has no SASS block or bracket point: nothing to predict"
    name, fn = doc.get("artifact"), doc.get("symbol") or doc.get("kernel")
    if not isinstance(name, str) or not name or not isinstance(fn, str) or not fn:
        return None, ("the capture names no CUDA Explorer artifact and function, so there is "
                      "no listing to model")
    pid = doc.get("patch_id")
    pid = 0 if pid is None else pid
    if isinstance(pid, bool) or not isinstance(pid, int) or pid < 0:
        return None, f"the capture's patch_id {pid!r} is not a patch id"
    if pid and not getattr(cfg, "workdir", None):
        return None, (f"patch {pid}'s rows live in the serve's workdir: read this run through "
                      "the serve (/api/ktime_report)")
    from .serve import listing_src
    try:
        L, err = listing_src.load(cfg, {"name": name, "function": fn, "patch_id": pid},
                                  "ktime_report")
    except Exception as e:                       # the listing's own failure: said, never raised
        return None, f"the listing could not be read: {type(e).__name__}: {e}"
    if err is not None:
        payload = err[1] if isinstance(err, tuple) and len(err) > 1 else {}
        return None, ("the listing could not be read: "
                      + str((payload or {}).get("error") or "refused"))
    ic, sass, addr = L.by_idx(tail=True)
    fl = L.flow
    return {"arch": L.arch, "ic": ic, "sass": sass, "addr": addr, "rw": fl.get("rw"),
            "regs": fl.get("regs") or [], "blocks": fl.get("blocks") or [],
            "edges": fl.get("edges") if isinstance(fl.get("edges"), list) else [],
            "head": L.head()}, None


def _identity_why(doc: dict, lst: dict) -> Optional[str]:
    """Why the listing is not provably the measured build (rows' address and encoding vs
    ``sass_identity``), or None."""
    ident = doc.get("sass_identity")
    rows = ident.get("instructions") if isinstance(ident, dict) else None
    if not isinstance(rows, list) or not rows:
        return ("the capture carries no sass_identity (a capture older than 2026-10), so the "
                "listing cannot be proved to be the build it measured")
    want = {}
    for r in rows:
        a = _int(r[0]) if isinstance(r, (list, tuple)) and len(r) == 2 else None
        c = _int("0x" + r[1]) if a is not None and isinstance(r[1], str) else None
        if a is None or c is None:
            return "the capture's sass_identity is malformed"
        want[a] = c
    have = {}
    for a, c in zip(lst["addr"], lst["ic"]):
        if a is not None and c is not None:
            have[a] = _int("0x" + c.lower().replace("0x", ""))
    if have != want:
        diff = sorted(set(want) ^ set(have)) or sorted(a for a in want if want[a] != have.get(a))
        return (f"the artifact's listing is not the build this capture measured (first "
                f"difference at 0x{diff[0]:x}; {len(want)} rows measured, {len(have)} in the "
                f"listing): rebuild or capture again")
    for who, a in (("capture's sass_identity", ident.get("arch")), ("capture", doc.get("arch"))):
        if a is not None and a != lst["arch"]:
            return f"the listing is {lst['arch']}, the {who} {a}"
    return None


# one block's rows
def _span_rows(pt: dict, by_addr: Dict[int, int],
               addrs: List[Optional[int]]) -> Tuple[Optional[Tuple[int, int]], Optional[str]]:
    """The flow idx range of a span point's rows in address order (identity proves encodings,
    not order)."""
    rec = pt.get("sass_block") if isinstance(pt.get("sass_block"), dict) else pt.get("bracket")
    if not isinstance(rec, dict):
        return None, "rows the listing cannot place: the point names no first and last pc"
    a, b = _int(rec.get("first_pc")), _int(rec.get("last_pc"))
    if a is None or b is None:
        return None, "rows the listing cannot place: the point names no first and last pc"
    for pc in (a, b):
        if pc not in by_addr:
            return None, f"rows the listing cannot place: 0x{pc:x} is no row of the listing"
    lo, hi = by_addr[a], by_addr[b]
    if any(not (isinstance(addrs[i], int) and isinstance(addrs[i + 1], int)
                                      and addrs[i] < addrs[i + 1]) for i in range(lo, hi)):
        return None, ("rows the listing cannot place: its rows "
                      f"0x{a:x}..0x{b:x} are not in address order")
    n = _int(rec.get("rows"))
    if hi < lo or (n is not None and n != hi - lo + 1):
        return None, (f"rows the listing cannot place: 0x{a:x}..0x{b:x} is {hi - lo + 1} rows "
                      f"of the listing, the point says {n}")
    return (lo, hi), None


def _straight_why(lst: dict, lo: int, hi: int) -> Optional[str]:
    """Why rows ``lo..hi`` are not one walkable straight line, or None; the last row may be a
    guarded latch back to the body's start (the capture keeps the last, falling-through firing)."""
    texts, ics = lst["sass"], lst["ic"]
    for i in range(lo, hi + 1):
        if ics[i] is None or not (texts[i] or "").strip():
            return f"rows the listing cannot place: row {i} has no instruction"
        root = _root(texts[i])
        if root in _SYNC:
            return (f"a barrier or convergence row inside (row {i}: {texts[i]}): the walk runs "
                    f"each warp's straight line alone, never a meeting of warps or lanes")
        if root in _LEAVES and not (i == hi and root == "BRA" and _guarded(texts[i])):
            return f"a branch inside (row {i}: {texts[i]})"
    blocks = lst["blocks"]
    ok = [k for k, b in enumerate(blocks) if isinstance(b, dict)
          and isinstance(b.get("first"), int) and isinstance(b.get("last"), int)]
    for k in ok:
        b = blocks[k]
        if lo < b["first"] <= hi:
            return (f"a branch inside: row {b['first']} is a branch target (or a convergence "
                    f"point)")
        if lo <= b["last"] < hi:
            return f"a branch inside: row {b['last']} ends a basic block"
    if _root(texts[hi]) == "BRA":
        # The latch (D2.3) goes back to its own block, which falls straight into the first row,
        # so each iteration re-enters through the entry stamp. A latch landing on the first row
        # skips that stamp (ktime/emit.py): the span is then the whole loop.
        home = next((k for k in ok if blocks[k]["first"] <= hi <= blocks[k]["last"]), None)
        edges = [e for e in lst["edges"] if isinstance(e, (list, tuple)) and len(e) >= 2]
        succ: Dict[int, set] = {}
        for e in edges:
            succ.setdefault(e[0], set()).add(e[1])

        def falls_into_home(t) -> bool:
            # t's rows run straight into home, each block's one successor the next
            cur, seen = t, set()
            while cur != home:
                if cur in seen or cur not in ok or succ.get(cur) != {cur + 1} \
                        or cur + 1 not in ok \
                        or blocks[cur]["last"] + 1 != blocks[cur + 1]["first"]:
                    return False
                seen.add(cur)
                cur += 1
            return True

        targets = [e[1] for e in edges if home is not None and e[0] == home and e[1] in ok
                   and blocks[e[1]]["first"] <= lo]
        if home is not None and home in targets and blocks[home]["first"] >= lo:
            return (f"the span is a whole loop (its latch, row {hi}, lands on its first row): "
                    f"the capture times every iteration, the model one")
        if not any(blocks[t]["first"] < lo and falls_into_home(t) for t in targets):
            return f"a branch inside (row {hi}: {texts[hi]} is not the body's loop latch)"
    return None


def _producer_why(lst: dict, lo: int, hi: int) -> Optional[str]:
    """Why a row waits on a producer outside the block (a scoreboard no earlier row sets), or
    None: the measured span holds that wait, the walk charges nothing."""
    from .pipemodel import ctrl_of
    set_: set = set()
    for i in range(lo, hi + 1):
        ic = _int("0x" + lst["ic"][i].lower().replace("0x", ""))
        if ic is None:
            return f"rows the listing cannot place: row {i} has no encoding"
        _st, _y, wbar, rbar, wait, _r = ctrl_of(ic)
        named = {b for b in range(6) if wait >> b & 1}
        if _root(lst["sass"][i]) == "DEPBAR":
            t = lst["sass"][i]
            got = {int(m) for m in _SB.findall(t)}
            for grp in _SB_SET.findall(t):
                for x in grp.split(","):
                    x = x.strip()
                    if not x.isdigit() or int(x) > 5:
                        return (f"waits on a producer outside the block, or not: row {i} "
                                f"({t}) names a scoreboard set this check cannot read")
                    got.add(int(x))
            if not got:
                return (f"waits on a producer outside the block, or not: row {i} ({t}) "
                        f"names no scoreboard this check can read")
            named |= got
        out = sorted(named - set_)
        if out:
            return (f"waits on a producer outside the block (row {i}: {lst['sass'][i]} waits "
                    f"on SB{out[0]}, which no earlier row of the block sets): the span holds "
                    f"that wait, the walk of the block does not")
        set_ |= {b for b in (wbar, rbar) if b < 6}
    return None


def _nested_why(pid, lo: int, hi: int, pts: Dict[Any, dict], by_addr: Dict[int, int]) -> Optional[str]:
    """Why another point sits on a row of ``lo..hi`` (its inserted rows are in the span), or None."""
    me = pts.get(pid) or {}
    shard = 0 if me.get("shard") is None else me.get("shard")
    for q in pts.values():
        # another shard's point is another launch's instrumentation
        if q.get("id") == pid or (0 if q.get("shard") is None else q.get("shard")) != shard:
            continue
        a = _int(q.get("pc"))
        i = by_addr.get(a) if a is not None else None
        if i is not None and lo <= i <= hi:
            return (f"another ktime point inside (point {q.get('id')}, {q.get('kind')}, row "
                    f"{i}): the span holds its inserted rows, the walk does not")
    return None


# warps per SMSP
def _occupancy_why(doc: dict, prof: Optional[dict]) -> Optional[str]:
    if prof is None:
        return "unknown occupancy: the capture has no time base or no timed warp"
    total = A.num(doc.get("warps_total"))
    recs = prof["records"]
    if prof["skipped"] or total is None or len(recs) != int(total):
        return (f"unknown occupancy: the warps alive on an SM need every warp of the grid, and "
                f"this capture times {len(recs)} of "
                f"{int(total) if total is not None else 'an unknown number of'} "
                f"(a lifetime capture records every warp)")
    if any(r[2] is None for r in recs):
        return "unknown occupancy: a warp carries no SM id"
    # a warp's life is entry to exit stamp; without them the profile under-reads it
    specs = A.compile_points(doc)
    ends = ([sp for sp in specs if sp.entry], [sp for sp in specs if sp.exit])
    if not ends[0] or not ends[1]:
        return "unknown occupancy: the capture has no entry or no exit stamp"
    for r in recs:
        w = r[8]
        for group in ends:
            if not any(A.fired_at(w, sp.post, sp.pt) for sp in group):
                return ("unknown occupancy: a warp's entry or exit stamp did not fire, so its "
                        "life on the SM is not known")
    return None


def _integrals(prof: dict) -> Dict[Any, tuple]:
    """Per SM, the alive-warps step curve as ``(ts, act, cumulative area, start, end)`` so a
    window's time-weighted mean is two lookups."""
    out = {}
    for sm, sc in prof["sms"].items():
        ts = np.asarray(sc["warp"]["ts"], dtype=np.float64)
        act = np.asarray(sc["warp"]["act"], dtype=np.float64)
        cum = np.zeros(ts.size)
        if ts.size > 1:
            cum[1:] = np.cumsum(act[:-1] * np.diff(ts))
        out[sm] = (ts, act, cum, sc["start"], sc["end"])
    return out


def _area(cv: tuple, t: np.ndarray) -> np.ndarray:
    ts, act, cum, _s, _e = cv
    k = np.searchsorted(ts, t, side="right") - 1
    kk = np.clip(k, 0, max(ts.size - 1, 0))
    v = cum[kk] + act[kk] * (t - ts[kk]) if ts.size else np.zeros_like(t)
    return np.where(k < 0, 0.0, v)


def _alive_all(doc: dict, prof: dict, pids: List[Any]) -> Dict[Any, tuple]:
    """``{pid: (alive per SMSP, None) | (None, why)}``: the median over the warps that timed the
    point (in its shard's launch) of the time-weighted warps alive on their SM, over SMSPS. One
    pass over the warps; points past ALIVE_BUDGET say so."""
    specs = {sp.pid: sp for sp in A.compile_points(doc)}
    recs = prof["records"]
    out: Dict[Any, tuple] = {}
    todo = []
    for pid in pids:
        sp = specs.get(pid)
        if sp is None or sp.pl[0] is None or not sp.plain:
            out[pid] = (None, "unknown occupancy: the point has no plain pre and post stamp")
        elif not all(isinstance(x, int) and not isinstance(x, bool) and 0 <= x < 1 << 31
                     for x in (sp.pre, sp.post)):
            out[pid] = (None, "unknown occupancy: the point's stamp slots are not word indices")
        elif (len(todo) + 1) * len(recs) > ALIVE_BUDGET:
            out[pid] = (None, f"occupancy budget: counting the warps alive for more than "
                              f"{len(todo)} block point(s) over {len(recs)} warps is past "
                              f"{ALIVE_BUDGET:,} reads")
        else:
            todo.append(sp)
    if not todo:
        return out
    curves = _integrals(prof)
    by_shard: Dict[Any, tuple] = {}
    for k, sp in enumerate(todo):
        by_shard.setdefault(sp.shard, ([], [], []))
        g = by_shard[sp.shard]
        g[0].append(k)
        g[1].append(sp.pre)
        g[2].append(sp.post)
    by_shard = {sh: tuple(np.asarray(x, dtype=np.int64) for x in g) for sh, g in by_shard.items()}
    other = np.zeros(len(todo), dtype=np.int64)
    ks, aa, bb, sms = [], [], [], []
    sm_id: Dict[Any, int] = {}
    for r in recs:
        w, shift, sm = r[8], r[7], r[2]
        wsh = w.get("shard")
        wsh = 0 if wsh is None else wsh
        for sh, g in by_shard.items():
            if sh != wsh:
                other[g[0]] += 1
        g = by_shard.get(wsh)
        if g is None or sm not in curves:
            continue
        kk, P, Q = g
        cl, fl = w.get("clocks"), w.get("fired")
        got = _gather(cl, fl, P, Q, [todo[k] for k in kk])
        if got is None:
            continue
        ok, a, b = got
        if not ok.any():
            continue
        ks.append(kk[ok])
        aa.append(a[ok] + shift)
        bb.append(b[ok] + shift)
        sms.append(np.full(int(ok.sum()), sm_id.setdefault(sm, len(sm_id)), dtype=np.int64))
    mean = np.zeros(0)
    K = np.zeros(0, dtype=np.int64)
    if ks:
        K, A_, B_, S_ = (np.concatenate(x) for x in (ks, aa, bb, sms))
        mean = np.zeros(K.size)
        for sm, j in sm_id.items():
            sel = S_ == j
            cv = curves[sm]
            a0, b0 = A_[sel], B_[sel]
            a = np.maximum(a0, cv[3])
            b = np.minimum(b0, cv[4])
            span = b - a
            area = _area(cv, b) - _area(cv, a)
            # mean over the window clipped to the SM's life (empty clip: dropped); a zero-length
            # window reads the population just after its instant
            mean[sel] = np.where(b0 > a0, np.where(span > 0, area / np.where(span > 0, span, 1),
                                                   0.0),
                                 _point_value(cv, a0))
    for k, sp in enumerate(todo):
        v = mean[(K == k) & (mean > 0)] / SMSPS if K.size else mean
        if v.size:
            out[sp.pid] = (float(np.median(v)), None)
        else:
            out[sp.pid] = (None, "unknown occupancy: the block was timed in shard "
                                 f"{sp.shard}, and no warp life of that launch was recorded"
                           if other[k] else
                           "unknown occupancy: no warp fired both of its stamps")
    return out


def _gather(cl, fl, P: np.ndarray, Q: np.ndarray, specs: list):
    """``(fired both, pre clock, post clock)`` of one warp at the points' slots (ktime_activity's
    rules), one numpy gather for the usual record."""
    if isinstance(cl, list) and isinstance(fl, list) and len(fl) == len(cl):
        try:
            c = np.asarray(cl, dtype=np.float64)
            f = np.asarray(fl)
        except (TypeError, ValueError):
            c = f = None
        if c is not None and f.dtype == np.bool_ and np.isfinite(c).all() \
                and set(map(type, cl)) <= {int, float}:
            n = c.size
            inside = (P >= 0) & (P < n) & (Q >= 0) & (Q < n)
            Pc, Qc = np.clip(P, 0, n - 1), np.clip(Q, 0, n - 1)
            a, b = c[Pc], c[Qc]
            return inside & f[Pc] & f[Qc] & (b >= a), a, b
    cl = cl if isinstance(cl, list) else None
    fl = fl if isinstance(fl, list) else None
    ok, a, b = [], [], []
    for sp in specs:
        x = y = None
        if A._fired_fast(fl, cl, sp.pre, sp.sentinel) and A._fired_fast(fl, cl, sp.post, sp.sentinel):
            x, y = A._clock_fast(cl, sp.pre), A._clock_fast(cl, sp.post)
        good = x is not None and y is not None and y >= x
        ok.append(good)
        a.append(x if good else 0)
        b.append(y if good else 0)
    return np.asarray(ok, dtype=bool), np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)


def _point_value(cv: tuple, t: np.ndarray) -> np.ndarray:
    ts, act = cv[0], cv[1]
    k = np.searchsorted(ts, t, side="right") - 1
    return np.where(k < 0, 0.0, act[np.clip(k, 0, max(ts.size - 1, 0))] if ts.size else 0.0)


# the walk
def _walk(lst: dict, lo: int, hi: int, p: int) -> Tuple[Optional[dict], Optional[str]]:
    """``({pred, model, validation}, None)`` or ``(None, why)``."""
    from .serve.pipe_ops import op_sass_pipe
    n = hi - lo + 1
    try:
        body = {"arch": lst["arch"], "ic": list(lst["ic"][lo:hi + 1]),
                "sass": list(lst["sass"][lo:hi + 1]), "rw": list(lst["rw"][lo:hi + 1]),
                "regs": list(lst["regs"]), "blocks": [{"id": 0, "first": 0, "last": n - 1}],
                "edges": [], "format": "json"}
        if p > 1:
            body["warps"] = p
        code, out = op_sass_pipe(None, body)
    except Exception as e:                       # never a traceback in a report
        return None, f"the model failed: {type(e).__name__}: {e}"
    if code != 200 or not isinstance(out, dict) or not out.get("ok"):
        err = (out or {}).get("error") if isinstance(out, dict) else None
        return None, f"the model refused: {err or code}"
    if p > 1:
        mw = out.get("mw") if isinstance(out.get("mw"), dict) else None
        med = ((mw or {}).get("window") or {}).get("median") if mw else None
        span = (mw or {}).get("span") if mw else None
        if not isinstance(med, (int, float)) or not isinstance(span, (int, float)):
            return None, "the model answered no multi-warp span / window"
    stall = out.get("stall")
    last = stall[n - 1] if isinstance(stall, list) and len(stall) == n else None
    if isinstance(last, bool) or not isinstance(last, (int, float)) or last < 0:
        return None, "the model answered no stall for the block's last row"
    if p > 1:
        # A loop body runs in steady state with warps interleaved (a pass ~ the block's span); a
        # one-pass block meets spread-out warps, which the window fits better (as measured, a loop's
        # span beat its window, and a one-pass block's window beat its span by far).
        loop = _root(lst["sass"][hi]) == "BRA"       # _straight_why allows only the latch there
        pick = "span (loop body)" if loop else "window (not a latch-ended loop body)"
        return {"pred": (span if loop else med) + last, "pred_kind": pick,
                "pred_span": span + last, "pred_window": med + last, "model": mw.get("model"),
                "validation": mw.get("validation")}, None
    ts = [t for t in (out.get("t") or []) if isinstance(t, (int, float)) and t >= 0]
    if not ts:
        return None, "the model placed none of the block's rows"
    return {"pred": max(ts) - min(ts) + last, "model": None, "validation": None}, None


# the view
def view(doc: dict, listing, prof: Optional[dict], table: List[dict]) -> dict:
    """The report's ``pred`` section and per point ``pred``, ``pred_err`` (% of measured median),
    ``pred_p``, ``pred_alive`` or ``pred_why``. ``listing``: :func:`listing_of`'s, or the reason
    there is none."""
    from .pipemodel import MW_ARCHES, mw_work_error
    arch = doc.get("arch")
    why = None
    if arch not in MW_ARCHES:
        why = (f"{arch} is outside the multi-warp model's arches ({', '.join(MW_ARCHES)}): "
               f"no silicon fit")
    elif isinstance(listing, str) or listing is None:
        why = listing or "no listing"
    else:
        why = _identity_why(doc, listing)
    occ_why = None if why else _occupancy_why(doc, prof)
    by_addr = {} if why else {a: i for i, a in enumerate(listing["addr"]) if a is not None}
    pts = {p["id"]: p for p in A.points_of(doc)}
    per: Dict[Any, dict] = {}
    memo: Dict[tuple, tuple] = {}
    models, labels = [], []
    ready: List[tuple] = []                     # (pid, rows, med) past every static check

    def guard(pid, fn, *a):
        try:
            return fn(*a)
        except Exception as e:                  # never a traceback in a report
            per[pid] = {"pred_why": f"internal: {type(e).__name__}"}
            return None

    def static(pid, sp):
        rows, r_why = _span_rows(pts.get(pid) or {}, by_addr, listing["addr"])
        for check in (lambda: _straight_why(listing, *rows),
                      lambda: _nested_why(pid, rows[0], rows[1], pts, by_addr),
                      lambda: _producer_why(listing, *rows)):
            if r_why is not None:
                break
            r_why = check()
        if r_why is None and occ_why:
            r_why = occ_why
        if r_why is not None:
            per[pid] = {"pred_why": r_why}
        else:
            ready.append((pid, rows, sp["med"]))
        return True

    for row in table:
        pid, kind = row.get("id"), row.get("kind")
        if row.get("med") is not None:
            per[pid] = {"pred_why": WAIT_WHY}
            continue
        sp = row.get("span")
        if kind not in _SPAN_KINDS or not isinstance(sp, dict) or sp.get("med") is None:
            continue
        if isinstance(sp["med"], bool) or not isinstance(sp["med"], (int, float)):
            per[pid] = {"pred_why": f"the measured median {sp['med']!r} is not a number"}
            continue
        if why:
            per[pid] = {"pred_why": why}
            continue
        guard(pid, static, pid, sp)
    alive_of: Dict[Any, tuple] = {}
    if ready:
        got_all = None
        try:
            got_all = _alive_all(doc, prof, [pid for pid, _r, _m in ready])
        except Exception as e:                  # the count's failure: every waiting point says so
            for pid, _r, _m in ready:
                per[pid] = {"pred_why": f"internal: {type(e).__name__}"}
        alive_of = got_all or {}

    def walk(pid, rows, med):
        alive, r_why = alive_of[pid]
        if r_why is None:
            # rounded at the printed precision first: the count's float sum never moves p
            p = max(1, int(math.floor(round(alive, 6) + 0.5)))
            r_why = mw_work_error(p, rows[1] - rows[0] + 1)
        if r_why is not None:
            per[pid] = {"pred_why": r_why}
            return
        key = (rows, p)
        if key not in memo:
            memo[key] = _walk(listing, rows[0], rows[1], p)
        got, w_why = memo[key]
        if w_why is not None:
            per[pid] = {"pred_why": w_why, "pred_p": p, "pred_alive": round(alive, 2)}
            return
        per[pid] = {"pred": got["pred"],
                    "pred_err": round(100.0 * (got["pred"] - med) / med, 1) if med else None,
                    "pred_p": p, "pred_alive": round(alive, 2)}
        for k_ in ("pred_kind", "pred_span", "pred_window"):
            if got.get(k_) is not None:
                per[pid][k_] = got[k_]
        if got.get("model") is not None and got["model"] not in models:
            models.append(got["model"])
        if got.get("validation") is not None and got["validation"] not in labels:
            labels.append(got["validation"])

    for pid, rows, med in ready:
        if pid in alive_of:
            guard(pid, walk, pid, rows, med)
    if not why and not any(p.get("kind") in _SPAN_KINDS for p in pts.values()):
        why = "the capture has no SASS block or bracket point: nothing to predict"
    head = {"model": "KernelScope pipeline model (sass_pipe)", "definition": DEFINITION,
            "column_validation": COLUMN_VALIDATION,
            "mw_model": models[0] if len(models) == 1 else (models or None),
            "validation": labels[0] if len(labels) == 1 else (labels or None),
            "refused": why,
            "listing": None if why else listing.get("head"),
            "points": sum(1 for v in per.values() if "pred" in v)}
    return {"head": head, "points": per}
