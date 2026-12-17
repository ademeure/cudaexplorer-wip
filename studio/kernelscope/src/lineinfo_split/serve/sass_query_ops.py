"""Two SASS-pane readouts for an agent, by name: ``/api/sass_range`` (the footer's
range readout, ``sassrange.range_stats``) and ``/api/sass_deps`` (one row's dependency
highlight: writers, readers, scoreboard setters and the waits retiring its
barriers). The page reads the same analyses through ``/api/sass_pane``. Both only read.
"""
from __future__ import annotations

import time
from typing import Tuple

from rsi_core import ctrl as _ctrl
from rsi_core.sass_text import depbar_drains, depbar_form, depbar_named

from .. import sassrange, sbfocus
from ..sassrange import opcode_counts  # noqa: F401 (textedit and tests read it here)
from . import listing_src
from .sass_pane_ops import queues
from .validate import _OpConfig, _ms, refuse, unknown_keys

RANGE_KEYS = frozenset({"name", "function", "patch_id", "rows", "clamp", "format", "bank_stall_hides",
                        "opcodes", "controls"})
DEPS_KEYS = frozenset({"name", "function", "patch_id", "idx", "reg", "format"})
_FORMATS = ("text", "json")
_NOTE_WORDS = {
    "nocfg": "the flow has no blocks: no walk",
    "incomplete": "the graph misses edges (an unresolved or indirect branch): they are not followed",
    "call": "a CALL on the way: its body is not followed",
    "noctrl": "a row without control bits stops a path",
}


def _bad(error: str, op: str) -> Tuple[int, dict]:
    return refuse(400, "request", "bad_request", error,
                  hint=f"send {{name, function}} (patch_id for a retained patch); "
                       f'help {{topic: "keys", tool: "{op}"}} names the keys')


def _load(cfg, body, op):
    if not listing_src.by_name(body):
        return None, _bad(f"/api/{op} reads a listing by name: send 'name' and 'function'", op)
    fmt = body.get("format", "text")
    if fmt not in _FORMATS:
        return None, _bad(f"'format' must be one of {', '.join(_FORMATS)}, got {fmt!r}", op)
    return listing_src.load(cfg, body, op)


def _arr_of(insns) -> dict:
    return {ins["idx"]: i for i, ins in enumerate(insns)
            if isinstance(ins, dict) and ins.get("label") is None
            and isinstance(ins.get("idx"), int) and not isinstance(ins.get("idx"), bool)}


def _pipe(cfg, L, hides=False):
    """The memoized pipeline reply, or (None, why); ``hides`` is the bank column's mode."""
    from .pipe_ops import op_sass_pipe
    body = dict(listing_src.post_body(L), format="json")
    if hides:
        body["bank_stall_hides"] = True
    try:
        code, rep = op_sass_pipe(cfg, body)
    except Exception as e:                     # the readout stands without it
        return None, f"the pipeline model failed: {type(e).__name__}: {e}"
    if code != 200 or not rep.get("ok"):
        return None, rep.get("error") or f"the pipeline model refused (HTTP {code})"
    if rep.get("bank") is None or not isinstance(rep.get("conf"), list):
        return rep, rep.get("bank_absent") or "no bank data for this arch"
    return rep, None


def _row_controls(L, lo: int, hi: int) -> list:
    """Each listed row of [lo, hi) with its control word's fields as nvdisasm wrote them (flow.ctrl): the stall,
    whether the warp yields, the write and read scoreboards it sets (None: none), the scoreboards it waits on, and
    the span the SASS editor reads and writes (``{S4 Y W0 R1 B0,1}``), or None on a row with no control word."""
    ctrls = L.flow.get("ctrl") or []
    _ic, sass, addr = L.by_idx()
    out = []
    for i in range(lo, hi):
        if sass[i] is None:
            continue                            # a label, or a row the pane does not list
        c = ctrls[i] if i < len(ctrls) else None
        row = {"idx": i, "pc": addr[i], "sass": sass[i]}
        if c is None:
            row["span"] = None
        else:
            stall, yields, wbar, rbar, wait = c[:5]
            none = _ctrl.BARRIER_NONE
            # flow.ctrl's yield is 1 where the warp yields; the span's raw field is the active-low bit
            row.update({"span": _ctrl.format_span({"stall": stall, "yield": 0 if yields else 1, "wbar": wbar,
                                                   "rbar": rbar, "wait": wait}),
                        "stall": stall, "yield": bool(yields), "wbar": None if wbar == none else wbar,
                        "rbar": None if rbar == none else rbar, "wait": [k for k in range(6) if (wait >> k) & 1]})
        out.append(row)
    return out


def _op_sass_range(cfg: _OpConfig, body: dict) -> Tuple[int, dict]:
    """The SASS footer's range readout over rows [lo, hi) of a listing, by
    name: instructions, summed stall, scoreboard waits by producer class,
    DEPBARs and bank-conflict cycles; with ``opcodes: true`` the rows by
    mnemonic too, and with ``controls: true`` each row's control word
    (``_row_controls``). ``rows`` absent is every listed row. Nothing runs."""
    t0 = time.monotonic()
    err = unknown_keys(body, RANGE_KEYS, "sass_range")
    if err:
        return err
    L, err = _load(cfg, body, "sass_range")
    if err is not None:
        return err
    want_ops = body.get("opcodes", False)
    if not isinstance(want_ops, bool):
        return _bad(f"'opcodes' must be true or false, got {want_ops!r}", "sass_range")
    want_ctrl = body.get("controls", False)
    if not isinstance(want_ctrl, bool):
        return _bad(f"'controls' must be true or false, got {want_ctrl!r}", "sass_range")
    clamp = body.get("clamp", False)
    if not isinstance(clamp, bool):
        return _bad(f"'clamp' must be true or false, got {clamp!r}", "sass_range")
    arr = _arr_of(L.insns)
    if not arr:
        return _bad("the listing lists no instruction", "sass_range")
    first, last = min(arr), max(arr)
    clamped_from = None
    if body.get("rows") is None:
        window = (first, last + 1)
    else:
        raw_rows = body.get("rows")
        if clamp and isinstance(raw_rows, list) and len(raw_rows) == 2 \
                and all(isinstance(v, int) and not isinstance(v, bool) for v in raw_rows) \
                and raw_rows[0] < raw_rows[1]:
            c_lo = max(first, raw_rows[0])
            c_hi = min(last + 1, raw_rows[1])
            while c_lo < c_hi and c_lo not in arr:
                c_lo += 1
            while c_hi > c_lo and (c_hi - 1) not in arr:
                c_hi -= 1
            if c_lo >= c_hi or c_lo not in arr or (c_hi - 1) not in arr:
                return _bad(f"rows [{raw_rows[0]}, {raw_rows[1]}) contain no listed instruction after clamping to [{first}, {last + 1})",
                            "sass_range")
            window = (c_lo, c_hi)
            if list(window) != raw_rows:
                clamped_from = raw_rows
        else:
            window, err = listing_src.rows_window(body, L.n, omit="or omit it for every listed row")
            if err is not None:
                return err
    lo, hi = window
    if lo not in arr or (hi - 1) not in arr:
        # a dump counts the hidden tail and the listing does not: name the end
        tail = (f"; the {L.tail_hidden} rows after it are hidden (the dead branch trap "
                "and NOP pad, as in the pane)" if L.tail_hidden else "")
        return _bad(f"rows [{lo}, {hi}) name no listed instruction at an end: the last "
                    f"listed row is idx {last}, so [{lo if lo in arr else min(arr)}, {last + 1}] "
                    f"is the widest window (omit rows for all of it){tail}",
                    "sass_range")
    hides = body.get("bank_stall_hides", False)
    if not isinstance(hides, bool):
        return _bad(f"'bank_stall_hides' must be true or false, got {hides!r}", "sass_range")
    pipe, bank_why = _pipe(cfg, L, hides)
    st = sassrange.range_stats(L.insns, L.flow, arr[lo], arr[hi - 1],
                               pipe if bank_why is None else None)
    bank = st.pop("bank")
    out = {"ok": True, "stage": "done", **L.head(), "rows": [lo, hi],
           **({"clamped_from": clamped_from} if clamped_from is not None else {}),
           "insns": st["insns"], "labels": st["labels"], "stall": st["stall"],
           "no_ctrl": st["noCtrl"], "waits": st["waits"], "depbar": st["depbar"],
           "bank": None if bank is None else {
               "cycles": bank["stall"], "rows": bank["rows"], "unknown": bank["unknown"]},
           "bank_absent": bank_why}
    w = st["waits"]
    stall = ("≥" if st["noCtrl"] else "") + str(st["stall"])
    lines = [f"idx {lo} -> {hi - 1}, both included (the UI's #{lo + 1} -> #{hi}) · {st['insns']} insns"
             + (f" + {st['labels']} labels" if st["labels"] else "")
             + f" · {stall} stall cy · SB waits {w['global']} global load · {w['other']} other"
             + (f" ({w['orphan']} with no earlier setter)" if w["orphan"] else "")
             + (f" · {st['depbar']} DEPBAR" if st["depbar"] else "")]
    if bank is not None:
        # unknown bank cycles are counted, never summed as 0: the sum is a lower bound
        lb = "≥" if bank["unknown"] else ""
        lines[0] += f" · bank {lb}+{bank['stall']} cy on {bank['rows']} rows"
        if bank["unknown"]:
            lines[0] += f" ({bank['unknown']} rows with unknown bank cycles, not counted as 0)"
    else:
        lines.append(f"bank: {bank_why or 'no bank column for this listing'}")
    lines.append("Stall cy: the control words' stall field summed: a floor, not a time. "
                 "SB waits: wait-mask bits, classed by the rows that armed the scoreboard "
                 "(global load: LDG, LD, LDGSTS, TMA). Bank: the pipeline model's conflict "
                 "cycles, one warp (model).")
    if want_ops:
        out["opcodes"] = opcode_counts(
            i.get("sass") for i in L.insns[arr[lo]:arr[hi - 1] + 1]
            if isinstance(i, dict) and i.get("label") is None)
        lines.append("opcodes: " + " · ".join(f"{k} {v}" for k, v in out["opcodes"].items()))
    if want_ctrl:
        out["controls"] = _row_controls(L, lo, hi)
        lines.append("controls: idx, pc, {S stall, Y when the warp yields, W and R the scoreboards the row sets, "
                     "B the ones it waits on}, the row")
        lines += [f"{r['idx']:>5} {r['pc']:#06x} {r['span'] or '(no control word)':<20} {r['sass']}"
                  if isinstance(r["pc"], int) else f"{r['idx']:>5} {r['span'] or '(no control word)':<20} {r['sass']}"
                  for r in out["controls"]]
    out["text"] = "\n".join(lines) + "\n"
    if body.get("format", "text") == "json":
        out.pop("text")
    out["elapsed_ms"] = _ms(t0)
    return 200, out


def _op_sass_deps(cfg: _OpConfig, body: dict) -> Tuple[int, dict]:
    """One row's dependencies, by name: the rows its reads come from, the rows
    that read its writes, the setters its scoreboard waits retire (and the
    in-order queue rows they cover), the waits that retire its barriers."""
    t0 = time.monotonic()
    err = unknown_keys(body, DEPS_KEYS, "sass_deps")
    if err:
        return err
    L, err = _load(cfg, body, "sass_deps")
    if err is not None:
        return err
    idx = body.get("idx")
    if isinstance(idx, bool) or not isinstance(idx, int) or not 0 <= idx < L.n:
        return _bad(f"'idx' must be an instruction idx 0..{L.n - 1} (0-based; the UI's # is "
                    f"idx + 1), got {idx!r}", "sass_deps")
    if L.tail_hidden and idx >= L.n - L.tail_hidden:
        return _bad(f"idx {idx} is in the dead branch trap and NOP pad the pane hides "
                    f"(the last {L.tail_hidden} rows)", "sass_deps")
    reg = body.get("reg")
    fl = L.flow
    regs = fl.get("regs") or []
    if reg is not None and (not isinstance(reg, str) or reg not in regs):
        return _bad(f"'reg' must name a register of the listing (flow.regs), got {reg!r}", "sass_deps")
    _ic, sass, addr = L.by_idx()
    rw = (fl.get("rw") or [])[idx] or []
    xcall = set(fl.get("raw_deps_xcall") or [])
    raw = fl.get("raw_deps")
    deps_known = isinstance(raw, list)
    raw = raw if deps_known else []

    def keep(rb):
        return reg is None or regs[rb] == reg
    reads = {}
    writes = {}
    for rb, mark in rw:
        if not keep(rb):
            continue
        if mark in (1, 2):
            reads[regs[rb]] = []
        if mark in (0, 2):
            writes[regs[rb]] = []
    for k, (use, dfn, rb) in enumerate(raw):
        if not keep(rb):
            continue
        if use == idx and regs[rb] in reads:
            reads[regs[rb]].append({"idx": dfn, "xcall": k in xcall})
        if dfn == idx and regs[rb] in writes:
            writes[regs[rb]].append({"idx": use, "xcall": k in xcall})
    ctrl = (fl.get("ctrl") or [None] * L.n)[idx]
    q, q_why = (None, None)
    waits, sets = [], []
    form = depbar_form(sass[idx])
    depbar = None if form is None else {
        "sb": form.sb, "count": form.count, "count_reg": form.count_reg, "listed": sorted(form.listed),
        "guarded": form.guarded, "known": form.known}
    if ctrl:
        ks = [k for k in range(6) if (ctrl[4] >> k) & 1]
        drains, vague = _depbar_waits(form, ks)
        ks += sorted((drains | vague) - set(ks))
        if ks:
            q, q_why = queues(cfg, L.arch, L.insns)
            for k in ks:
                f = sbfocus.wait_focus(fl, idx, [k], q)
                found = [{"idx": s["i"], "how": s["how"]} for s in f["setters"]]
                # a DEPBAR wait short of a full drain waits for some of these: candidates, not setters
                dc = 0 if k in drains else form.count if k in vague and k == form.sb else None
                waits.append({"sb": k, **({"depbar_count": dc} if dc is not None else {}),
                              "setters": None if k in vague else found,
                              **({"candidates": found} if k in vague else {}),
                              "inorder": [{"idx": o["i"], "by": o["by"], "queue": o["q"]} for o in f["inorder"]],
                              "guarded": f["guarded"], "no_queue": f["noQueue"], "notes": f["notes"]})
        for bar, how in ((ctrl[2], "w"), (ctrl[3], "r")):
            if 0 <= bar < 6:
                f = sbfocus.set_focus(fl, idx, [bar])
                sets.append({"sb": bar, "how": how, "waits": [w["i"] for w in f["waits"]],
                             "notes": f["notes"]})
    out = {"ok": True, "stage": "done", **L.head(), "idx": idx, "sass": sass[idx],
           "addr": addr[idx], "reg": reg, "ctrl": ctrl,
           # no reaching definitions: writers and readers unknown
           "reads": [dict({"reg": r, "from": v if deps_known else None},
                          **({"entry_live": _entry_live(fl, r)} if deps_known and not v else {}))
                     for r, v in reads.items()],
           "depbar": depbar,
           "writes": [{"reg": r, "to": v if deps_known else None} for r, v in writes.items()],
           "deps_absent": None if deps_known else "the flow has no raw_deps (reaching "
                                                   "definitions): writers and readers unknown",
           # no control word: scoreboards unknown, never "none"
           "waits": waits if ctrl else None, "sets": sets if ctrl else None,
           "ctrl_absent": None if ctrl else "the row has no control word (flow.ctrl): its "
                                           "scoreboard waits and sets are unknown",
           "queues_absent": q_why if (waits and q is None) else None,
           "dataflow": (fl.get("validation") or {}).get("dataflow_mode")}
    if body.get("format", "text") == "text":
        out["text"] = _deps_text(out, sass)
    out["elapsed_ms"] = _ms(t0)
    return 200, out


def _depbar_waits(form, bits) -> Tuple[frozenset, frozenset]:
    """``(drained, vague)`` for a row's DEPBAR (rsi_core.sass_text.depbar_form): the indices it
    drains like a wait bit, and those it waits on for an unknown share of their setters (a
    nonzero or register count, a list beside a .LE count, a guard that may skip it, or any index
    for a spelling the parser does not read). A wait bit in ``bits`` drains its index anyway."""
    if form is None:
        return frozenset(), frozenset()
    drains = depbar_drains(form)
    return drains, frozenset(depbar_named(form) - drains - set(bits))


def _depbar_words(dep: dict, w: dict) -> str:
    """The DEPBAR's part of a ``waits sbK`` line."""
    dc = w.get("depbar_count")
    if w["setters"] is not None:
        return f" (DEPBAR: until at most {dc} outstanding)" if dc is not None else ""
    if not dep["known"]:
        why = "a DEPBAR spelling the parser does not read may wait on any scoreboard"
    elif dep["guarded"]:
        why = "a guard may skip the DEPBAR"
    elif w["sb"] == dep["sb"] and dep["count_reg"]:
        why = f"until at most {dep['count_reg']} outstanding; a register count is not modelled"
    elif w["sb"] == dep["sb"]:
        why = f"until at most {dc} outstanding; a nonzero count is not modelled"
    else:
        why = "a scoreboard list beside a .LE count is not modelled"
    return f" (DEPBAR: {why}: which setters it waits for is not known)"


def _entry_live(flow: dict, reg: str) -> bool:
    """Whether ``reg`` is live on entry (an interval of it covers row 0)."""
    iv = (flow.get("live") or {}).get(reg) or ()
    return any(isinstance(x, list) and x and x[0] == 0 for x in iv)


def _row(i, sass) -> str:
    t = sass[i] if 0 <= i < len(sass) and sass[i] else ""
    return f"[{i}] {t}".rstrip()


def _deps_text(d: dict, sass) -> str:
    idx = d["idx"]
    L = [f"sass_deps {d['name']} {d['function']} p{d['patch_id']}: {_row(idx, sass)} "
         f"(the UI's #{idx + 1}); [idx] is 0-based"]
    if d.get("dataflow") and d["dataflow"] != "exact":
        L.append(f"dataflow: {d['dataflow']} (reaching definitions over an incomplete graph)")
    if d.get("deps_absent"):
        L.append(f"registers: {d['deps_absent']}")
    for r in d["reads"] if not d.get("deps_absent") else ():
        src = ", ".join(_row(x["idx"], sass) + (" (across a CALL)" if x["xcall"] else "")
                        for x in r["from"]) or ("no write in the listing reaches it: live on entry "
                                                "(an input)" if r.get("entry_live") else
                                                "no write in the listing reaches it (after a CALL, "
                                                "or on a path the graph does not follow: unknown)")
        L.append(f"reads {r['reg']} <- {src}")
    for w in d["writes"] if not d.get("deps_absent") else ():
        dst = ", ".join(_row(x["idx"], sass) + (" (across a CALL)" if x["xcall"] else "")
                        for x in w["to"]) or "no row reads it"
        L.append(f"writes {w['reg']} -> {dst}")
    if d.get("ctrl_absent"):
        L.append(f"scoreboards unknown: {d['ctrl_absent']}")
    for w in d["waits"] or ():
        s = ", ".join(f"{_row(x['idx'], sass)} ({'write' if x['how'] == 'w' else 'read' if x['how'] == 'r' else 'write+read'} barrier)"
                      for x in (w["setters"] if w["setters"] is not None else w["candidates"])) \
            or "no setter on any path"
        if w["setters"] is None:
            s = "candidates (which ones it waits for is not known): " + s
        L.append(f"waits sb{w['sb']}" + (_depbar_words(d["depbar"], w) if d.get("depbar") else "")
                 + f" <- {s}")
        if w["inorder"]:
            L.append("  also covers (in-order queue): " + ", ".join(
                f"{_row(o['idx'], sass)} (behind [{o['by']}], {'result written' if o['queue'] == 'w' else 'operands read'})"
                for o in w["inorder"]))
        if w["guarded"]:
            L.append(f"  guarded setters (their queue is not proven): {w['guarded']}")
        for n in w["notes"]:
            L.append(f"  note: {_NOTE_WORDS.get(n, n)}")
    if d.get("queues_absent"):
        L.append(f"in-order queues unknown: {d['queues_absent']} (direct setters only)")
    for s in d["sets"] or ():
        L.append(f"sets sb{s['sb']} ({'write' if s['how'] == 'w' else 'read'} barrier) -> "
                 + (", ".join(_row(i, sass) for i in s["waits"]) or "no wait retires it on any path"))
        for n in s["notes"]:
            L.append(f"  note: {_NOTE_WORDS.get(n, n)}")
    if not (d["reads"] or d["writes"] or d["waits"] or d["sets"] or d.get("ctrl_absent")):
        L.append("no register or scoreboard dependency" + (f" on {d['reg']}" if d["reg"] else ""))
    return "\n".join(L) + "\n"

