"""The SM pipeline view as text, one line per ``sass_pipe`` row (the columnar
reply is ~80 KB; docs/PIPELINE_VIEW.md):

    [idx] t  unit/pipe  why(setter)  stall  bank  flags  sass

``t`` is the one-warp walk's issue cycle (``>=`` a lower bound); ``why(setter)``
is what set it: ``start``, ``gap(j)``, ``sb<k>(j)``, ``unit(j)``, ``bank(j)`` or
``ctl(j)``. Bank ``h`` is a reuse hit, ``?`` unknown.
The stored artifact and the text and TSV forms read the same blockers from pipecells.
"""
from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

from .. import pipecells, pipemodel
from ..pipecells import FLAG_WORDS, cell, setters, why_of

CF_HIT = 2
TSV_COLS = (
    "idx", "src_line", "block_id", "t", "t_bound", "dt", "unit", "pipe",
    "why", "setter_idx", "sb", "stall", "yield", "wbar", "rbar", "wait_mask",
    "bank_cy", "bank_flags", "busy", "lat", "rrel", "bw", "br", "iter", "setter_iter", "flags", "sass",
)
TSV_HEADER = "\t".join(TSV_COLS)

# every mark a line can carry (tests/test_pipe_words.py holds it to FLAG_WORDS)
LEGEND = (
    "legend: [idx] is 0-based (the UI's # is idx + 1). t: issue cycle of the one-warp straight-line walk "
    "(model, not a measurement); >=t a lower bound, - no cycle. unit/pipe: the lane the walk holds / the "
    "pipe the catalog names, one word when they agree (? unknown). why(setter): start | gap(prev row) | "
    "sb<k>(the row that set scoreboard k) | unit(the row holding the unit) | bank(the row holding the "
    "collector) | ctl(control-flow cost). stall: the control word (y: the warp yields). bank: conflict "
    "cycles of the row's reads, h a reuse hit, ? unknown "
    "(never 0). flags: est an estimate, class-est t rests on a class-table estimate, unit? no known unit "
    "for the form, rel? its barrier release is not measured, waits-rel? waits on such a release, "
    "wait-too-soon a wait issued too soon after its barrier's setter (silicon does not honour it), never-runs "
    "padding after an unguarded EXIT / BRA, guard-off its guard is off for every active lane, "
    "below-contract a read below NVIDIA's contract, below-observed below our silicon's observed value "
    "(a lower bound, not the contract).")
# the most forms the unit? line names
_UNKNOWN_SHOWN = 12


def _unit_pipe(res: dict, i: int) -> str:
    units, pipes = res.get("units") or [], res.get("pipes") or []
    u, pp = cell(res, "u", i), cell(res, "pp", i)
    un = units[u].get("id") if isinstance(u, int) and 0 <= u < len(units) else "?"
    pn = pipes[pp].get("pipe") if isinstance(pp, int) and 0 <= pp < len(pipes) else None
    return un if pn is None or pn == un else f"{un}/{pn}"


def _cy(v) -> str:
    v = round(float(v or 0), 2)
    return str(int(v)) if v == int(v) else str(v)


def _bank_cell(res: dict, i: int):
    """The row's bank cycles, or None when unknown (never the model's padded 0)."""
    return pipecells.bank_cycles(res, i)


def row_of(res: dict, i: int, sass: Optional[str], held=None) -> dict:
    t = cell(res, "t", i)
    fl = cell(res, "flags", i, 0) or 0
    word, setter = why_of(res, i, sass, held)
    rat = res.get("rat") or []
    cfs = res.get("cfs") or []
    hit = False
    if isinstance(rat, list) and i + 1 < len(rat):
        hit = any(k < len(cfs) and cfs[k] == CF_HIT for k in range(rat[i], rat[i + 1]))
    ops = res.get("opcodes") or []
    oc = cell(res, "opc", i)
    return {"idx": i, "t": t if t is not None and t >= 0 else None,
            "unit": _unit_pipe(res, i), "why": word, "setter": setter,
            "stall": cell(res, "stall", i), "yield": cell(res, "y", i, 1) == 0,
            # unknown, never a free 0
            "bank": _bank_cell(res, i),
            "hit": hit,
            "flags": [w for bit, w in FLAG_WORDS if fl & bit],
            "op": ops[oc] if isinstance(oc, int) and 0 <= oc < len(ops) else None,
            "sass": sass}


def line_of(r: dict) -> str:
    t = "-" if r["t"] is None else (">=" if "lb" in r["flags"] else "") + str(r["t"])
    why = r["why"] + (f"({r['setter']})" if r["setter"] is not None else "")
    st = f"{r['stall']}{'y' if r['yield'] else ''}"
    bank = ("?" if r["bank"] is None else _cy(r["bank"])) + ("h" if r["hit"] else "")
    fl = ",".join(w for w in r["flags"] if w != "lb") or "-"
    return f"[{r['idx']}] {t} {r['unit']} {why} {st} {bank} {fl}  {r['sass'] or r['op'] or ''}".rstrip()


def rows(res: dict, sass: Sequence[Optional[str]], window: Optional[Tuple[int, int]],
         guard_on: Sequence[int] = (), base: int = 0) -> List[dict]:
    """The rows of ``window`` (or all), each named ``base`` + its idx: a section's rows, and their setters, by
    their flow idx."""
    n = res.get("n") or 0
    lo, hi = window if window else (0, n)
    held = setters(res, sass, guard_on)
    out = []
    for i in range(lo, min(hi, n)):
        if cell(res, "t", i) is None:
            continue
        if not (cell(res, "flags", i, 0) or 0) & 1 and cell(res, "t", i) < 0:
            continue
        r = row_of(res, i, sass[i] if i < len(sass) else None, held)
        out.append(dict(r, idx=base + i, setter=None if r["setter"] is None else base + r["setter"]))
    return out


def _bank_flags_str(res: dict, i: int) -> str:
    rat = res.get("rat") or []
    cfs = res.get("cfs") or []
    if not (isinstance(rat, list) and i + 1 < len(rat)):
        return ""
    lo, hi = rat[i], rat[i + 1]
    seen = []
    for k in range(lo, hi):
        f = cfs[k] if k < len(cfs) else 0
        tag = {1: "file", 2: "hit", 3: "anyway"}.get(f)
        if tag and tag not in seen:
            seen.append(tag)
    return ",".join(seen)


def tsv_row(values) -> str:
    """Keep one physical line per record, including free-form labels and instruction text."""
    def cell(v):
        text = "" if v is None else str(v).replace("\t", " ").replace("\r", " ").replace("\n", " ")
        return '"' + text.replace('"', '""') + '"' if '"' in text else text
    return "\t".join(map(cell, values))


def tsv(res, sass, window, guard_on=(), *, base=0, src_lines, block_ids, iteration_width=None):
    """Keep flow indices stable when a loop body is repeated. Iterations start at zero."""
    n = res["n"]
    lo, hi = window or (0, n)
    width = iteration_width or n
    held = setters(res, sass, guard_on)
    # dt is the page's lat column (webui sasspipe_model.js issueGaps): from a row's issue to the next one's, so it stands
    # beside the stall that covers it. The walk's last row (a section's, for a section) has none.
    issued_rows = [i for i in range(n) if res["flags"][i] & pipemodel.F_INSN and res["t"][i] >= 0
                   and not res["flags"][i] & pipemodel.F_UNREACHABLE]
    next_t = {i: res["t"][q] for i, q in zip(issued_rows, issued_rows[1:])}
    units, pipes = res["units"], res["pipes"]
    lines = [TSV_HEADER]
    for i in range(lo, hi):
        flags = res["flags"][i]
        if not flags & pipemodel.F_INSN:
            continue
        t = res["t"][i]
        issued = t >= 0 and not flags & pipemodel.F_UNREACHABLE
        dt = next_t[i] - t if i in next_t else None
        why, setter = why_of(res, i, sass, held) if issued else ("", None)
        sb = None
        if why.startswith("sb"):
            why, sb = "sb", why[2:]
        bound = "lb" if flags & pipemodel.F_LOWER else "est" if flags & pipemodel.F_T_EST else "exact"
        u, pp = res["u"][i], res["pp"][i]
        wb, rb = res["wb"][i], res["rb"][i]
        bc = _bank_cell(res, i)
        timing = [res[k][i] if issued and res[k][i] >= 0 else None for k in ("busy", "lat", "rrel", "bw", "br")]
        if timing[0] == 0:
            timing[0] = None             # busy 0 is the model's unknown (docs/PIPELINE_VIEW.md), never a free unit
        lines.append(tsv_row((
            base + i % width, src_lines[i], block_ids[i], t if issued else None, bound if issued else None, dt,
            units[u]["id"] if u >= 0 else None, pipes[pp]["pipe"] if pp >= 0 else None,
            why, base + setter % width if setter is not None else None, sb,
            res["stall"][i], int(not res["y"][i]), wb if 0 <= wb < 6 else None, rb if 0 <= rb < 6 else None,
            res["wait"][i], _cy(bc) if bc is not None else None, _bank_flags_str(res, i), *timing,
            i // width, setter // width if setter is not None else None,
            ",".join(w for bit, w in FLAG_WORDS if flags & bit), sass[i])))
    return "\n".join(lines) + "\n"


def _mem_tag(d) -> str:
    """The default global-load latency in words (empty when mem_cycles was given)."""
    return f" (default: {d.get('arch')} L1 hit, {d.get('status')})" if isinstance(d, dict) else ""


def _unknown_forms(rws: List[dict]) -> Tuple[List[str], List[str]]:
    """``unit?`` forms in first-seen order -> ``(named nowhere, unmeasured)``."""
    from .. import pipemodel
    nowhere: dict = {}
    unmeasured: dict = {}
    for r in rws:
        if "unit?" in r["flags"]:
            f = (pipemodel.mnemonic_of(r["sass"])[0] if r.get("sass") else None) or r.get("op") or "?"
            (nowhere if r.get("unit", "?") == "?" else unmeasured).setdefault(f, None)
    return list(nowhere), list(unmeasured)


def _forms(fs: List[str]) -> str:
    more = len(fs) - _UNKNOWN_SHOWN
    return ", ".join(fs[:_UNKNOWN_SHOWN]) + (f" (+{more} more)" if more > 0 else "")


def _mw_line(res: dict) -> Optional[str]:
    """Several warps: the multi-warp headline (``mw``) and what the rows' t mean."""
    mw = res.get("mw")
    if not isinstance(mw, dict):
        return None
    w = mw.get("window") or {}
    v = mw.get("validation") if isinstance(mw.get("validation"), dict) else {}
    label = f"model {mw.get('model') or 'v1'}" + (f", {v['label']}" if v.get("label") else "")
    # held-out |error| at this occupancy (W = 4 SMSPs x warps), when the check has it
    b = v.get("blind") if isinstance(v.get("blind"), dict) else {}
    W, rows = b.get("W") or [], b.get("v2") or []
    k = W.index(4 * mw["warps"]) if isinstance(mw.get("warps"), int) and 4 * mw["warps"] in W else -1
    if 0 <= k < len(rows):
        # set P: predicted blind before its silicon
        label += f"; blind held-out span |error| median {rows[k][0]}% / p90 {rows[k][1]}% at W {W[k]}"
    return (f"warps {mw.get('warps')} per SMSP ({label}): block span {mw.get('span')} cycles, each "
            f"warp's own window min {w.get('min')} / median {w.get('median')} / max {w.get('max')}; "
            f"the rows' t below are the one-warp walk (per-row mw.t, mw.delay, own, share, wall, "
            f"mw.validation: format json)")


def text(res: dict, rws: List[dict], window: Optional[Tuple[int, int]], head: dict, base: int = 0) -> str:
    n = res.get("n") or 0
    who = " ".join(x for x in (head.get("name"), head.get("function")) if x)
    first = (f"sass_pipe {who + ' ' if who else ''}"
             f"{res.get('arch')}: {n} rows, calibration {res.get('calibration')}, "
             f"mem_cycles {res.get('mem_cycles')}{_mem_tag(res.get('mem_default') if res.get('mem_source') == 'default' else None)}, warps {res.get('warps') or 1}"
             + (f"; rows idx {base + window[0]}..{base + min(window[1], n) - 1}" if window else ""))
    lines = [first, LEGEND, "cols: [idx] t unit/pipe why(setter) stall bank flags sass"]
    s = head.get("section")
    if s:
        lines.append(f"section: idx {s['lo']}..{s['hi'] - 1}, {s['blocks']} whole blocks; the walk enters it "
                     f"with nothing in flight, and the {s['edges_dropped']} edge(s) into or out of it are dropped")
    if head.get("stale_warning"):
        lines.append(f"stale: {head['stale_warning']}")
    if head.get("tail_hidden"):
        lines.append(f"tail: the {head['tail_hidden']} rows of the dead trap and NOP pad at the end "
                     f"are hidden, as the SASS pane hides them")
    if res.get("bank_absent"):
        lines.append(f"bank: no bank data: {res['bank_absent']}")
    if res.get("warning"):
        lines.append(f"warning: {res['warning']}")
    mw = _mw_line(res)
    if mw:
        lines.append(mw)
    nowhere, unmeasured = _unknown_forms(rws)
    if nowhere:
        lines.append(f"unit?: no known unit for {_forms(nowhere)}"
                     + (": neither the timing law nor the pipe catalog names the form (check its spelling); "
                        "the row holds no unit" if res.get("catalog") else
                        ": the arch has no pipe catalog (warning above); the row holds no unit"))
    if unmeasured:
        lines.append(f"unit?: no measured unit for {_forms(unmeasured)}: the pipe after the / is the "
                     f"catalog's; the timing law gives the form no unit, so the row holds none")
    if not rws:
        lines.append("no instruction rows" + (" in this window" if window else " in this listing"))
    lines += [line_of(r) for r in rws]
    return "\n".join(lines) + "\n"
