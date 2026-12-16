"""Plain words for a scheduling refusal of an inline-SASS patch: the minimal-pin scoreboard diagnosis,
the floor-shortfall hint and the context sched_explain renders."""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

from rsi_core.sched_records import dependency_rows


# A minimal-pin refusal's scoreboard site (sched_constraints Infeasibility.render): in "dep A->B", A is the
# row whose WAIT the fill needs and B the row whose SET it collides with (index order, not data flow). An
# unscoreboarded site (note "nosb") has no SET.
_SB_SITE_RE = re.compile(
    r"\[SCOREBOARD\] dep (\d+)->(\d+) cannot be covered without changing a "
    r"pin[^\n]*?verify_barriers (S\d+|X\d+)\)(?::[ \t]*([^\n;]*))?")
_SENTINELS = frozenset({"RZ", "URZ", "PT", "UPT"})
_NOBAR = 7


def _clean_row(text: str) -> str:
    return text.strip().rstrip(";").strip()


def _reg_key(name: str) -> Tuple[str, int]:
    m = re.match(r"^([A-Z]+)(\d+)$", name)
    return (m.group(1), int(m.group(2))) if m else (name, -1)


def _classify_rows(texts: List[str]):
    """sass_rw.classify per row via regflow_edge, or None when the R/W model is unavailable."""
    try:
        from . import regflow_edge
        rw = regflow_edge.stall_mods()["sass_rw"]
    except Exception:
        return None

    def cls(text: str):
        try:
            c = rw.classify(_clean_row(text))
        except Exception:
            return None
        if getattr(c, "unknown", False):
            return None
        return (set(c.reads) - _SENTINELS, set(c.writes) - _SENTINELS)
    return cls


#: an absolute call, which a printf (vprintf) or another device-library function compiles to. The
#: scheduler follows its return only when sass_sched.cfg proves it (_proven_calls)
_ABS_CALL_RE = re.compile(r"^(?:@!?U?P\w+\s+)?CALL\.ABS\b")
#: a tier's name heading its records in a refusal ("(barrier-realloc: [RAW] ...; [SCOREBOARD] ..."
#: or "... | minimal-pin: ..."), read wherever its records start
_TIER_RE = re.compile(r"(?:\(|\| )(minimal-pin|barrier-realloc|full-refill)(?:\+[\w-]+)*: ")
#: the sb_scope whose fill ends at each tier, and the name a refusal there goes by
_SCOPE_OF_TIER = {"minimal-pin": "block", "barrier-realloc": "program",
                  "full-refill": "program+stalls"}
_TIER_OF_SCOPE = {"block": "minimal-pin cap", "program": "barrier-realloc",
                  "program+stalls": "full-refill"}
#: what let 6f's softmax_rows variants patch beside a printf (C prints a block's cycles, E a
#: constant; sm_120a, --use_fast_math): both patch at sb_scope program+stalls, and at
#: block once built with --no-fast-math, the opt-out from the fast math every build gets by
#: default (rsi_core.mathmode), and as they are, since the vouch follows the printf's proven return;
#: at program C patches, and E refused until main's batch 4 changed its lane glue.
#: Each scope that refuses advises only these, and never
#: itself. The diagnosis cannot see the build's flags, so the fast-math advice names its condition
_PRINTF_FIXES = {
    "block": "build with --no-fast-math if the kernel has fast math (every build's default), set "
             "sb_scope program+stalls, or move the printf out of the kernel you time",
    "program": "set sb_scope program+stalls, or move the printf out of the kernel you time",
    "program+stalls": "move the printf out of the kernel you time",
}


def _refused_scope(message: str, sb_scope: Optional[str]) -> str:
    """The sb_scope that refused: the caller's, else the widest tier the message names records
    for, in whatever order the records come."""
    if sb_scope in _TIER_OF_SCOPE:
        return sb_scope
    tiers = {m.group(1) for m in _TIER_RE.finditer(message or "")}
    return next((_SCOPE_OF_TIER[t] for t in ("full-refill", "barrier-realloc") if t in tiers),
                "block")


def _proven_calls(texts: List[str], sched_texts: Optional[List[str]] = None) -> frozenset:
    """The rows of ``texts`` that are system calls sass_sched.cfg proves return to their next row
    (ptxas's printf shape). The proof reads ``sched_texts``, the same rows as the fill reads them: each
    branch target a pc, and an LEPC's literal in KernelBox's spelling (kerneltools.sassedit's
    SCHED_LEPC). Without them it makes them from ``texts`` (rsi_core.sass_text.scheduler_targets).
    None when it cannot say."""
    try:
        from . import patch as _patch, regflow_edge
        cfg = regflow_edge.stall_mods()["cfg"]
        lepc = _patch._kbox().SCHED_LEPC
        if sched_texts is None:
            from rsi_core.sass_text import scheduler_targets
            sched_texts = scheduler_targets([_clean_row(t) for t in texts])
        if len(sched_texts) != len(texts):
            return frozenset()
        rows = [_clean_row(t) for t in sched_texts]
        return frozenset(cfg.proven_call_rows(rows, [16 * k for k in range(len(rows))],
                                              lepc=lepc))
    except Exception:  # noqa: BLE001 -- no proof: every call stays one the scheduler cannot follow
        return frozenset()


def _compiler_row(origin) -> bool:
    """A row ptxas emitted: its origin is a pre-edit pc, where an inserted row's is "new"."""
    try:
        int(str(origin), 0)
    except ValueError:
        return False
    return True


def _call_sentence(sites, texts: List[str], origins, free_set, scope: str,
                   sched_texts: Optional[List[str]] = None) -> Optional[str]:
    """One sentence for a scoreboard refusal on two of the compiler's rows that the edit left
    alone, as it left every row between them, in a function that holds an absolute call; else
    None. A row is the compiler's by its origin, a pre-edit pc, and left alone when the fill sets
    none of its controls; without origins no row is known to be the compiler's. At sb_scope block
    no proof vouches for the compiler's scoreboards in a function that holds an absolute call the
    scheduler cannot follow (a system call sass_sched.cfg proves, the printf's, it follows), and a
    tier that rebuilds them waits on every one at any absolute call, proven or not. The sentence
    names the call nearest before the pair's later row, else the first after it, and advises only
    what let a printf kernel patch (``_PRINTF_FIXES``). The proof reads ``sched_texts``, the rows as
    the fill reads them."""
    if origins is None or len(origins) != len(texts):
        return None
    calls = [k for k, t in enumerate(texts) if _ABS_CALL_RE.match(_clean_row(t))]
    if scope == "block" and calls:
        proven = _proven_calls(texts, sched_texts)
        calls = [k for k in calls if k not in proven]
    for a, b, _rule, _note in sites:
        lo, hi = sorted((a, b))
        if not calls or not 0 <= lo < hi < len(texts) or any(
                k in free_set or not _compiler_row(origins[k]) for k in range(lo, hi + 1)):
            continue
        before = [k for k in calls if k < hi]
        row = before[-1] if before else calls[0]
        if scope == "block":
            return (f"Row {row} ({_clean_row(texts[row])}) is a call the scheduler cannot follow, "
                    "such as the one a printf compiles to, so it cannot prove that the "
                    "compiler's scoreboards in this function are safe to keep; "
                    f"{_PRINTF_FIXES[scope]}.")
        return (f"Row {row} ({_clean_row(texts[row])}) is an absolute call, such as the one a "
                "printf compiles to, and this tier waits at that call on every scoreboard it "
                f"rebuilds; {_PRINTF_FIXES[scope]}.")
    return None


def diagnose_sched_refusal(message: str, texts: List[str],
                           controls: List[Dict[str, int]],
                           free: List[int], sb_scope: Optional[str] = None,
                           origins: Optional[List[str]] = None,
                           sched_texts: Optional[List[str]] = None,
                           bar_pinned: Optional[List[int]] = None) -> Optional[str]:
    """Plain words for a scoreboard refusal, or None. Never raises.

    ``texts``/``controls`` are the pre-fill program and ``free`` its SCHED-pending rows. Each
    ``[SCOREBOARD] dep A->B`` site names the inserted rows' dependencies at A, the pinned setter B and the
    idle barrier indices. ``sb_scope`` is the scope that refused, else read from the tiers the
    message names. ``origins`` are the rows' pre-edit pcs, "new" for an inserted row
    (prefill_program's): only a pair of the compiler's rows is named beside an absolute call.
    ``sched_texts`` are the same rows as the fill reads them, each branch target a pc
    (prefill_program's), and the call proof reads them; without them they are made from ``texts``.
    ``bar_pinned`` are the free rows whose scoreboards are pinned (an S- span): their barriers count as
    pinned setters, and their stall, which the fill chooses, is not quoted."""
    sites = []
    for a, b, rule, note in _SB_SITE_RE.findall(message or ""):
        s = (int(a), int(b), rule, note.strip())
        if s not in sites:
            sites.append(s)
    if not sites:
        return None
    n = len(texts)
    free_set = set(int(i) for i in free)
    bar_set = set(int(i) for i in bar_pinned or ())
    if not free_set or n == 0 or len(controls) != n:
        return None
    classify = _classify_rows(texts)
    scope = _refused_scope(message, sb_scope)
    known = origins is not None and len(origins) == n
    lines: List[str] = []
    for a, b, rule, note in sites:
        if not (0 <= a < n and 0 <= b < n):
            continue
        ta, tb = _clean_row(texts[a]), _clean_row(texts[b])
        if note.startswith("nosb"):
            # no barrier involved: the earlier row's event has no scoreboard
            lo_r, hi_r = sorted((a, b))
            pinned = a not in free_set and b not in free_set and (
                not known or (_compiler_row(origins[a]) and _compiler_row(origins[b])))
            lines.append(
                f"rows {lo_r} ({_clean_row(texts[lo_r])}) and {hi_r} "
                f"({_clean_row(texts[hi_r])}) are an unscoreboarded pair (verify_barriers "
                f"{rule}: {note}): the earlier row sets no barrier the later one could wait "
                "on, so only issue spacing or a barrier written into a pinned word covers it"
                + ("; both rows are the compiler's own, and the fill could "
                   "not match them to the pre-edit kernel to vouch for them."
                   if pinned else "."))
            continue
        cb = controls[b]
        bar = cb.get("wr_barrier", _NOBAR)
        if bar == _NOBAR:
            bar = cb.get("rd_barrier", _NOBAR)
        bar_txt = f"barrier {bar}" if bar != _NOBAR else "a barrier"
        kind_a = "inserted" if a in free_set and a not in bar_set else "pinned"
        kind_b = "inserted" if b in free_set and b not in bar_set else "pinned"
        stall_b = "its stall the fill's" if b in bar_set else f"stall {cb.get('stall')}"
        deps: List[str] = []
        if classify is not None:
            ca = classify(texts[a])
            for f in sorted(free_set):
                if f == a:
                    continue
                cf = classify(texts[f])
                if ca is None or cf is None:
                    continue
                fr, fw = cf
                ar, aw = ca
                if f < a:
                    pairs = (("WAR", fr & aw, "reads them late, row %d overwrites them"),
                             ("RAW", fw & ar, "writes them, row %d reads them"),
                             ("WAW", fw & aw, "writes them, row %d rewrites them"))
                else:
                    pairs = (("RAW", aw & fr, "reads them, row %d writes them"),
                             ("WAR", ar & fw, "overwrites them, row %d reads them late"),
                             ("WAW", aw & fw, "rewrites them, row %d writes them"))
                for name, regs, why in pairs:
                    if regs:
                        rl = ", ".join(sorted(regs, key=_reg_key))
                        deps.append(
                            f"{name} on {rl} with inserted row {f} "
                            f"({_clean_row(texts[f])}): row {f} {why % a}")
        lo = min(free_set)
        hi = max(a, b, max(free_set))
        setters = set()
        for k in range(lo, hi + 1):
            if k in free_set and k not in bar_set:
                continue
            ck = controls[k]
            for key in ("wr_barrier", "rd_barrier"):
                v = ck.get(key, _NOBAR)
                if v != _NOBAR:
                    setters.add(v)
        idle = [x for x in range(6) if x not in setters]
        # program+stalls re-stalls every row, so only the narrower scopes keep the pins' stalls
        head = (f"{kind_a} row {a} ({ta}) needs a wait that the fill "
                f"placed on {bar_txt}; {kind_b} row {b} ({tb}; {stall_b}) "
                f"sets {bar_txt} too close before it (verify_barriers {rule}), and "
                + ("no free row can pad the gap without moving a pin." if scope != "program+stalls"
                   else "the fill found no stalls that cover it."))
        if deps:
            # the edit's own dependencies at A; the wait itself may belong to a pinned row's event
            head += (" Dependencies the edit adds at row %d: %s."
                     % (a, "; ".join(deps)))
        if idle and scope == "block":
            # a wider scope renumbers the pinned rows' scoreboard SETs
            head += (" Barrier(s) %s are set by no pinned row in rows "
                     "%d..%d — but a wait must name the index its own producer sets, and where that producer "
                     "is a pinned row its word fixes the index, so a free one cannot take the collision."
                     % (", ".join(str(x) for x in idle), lo, hi))
        lines.append(head)
    if not lines:
        return None
    call = _call_sentence(sites, texts, origins, free_set, scope, sched_texts)
    if call:
        lines.append(call)
    # at sb_scope block only minimal-pin ran, so raising the cap stands as the engine's own text
    # advises, beside a printf's call too: there it patches some printf kernels and not others,
    # which is why the call's sentence leaves it out. A wider scope already ran barrier-realloc
    raise_cap = scope == "block"
    lines.append(
        "Options: narrow the edit (fewer inserted rows near the seam), "
        + ("raise --sched-max-tier to barrier-realloc (regenerates scoreboard SETs kernel-wide; "
           "the surrounding schedule changes), " if raise_cap else "")
        + "or write the pinned rows' control words by hand. Note: on a "
        "SCOREBOARD site the engine's 'producer [A]' / 'consumer [B]' labels are index order "
        "(A = the row that needs the wait, B = the colliding setter), not data flow.")
    return "inline-sass diagnosis (%s): " % _TIER_OF_SCOPE[scope] + " ".join(lines)


#: The engine's words for a fixed-latency floor the pinned rows cannot meet.
_FLOOR_SHORT_RE = re.compile(r"pinned stalls cap it at \d+ \(short by \d+\)")


def _stall_rows(groups):
    out: Dict[Any, List[List[int]]] = {}
    for notes, keep in groups:
        for note in notes or []:
            rows = [list(r) for r in note.get("rows", []) if keep(r)]
            if rows:
                out.setdefault(note.get("kernel") or note.get("label"), []).extend(rows)
    return [{"kernel": k, "rows": v} for k, v in out.items()]


def raised_report(notes, restalled=None):
    """The compiler rows whose stall went up, per kernel (a row index means nothing without its kernel):
    kbox's ``sched_raised`` notes (a raise that covers a floor at the edit) and the rising rows of its
    ``sched_restalled`` notes (a tier that re-stalls the kernel: sb_scope program+stalls)."""
    return _stall_rows([(notes, lambda r: True), (restalled, lambda r: r[2] > r[1])])


def lowered_report(restalled):
    """The compiler rows a re-stalling tier lowered, per kernel."""
    return _stall_rows([(restalled, lambda r: r[2] < r[1])])


def floor_shortfall_hint(message: str, mode: str,
                         sb_scope: str = "block") -> Optional[str]:
    """What the author can do when a floor-carrying mode refuses for lack of issue spacing, or None."""
    if mode == "exact" or not _FLOOR_SHORT_RE.search(message or ""):
        return None
    rows = {"program+stalls": "re-stalls the compiler's own rows",
            "program": "keeps the compiler's stalls"}.get(
                sb_scope, "may raise a compiler row's stall")
    wider = ("" if sb_scope == "program+stalls" else
             ", or set sb_scope program+stalls (it re-stalls the compiler's rows)")
    return ("inline-sass: a fixed-latency floor needs more issue spacing than "
            f"the rows allow ({mode} under sb_scope {sb_scope} {rows}, but never changes the stall "
            "of a span you wrote; one stall holds at most 15). If the producer is a span you wrote, "
            "raise its S. If one of your blocks starts between the pair's two rows, start that "
            "block with a NOP the scheduler can pad" + wider + ". A NOP "
            "reaches no pair that no block of yours starts inside. sched(exact) ships "
            "without the floor check, and a pair below its floor can read a stale value.")


#: a row the scheduler's CFG does not follow (kernelbox sched_check._vouched_cfg), unless it is a
#: system call sass_sched.cfg proves (_proven_calls)
_UNVOUCHED_RE = re.compile(r"^(?:@!?U?P\w+\s+)?(CALL[UA]?|RETU?|LONGJMP|BRXU?|JMXU?|JCAL|WARPSYNC\.(?:\w+\.)*COLLECTIVE)\b")


def _user_line_of(line_translation: Optional[Dict[str, Any]]):
    """``line_of(file, line)``: a compiled line as the author's, inverting the per-file
    ``line_translation`` (marked -> compiled images, None = identity, False = a basename two files
    share; contract §13.1). A file it does not name was not split; a line no marked line compiled
    to, or any line of an ambiguous file, is None."""
    inv: Dict[str, Any] = {}
    for f, xl in (line_translation or {}).items():
        inv[f] = xl if xl is None or xl is False else {
            int(c): int(m) for m, cs in xl.items() for c in ((cs,) if isinstance(cs, int) else cs)}
    return lambda f, ln: (ln if f not in inv or inv[f] is None
                          else None if inv[f] is False else inv[f].get(ln))


def _refusal_context(smap: Dict[str, Any], facts: Dict[str, Any],
                     workspace: Dict[str, Dict[str, Any]], prefill,
                     cubin: bytes, sb_scope: str, workdir: str,
                     line_translation: Optional[Dict[str, Any]] = None) -> None:
    """Context for a scheduling refusal's words (sched_explain): the scope, the waiver's kept tiers, the
    CALL/RET rows the scheduler's CFG does not follow (a proven system call's return it follows) and the
    source line of each compiler row a dependency names, at the author's lines
    when the cubin is a split twin (``line_translation``). In place; never raises."""
    try:
        smap["sb_scope"] = sb_scope
        fn = smap.get("function")
        ws = workspace.get(fn or "") or {}
        kept = [k for k in facts.get("sched_waiver_kept") or ()
                if isinstance(k, dict) and (k.get("kernel") == fn or (
                    ws.get("jsonl") and k.get("label") == ws["jsonl"]))]
        if kept:
            smap["waiver_kept"] = list(kept[0].get("tiers") or [])
        snap, sm = ws.get("prefill_jsonl"), ws.get("sm")
        if snap and sm is not None:
            pre = prefill(snap, int(sm))
            texts = pre["texts"]
            proven = _proven_calls(texts, pre.get("sched_texts"))
            calls = [{"row": i, "sass": str(t).split(";", 1)[0].strip()}
                     for i, t in enumerate(texts)
                     if _UNVOUCHED_RE.match(str(t).strip()) and i not in proven]
            smap["transfers"] = calls[:4]
        # the compiler rows' source lines: one nvdisasm -gi of the base
        eps = [ep for d in smap.get("deps") or ()
               for ep in (d.get("producer"), d.get("consumer"))
               if isinstance(ep, dict) and not ep.get("in_block")
               and ep.get("base_row") is not None]
        if eps and fn:
            from ..ktime import where as _where
            got = _where.source_map(cubin, fn, [16 * int(ep["base_row"]) for ep in eps], workdir=workdir)
            line_of = None if line_translation is None else _user_line_of(line_translation)
            for ep in eps:
                table = got.get(16 * int(ep["base_row"]))
                w = _where.at_user_lines(table, line_of)[0]
                if w is not None and _where.words(w):
                    ep["source"] = _where.words(w)
                    site = _kernel_line(table, line_of,
                                        None if line_translation is None else frozenset(line_translation))
                    if site is not None:
                        ep["compiled_from"] = site
    except Exception:                                   # noqa: BLE001
        return


def _kernel_line(w, line_of, files=None) -> Optional[Dict[str, Any]]:
    """``{"file", "line"}``: the line of the kernel's own body a compiler row was compiled from, the
    outermost frame of its inline chain that lies in one of the project's ``files`` (``atomicOr``'s rows
    from CUDA's device_atomic_functions.hpp sit at the kernel line that calls it), at the author's line
    through ``line_of``; None when the line table or the translation cannot place it. ``files``: the
    files a split twin's translation names; None (a CLI build of the author's own file) takes the
    outermost frame. A refusal about compiler rows is shown there, and never at the block (SASS-FLOOR-GB,
    2026-11-18: the page put ptxas's own pair on the block's line)."""
    if w is None:
        return None
    for file, line in reversed(w.chain or ((w.file, w.line),)):
        # a line with no file names no place, as the page puts it in whichever file it shows, and a frame
        # outside the project (a kernel template's body in a library header) is no line the author can
        # open
        if line is None or not file or (files is not None and file not in files):
            continue
        if line_of is not None:
            try:
                line = line_of(file, line)
            except Exception:                           # noqa: BLE001
                line = None
        return None if line is None else {"file": file, "line": int(line)}
    return None


def _sched_diagnosis(message: str, workspace: Dict[str, Dict[str, Any]],
                     edited: List[str], prefill=None,
                     sb_scope: Optional[str] = None) -> Optional[str]:
    """:func:`diagnose_sched_refusal` on the pre-fill snapshot of the named kernel (else every edited
    one), for the sb_scope that refused. Never raises."""
    from . import patch as _patch
    se = _patch._kbox()
    picked = [fn for fn in edited
              if workspace.get(fn, {}).get("jsonl") and
              workspace[fn]["jsonl"] in (message or "")] or list(edited)
    out: List[str] = []
    for fn in picked:
        ws = workspace.get(fn) or {}
        snap, sm = ws.get("prefill_jsonl"), ws.get("sm")
        if not snap or sm is None:
            continue
        try:
            pre = (prefill or _patch.prefill_program)(snap, int(sm))
            controls = [se.control_from_word(h << 64) for h in pre["his"]]
            d = diagnose_sched_refusal(message, pre["texts"], controls, pre["free"], sb_scope,
                                       origins=pre.get("origins"),
                                       sched_texts=pre.get("sched_texts"),
                                       bar_pinned=pre.get("bar_pinned"))
        except Exception:
            d = None
        if d:
            out.append(d if len(picked) == 1 else f"[{fn}] {d}")
    return "\n".join(out) or None


def _unmapped_records(audit: Dict[str, Any]) -> List[str]:
    """One line per audit record the source map could not place, in SASS-pane rows (from 1), e.g.
    ``is_text: RAW P0 rows 15 -> 16: needs 13 cycles, has 5``. A raw_or_dep twin of a named record is
    left out; unreadable records still leave a count."""
    out: List[str] = []
    recs = [r for r in audit.get("infeasibilities") or [] if isinstance(r, dict)]
    need: Dict[Tuple[Any, Any], int] = {}
    for r in recs:
        if r.get("rule") not in ("raw_or_dep", "scoreboard") and \
                isinstance(r.get("floor"), int):
            key = (r.get("i"), r.get("j"))
            need[key] = max(need.get(key, r["floor"]), r["floor"])
    kern = f"{audit['kernel']}: " if audit.get("kernel") else ""
    for rec in recs:
        try:
            rule = str(rec.get("rule"))
            i, j = int(rec["i"]), int(rec["j"])
            if rule == "raw_or_dep" and (i, j) in need and \
                    need[(i, j)] >= int(rec.get("floor") or 0):
                continue      # the twin of a named record on the same pair
            i, j = dependency_rows(rule, i, j, rec.get("walk_rule"), rec.get("note"))
            reg = f" {rec['reg']}" if rec.get("reg") else ""
            if i < 0 and j < 0:
                continue
            where = f"row {max(i, j) + 1}" if i < 0 or j < 0 else f"rows {i + 1} -> {j + 1}"
            line = f"{kern}{rule.upper()}{reg} {where}"
            if rec.get("floor") is not None and rec.get("achieved") is not None:
                line += (f": needs {int(rec['floor'])} cycles, has "
                         f"{int(rec['achieved'])}")
        except (KeyError, TypeError, ValueError):
            continue
        if line not in out:
            out.append(line)
    if recs and not out:
        out.append(f"{kern}{len(recs)} record(s) the audit could not name")
    return out
