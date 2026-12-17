"""The run outcome: one server-side reading of a /api/sassrun reply.

A raw reply can say ``identical: true`` over zero elements (capture off) or
``verdict.pass: true`` over an evaluated map that judged nothing; an agent
reading it raw could keep a wrong kernel. So the rule lives here, the reply
carries ``outcome``, and the UI renders it.

``outcome`` = ``{state, n, differ, worst, sampled, note?}``. Only ``pass`` and
``identical`` are good states. A comparison (a compare run, or a pair under
``outputs: "same"``) also carries ``word`` and ``tolerance``, which every page
prints instead of wording the result itself (:func:`compare_word`,
:func:`tolerance_in_force`), so no two views can disagree about one result.

* compare runs: ``pass``/``fail`` (the acceptance verdict); ``unverified`` (the
  only failure is past a buffer's compared window, with nothing beyond
  tolerance there); ``unknown`` (a pass that judged nothing); ``differ``,
  ``identical`` (every compared verdict known), ``incomplete`` or ``none``
  without a verdict.
* single runs: ``pass``/``fail`` from expected outputs, ``unknown`` (one not
  compared, or an unknown verdict), ``ran`` (no expected outputs: no claim).
* pairs (bench_pair, ``mode: "pair"``): each side judged as a single run of it,
  b's outputs against a's under ``outputs: "same"``, and the worst part decides
  (:func:`pair_outcome`); each side's own reading is :func:`side_outcome`.
* both: a known expected fail (compare: the patched side's) is ``fail`` whatever
  the pair or ``same_as`` says, an unknown one is never good, and a failed
  benchmark verify on the executed side (or a failed patched timed copy) is
  ``unverified``; ``error`` means dispatched and failed.
* a run that asked for the determinism check (``repeat``) is ``fail`` when a later run's bytes
  differed from its first run's (:func:`_repeat_held`); a stable one keeps its state.

``n`` counts the covered buffers, ``differ`` the non-identical ones, ``worst``
the first failing ``{name, abs}``, ``sampled`` the buffers judged on a read-back
window (a sample's claim). A compare's note says how many elements its verdict
covers: every element where the GPU server compared the whole buffer
(``judged_elements``), else only the read-back window and why no more. Pure;
tests/test_run_outcome.py holds it to the JS rule it replaced.
"""
from __future__ import annotations

import math
from typing import Optional

from ..launch.base import RUN_DEFAULT_TOL

GOOD_STATES = ("pass", "identical")

# The words a person reads for a comparison. "identical" is a claim about every bit of every judged buffer, so
# only compare_word and diff_reading may say it. "passed" is a pass whose record cannot say which of the good words
# holds: a record from before the record kept the word, or a pair that judged each side alone.
WORD_IDENTICAL = "identical"
WORD_SAMPLE = "identical in a sample"
WORD_WITHIN = "within tolerance"
WORD_PASSED = "passed"
WORD_DIFFERENT = "different"
WORD_FAILED = "failed"
_PASS_WORDS = (WORD_IDENTICAL, WORD_SAMPLE, WORD_WITHIN)
_FAIL_WORDS = (WORD_DIFFERENT, WORD_FAILED)
_TOLERANCE_TEXT_MAX = 300


def compare_word(state: str, n: int = 0, same: int = 0, differ: int = 0, sampled: int = 0) -> str:
    """The word for a comparison in ``state`` over ``n`` judged buffers, of which ``same`` are known identical and
    ``differ`` known different. A changed output never reads as equal: "identical" needs every judged buffer known
    identical, and a pass short of that is "within tolerance". A state that makes no claim is its own word."""
    if state in GOOD_STATES:
        if n and same == n:
            return WORD_SAMPLE if sampled else WORD_IDENTICAL
        return WORD_WITHIN if n else WORD_PASSED
    if state == "differ" or (state == "fail" and differ):
        return WORD_DIFFERENT
    return WORD_FAILED if state == "fail" else state


def row_word(passed: bool, stored) -> str:
    """The word for a stored compare whose verdict is ``passed``, which the verdict gate may have turned against what
    was stored (an expected-output failure). A record without a word says only that it passed or failed."""
    if passed:
        return stored if stored in _PASS_WORDS else WORD_PASSED
    return stored if stored in _FAIL_WORDS else WORD_FAILED


def tolerance_words(atol, rtol, source: Optional[str] = None) -> dict:
    """One tolerance as the reply's block: its numbers, where they came from, and the text a page prints."""
    said = {"plan": " (the plan's)", "default": " (the default)"}.get(source, "")
    return {"atol": atol, "rtol": rtol, **({"source": source} if source else {}),
            "text": f"atol {atol:g}, rtol {rtol:g}{said}"}


def _predicate_text(predicate) -> str:
    tol = predicate.get("tolerance") if isinstance(predicate, dict) else None
    tol = tol if isinstance(tol, dict) else {}
    flat = [f"{k} {v:g}" for k, v in tol.items() if _num(v) is not None]
    each = tol.get("per_output")
    return ("the pinned predicate" + (f": {', '.join(flat)}" if flat else "")
            + (f"; its own limit for {', '.join(map(str, each))}" if isinstance(each, dict) and each else
               ""))[:_TOLERANCE_TEXT_MAX]


def tolerance_in_force(rows: list, predicate=None) -> Optional[dict]:
    """What judged these compare ``rows``: a pinned predicate wins outright (acceptance.py), else each row's atol and
    rtol. A plan that names no tolerance resolves to the run's default, so the numbers say which it was. One block
    when every buffer has one tolerance, else named by buffer; None when a row does not say (never a guess)."""
    if predicate:
        return {"source": "predicate", "text": _predicate_text(predicate)}
    ones = {}
    for x in rows:
        atol, rtol = _num(x.get("atol")), _num(x.get("rtol"))
        if atol is None or rtol is None:
            return None
        source = "default" if atol == rtol == RUN_DEFAULT_TOL else "plan"
        ones.setdefault((atol, rtol, source), []).append(str(x.get("name")))
    if not ones:
        return None
    if len(ones) == 1:
        (atol, rtol, source), = ones
        return tolerance_words(atol, rtol, source)
    text = "; ".join(f"{', '.join(names)}: {tolerance_words(*key)['text']}" for key, names in ones.items())
    return {"source": "per buffer", "text": text[:_TOLERANCE_TEXT_MAX]}


def diff_reading(res: dict) -> dict:
    """``word`` and ``tolerance`` for an h5x.diff_arrays result, in the words a compare gets. What a file stores of a
    buffer is the diff's whole evidence, so a stored prefix (``partial``) is only ever a sample. Zero elements are
    not compared at all, so they are neither a pass nor a difference."""
    state = ("pass" if res.get("allclose") else "fail") if res.get("n") else "not compared"
    return {"word": compare_word(state, 1 if res.get("n") else 0, 1 if res.get("identical") else 0,
                                 0 if state == "pass" else 1, 1 if res.get("partial") else 0),
            "tolerance": tolerance_words(res.get("atol"), res.get("rtol"))}


def _num(v) -> Optional[float]:
    return v if isinstance(v, (int, float)) and not isinstance(v, bool) else None


def _read_back_of(row: dict, output: dict):
    """Elements a compare row covered: every one the GPU server compared, else its read_back,
    else the output's, else its values' length."""
    if row.get("whole_by"):
        v = _num(row.get("judged_elements"))
        if v is not None:
            return v
    for src in (row, output):
        v = _num(src.get("read_back"))
        if v is not None:
            return v
    vals = output.get("values")
    return len(vals) if isinstance(vals, list) else None


def _abs_of(x: dict):
    for k in ("max_abs_diff", "max_abs"):
        if x.get(k) is not None:
            return x[k]
    w = x.get("worst")
    return w.get("abs") if isinstance(w, dict) else None


def _expected_state(ev) -> Optional[str]:
    """``pass``/``fail``/``unknown`` for one expected verdict, ``unverified`` for one judged on
    only the first values of its buffer with none wrong, None without one."""
    if not isinstance(ev, dict):
        return None
    keys = ("pass", "ok", "allclose")
    if any(ev.get(k) is False for k in keys):
        return "fail"
    if ev.get("unverified_beyond_window"):
        return "unverified"
    # a pass over zero elements compared nothing
    if any(ev.get(k) is True for k in keys) and ev.get("numel") != 0:
        return "pass"
    return "unknown"


def _judged(verdict: dict):
    """Judged entries of the evaluated map, or None without a map (an older serve, taken at its word)."""
    ev = verdict.get("evaluated")
    if not isinstance(ev, dict):
        return None
    return [e for e in ev.values() if e and not (isinstance(e, dict) and e.get("skipped"))]


# compare-row flags: compared on a window, the rest never value-compared
UNCOVERED = ("tail_unverified", "differs_beyond_window", "unverified_beyond_window")


# acceptance's words for a window-gap reason
_GAP_WORDS = ("never value-compared", "no whole-buffer digest vouches")


def _coverage_gap(outs: list, reasons: list, selected: bool = False) -> Optional[str]:
    """The note when a failed compare's only failure is past a buffer's compared
    window (nothing beyond tolerance there), else None: ``unverified``, neither
    a pass nor a shown difference. Where a side kept only the selected elements
    (``selected``), it names readback_storage "full", whose whole-buffer digests
    can decide the rest."""
    bad = [x for x in outs if x.get("within_tol") is False
           or (x.get("identical") is False and x.get("within_tol") is not True)]
    if not bad or not reasons:
        return None
    for x in bad:
        if not any(x.get(k) for k in UNCOVERED) or x.get("n_bad") not in (0, None):
            return None
    names = {str(x.get("name")) for x in bad}
    # every reason must be acceptance's window-gap words about those rows; a
    # pinned check failing on the same buffer stays a fail
    if not all(any(str(r).startswith(n + ":") for n in names)
               and any(w in str(r) for w in _GAP_WORDS) for r in reasons):
        return None
    x = bad[0]
    rb, cnt = _num(x.get("read_back")), _num(x.get("count"))
    of = (f"{int(rb):,} of {int(cnt):,}" if rb is not None and cnt is not None
          else "a window of the")
    why = x.get("whole_unavailable")
    note = (f"no element of {x.get('name')} compared; it is unverified" if rb == 0
            else f"only {of} elements of {x.get('name')} compared; the rest is unverified")
    if why:
        note += f" because {why}"
    # the fix is never cut: a long output name or reason gives way to it
    fix = '; readback_storage "full" lets whole-buffer digests decide it' if selected else ""
    return note[:200 - len(fix)] + fix


def _elements_note(outs: list, state: str) -> Optional[str]:
    """How many elements a compare's verdict covers, in the words the Overview shows: on a fail
    the first failing buffer's misses out of its elements, on a pass every judged element, and
    where a buffer was judged on its read-back window only, that and why."""
    if state == "fail":
        for x in outs:
            if x.get("whole_by") and x.get("within_tol") is False and _num(x.get("n_bad")):
                return (f"{int(x['n_bad']):,} of {int(x['judged_elements']):,} elements of "
                        f"{x.get('name')} beyond tolerance")
        return None
    if state not in GOOD_STATES:
        return None
    covered = []
    for x in outs:
        if x.get("whole_by") and _num(x.get("judged_elements")) is not None:
            covered.append(int(x["judged_elements"]))
        elif x.get("compared") == "full" and _num(x.get("read_back")) is not None:
            covered.append(int(x["read_back"]))
        elif (x.get("compared") == "digest+window" and x.get("identical") is True
              and _num(x.get("count")) is not None):
            covered.append(int(x["count"]))          # equal bytes, by the whole-buffer digests
        else:
            rb, cnt = _num(x.get("read_back")), _num(x.get("count"))
            if rb is None or cnt is None:
                return None
            why = x.get("whole_unavailable")
            return (f"sample: only {int(rb):,} of {int(cnt):,} elements of {x.get('name')} "
                    "compared" + (f", because {why}" if why else ""))[:200]
    if not covered:
        return None
    n = sum(covered)
    names = f"of {outs[0].get('name')}" if len(outs) == 1 else f"in {len(outs)} buffers"
    return f"all {n:,} elements {names} compared"


def _judged_output(row: dict, reply: dict) -> bool:
    """Whether the outcome counts this row: an output role, or a written buffer
    the verdict judged anyway (acceptance.judged_as_output)."""
    if row.get("role") != "input":
        return True
    ev = (reply.get("verdict") or {}).get("evaluated") \
        if isinstance(reply.get("verdict"), dict) else None
    e = ev.get(row.get("name")) if isinstance(ev, dict) else None
    return isinstance(e, dict) and e.get("role") == "output"


def _unjudged(row: dict, reply: dict) -> bool:
    """Whether the verdict left this row unjudged: ``not_judged`` unless the
    evaluated map judged it anyway; without an entry the mark decides."""
    if not row.get("not_judged"):
        return False
    ev = (reply.get("verdict") or {}).get("evaluated") \
        if isinstance(reply.get("verdict"), dict) else None
    e = ev.get(row.get("name")) if isinstance(ev, dict) else None
    return not isinstance(e, dict) or e.get("role") == "not_judged"


def _input_checks_note(o: dict, checks: dict) -> None:
    """The note for a compare's input sets (serve/run/input_checks.py), count and verdict first:
    a failure on a further set fails the run; one on the compare's own inputs keeps its note."""
    extra = []
    if checks.get("off"):
        extra = ["input checks off: " + str(checks["off"])]
    sets = checks.get("sets")
    if isinstance(sets, list) and sets:
        n, failed = len(sets), [str(x) for x in checks.get("failed") or []]
        unchecked = checks.get("unchecked") or []
        extra = [str(x) for x in checks.get("notes") or []]
        why = next((r.get("reasons") or ["?"] for r in sets
                    if isinstance(r, dict) and r.get("pass") is None), ["?"])[0]
        labels = ", ".join(map(str, unchecked))
        # what a reader must see leads: the Overview cuts a long note at its end, after about 20 characters in a
        # narrow pane, so a pass leads with the sets not checked, else with a check that did not run
        if any(f != "your inputs" for f in failed):
            o["state"] = "fail"
            o["note"] = f"{len(failed)} of {n} input sets fail: " + ", ".join(failed)
            if unchecked:
                extra.insert(0, f"{len(unchecked)} not checked ({labels}): {why}")
        elif not failed and o["state"] == "pass":
            o["note"] = ("; ".join([f"{len(unchecked)} not checked ({labels}), {n - len(unchecked)} of {n} "
                                    f"input sets pass: {why}"] + extra) if unchecked
                         else "; ".join(extra + [f"all {n} input sets pass, every element compared on each"]))
            extra = []
        elif unchecked:
            extra.insert(0, f"{len(unchecked)} of {n} input sets not checked: {why}")
    if extra:
        o["note"] = "; ".join(([o["note"]] if o.get("note") else []) + extra)


def _name_the_one_set(o: Optional[dict], reply: dict) -> Optional[dict]:
    """A run on one chosen input set says so first: its verdict covers that set alone."""
    chosen = reply.get("input_set") if isinstance(reply, dict) else None
    if o is not None and isinstance(chosen, dict) and chosen.get("only"):
        o["note"] = "; ".join(filter(None, (f"{chosen.get('label')} only", o.get("note"))))
    return o


def _further_sets_differ(checks, predicate) -> bool:
    """Whether an input set the run also checked (serve/run/input_checks.py) changed a judged output, which under a
    pin includes every buffer the kernel writes (acceptance.judged_as_output)."""
    sets = checks.get("sets") if isinstance(checks, dict) else None
    return isinstance(sets, list) and any(
        x.get("identical") is False and (predicate or x.get("role") != "input") and not x.get("probe")
        and (predicate or not x.get("not_judged"))
        for rec in sets if isinstance(rec, dict)
        for x in rec.get("compare") or () if isinstance(x, dict))


def outcome(reply: dict) -> Optional[dict]:
    """The outcome of one sassrun reply, or None when nothing ran."""
    return _name_the_one_set(_repeat_held(_outcome(reply), reply), reply)


def repeat_words(rep: dict) -> str:
    """A failed determinism check in words: which buffers (and module globals) differed from the
    first run, in how many words over how many of the later runs."""
    later = max(int(rep.get("runs") or 2) - 1, 1)
    moved = [*(rep.get("unstable") or {}).items(),
             *((f"global {g}", v) for g, v in (rep.get("unstable_globals") or {}).items())]
    parts = [f"{name} in {v.get('words')} words over {v.get('runs')} of {later} later runs"
             for name, v in moved if isinstance(v, dict)]
    return "not deterministic: " + ("; ".join(parts) or "a later run differed from the first")


def _repeat_held(o: Optional[dict], reply: dict) -> Optional[dict]:
    """A run that asked for the determinism check (``repeat``) fails when a later run's bytes
    differ from its first run's, whatever its outputs' own verdict; a stable one keeps its state,
    because the same bits every time says nothing about whether they are right."""
    rep = reply.get("repeat") if isinstance(reply, dict) else None
    if o is None or not isinstance(rep, dict) or rep.get("stable") is not False \
            or o["state"] == "error":
        return o
    words = repeat_words(rep)
    # the determinism words first, so a long note of the outputs' own cannot cut them off
    o["note"] = (f"{words}; {o['note']}" if o.get("note") else words)[:120]
    if o["state"] != "fail" and "word" in o:
        # compare_word's rule for a fail: "different" when a judged buffer differs
        o["word"] = WORD_DIFFERENT if o.get("differ") else WORD_FAILED
    o["state"] = "fail"
    if not o.get("worst"):
        name = next(iter(rep.get("unstable") or {}), None)
        if name is not None:
            o["worst"] = {"name": name, "abs": None}
    o.pop("worst_passing", None)
    return o


def _outcome(reply: dict) -> Optional[dict]:
    if not isinstance(reply, dict):
        return None
    if reply.get("ok") is not True:
        if reply.get("runner") is None:
            return None
        o = {"state": "error", "n": 0, "differ": 0, "worst": None, "sampled": 0}
        why = reply.get("code") or reply.get("stage")
        if why:
            o["note"] = str(why)[:80]
        return o
    if reply.get("mode") == "pair":
        return pair_outcome(reply)
    compare = reply.get("mode") == "compare" or (
        isinstance(reply.get("original"), dict) and isinstance(reply.get("patched"), dict))
    if not compare and "outputs" not in reply:
        return None
    o = {"state": "ran", "n": 0, "differ": 0, "worst": None, "sampled": 0}
    if compare:
        by1 = {x.get("param"): x for x in ((reply.get("patched") or {}).get("outputs") or [])
               if isinstance(x, dict)}
        rows = ((reply.get("run") or {}).get("compare")) or []
        # read_back 0 (capture off) compares nothing, unless the row says it is unverified (a
        # compare: "summary" buffer the GPU server could not judge); a plan probe changes every
        # launch; an unjudged buffer is neither difference nor match
        unjudged = [str(x.get("name")) for x in rows
                    if isinstance(x, dict) and _unjudged(x, reply)]
        outs = [x for x in rows if isinstance(x, dict) and _judged_output(x, reply)
                and not x.get("probe") and not _unjudged(x, reply)
                and (_read_back_of(x, by1.get(x.get("param")) or {}) != 0
                     or x.get("unverified_beyond_window"))]
        differ = [x for x in outs if x.get("identical") is False]
        same = [x for x in outs if x.get("identical") is True]

        def sampled(x):
            if x.get("compared") is not None:
                return x["compared"] == "window"
            p = by1.get(x.get("param")) or {}
            n = _read_back_of(x, p)
            cnt = _num(p.get("count"))
            return cnt is not None and n is not None and n < cnt

        o["n"], o["differ"] = len(outs), len(differ)
        o["sampled"] = sum(1 for x in outs if sampled(x))
        if differ:
            o["worst"] = {"name": differ[0].get("name"), "abs": _abs_of(differ[0])}
        v = reply.get("verdict")
        if isinstance(v, dict) and isinstance(v.get("pass"), bool):
            judged = _judged(v)
            if not v["pass"]:
                o["state"] = "fail"
                reasons = v.get("reasons") or []
                if not o["worst"] and reasons:
                    o["note"] = str(reasons[0])[:80]
                gap = _coverage_gap(outs, reasons, _selected(reply))
                if gap is not None:
                    o["state"], o["note"] = "unverified", gap
            else:
                o["state"] = "unknown" if judged is not None and not judged else "pass"
        elif differ:
            o["state"] = "differ"
        elif same and len(same) == len(outs):
            # identical only when every compared verdict is known
            o["state"] = "identical"
            if o["sampled"]:
                o["note"] = "read-back sample"
        else:
            o["state"] = "incomplete" if outs else "none"
        # expected outputs of the patched side: a pair agreeing on the same
        # wrong bytes fails here; an uncompared one makes the state unknown
        side = reply.get("patched") if isinstance(reply.get("patched"), dict) else {}
        evs, top = _expected_of(side)
        if not evs and top is None:
            evs, top = [], _expected_top(reply.get("expected_verdict"))
        if evs or top is not None:
            e = _expected_outcome({"state": "ran", "differ": 0, "worst": None}, evs, top)
            if e["state"] == "fail" and o["state"] != "fail":
                o["state"] = "fail"
                o["worst"] = o["worst"] or e["worst"]
                o["note"] = "fails the expected outputs"
            elif e["state"] in ("unknown", "unverified") and o["state"] in GOOD_STATES:
                o["state"], o["note"] = e["state"], e.get("note") or "expected not compared"
        if isinstance(reply.get("reference"), dict):
            _reference_expected(o, reply.get("original"))
        if unjudged and not o.get("note"):
            o["note"] = ("not judged: " + ", ".join(unjudged))[:80]
        if o["state"] in ("pass", "fail") and not o.get("note"):
            note = _elements_note(outs, o["state"])
            if note:
                o["note"] = note
        checks = v.get("input_checks") if isinstance(v, dict) else None
        if isinstance(checks, dict):
            _input_checks_note(o, checks)
        o = _bench_held(o, reply)
        sets = checks.get("sets") if isinstance(checks, dict) else None
        pred = v.get("predicate") if isinstance(v, dict) else None
        against = "ref" if isinstance(reply.get("reference"), dict) else "original"
        _worst_passing(o, [(x, against, None) for x in outs]
                       + _expected_rows(evs)
                       # each further input set's rows, read as _further_sets_differ reads them
                       + [(x, against, rec.get("label"))
                          for rec in (sets if isinstance(sets, list) else ()) if isinstance(rec, dict)
                          for x in rec.get("compare") or () if isinstance(x, dict)
                          and (pred or x.get("role") != "input") and not x.get("probe")
                          and (pred or not x.get("not_judged"))])
        # a difference on a further input set is a difference too, though the compare's own inputs agree
        all_same = len(same) if not _further_sets_differ(
            checks, v.get("predicate") if isinstance(v, dict) else None) else 0
        o["word"] = compare_word(o["state"], len(outs), all_same, len(differ), o["sampled"])
        t = tolerance_in_force(outs, v.get("predicate") if isinstance(v, dict) else None)
        if t is not None:
            o["tolerance"] = t
        return o
    outs = [x for x in (reply.get("outputs") or []) if isinstance(x, dict)]
    o["n"] = sum(1 for x in outs if x.get("read_back") != 0 or (x.get("values") or []))
    # the worker compared the full buffer, so the verdict counts whatever was read back
    evs, top = _expected_of(reply)
    if not evs and top is None:
        digs = reply.get("digests")
        # a later same_as needs some output's whole-buffer digest (run_digests.check_request)
        hashed = (any(isinstance(d, str) and d for d in digs.values())
                  if isinstance(digs, dict) and digs else not _selected(reply))
        # a run that kept some digests and not others: a later same_as names the outputs it kept, or the
        # null ones leave it "incomplete" after its GPU time
        only = bool(isinstance(digs, dict) and any(d is None for d in digs.values()))
        return _bench_held(_same_as(o, reply.get("same_as"), reply.get("run_id"), hashed=hashed,
                                    selected=_selected(reply), only=only), reply)
    # expected first: same_as can turn it into a fail, never an unknown into a pass
    _o = _expected_outcome(o, evs, top)
    sa = reply.get("same_as")
    if isinstance(sa, dict) and sa.get("state") == "differ" and _o["state"] != "fail":
        # within tolerance but different from the run the caller named: asked for, so it decides
        _o = _same_as(_o, sa, None)
    elif isinstance(sa, dict):
        _o.setdefault("note", f"same_as: {sa.get('state')}")
    return _worst_passing(_bench_held(_o, reply), _expected_rows(evs))


def _expected_rows(evs: list) -> list:
    return [(dict(x["expected_verdict"], name=x.get("name")), "expected", None) for x, st in evs if st == "pass"]


# the strings json_indent.json_sanitize leaves where a reply's rows held a non-finite float
_NON_FINITE = {"NaN": math.nan, "Infinity": math.inf, "-Infinity": -math.inf}


def _is_int(v) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _diff_rank(row: dict):
    """A row's difference as a sort key, NaN above everything, or None. The exact integer difference
    wins where the row has one, since the verdict judges it and the float rounds it past 2**53."""
    exact = row.get("max_abs_diff_int")
    if _is_int(exact):
        return (False, exact)
    a = _abs_of(row)
    a = _num(_NON_FINITE.get(a, a) if isinstance(a, str) else a)
    return None if a is None else (math.isnan(a), 0.0 if math.isnan(a) else a)


def _worst_passing(o: dict, rows: list) -> dict:
    """A pass's largest difference over the ``(row, against, set label)`` rows it judged, as
    ``worst_passing``, since a pass within tolerance has no failing ``worst`` and its margin is the next
    question. A NaN ranks worst and the first of equal rows wins, so the row order never hides one."""
    if o["state"] != "pass":
        return o
    best = None
    for row, against, label in rows:
        rank = _diff_rank(row)
        if rank is not None and (best is None or rank > best[0]):
            best = (rank, row, against, label)
    if best is not None:
        _rank, row, against, label = best
        exact = row.get("max_abs_diff_int")
        rel = next((row[k] for k in ("max_rel_diff", "max_rel") if row.get(k) is not None), None)
        zref = row.get("zero_ref_diffs")
        if _is_int(zref) and zref > 0:
            # differences at a zero reference have no share: max_rel covers the rest, and none is not 0
            rel = rel or None
        o["worst_passing"] = {"name": row.get("name"), "abs": exact if _is_int(exact) else _abs_of(row),
                              "rel": rel, **({"zero_ref_diffs": zref} if _is_int(zref) and zref > 0 else {}),
                              "against": against, **({"set": label} if label else {}), "ranked_by": "abs"}
    return o


def _reference_expected(o: dict, ref) -> None:
    """A pinned reference is held to today's [expected] too, as a pair holds it, because a
    current build that matches a wrong reference proves nothing. A compare against the
    kernel's own original is not, since a patch may be the fix for the expected outputs."""
    evs, top = _expected_of(ref) if isinstance(ref, dict) else ([], None)
    if not evs and top is None:
        return
    e = _expected_outcome({"state": "ran", "differ": 0, "worst": None}, evs, top)
    if e["state"] == "fail" and o["state"] != "fail":
        o["state"], o["note"] = "fail", "the reference fails the expected outputs"
        o["worst"] = o["worst"] or e["worst"]
    elif e["state"] in ("unknown", "unverified") and o["state"] in GOOD_STATES:
        o["state"], o["note"] = e["state"], "the reference: " + (e.get("note") or "expected not compared")


def _expected_top(ev) -> Optional[str]:
    """A side's top-level ``expected_verdict`` state: ``pass: false`` fails,
    ``pass: null`` or any ``not_compared`` output is unknown; None without one."""
    if not isinstance(ev, dict):
        return None
    if ev.get("pass") is False:
        return "fail"
    if ev.get("unverified") and not ev.get("not_compared") and ev.get("pass") is None:
        return "unverified"
    if ev.get("not_compared") or ev.get("pass") is not True:
        return "unknown"
    return "pass"


def _expected_of(holder: dict):
    """``(per-output [(output, state)], top-level state)`` of one side."""
    outs = [x for x in (holder.get("outputs") or []) if isinstance(x, dict)]
    evs = [(x, _expected_state(x.get("expected_verdict"))) for x in outs]
    return [(x, s) for x, s in evs if s], _expected_top(holder.get("expected_verdict"))


def _expected_outcome(o: dict, evs: list, top: Optional[str] = None) -> dict:
    """Any known fail fails; any uncompared output or unknown verdict is unknown; one judged on
    only the first values of its buffer is unverified."""
    bad = [x for x, s in evs if s == "fail"]
    unknown = [x for x, s in evs if s == "unknown"]
    part = [x for x, s in evs if s == "unverified"]
    if bad:
        o["state"] = "fail"
        o["differ"] = len(bad)
        o["worst"] = {"name": bad[0].get("name"), "abs": _abs_of(bad[0]["expected_verdict"])}
    elif top == "fail":
        o["state"] = "fail"
        o["note"] = "the expected verdict failed"
    elif unknown or top == "unknown":
        o["state"] = "unknown"
        o["note"] = (f"{len(unknown)} not compared" if unknown
                     else "the expected verdict is unknown")
    elif part or top == "unverified":
        o["state"] = "unverified"
        ev = part[0]["expected_verdict"] if part else {}
        n, cnt = _num(ev.get("numel")), _num(ev.get("count"))
        o["note"] = (f"only {int(n):,} of {int(cnt):,} elements of {part[0].get('name')} compared; "
                     "the rest is unverified" if n is not None and cnt is not None
                     else "only part of a buffer was compared; the rest is unverified")
    else:
        o["state"] = "pass"
    return o


# states a withheld benchmark takes away: the check launch did not reproduce the outputs
_HELD_FROM = ("pass", "identical", "ran")


def _verify_failed(b) -> bool:
    return isinstance(b, dict) and ("withheld" in b
                                    or (b.get("verify") or {}).get("ok") is False)


def _executed_side_held(reply: dict) -> Optional[str]:
    """Why the executed side's benchmark does not vouch for its outputs, or None:
    its verify failed or was withheld, or a timed copy failed or did not run. A
    compare reads the patched side only; the reference side's failures withhold
    the time (timing_verdict.withhold_times), not the verdict."""
    raw = reply.get("withheld_rounds_raw")
    raw = raw if isinstance(raw, dict) else {}
    if reply.get("mode") != "compare" and not (
            isinstance(reply.get("original"), dict) and isinstance(reply.get("patched"), dict)):
        # a single run: withhold_times keeps the replaced block in raw
        b = raw.get("benchmark") if "benchmark" in raw else reply.get("benchmark")
        return "the benchmark verify failed" if _verify_failed(b) else None
    return _side_held(reply, "patched")


def _side_held(reply: dict, side: str) -> Optional[str]:
    """Why one side of a two-sided reply (a compare's patched side, either side of a
    pair) has a benchmark that does not vouch for its outputs, or None: its own
    verify failed or was withheld, or one of its timed copies failed or did not run."""
    raw = reply.get("withheld_rounds_raw")
    raw = raw if isinstance(raw, dict) else {}
    # the side's block as the worker sent it
    pb = raw[side] if side in raw else (reply.get(side) or {}).get("benchmark")
    if _verify_failed(pb):
        return f"the {side} side's benchmark verify failed"
    br = reply.get("bench_rounds")
    items = list((br or {}).get("items") or ()) if isinstance(br, dict) else []
    benches = {it.get("item"): it.get("benchmark") for it in items if isinstance(it, dict)}
    for it in raw.get("items") or ():
        if isinstance(it, dict) and it.get("benchmark") is not None:
            benches[it.get("item")] = it["benchmark"]
    for it in items:
        if not isinstance(it, dict) or it.get("side") != side:
            continue
        if it.get("ok") is False:
            if it.get("timed_out") is True:
                # a timeout (a structured code, never the worker's words) withholds
                # the copy's time but says nothing against its outputs
                continue
            return (f"round {it.get('round')}'s {side} copy failed: "
                    f"{str(it.get('why') or 'no reason given')[:80]}")
        if it.get("expected_pass") is False:
            return f"round {it.get('round')}'s {side} copy failed its expected outputs"
        if _verify_failed(benches.get(it.get("item"))):
            return f"round {it.get('round')}'s {side} benchmark verify failed"
    return None


def _bench_held(o: dict, reply: dict) -> dict:
    """``unverified`` when :func:`_executed_side_held`; other withheld times leave the outcome."""
    if o["state"] not in _HELD_FROM:
        return o
    why = _executed_side_held(reply)
    if why:
        o["state"], o["note"] = "unverified", f"timing withheld: {why}"[:120]
    return o


# a single run's same_as state -> outcome: the stored run's digests act as expected outputs
_SAME_AS_STATE = {"identical": "pass", "differ": "fail", "incomplete": "unknown"}


def _same_as(o: dict, sa, run_id, hashed: bool = True, selected: bool = False, only=None) -> dict:
    """A single run without expected outputs: ``same_as`` (serve/run_digests.py)
    is its verdict (identical pass, differ fail, incomplete unknown); without
    one it ``ran`` and the note says how to judge a later run, which needs this
    run's whole-buffer digests (``hashed``: some output kept one; ``selected``: its
    storage kept only the selected elements, which "full" would not; ``only``: some
    digests are null, so a later same_as names the outputs it kept)."""
    st = sa.get("state") if isinstance(sa, dict) else None
    if isinstance(sa, dict) and sa.get("auto"):
        # same_as "auto": the last comparable run, never one known to be right, so the state stays "ran"
        # (no claim) and the note says "same as" or "changed", and names the outputs it could not compare
        rid, left = sa.get("run_id"), list(sa.get("not_compared") or [])

        def names(ns):
            return ", ".join(ns[:3]) + (f" and {len(ns) - 3} more" if len(ns) > 3 else "")
        tail = f"; {names(left)} not compared" if left else ""
        o["note"] = ({"identical": f"same outputs as the last run {rid}{tail}; not a check that they are right",
                      "differ": f"outputs changed since the last run {rid}: {names(sa.get('differ') or [])}{tail}",
                      }.get(st) or f"not compared with an earlier run: {sa.get('why') or st}{tail}")[:200]
        return o
    if st in _SAME_AS_STATE:
        o["state"] = _SAME_AS_STATE[st]
        o["differ"] = len(sa.get("differ") or [])
        if sa.get("differ"):
            o["worst"] = {"name": sa["differ"][0], "abs": None}
        o["note"] = f"outputs vs run {sa.get('run_id')}"
    elif isinstance(sa, dict):
        o["note"] = f"same_as not judged: {sa.get('why') or st}"[:80]
    elif isinstance(run_id, str) and hashed and only:
        # no list: a whole-volume input carries a digest too, and a list cut at 200 characters would pass a
        # change in the names it left out
        o["note"] = (f"no expected; a later run's same_as: {run_id} with same_as_outputs naming the outputs "
                     f"whose digests it kept judges it")
    elif isinstance(run_id, str) and hashed:
        o["note"] = f"no expected; a later run's same_as: {run_id} judges it"
    elif isinstance(run_id, str) and selected:
        o["note"] = ("no expected, and no whole-buffer digests for a later same_as: run with "
                     "readback_storage: \"full\" for a baseline")
    elif isinstance(run_id, str):
        o["note"] = ("no expected, and no output kept a whole-buffer digest, so a later "
                     "same_as cannot judge against this run")
    return o


def _selected(reply: dict) -> bool:
    """Whether a run reply's dispatch kept only the selected elements on either side."""
    rs = reply.get("readback_storage")
    return isinstance(rs, dict) and "selected" in (rs.get("used"), rs.get("side0_used"))


def side_outcome(reply: dict, side: str) -> Optional[dict]:
    """One side of a bench_pair reply (``a`` or ``b``) judged as a single run of it is:
    its own expected outputs (``ran`` without any), then ``unverified`` when its
    benchmark or one of its timed copies does not vouch for its outputs."""
    h = reply.get(side) if isinstance(reply.get(side), dict) else None
    if h is None:
        return None
    o = outcome({"ok": True, "runner": reply.get("runner"),
                 "outputs": h.get("outputs") or [], "expected_verdict": h.get("expected_verdict")})
    if o is not None and o["state"] in _HELD_FROM:
        why = _side_held(reply, side)
        if why:
            o["state"], o["note"] = "unverified", f"timing withheld: {why}"[:120]
            o.pop("worst_passing", None)    # a pass's alone
    return o


# the states of a pair's parts, worst first: the pair takes the worst one it has
_PAIR_WORST_FIRST = ("fail", "error", "differ", "unverified", "unknown", "incomplete", "none")


def same_beyond(out_block: dict) -> list:
    """The judged buffers b's outputs differ from a's in under ``outputs: "same"``: out of
    the plan's tolerance, or under a predicate (ref_compare's pinned reference) refused by
    its own judgement of a buffer that does differ. Empty means the comparison found no
    wrong answer, whatever its verdict says about what it could not compare."""
    verdict = out_block.get("verdict") or {}
    refused = ({n for n, e in (verdict.get("evaluated") or {}).items()
                if isinstance(e, dict) and e.get("pass") is False}
               if verdict.get("predicate") else set())
    # a buffer the predicate refused counts whatever its plan role or judgement mark, since
    # the predicate judged it anyway (acceptance.judged_as_output)
    return [r for r in out_block.get("compare") or () if isinstance(r, dict)
            and ((r.get("role") != "input" and not r.get("not_judged")
                  and r.get("within_tol") is False)
                 or (r.get("identical") is False and r.get("name") in refused))]


def pair_outcome(reply: dict) -> dict:
    """A bench_pair reply's outcome (docs/SAME_BOARD_COMPARE.md section 6.2): each side as
    a single run of it (:func:`side_outcome`), and with ``outputs: "same"`` b's outputs
    against a's (``outputs.compare`` and ``outputs.verdict``, judged as a compare is). The
    pair takes its worst part. With ``"each"``, a side with nothing to check makes the
    pair ``ran``; with ``"same"`` the agreement of the two sides is the check."""
    parts = {s: side_outcome(reply, s) or {"state": "none", "n": 0, "differ": 0,
                                           "worst": None, "sampled": 0}
             for s in ("a", "b")}
    out_block = reply.get("outputs") if isinstance(reply.get("outputs"), dict) else {}
    mode = "same" if out_block.get("mode") == "same" else "each"
    if mode == "same":
        parts["same"] = outcome({"ok": True, "runner": reply.get("runner"), "mode": "compare",
                                 "run": {"compare": out_block.get("compare") or []},
                                 "verdict": out_block.get("verdict"), "patched": {}}) or {
            "state": "none", "n": 0, "differ": 0, "worst": None, "sampled": 0}
        # A compare run fails closed on a verdict that compared nothing, or not all of it, but
        # for a pair that found no judged buffer out of tolerance it is no wrong answer: the
        # comparison could not judge, as the pair's gates read it (pair_verdict.py), so the
        # state is unverified and no row fails for it (05-01's rms_pair reads nothing back at
        # its timed shape, and its vouch carries the outputs claim)
        # (under a predicate, ref_compare's pinned reference, the compare rule's fail stands:
        # the pin judges what it judges, and ref_compare carries no vouch)
        if parts["same"].get("state") == "fail" and not same_beyond(out_block) \
                and not (out_block.get("verdict") or {}).get("predicate"):
            reasons = (out_block.get("verdict") or {}).get("reasons") or []
            parts["same"] = dict(parts["same"], state="unverified", word=compare_word("unverified"),
                                 note=("could not judge: " + str(reasons[0]) if reasons
                                       else "could not judge b against a")[:120])
    vouch = reply.get("vouch") if isinstance(reply.get("vouch"), dict) else {}
    # (a vouch that did not run, "not_run", checked nothing and changes nothing)
    failed = [s for s in ("a", "b") if isinstance(vouch.get(s), dict)
              and vouch[s].get("state") in ("fail", "differ", "error")]
    if failed:
        # PAIR_VOUCH: a vouch that failed or faulted is a wrong answer from the cubin that
        # was timed, so the pair's outcome says so (docs/SAME_BOARD_COMPARE.md section 13.5)
        faulted = all(vouch[s]["state"] == "error" for s in failed)
        parts["vouch"] = {"state": "error" if faulted else "fail", "n": 0, "differ": 0,
                          "worst": None, "sampled": 0,
                          "note": f"side {' and '.join(failed)}'s check launch "
                                  + ("faulted" if faulted else "gave a wrong answer")}
    states = [p["state"] for p in parts.values()]
    bad = next((st for st in _PAIR_WORST_FIRST if st in states), None)
    if bad is not None:
        state = bad
        name, deciding = next((k, p) for k, p in parts.items() if p["state"] == bad)
    elif mode == "each" and "ran" in states:
        state = "ran"
        name, deciding = next((k, p) for k, p in parts.items() if p["state"] == "ran")
    else:
        state = parts["same"]["state"] if mode == "same" else "pass"
        name, deciding = (("same", parts["same"]) if mode == "same" else (None, None))
    o = {"state": state, "n": sum(p.get("n") or 0 for p in parts.values()),
         "differ": sum(p.get("differ") or 0 for p in parts.values()),
         "worst": next((p["worst"] for p in parts.values() if p.get("worst")), None),
         "sampled": sum(p.get("sampled") or 0 for p in parts.values()),
         "sides": {s: parts[s]["state"] for s in ("a", "b")}}
    if mode == "same":
        o["same"] = parts["same"]["state"]
        # the comparison's own word while it decides; a side or a check that decided has only the state's
        o["word"] = (parts["same"].get("word") if deciding is parts["same"] and state == parts["same"]["state"]
                     else None) or compare_word(state)
        if parts["same"].get("tolerance"):
            o["tolerance"] = parts["same"]["tolerance"]
    if deciding is not None and deciding.get("note"):
        o["note"] = f"{name}: {deciding['note']}"[:120]
    return o


def attach(reply):
    """``reply`` with ``outcome`` added in place, returned for chaining. Every reply that ran gets
    one, a run that read no buffer back included (it "ran", unless its benchmark did not vouch for
    it), so the page reads the serve's outcome and keeps no rule of its own."""
    o = outcome(reply) if isinstance(reply, dict) else None
    if o is None and isinstance(reply, dict) and reply.get("ok") is True and not reply.get("dry_run") \
            and reply.get("mode") != "pair":
        o = outcome({**reply, "outputs": []})
    if o is not None:
        reply["outcome"] = o
    return reply
