"""POST /api/ref_compare: the current version of a kernel against its reference in one call,
behind the web UI header's "vs ref" strip (webui/refcompare.js) and MCP agents. The reference is
what ``ref`` names; without it, the pin when there is one, else this source's reference (its
``__sass__`` else bodies or ``__ref__`` blocks, serve/ref_blocks_build.py), which is built first
when it is not built.

The outputs and the timing come from one ``bench_pair`` (serve/pair_ops.py,
docs/SAME_BOARD_COMPARE.md section 10, question 2): side a is the reference, run
as a saved state (``version_id``), side b the working build, ``outputs: "same"`` judges
b against a with the reference's acceptance predicate, and each side's own [expected]
is checked as a single run of it would be. ``ref_launch`` is side a's own grid, block
and shared memory, so the reference may launch as it was built to, cluster and all.
Then the hermetic lenses: ``sass_diff`` and the value ``compare``.

A few requests need what only the old one-run compare (``sassrun {ref: "ref", compare:
true}``) does, and take it, saying so in ``perf.path`` and ``perf.path_why``: an
untimed check (``bench: false``), tier-2 evidence (``numscope: true``, or a pinned
predicate whose tolerances need it), a readback pick, a remembered launch, and a pin
that bench_pair cannot run as a side (another target's version, a kernel that takes its
parameters in another order or under another symbol, which the compare binds by name,
or an imported kernel).

Fail-closed per lens: a refused lens carries its refusal, never a guess, and a failed
timing answers alone (a pre-GPU refusal usually refuses the other lenses too). ``text``
is the strip as one line; the stored run (a pair, or a compare) is ``run_id``.
"""
from __future__ import annotations

import json
import time
from typing import Optional, Tuple

from .math_ab import lead_with_math_warning, version_nvcc_flags
from .timing_verdict import own_launches_clause, timer_clause
from .validate import _OpConfig, _ms, _req_name, refuse

# the request keys a run would take; `ref` and `compare` are this op's own
_RUN_PASS = ("grid", "block", "shmem", "dims", "args", "input", "gpu_type",
             "timeout", "cooperative", "stored_launch", "remember", "plan", "shape", "bench",
             "phased_timing",
             "numscope", "readback_elements", "readback_storage", "sol", "ref_launch",
             "input_checks", "expected")
REF_COMPARE_KEYS = frozenset({"name", "function", "sass", "values", "ref", *_RUN_PASS})
# the UI's timing when the caller names none
DEFAULT_BENCH = {"benchtime": 0.3, "warmup": 5}
# the launch keys both sides of the pair take as they are
_SIDE_PASS = ("plan", "shape", "dims", "args", "input", "grid", "block", "shmem",
              "cooperative", "stored_launch")
# what ref_launch may set on the reference's side
_REF_LAUNCH_KEYS = ("grid", "block", "shmem")
# side a's own refusals of a pin that the run compare can still run, because it binds the
# reference's parameters by name and takes any frozen version (serve/look_measure.py)
_RUN_COMPARE_PINS = ("look_signature_differs", "not_this_target", "imported")
# the precheck's answer that sends a pair request to the run compare; never in a reply
_NEEDS_RUN = "ref_needs_run_compare"
PATH_PAIR, PATH_RUN = "bench_pair", "run_compare"
_CALLS = ("FASTER", "SLOWER", "PARITY")
# a verdict's per-output evidence past this many bytes keeps its states, not its checks
_EVIDENCE_MAX = 2500
# a run compare's numscope block past this many bytes keeps its headline and its link
_NUMSCOPE_MAX = 3000


def _refusal(p: dict) -> dict:
    return {k: p.get(k) for k in ("error", "stage", "code", "hint") if p.get(k) is not None}


def _pct(v) -> str:
    return "-" if not isinstance(v, (int, float)) else f"{v:+.1f} %"


def _noise(v) -> str:
    """The noise to two significant figures (one decimal printed 0.017 % as 0.0 %)."""
    if not isinstance(v, (int, float)) or isinstance(v, bool):
        return "-"
    return (f"{float(f'{v:.2g}'):.0f}" if abs(v) >= 10 else f"{v:.2g}") + " %"


def _text(out: dict) -> str:
    bits = []
    o = out.get("outputs") or {}
    if o.get("error"):
        bits.append(f"outputs: {o['error']}")
    else:
        st = o.get("state")
        head = {"pass": "PASS", "fail": "FAIL", "unknown": "not evaluated"}.get(st, st)
        tol = (o.get("tolerance") or {}).get("text")
        bits.append(f"outputs{' (current vs ref)' if o.get('compared') else ''} {head} "
                    f"({o.get('n', 0)} buffer{'' if o.get('n') == 1 else 's'})"
                    + (f", worst buffer: {o['worst']['name']}"
                       + (f" (largest difference {_num_words(o['worst']['abs'])})"
                          if o["worst"].get("abs") is not None else "")
                       if o.get("worst") else "")
                    + (f", {o['sampled']} sampled" if o.get("sampled") else "")
                    # the plan's work space, never a verdict; a side failing its
                    # plan's [expected] (the note names it)
                    + (f", {o['note']}" if o.get("expected") or str(o.get("note") or "")
                       .startswith("not judged:") else "")
                    + (f", {o['word']}" + (f" at {tol}" if tol else "") if o.get("word") else ""))
    p = out.get("perf") or {}
    if p.get("why_code") and p.get("call") not in _CALLS and p.get("expected_failed"):
        # the outputs part already names the failed [expected] check
        bits.append(f"perf {p.get('call') or 'no call'} ({p['why_code']}): the "
                    + " and the ".join({"ref": "reference", "current": "current build"}[k]
                                       for k in p["expected_failed"])
                    + " failed today's [expected], so neither time is a win or a baseline")
    elif p.get("why_code") and p.get("call") not in _CALLS:
        # a pair's gate held the call: its reason, never the two times it holds apart
        bits.append(f"perf {p.get('call') or 'no call'} ({p['why_code']}): "
                    f"{p.get('why') or 'no reason given'}")
    elif p.get("call") and p.get("ref_median_us") is None and p.get("cur_median_us") is None:
        # no time on either side (a withheld ABBA round): the reason, never zeros
        bits.append(f"perf {p['call']}: {p.get('why') or 'no time on either side'}")
    elif p.get("call"):
        # judged on every launch, the means over every launch, which the call is about
        om = (p.get("own_launches") or {}).get("mean_us") if isinstance(p.get("own_launches"), dict) else None
        ru, cu = ((om["a"], om["b"]) if isinstance(om, dict) and all(
            isinstance(om.get(s), (int, float)) for s in "ab")
                  else (p.get("ref_median_us", 0) or 0, p.get("cur_median_us", 0) or 0))
        bits.append(f"perf {p['call']} {_pct(p.get('delta_pct'))} "
                    f"(noise {_noise(p.get('noise_pct'))}; "
                    f"{ru:.2f} -> {cu:.2f} us"
                    + (f"; launches differ: {', '.join(p['launch_differs'])}"
                       if p.get("launch_differs") else "")
                    # D8: a PARITY the tail charge made, which the delta alone contradicts
                    + (f"; faster only without its own slow launches, "
                       f"+{p['tail_charge_us']:.2f} us per launch"
                       if p["call"] == "PARITY" and isinstance(p.get("tail_charge_us"), (int, float))
                       else "")
                    + own_launches_clause(p, ("ref", "current"))
                    # D8: a time the dither could not reach (phased timing, chained launches, a
                    # failed phase guard) resolves only the verdict's step
                    + timer_clause(p)
                    # a pair that fell back to one round says so; four is the rule
                    + (f"; {p['rounds']} ABBA round{'' if p['rounds'] == 1 else 's'}"
                       if p.get("one_round") and isinstance(p.get("rounds"), int) else "")
                    + ")"
                    + (" NOT A WIN: the outputs are not correct" if p.get("discounted") else ""))
    elif p:
        bits.append(f"perf: {p.get('why') or 'not timed'}")
    if p.get("defines_caveat"):
        # the reference and this build were built with different defines, whatever the call
        bits.append("perf caveat: " + str(p["defines_caveat"]))
    su = out.get("split_unproven") if isinstance(out.get("split_unproven"), dict) else {}
    hit = [w for k, w in (("ref", "the reference"), ("cur", "the current build"))
           if k in (su.get("sides") or ())]
    if hit:
        # the timed cubin is not nvcc's compile of the source, whatever the call
        bits.append("perf caveat: " + " and ".join(hit) + " built with verify \"off\" ran "
                    "the unproven line-split rewrite, not nvcc's compile of the source (#2335)")
    po = p.get("pool_overlap") if isinstance(p.get("pool_overlap"), dict) else {}
    hit = [w for k, w in (("ref", "the reference's"), ("cur", "the current build's")) if po.get(k)]
    if hit:
        # a worker of the pool started or exited inside a side's samples, whatever the call
        bits.append("perf caveat: a pool worker started or exited in "
                    + " and ".join(hit) + " samples")
    if out.get("lens_note"):
        bits.append(out["lens_note"])
    s = out.get("sass") or {}
    if s.get("error"):
        bits.append(f"SASS: {s['error']}")
    elif s.get("why"):
        bits.append(f"SASS not compared: {s['why']}")
    elif s.get("same_id"):
        bits.append("SASS = ref (the current version is the reference)")
    elif s:
        bits.append(f"SASS {s.get('state')}: ~{s.get('changed', 0)} +{s.get('added', 0)} "
                    f"-{s.get('removed', 0)} ({s.get('renamed_only', 0)} renamed-only"
                    + (f"; {s['encoding_only']} encoding-only" if s.get("encoding_only") else "")
                    + (f"; {s['only_a']} fn only in ref" if s.get("only_a") else "")
                    + (f"; {s['only_b']} fn only in current" if s.get("only_b") else "")
                    + (f"; {s['skipped']} undiffed" if s.get("skipped") else "") + ")")
    v = out.get("values") or {}
    if v.get("error"):
        bits.append(f"values: {v['error']}")
    elif v:
        bits.append(f"values {v.get('series_diverged', 0)}/{v.get('series_compared', 0)} "
                    "series diverged" if v.get("series_compared") else
                    "values: no cross-side series")
    return " · ".join(bits)


def _bad(msg: str, code: str = "bad_request") -> Tuple[int, dict]:
    return 400, {"ok": False, "stage": "request", "code": code, "error": msg}


def _check_request(body: dict) -> Optional[Tuple[int, dict]]:
    """This op's own keys, before the pin is read or anything runs."""
    for k in ("sass", "values", "expected"):
        if body.get(k) is not None and not isinstance(body[k], bool):
            return _bad(f"'{k}' must be true, false or absent")
    if "ref" in body and body["ref"] is not None and (not isinstance(body["ref"], str) or not body["ref"]):
        return _bad("'ref' must be 'ref', 'stated', a version id (v_…/patch:…), or absent")
    # run's own words: on the pair these keys only choose the path, so they are checked here
    if body.get("numscope") is not None and not isinstance(body["numscope"], bool):
        return _bad("'numscope' must be a boolean (true to compute tier-2 ULP/exactness "
                    "evidence alongside a compare) or absent")
    if body.get("remember") is not None and not isinstance(body["remember"], bool):
        return _bad("'remember' must be a boolean (false runs with the remembered launch but "
                    "does not overwrite it) or absent")
    rl = body.get("ref_launch")
    if rl is not None:
        if not isinstance(rl, dict) or not rl or set(rl) - set(_REF_LAUNCH_KEYS):
            return _bad("'ref_launch' is {grid, block, shmem} (any of them): the reference's "
                        "own launch, while every other launch key is both sides'")
        nulls = sorted(k for k, v in rl.items() if v is None)
        if nulls:
            return _bad(f"ref_launch.{nulls[0]} is null: omit the key to keep the current "
                        "build's value")
    if body.get("sol") is not None:
        from .sol_ops import check_request
        why = check_request(body["sol"])
        if why is not None:
            return _bad(why)
    return None


def _plan_readback(rbe) -> bool:
    """Whether ``readback_elements`` asks for what the plan reads back anyway (the
    launch pane sends ``{inputs: "plan", outputs: "plan"}`` on every press)."""
    # anything else, a malformed one included, is the run compare's, whose run checks it
    return rbe is None or (isinstance(rbe, dict) and set(rbe) <= {"inputs", "outputs"}
                           and all(v == "plan" for v in rbe.values()))


def _run_compare_why(body: dict) -> Optional[str]:
    """Why this request needs the run compare rather than a pair, or None."""
    if body.get("input_checks") is not None:
        return "input_checks needs seed pairs and whole-buffer comparisons in one run dispatch"
    if body.get("bench") is False:
        return "bench: false asks for an untimed check, and a pair is always timed"
    if body.get("numscope") is True:
        return "numscope: true asks for tier-2 evidence, which only the run compare computes"
    if not _plan_readback(body.get("readback_elements")):
        return ("readback_elements picks a readback, and a pair's sides read back what "
                "their plan says")
    if body.get("remember") is True:
        return "remember: true asks for the launch record a run writes, and a pair keeps none"
    if body.get("expected") is False:
        return "expected: false skips the plan's [expected] check, which only sassrun applies"
    return None


def _sets_cannot_run(body: dict, rfail) -> bool:
    """Whether the run compare refused because the launch reads an output back nothing, which only
    the further input sets asked for: a pair times that launch and calls its outputs unchecked. A
    chosen set never falls back, because other inputs are not what was asked."""
    checks = body.get("input_checks")
    return (rfail is not None and isinstance(rfail[1], dict)
            and rfail[1].get("code") == "compare_capture_off"
            and isinstance(checks, dict) and "only" not in checks)


def _pinned(cfg, name: str) -> Tuple[Optional[dict], Optional[str]]:
    """The reference's acceptance predicate and the pin it was authored for (ref_config)."""
    from ..versions import ref_config_of
    if getattr(cfg, "data_dir", None) is None:
        return None, None
    rc = ref_config_of(cfg.data_dir, name)
    rc = rc if isinstance(rc, dict) else {}
    acc = rc.get("acceptance")
    from ..versions import authored_shown
    # in the form the shown pin takes: equal to it exactly while the pin names that very instance
    return (acc if isinstance(acc, dict) else None), authored_shown(
        cfg.data_dir, name, rc.get("authored_for_version_id"))


def _pick_gpu(cfg, body: dict, pin: dict, name: str, out: dict) -> Optional[str]:
    """The GPU as refcompare.js picks it: explicit, else the serve default (None here),
    else the catalog GPU that loads both the reference's arch and the current cubin's."""
    if body.get("gpu_type") is not None:
        return body["gpu_type"]
    if getattr(cfg, "gpu_type", None):
        return None
    from .patches import _find_cubin
    from .run import cubin_arch, gpu_for_arch
    try:
        cur = _find_cubin(cfg, name)
        cur_arch = cubin_arch(cur) if cur else None
    except Exception:
        cur_arch = None
    g = gpu_for_arch(pin.get("arch"), cur_arch)
    if g:
        out["gpu_from"] = "the reference's arch"
    return g


def _evidence(v: dict, bounded: bool = True) -> dict:
    """``outputs.verdict``: the acceptance verdict the strip and its panel render
    (docs/ACCEPTANCE.md), with whether the predicate was authored for this pin; bounded
    for an MCP reply, whole for the web UI's panel."""
    out = {"pass": v["pass"], "tier": v.get("tier"),
           "reasons": [str(r)[:200] for r in (v.get("reasons") or [])][:4]}
    for k in ("predicate", "predicate_stale", "authored_for_version_id"):
        if v.get(k) is not None:
            out[k] = v[k]
    ev = v.get("evaluated")
    if isinstance(ev, dict) and ev:
        if bounded and len(json.dumps(ev, default=str)) > _EVIDENCE_MAX:
            # the states only; the checks stay in the stored run
            ev = {n: {k: e[k] for k in ("role", "read_back", "identical", "pass", "skipped")
                      if k in e} for n, e in ev.items() if isinstance(e, dict)}
            out["evaluated_cut"] = "each output's checks were left out for size"
        out["evaluated"] = ev
    return out


def _bounded(cfg) -> bool:
    """Whether the reply is for an MCP client, whose replies are kept small; the web UI
    reads the whole verdict and numscope block into its acceptance panel."""
    return bool(getattr(cfg, "via_mcp", False))


def _compared(vid: str, name: str, sha) -> dict:
    # b by the bytes that ran: the current alias can name an old version when a snapshot failed
    return {"a": f"ref {vid}",
            "b": f"current {name}" + (f" (cubin {sha[:12]})" if isinstance(sha, str) and sha
                                      else "")}


# ------------------------------------------------------------------ the pair

def _who(side) -> str:
    return {"a": "reference", "b": "current build"}.get(side, "pair")


def _pair_failed(pr: dict) -> dict:
    """A pair that answered ``ok: false``, in the strip's words: its own error, and for a
    side's own launch refusal (``pair_side_refused``, whose side, code and words are
    structured) that side said as the reference or the current build. No other word is
    changed, because the error is the pair's (or a side's export's) own."""
    side = pr.get("side")
    if pr.get("code") == "pair_side_refused" and side in ("a", "b"):
        error = (f"the {_who(side)}'s launch refused ({pr.get('side_code') or 'refused'}): "
                 f"{pr.get('side_error') or pr.get('error') or 'no reason given'}")
    else:
        error = str(pr.get("error") or pr.get("stage") or "no reason given")
    o = _refusal(pr)
    o["error"] = error
    o.setdefault("code", "pair_refused")
    # a pair that ran an "off" cubin and failed still says so
    o.update(_unproven_of(pr.get("split_unproven"), "a", "b"))
    if side in ("a", "b"):
        o["side"] = "ref" if side == "a" else "current"
    if pr.get("side_code"):
        o["side_code"] = pr["side_code"]
    return o


def _default_launch(pr: dict, out: dict) -> None:
    """A side on a launch nobody set, said first as the pair says it, with its structured
    ``default_launch`` (the current build's, else the reference's, naming its side), as a
    run's reply carries it, a failed one included."""
    if pr.get("warning"):
        out["warning"] = pr["warning"]
    dls = dict(pr.get("default_launch") or {})
    for s in ("a", "b"):
        if isinstance((pr.get(s) or {}).get("default_launch"), dict):
            dls[s] = pr[s]["default_launch"]
    for s in ("b", "a"):
        if isinstance(dls.get(s), dict):
            out["default_launch"] = dict(dls[s], side="current" if s == "b" else "ref")
            return


def _pair_body(body: dict, name: str, fn: str, vid: str, gpu_type) -> dict:
    side = {k: body[k] for k in _SIDE_PASS if k in body}
    a = dict(side, function=fn, version_id=vid)
    a.update(body.get("ref_launch") or {})
    pb = {"name": name, "a": a, "b": dict(side, function=fn), "outputs": "same",
          "bench": body.get("bench", dict(DEFAULT_BENCH))}
    if body.get("phased_timing") is not None:
        # the Timing tab's choice, resolved by the pair as a run resolves it
        pb["phased_timing"] = body["phased_timing"]
    if gpu_type is not None:
        pb["gpu_type"] = gpu_type
    if body.get("timeout") is not None:
        pb["timeout"] = body["timeout"]
    return pb


def _num_words(v) -> str:
    return f"{v:.3g}" if isinstance(v, (int, float)) and not isinstance(v, bool) else str(v)


def _expected_failed(pr: dict, s: str) -> Optional[dict]:
    """Side ``s`` failing its plan's ``[expected]`` in the pair, read off its own
    ``expected_verdict`` (the worker's or the host's check, as a single run reads it) ->
    ``{buffers: [...], words}`` naming each failing buffer, how many of its elements are
    out, the tolerance and the worst error, or None when the side passed or has no
    ``[expected]``. Nothing is inferred: a fact the verdict lacks is left out."""
    side = pr.get(s) or {}
    ev = side.get("expected_verdict")
    if not isinstance(ev, dict) or ev.get("pass") is not False:
        return None
    counts = {str(m.get("name")): m.get("read_back", m.get("count"))
              for m in side.get("params") or () if isinstance(m, dict)}
    bufs, said = [], []
    for bn, o in (ev.get("outputs") or {}).items():
        if not isinstance(o, dict) or o.get("pass") is not False:
            continue
        of = o.get("numel") if isinstance(o.get("numel"), int) else counts.get(bn)
        first = next((d for d in o.get("first_diffs") or () if isinstance(d, dict)), None)
        b = {"buffer": bn, "bad": o.get("n_bad"), "of": of,
             "tolerance": ("exact" if o.get("exact") else
                           {"atol": o.get("atol"), "rtol": o.get("rtol")}),
             **({"max_abs": o["max_abs"]} if o.get("max_abs") is not None else {}),
             **({"first": {k: first.get(k) for k in ("idx", "ref", "out", "abs")}}
                if first else {})}
        bufs.append(b)
        tol = ("an exact match" if o.get("exact") else
               f"atol {_num_words(o.get('atol'))}, rtol {_num_words(o.get('rtol'))}")
        n = (f"{o['n_bad']}" if isinstance(o.get("n_bad"), int) else "some")
        n += f" of {of}" if isinstance(of, int) else ""
        worst = (f"worst abs error {_num_words(o['max_abs'])}" if o.get("max_abs") is not None
                 else (f"first bad element {first.get('idx')}: want "
                       f"{_num_words(first.get('ref'))}, got {_num_words(first.get('out'))}, "
                       f"abs error {_num_words(first.get('abs'))}" if first else
                       "no error size given"))
        said.append(f"{bn}: {n} element(s) beyond {tol} ({worst})")
    if not bufs:
        return None
    who = ("the reference (side a, the pinned version)" if s in ("a", "original")
           else "the current build (side b)")
    return {"buffers": bufs,
            "words": f"{who} fails today's plan [expected] ({'; '.join(said)})"}


def _pair_outputs(pr: dict, vid: str, name: str, authored_for, bounded: bool = True) -> dict:
    """``outputs`` from a pair: b against a (the "same" comparison), with each side's own
    check, in the shape the run compare's outcome has."""
    from . import run_outcome
    po = pr.get("outputs") or {}
    same = run_outcome.outcome({"ok": True, "runner": pr.get("runner"), "mode": "compare",
                                "run": {"compare": po.get("compare") or []},
                                "verdict": po.get("verdict"), "patched": {}}) or {}
    whole = pr.get("outcome") or {}
    oc = {"state": whole.get("state"), "n": same.get("n", 0), "differ": same.get("differ", 0),
          "worst": same.get("worst") or whole.get("worst"), "sampled": same.get("sampled", 0),
          "word": whole.get("word") or run_outcome.compare_word(str(whole.get("state"))),
          **({"tolerance": whole["tolerance"]} if whole.get("tolerance") else {})}
    note = str(whole.get("note") or "")
    # the pair names the part its note is from ("same: ", "a: ", "b: "): the comparison's
    # own note reads as a compare run's, and a side is said as the side it is
    part, sep, rest = note.partition(": ")
    if sep and part in ("same", "a", "b"):
        note = rest if part == "same" else f"{'ref' if part == 'a' else 'current'}: {rest}"
    note = note or same.get("note")
    # a side failing its own [expected] (the reference is held to today's plan too) is said
    # by buffer, count, tolerance and error, and leads the note
    failed = {k: f for k, f in (("ref", _expected_failed(pr, "a")),
                                ("current", _expected_failed(pr, "b"))) if f}
    if failed:
        oc["expected"] = {k: {"buffers": f["buffers"]} for k, f in failed.items()}
        note = "; ".join(f["words"] for f in failed.values())
    if note:
        oc["note"] = note
    sides = whole.get("sides") or {}
    oc["sides"] = {"ref": sides.get("a"), "current": sides.get("b")}
    v = po.get("verdict")
    if isinstance(v, dict) and isinstance(v.get("pass"), bool):
        v = dict(v)
        if v.get("predicate") is not None:
            # stale when it was authored for another pin, as a compare run says it
            v["predicate_stale"] = authored_for is None or authored_for != vid
            v["authored_for_version_id"] = authored_for
        oc["verdict"] = _evidence(v, bounded)
    oc["compared"] = _compared(vid, name, (pr.get("b") or {}).get("cubin_sha256"))
    oc["meaning"] = ("b's outputs against a's, one dispatch (the pair's round 0), same inputs: "
                     "differ counts buffers that are not bit-identical; state pass means within "
                     "the tolerance (the plan's atol/rtol, or the pinned predicate), and each "
                     "side also met its plan's [expected] where it has one")
    return oc


def _perf_power(pw, ref: str, cur: str) -> Optional[dict]:
    """``perf.power``: each side's power summary (timing_verdict.power_block) under the
    strip's names, ``ref`` and ``cur``, and the serve's one line; None when neither side
    asked for power."""
    if not isinstance(pw, dict):
        return None
    out = {name: pw[side] for name, side in (("ref", ref), ("cur", cur))
           if isinstance(pw.get(side), dict)}
    if not out:
        return None
    if pw.get("line"):
        out["line"] = pw["line"]
    return out


def _perf_overlap(overlap, ref_side: str, cur_side: str) -> dict:
    """``{"pool_overlap": {ref, cur}}`` from a pair's (a, b) or a run's (original, patched)
    timing.pool_overlap, named as perf names its sides (ref, cur); empty when none."""
    if not isinstance(overlap, dict):
        return {}
    named = {k: overlap[s] for k, s in (("ref", ref_side), ("cur", cur_side)) if overlap.get(s)}
    return {"pool_overlap": named} if named else {}


def _unproven_of(note, ref_side: str, cur_side: str) -> dict:
    """``{"split_unproven": {sides, why}}`` from a pair's or a run's split_unproven, its
    sides named as perf names them (ref, cur); empty when neither side is an unproven build."""
    if not isinstance(note, dict):
        return {}
    named = [k for k, s in (("ref", ref_side), ("cur", cur_side)) if s in (note.get("sides") or ())]
    return {"split_unproven": {"sides": named, "why": note.get("why")}} if named else {}


def _pair_perf(pr: dict, body: dict) -> dict:
    """``perf`` from a pair: both medians, the call and its noise as the run compare gave
    them, and the pair's own facts: why there is no call, the rounds, the caveats, each
    side's power and, for a phased pair, its phased subject."""
    t = pr.get("timing") or {}
    a, b = pr.get("a") or {}, pr.get("b") or {}
    perf = {"path": PATH_PAIR, "ref_median_us": a.get("median_us"),
            "cur_median_us": b.get("median_us"),
            **{k: t.get(k) for k in ("call", "delta_pct", "noise_pct", "rule", "time",
                                     "median_delta_pct", "quantum_us", "why", "why_code",
                                     "why_codes", "launch_differs", "caveat", "rounds",
                                     "order", "l2", "one_round", "left_out", "clock_caveat",
                                     "thermal_caveat", "dithered", "on_the_tick",
                                     "tail_charge_us", "own_launches", "pool_note")
               if t.get(k) is not None},
            **_perf_overlap(t.get("pool_overlap"), "a", "b")}
    if "call" not in perf:
        # a null call stays a key, so a reader never takes it for "not timed"
        perf["call"] = None
    power = _perf_power(t.get("power"), "a", "b")
    if power:
        perf["power"] = power
    from .timing_verdict import phased_subject
    ph = phased_subject(b.get("benchmark"))
    if ph != "off":
        # a phased time per launch is back to back with the L2 carried over (design 8.3)
        perf["phased"] = ph
    if body.get("sol") is not None:
        from .sol_ops import sol_block
        ex = pr.get("execution") or {}
        try:
            perf["sol"] = ({"why": pr["timing_withheld"]} if pr.get("timing_withheld")
                           else sol_block(body["sol"], b.get("median_us"), ex.get("gpu"),
                                          (pr.get("gpu") or {}).get("gpu_type")))
        except Exception as e:      # advisory: the GPU already ran
            perf["sol"] = {"why": f"sol could not be computed: {e!r}"[:200]}
    return perf


def _pair_leg(cfg, body: dict, name: str, fn: str, vid: str, gpu_type, predicate,
              authored_for, out: dict, legs: dict, check_build):
    """The timing and outputs from one bench_pair -> ``(None, None)`` when ``out`` is
    filled, ``(why, None)`` when the request belongs to the run compare instead, or
    ``(None, (code, failed))`` when the pair refused or failed."""
    from .pair_ops import _plan_bench, run_pair
    pb = _pair_body(body, name, fn, vid, gpu_type)
    # a pinned state measures from the plan as evaluated, so evaluate it here first, as a
    # run of the current build would (a stale one refuses plan_pending on side a)
    _t, why = _plan_bench(cfg, name, pb["b"])
    if why is not None:
        # the plan both sides launch from refused: its own words and code
        return None, (why[0], _pair_failed(why[1] if isinstance(why[1], dict) else {}))
    # Like a run, freeze a promoted patch by the bytes staged for dispatch. Its alias
    # can move while the GPU is busy. The pair reply's version_id names the base build.
    patch_vid = None

    def precheck(sides):
        nonlocal patch_vid
        from .run.records import version_of_build
        from .run.verdict import tier2_wanted
        side = sides["b"]
        if predicate is not None:
            names = [m.get("name") for m in side.judge.get("meta") or () if isinstance(m, dict)]
            if tier2_wanted(predicate, names):
                return 200, {"ok": False, "code": _NEEDS_RUN,
                             "why": "the pinned predicate's tolerances need tier-2 (numscope) "
                                    "evidence, which only the run compare computes"}
        if side.export.get("patch_id") and out["current_version_id"]:
            sha = side.judge["ctx"].get("source_cubin_sha256")
            patch_vid = version_of_build(cfg, name, side.export["patch_id"], sha)
        return check_build() if check_build else None

    t = time.monotonic()
    code, pr = run_pair(cfg, pb, predicate=predicate, precheck=precheck)
    legs["run_ms"] = _ms(t)
    pr = pr if isinstance(pr, dict) else {}
    if pr.get("code") == _NEEDS_RUN:
        return pr.get("why"), None
    if pr.get("code") == "pair_side_refused" and pr.get("side") == "a" \
            and pr.get("side_code") in _RUN_COMPARE_PINS:
        # the run compare binds the reference by name and takes any frozen version
        return (f"bench_pair cannot run this pin as a saved state of {fn!r} "
                f"({pr['side_code']}: {pr.get('side_error') or 'refused'})"), None
    if pr.get("ok") is not True:
        _default_launch(pr, out)
        return None, (code, _pair_failed(pr))
    out["run_id"] = pr.get("run_id")
    if pr.get("bench_note"):
        out["bench_note"] = pr["bench_note"]
    b = pr.get("b") or {}
    if b.get("patch_id") and out["current_version_id"]:
        out.update(patch_id=b["patch_id"], measured_version_id=patch_vid)
    if isinstance(b.get("plan"), dict) or b.get("shape"):
        # the named plan and shape point both sides ran
        out["launch_plan"] = {**(b.get("plan") or {}),
                              **({"shape": b["shape"]} if b.get("shape") else {})}
    out["outputs"] = _pair_outputs(pr, vid, name, authored_for, _bounded(cfg))
    out["perf"] = _pair_perf(pr, body)
    out.update(_unproven_of(pr.get("split_unproven"), "a", "b"))
    exp = out["outputs"].get("expected")
    if exp and out["perf"].get("why_code") == "pair_outputs_not_correct":
        # the pair's own words name only "side a's outputs are fail": the expected check's
        # facts say which check, and the pair's words stay beside them
        out["perf"].update(pair_why=out["perf"].get("why"), expected_failed=sorted(exp),
                           why=out["outputs"]["note"] + ", so neither time is a win or a "
                               "baseline")
    g = (pr.get("execution") or {}).get("gpu") or {}
    if g.get("device_name") or g.get("uuid"):
        routing = g.get("gpu_type_requested") or (pr.get("gpu") or {}).get("gpu_type") or gpu_type
        out["gpu"] = {"name": g.get("device_name"), "uuid": g.get("uuid")}
        if routing:
            out["gpu"]["gpu_type"] = routing
    if body.get("ref_launch"):
        al = (pr.get("a") or {}).get("launch") or {}
        out["ref_launch"] = {k: al.get(k) for k in _REF_LAUNCH_KEYS if k in al}
    _default_launch(pr, out)
    return None, None


# ------------------------------------------------------------------ the run compare

def _numscope_block(ns, bounded: bool = True) -> Optional[dict]:
    """A run compare's tier-2 block for the strip's numscope chip and panel, bounded for an
    MCP reply."""
    if not isinstance(ns, dict):
        return None
    if not bounded or len(json.dumps(ns, default=str)) <= _NUMSCOPE_MAX:
        return ns
    rep = ns.get("report") if isinstance(ns.get("report"), dict) else {}
    keep = {k: ns[k] for k in ("stage", "why", "judged", "html_file", "html_error")
            if ns.get(k) is not None}
    keep["report"] = {k: rep[k] for k in ("headline", "diagnosis", "certification",
                                         "worst_output") if rep.get(k) is not None}
    keep["cut"] = "the per-output report was left out for size: html_file has it whole"
    return keep


def _run_chaining(run: dict, dropped=()) -> Optional[str]:
    """Words for a run compare's sides chaining other launch counts, as a pair says them,
    else None. Only the rounds its call rests on count, so ``dropped`` (the timing's
    ``rounds_dropped``) is left out. So is a phased round, because ``same_dispatch`` already
    holds a call on phases that differ."""
    from .pair_verdict import chaining_differs
    from .timing_verdict import phased_subject, rounds_of
    rounds = rounds_of(run) or [((run.get("original") or {}).get("benchmark"),
                                 (run.get("patched") or {}).get("benchmark"))]
    chained = {"a": {}, "b": {}}
    for k, pair in enumerate(rounds):
        if k in dropped:
            continue
        for s, block in zip(("a", "b"), pair):
            lps = block.get("launches_per_sample") if isinstance(block, dict) else None
            if (isinstance(lps, int) and not isinstance(lps, bool)
                    and phased_subject(block) == "off"):
                chained[s][k] = lps
    return chaining_differs(chained)


def _ref_moved(out: dict, executed) -> Optional[tuple]:
    """``(409, refusal)`` when the run executed another reference than the pin ``out["ref"]`` names, else None.

    The run reads the pin again (``serve/run/prepare.py``), so a pin a person or an agent sets meanwhile can run in
    place of the one this compare read. ``out["ref"]`` then names the executed reference, so the page drops the
    reply and reads the pin again. A run that says nothing of its reference (an older or faked reply) is trusted.
    ``executed`` is ``{"version_id": None}`` when a failed run found the pin cleared."""
    if not isinstance(executed, dict):
        return None
    from ..versions import content_id
    pinned = out["ref"]

    def same_version(a, b) -> bool:
        return (content_id(a) or a) == (content_id(b) or b)

    if (same_version(pinned.get("version_id"), executed.get("version_id"))
            and pinned.get("function") == executed.get("function")):
        return None
    now = executed.get("version_id")
    out["ref"] = {"version_id": now, "label": executed.get("label"),
                  **({"function": executed["function"]} if executed.get("function") else {})}
    return 409, {"ok": False, "stage": "reference", "code": "ref_moved",
                 "error": (f"the pin of the kernel moved to {now!r}" if now else "the pin of the kernel was cleared")
                          + " while the compare ran, so its outcome is credited to neither pin",
                 "hint": ("compare again against the pin now shown" if now
                          else "pin a reference (ref_set), then compare again")}


def _pin_now(cfg, name: str) -> Optional[dict]:
    """The pin of ``name`` as ``ref_set`` reads it now, ``{"version_id": None}`` when nothing is pinned, or None
    when the read fails or raises, for a failed run, whose reply names no reference: the run's own failure then
    stands, as ref_blocks_build._pin_state lets the page read the pin itself."""
    from .ref_ops import _op_ref_set
    try:
        code, ref = _op_ref_set(cfg, {"name": name})
    except Exception:                            # noqa: BLE001
        return None
    if code != 200 or not isinstance(ref, dict) or not ref.get("ok"):
        return None
    pin = ref.get("ref") or {}
    if not pin.get("version_id"):
        return {"version_id": None}
    return {k: pin.get(k) for k in ("version_id", "label", "function")}


def _run_leg(cfg, body: dict, name: str, fn: str, vid: str, gpu_type, path_why: str,
             out: dict, legs: dict, ref_tok: str = "ref", check_build=None):
    """The timing and outputs from one ``sassrun {ref: ..., compare: true}`` -> None
    when ``out`` is filled, else ``(code, run)`` of the failed run."""
    from .run import run_launch
    from .run.prepare import GuardedLaunch
    rb = {k: body[k] for k in _RUN_PASS if k in body}
    # A new kernel build can change "stated" between legs. Run exactly the version the other legs use.
    rb.update(name=name, function=fn, ref=vid if ref_tok == "stated" else ref_tok, compare=True)
    rb.pop("gpu_type", None)                # null is no pick, as sassrun reads it
    if gpu_type is not None:
        rb["gpu_type"] = gpu_type
    rb.setdefault("bench", dict(DEFAULT_BENCH))
    # a compare that takes this path only for its input sets writes no launch record, as a pair writes none
    if path_why.startswith("input_checks"):
        rb.setdefault("remember", False)
    t = time.monotonic()
    kw = {"context": GuardedLaunch(check_build=check_build)} if check_build else {}
    rcode, run = run_launch(cfg, rb, **kw)
    legs["run_ms"] = _ms(t)
    if not isinstance(run, dict) or run.get("ok") is not True:
        # a failed run names no reference, so the pin is read again: a failure after the pin moved or was cleared
        # is credited to neither pin
        moved = _ref_moved(out, _pin_now(cfg, name)) if ref_tok == "ref" else None
        return moved or (rcode, (run if isinstance(run, dict) else {}))
    moved = _ref_moved(out, run.get("reference"))
    if moved is not None:
        return moved
    if run.get("patch_id") and out["current_version_id"]:
        out.update(patch_id=run["patch_id"], measured_version_id=run.get("measured_version_id"))
    out["run_id"] = run.get("run_id")
    # the .h5 this run wrote (serve/run_h5.py), or why it wrote none
    for k in ("h5_path", "h5_note"):
        if run.get(k):
            out[k] = run[k]
    if isinstance(run.get("readback_storage"), dict):
        # what the run kept of its buffers, and how to ask for whole-buffer digests (its note)
        out["readback_storage"] = run["readback_storage"]
    if run.get("bench_note"):
        out["bench_note"] = run["bench_note"]
    if isinstance(run.get("launch_plan"), dict):
        # the named plan and shape point the compare ran
        out["launch_plan"] = run["launch_plan"]
    oc = dict(run.get("outcome") or {})
    v = run.get("verdict") or {}
    if isinstance(v.get("pass"), bool):
        oc["verdict"] = _evidence(v, _bounded(cfg))
    sha = (run.get("patched") or {}).get("cubin_sha256")
    oc["compared"] = _compared(vid, name, sha)
    skipped = run.get("expected_skipped") is True
    if skipped:
        # expected: false: neither side was held to the plan's [expected], and the reply says so
        oc["expected_skipped"] = out["expected_skipped"] = True
    oc["meaning"] = ("b's outputs against a's, one dispatch, same inputs: differ counts "
                     "buffers that are not bit-identical; state pass means within the "
                     "tolerance (the plan's atol/rtol, or the pinned predicate), "
                     + ("and the plan's [expected] was skipped (expected: false)" if skipped else
                        "and each side also met its plan's [expected] where it has one"))
    # a run's own verdict judges the patched side only, so the reference is held to today's
    # [expected] here, as a pair holds it
    failed = {k: f for k, f in (("ref", _expected_failed(run, "original")),
                                ("current", _expected_failed(run, "patched"))) if f}
    if failed:
        oc["expected"] = {k: {"buffers": f["buffers"]} for k, f in failed.items()}
        oc.update(state="fail", note="; ".join(f["words"] for f in failed.values()))
    out["outputs"] = oc
    if v.get("input_checks") is not None:
        out["input_checks"] = v["input_checks"]
    if run.get("input_set"):
        out["input_set"] = run["input_set"]
    tb = run.get("timing") or {}
    tc = tb.get("compare")
    b0 = (run.get("original") or {}).get("benchmark") or {}
    b1 = (run.get("patched") or {}).get("benchmark") or {}
    if tc:
        out["perf"] = {"ref_median_us": b0.get("median_us"), "cur_median_us": b1.get("median_us"),
                       **{k: tc.get(k) for k in ("call", "delta_pct", "noise_pct", "rule", "time",
                                                 "median_delta_pct", "quantum_us", "why",
                                                 "discounted", "launch_differs", "caveat",
                                                 "clock_caveat", "thermal_caveat", "dithered",
                                                 "on_the_tick", "tail_charge_us", "own_launches",
                                                 "defines_caveat")
                          if tc.get(k) is not None},
                       # a worker of the pool started or exited inside a side's samples
                       **({"pool_note": tb["pool_note"]} if tb.get("pool_note") else {}),
                       **_perf_overlap(tb.get("pool_overlap"), "original", "patched")}
    else:
        out["perf"] = {"why": "not timed (bench: false)" if body.get("bench") is False
                       else "the reply carried no timing"}
    out["perf"].update(path=PATH_RUN, path_why=path_why)
    # the outputs were judged on these cubins too, so it is said timed or not
    out.update(_unproven_of(run.get("split_unproven"), "original", "patched"))
    # the gates a pair applies, with its codes, so every reader says them as it says a pair's
    from .pair_verdict import (PAIR_LAUNCHES_DIFFER, PAIR_OUTPUTS_NOT_CORRECT,
                               launches_differ_why)
    holds = []
    if failed and tc:
        out["perf"]["expected_failed"] = sorted(failed)
        holds.append((PAIR_OUTPUTS_NOT_CORRECT, "INCONCLUSIVE",
                      oc["note"] + ", so neither time is a win or a baseline"))
    chaining = _run_chaining(run, tc.get("rounds_dropped") or ()) if tc else None
    if chaining:
        # these two times are not alike, so no difference is claimed
        for k in ("delta_pct", "median_delta_pct", "noise_pct"):
            out["perf"].pop(k, None)
        holds.append((PAIR_LAUNCHES_DIFFER, None, launches_differ_why(chaining)))
    if holds:
        out["perf"].update(why_code=holds[0][0], call=holds[0][1],
                           why="; ".join(h[2] for h in holds))
        # D8: the tail charge explained a PARITY this hold replaced, so it goes with it, as does
        # the reported case's own-launches note for a call it replaced
        out["perf"].pop("tail_charge_us", None)
        out["perf"].pop("own_launches", None)
        if len(holds) > 1:
            out["perf"]["why_codes"] = [h[0] for h in holds]
    if tb.get("sol"):
        out["perf"]["sol"] = tb["sol"]
    if tb.get("l2"):
        # how L2 was prepared before each timed launch (bench l2_mode)
        out["perf"]["l2"] = tb["l2"]
    power = _perf_power(tb.get("power"), "original", "patched")
    if power:
        out["perf"]["power"] = power
    if tb.get("phased"):
        out["perf"]["phased"] = tb["phased"]
    g = (run.get("execution") or {}).get("gpu") or {}
    if g.get("device_name") or g.get("uuid"):
        routing = g.get("gpu_type_requested") or (run.get("run") or {}).get("gpu_type") or gpu_type
        out["gpu"] = {"name": g.get("device_name"), "uuid": g.get("uuid")}
        if routing:
            out["gpu"]["gpu_type"] = routing
    if run.get("ref_launch"):
        out["ref_launch"] = run["ref_launch"]
    if run.get("numscope") is not None:
        ns = run["numscope"]
        out["numscope_stage"] = ns.get("stage") if isinstance(ns, dict) else None
        if isinstance(ns, dict):
            out["numscope"] = _numscope_block(ns, _bounded(cfg))
    if isinstance(run.get("default_launch"), dict):
        out["default_launch"] = run["default_launch"]
    return None


# ------------------------------------------------------------------ the op

_BUILD_WAIT_S = 2.0


def _build_check(cfg, name: str, built: Optional[str]):
    """Remember the current head's generation before staging, including for a rebuild A -> B -> A.
    Promotion selects a patch. Publishing its aliases leaves this head alone.
    """
    from .. import items, versions
    data = getattr(cfg, "data_dir", None)
    if not built or data is None:
        return None

    def generation():
        with items.reading(data) as db:
            return db.execute("SELECT generation FROM heads WHERE kernel=? AND name='current'", (name,)).fetchone()

    def unavailable(e):
        return refuse(409, "reference", e.code,
                      f"Cannot check the build of {name!r} ({e}). Send the compare again.")

    try:
        start = generation()
    except items.ItemError as e:
        failure = unavailable(e)
        return lambda: failure

    def check():
        # A writer can swap the working cubin before committing its head. Give a short
        # write time to finish, but a recompile holds this lock across the entire build.
        deadline = time.monotonic() + _BUILD_WAIT_S
        while True:
            try:
                with items.heads.kernel_lock(data, name, blocking=False):
                    current = versions.alias_version_id(data, name + ".json")
                    # ref_set can show a legacy instance by its content id.
                    if generation() == start and (current == built or versions.content_id(current) == built):
                        return None
                    break
            except items.ItemError as e:
                if e.code != "kernel_busy":
                    return unavailable(e)
                left = deadline - time.monotonic()
                if left <= 0:
                    return refuse(409, "reference", "kernel_rebuilding",
                                  f"The kernel {name!r} is being rebuilt. Send the compare again.")
                time.sleep(min(0.05, left))
        return refuse(409, "reference", "kernel_rebuilt",
                      f"The kernel {name!r} was rebuilt during the compare. Send the compare again.")

    return check


def _op_ref_compare(cfg: _OpConfig, body: dict) -> Tuple[int, dict]:
    """The current version of ``name`` against its reference (``ref``; without one, the pin when there is one,
    else this source's reference, built first when it is not built): the outputs, perf, SASS and values lenses in
    one reply (the module doc)."""
    from .compare_ops import _op_compare
    from .ref_ops import _op_ref_set
    from .sassdiff_ops import _op_sass_diff
    t0 = time.monotonic()
    name, nerr = _req_name(body)
    if nerr is not None:
        return nerr
    fn = body.get("function")
    if not isinstance(fn, str) or not fn:
        return 400, {"ok": False, "stage": "request", "code": "missing_function",
                     "error": "'function' (the kernel to run against the reference) "
                              "is required"}
    bad = _check_request(body)
    if bad is not None:
        return bad
    ref_tok = body.get("ref")
    named = ref_tok is not None
    ref = None
    if not named:
        # the pin when there is one, else this source's reference: the A/B of a source with else bodies
        code, ref = _op_ref_set(cfg, {"name": name})
        if code != 200 or not ref.get("ok"):
            return code, ref
        ref_tok = "ref" if (ref.get("ref") or {}).get("version_id") else "stated"
    if ref_tok == "ref":
        if ref is None:
            code, ref = _op_ref_set(cfg, {"name": name})
            if code != 200 or not ref.get("ok"):
                return code, ref
        pin = ref.get("ref") or {}
        vid = pin.get("version_id")
        if not vid or pin.get("missing"):
            return 409, {"ok": False, "stage": "reference", "code": "no_reference",
                         "name": name,
                         "error": f"{name!r} has no pinned reference"
                                  + (f" (the pin {vid!r} is gone)" if vid else ""),
                         "hint": "ref_set {name, version: \"current\"} pins the version "
                                 "on screen; then change the kernel and compare"}
        cur_vid = ref.get("current_version_id")
        predicate, authored_for = _pinned(cfg, name)
    elif ref_tok == "stated":
        from .ref_blocks_build import ensure_stated_twin, stated_version_id
        rec, err = ensure_stated_twin(cfg, name)
        if err is not None:
            if not named and (err[1] or {}).get("code") == "no_stated_reference":
                # nothing named, nothing pinned, and no reference stated in the source
                return 409, {"ok": False, "stage": "reference", "code": "no_reference", "name": name,
                             "error": f"{name!r} has no pinned reference, and its source states none "
                                      "(__sass__ else bodies or __ref__ blocks)",
                             "hint": "ref_set {name, version: \"current\"} pins the version "
                                     "on screen; then change the kernel and compare"}
            return err
        desc = rec["descriptor"]
        vid = stated_version_id(cfg, rec)
        pin = {"version_id": vid, "label": desc.get("label"), "arch": (desc.get("target") or {}).get("arch")}
        cur_vid = rec["built"]
        predicate, authored_for = None, None
    else:
        from ..versions import instance_of, is_slim, slim_error
        from .ref_ops import _pin_target, patch_gate, shown_alias
        desc, snap = _pin_target(cfg, name, ref_tok)
        if ref_tok.startswith("patch:"):
            gate = patch_gate(cfg, ref_tok, action="compare as reference")
            if desc is None:
                desc, snap = _pin_target(cfg, name, ref_tok)
            if gate is not None:
                return gate
        if desc is None:
            return 404, {"ok": False, "stage": "resolve", "code": "unknown_version",
                         "error": f"unknown reference version {ref_tok!r}"}
        if snap is None:
            if is_slim(desc):
                return 409, {"ok": False, "stage": "resolve", "code": "slim", "error": slim_error(desc)}
            return 409, {"ok": False, "stage": "resolve",
                         "error": f"reference version {ref_tok!r} failed snapshot validation"}
        vid = instance_of(desc) or desc.get("id")
        pin = {"version_id": vid, "label": desc.get("label"),
               "arch": (desc.get("target") or {}).get("arch")}
        cur_vid = shown_alias(cfg.data_dir, name + ".json")
        predicate, authored_for = None, None
    check_build = _build_check(cfg, name, cur_vid)
    legs = {}
    out = {"ok": True, "stage": "done", "name": name, "function": fn,
           # kind: the pin ("ref"), this source's reference ("stated"), or a version the request named ("version")
           "ref": {"version_id": vid, "label": pin.get("label"),
                   "kind": ref_tok if ref_tok in ("ref", "stated") else "version",
                   **({"function": pin["function"]} if pin.get("function") else {})},
           "current_version_id": cur_vid}
    gpu_type = _pick_gpu(cfg, body, pin, name, out)
    # 1. outputs and perf: one dispatch, both cubins, identical inputs
    # a pair runs `function` on both sides; the run compare launches the function the pin names
    pin_fn_why = (f"the pin names the reference's function {pin['function']!r}, which only the run "
                  "compare launches in place of this one") if pin.get("function") else None
    path_why = _run_compare_why(body) or pin_fn_why
    failed = None
    if path_why is None:
        path_why, failed = _pair_leg(cfg, body, name, fn, vid, gpu_type, predicate,
                                     authored_for, out, legs, check_build)
    if path_why:
        rfail = _run_leg(cfg, body, name, fn, vid, gpu_type, path_why, out, legs, ref_tok, check_build)
        if _sets_cannot_run(body, rfail):
            # the timing stays, on your inputs alone, and the reply says why no further set ran
            why = rfail[1].get("error") or "an output reads nothing back"
            body = {k: v for k, v in body.items() if k != "input_checks"}
            out["input_checks"] = {"off": why}
            # a pinned function runs only in the run compare, and so does what else the request asks only the run
            # compare for (expected: false, which a pair would drop), so the timing goes there again, not to the pair,
            # and says why it runs there now that the input sets are aside
            again = _run_compare_why(body) or pin_fn_why
            if again:
                path_why = again
                rfail = _run_leg(cfg, body, name, fn, vid, gpu_type, path_why, out, legs, ref_tok, check_build)
            else:
                rfail, path_why, failed = None, *_pair_leg(cfg, body, name, fn, vid, gpu_type, predicate,
                                                           authored_for, out, legs, check_build)
                if path_why:
                    rfail = _run_leg(cfg, body, name, fn, vid, gpu_type, path_why, out, legs, ref_tok, check_build)
                elif failed is not None:
                    # the pair's own refusal, in the four parts the failure below reads
                    failed[1]["path"] = PATH_PAIR
                    failed = failed + ({}, "the ref compare's pair failed")
        if rfail is not None:
            rcode, run = rfail
            f = _refusal(run)
            # the run's own code, for callers that branch on it
            f["code"] = run.get("code") or ("cancelled" if run.get("stage") == "cancelled"
                                            else "run_failed")
            f.update(path=PATH_RUN, path_why=path_why)
            failed = (rcode, f, run, "the compare run failed")
    elif failed is not None:
        failed[1]["path"] = PATH_PAIR
        failed = failed + ({}, "the ref compare's pair failed")
    if failed is not None:
        fcode, f, run, head = failed
        # a failed leg that ran an "off" cubin still says so, as ref and cur
        out.update(_unproven_of(run.get("split_unproven"), "original", "patched")
                   or ({"split_unproven": f.pop("split_unproven")} if "split_unproven" in f else {}))
        out.update(ok=False, stage="run", outputs=f,
                   error=f"{head}: {f.get('error') or f.get('stage')}",
                   code=f.get("code") or "run_failed")
        if f.get("stage"):
            out["run_stage"] = f["stage"]
        if f.get("hint"):
            out["hint"] = f["hint"]
        out["legs"] = legs
        out["text"] = _text(out)
        out["elapsed_ms"] = _ms(t0)
        from .run import hoist_default_launch
        return ((fcode if isinstance(fcode, int) and fcode >= 400 else 200),
                # out["ref"] names the pin now when _ref_moved replaced it
                hoist_default_launch(_lead_with_math(cfg, out, out["ref"].get("version_id") or vid, name), run))
    # 2. SASS (hermetic). Its diff and the values' compare read whole versions by function name, so a pin of another
    # function (ref_set's `function`) says it was not compared rather than call two functions of one version identical.
    fn_sym = fn
    if pin.get("function") and pin.get("function") != fn:
        try:
            from .. import entries as _entries
            from .. import versions as _versions
            from .ref_ops import _pin_target
            _desc, _snap = _pin_target(cfg, name, vid)
            _rp = _versions.resource_path(cfg.data_dir, _desc, "cubin") if _desc else None
            if _rp:
                with open(_rp, "rb") as _f:
                    _cat = _entries.entry_catalog(_f.read())
                _ent, _err = _entries.resolve_symbol(_cat, fn)
                if _ent and _ent.get("symbol"):
                    fn_sym = _ent["symbol"]
        except Exception:                        # noqa: BLE001
            pass
    fn_pin = pin.get("function") if pin.get("function") != fn_sym else None   # a pin of the same function diffs as before
    lens_vid = out.get("measured_version_id") or cur_vid
    if (out.get("patch_id") and not out.get("measured_version_id") and not fn_pin
            and (body.get("sass", True) or body.get("values", True))):
        out["lens_note"] = (f"The run measured patch p{out['patch_id']}, which has no matching saved version. "
                            f"The requested SASS and values comparisons describe the build {cur_vid}.")
    if body.get("sass", True) and fn_pin:
        out["sass"] = {"state": "not_compared",
                       "why": f"the pin names the reference's function {fn_pin!r}; the SASS pane's diff shows it"}
    if body.get("values", True) and fn_pin:
        out["values"] = {"error": f"the pin names the reference's function {fn_pin!r}, and the stored value traces "
                                  "pair functions by name"}
    if body.get("sass", True) and not fn_pin:
        t = time.monotonic()
        _c, sd = _op_sass_diff(cfg, {"a": vid, "b": lens_vid or "current:" + name})
        legs["sass_ms"] = _ms(t)
        if sd.get("code") == "same_version":
            out["sass"] = {"same_id": True, "state": "identical"}
        else:
            out["sass"] = (dict(sd["summary"]) if sd.get("ok") and sd.get("summary")
                           else _refusal(sd) or {"error": "sass_diff answered nothing"})
    # 3. values (stored traces; no GPU)
    if body.get("values", True) and not fn_pin:
        t = time.monotonic()
        _c, cp = _op_compare(cfg, {"a": vid, "b": lens_vid or name + ".json"})
        legs["values_ms"] = _ms(t)
        if cp.get("ok"):
            s = cp.get("summary") or {}
            out["values"] = {"series_compared": s.get("series_compared"),
                             "series_diverged": s.get("series_diverged"),
                             "comparability": s.get("comparability"),
                             "comparison_id": cp.get("comparison_id"), "file": cp.get("file")}
        else:
            out["values"] = _refusal(cp) or {"error": "compare answered nothing"}
    out["legs"] = legs
    out["text"] = _text(out)
    out["elapsed_ms"] = _ms(t0)
    return 200, _lead_with_math(cfg, out, vid, name)


def _lead_with_math(cfg: _OpConfig, out: dict, vid: str, name: str) -> dict:
    """``out`` led by the math warning when the pinned reference and the current build
    differ, and by any other warning it carries."""
    from .. import versions
    from .run.default_launch import warning_first
    from .run.verdict import artifact_nvcc_flags
    if getattr(cfg, "data_dir", None) is not None:
        try:
            cur_vid = out.get("current_version_id")
            current = (version_nvcc_flags(cfg.data_dir, cur_vid, kernel=name) if cur_vid else
                       artifact_nvcc_flags(versions.artifact_path(cfg.data_dir, name)))
        except OSError:
            current = None
        out = lead_with_math_warning(out, version_nvcc_flags(cfg.data_dir, vid), current,
                                     ("reference", "current"))
    return warning_first(out)
