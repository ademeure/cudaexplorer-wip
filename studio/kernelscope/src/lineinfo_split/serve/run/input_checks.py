"""Input checks for a reference compare (docs/INPUT_CHECKS.md): the compare's own inputs, then
a few fresh random seeds, then one input set with a few NaN and Inf values. Every set is one
adjacent reference/run pair in the compare's dispatch, and KernelBox judges every element of
each (slice 1's ``outputs[].reference``), so the run passes only when every set does."""
from __future__ import annotations

import secrets

from ... import mcp_result
from ...seed_policy import PAIR_DEFAULT_PATTERNS, SALT_STREAM_PATTERNS, fill_salt
from .verdict import compare_outputs
from ...context_policy import (  # noqa: F401 - preserve the existing serve helper surface
    stateless as stateless,
    may_share_context as may_share_context,
    keep_apart as keep_apart,
    item_runs as item_runs,
    mark_apart as mark_apart,
    _uses_local as _uses_local,
    _calls_outside as _calls_outside,
)

# each further set loads its modules in a fresh session, about 0.6 s on a warm B300
SEEDS_DEFAULT, NONFINITE_DEFAULT = 3, 3
# 1 + 16 + 1 pairs and the first pair's ABBA copies stay well inside run_cubin's 64 items
MAX_SEEDS, MAX_NONFINITE = 16, 96
# every random fill, its quantized and paired ones included, draws from its seed
_SEEDED = SALT_STREAM_PATTERNS | PAIR_DEFAULT_PATTERNS
_FLOAT = ("f16", "bf16", "f32", "f64")
# generated fills NaN and Inf may go into; a zero fill is an output's, and bytes are captured
_GENERATED = _SEEDED | {"lis", "linspace", "seq", "constant", "bits", "ones"}


def _int(raw, name, default, lo, hi):
    v = raw.get(name, default)
    if isinstance(v, bool) or not isinstance(v, int) or not lo <= v <= hi:
        raise ValueError(f"input_checks.{name} must be a whole number from {lo} to {hi}")
    return v


def _buffers(args):
    return [(pi, a) for pi, a in enumerate(args) if a.get("kind") == "buffer"]


def _never_applies(args, *, captured, expected, export):
    """Why no other input set can run on this launch, or None."""
    return ("the inputs are captured" if captured else
            "the plan fixes the expected outputs" if expected else
            "a packed buffer cannot be judged whole" if any(a.get("pack") for a in args) else
            "an export runs one pair" if export else None)


class SetRefused(ValueError):
    """The one input set a run asked for cannot run on this launch."""


def _only(raw, args, *, expected, captured, export):
    """``input_checks.only`` -> the one input set to run in place of the launch's own inputs. It
    never falls back to other inputs: a set that cannot run refuses, because a label on the wrong
    data is worse than no run."""
    if not isinstance(raw, dict) or "seed" not in raw or set(raw) - {"seed", "nonfinite"}:
        raise ValueError("input_checks.only takes a seed and, for the NaN and Inf set, nonfinite")
    pair = {"seed": _int(raw, "seed", 0, 0, (1 << 31) - 1)}
    if "nonfinite" in raw:
        pair["nonfinite"] = _int(raw, "nonfinite", NONFINITE_DEFAULT, 1, MAX_NONFINITE)
    why = _never_applies(args, captured=captured, expected=expected, export=export)
    if not why and not any(a.get("init") in _SEEDED for _, a in _buffers(args)):
        why = "no input of this launch takes a seed"
    if not why and "nonfinite" in pair and not any(_takes_nonfinite(a) for _, a in _buffers(args)):
        why = "no input of this launch is generated floating point"
    if why:
        raise SetRefused(f"{label(pair)} cannot run alone: {why}. Choose several seeds or your "
                         "inputs.")
    return {"only": pair}


def _takes_nonfinite(a):
    return a.get("elem") in _FLOAT and a.get("init") in _GENERATED


def prepare(raw, args, *, compare, expected=False, captured=False, export=False):
    """``input_checks`` -> None (not asked), ``{"off": why}`` when it cannot apply to this run
    (the compare runs as before and says so), ``{"only": pair}`` for one chosen set, or the pairs
    to run. A malformed value refuses."""
    if raw is None:
        return None
    if isinstance(raw, dict) and "only" in raw:
        if set(raw) != {"only"}:
            raise ValueError("input_checks.only runs one set, so it takes no seeds, nonfinite or "
                             "starting seed beside it")
        return _only(raw["only"], args, expected=expected, captured=captured, export=export)
    if not isinstance(raw, dict) or set(raw) - {"seeds", "nonfinite", "seed"}:
        raise ValueError("input_checks takes seeds, nonfinite and an optional starting seed, or "
                         "only: {seed, nonfinite?}")
    seeds = _int(raw, "seeds", SEEDS_DEFAULT, 0, MAX_SEEDS)
    nonfinite = _int(raw, "nonfinite", NONFINITE_DEFAULT, 0, MAX_NONFINITE)
    start = _int(raw, "seed", 0, 0, (1 << 31) - 1) if "seed" in raw else secrets.randbelow(1 << 31)
    if not compare:
        raise ValueError("input_checks needs compare: true, because each input set is judged "
                         "against the reference")
    why = _never_applies(args, captured=captured, expected=expected, export=export)
    if why:
        return {"off": why}
    notes = []
    if seeds and not any(a.get("init") in _SEEDED for _, a in _buffers(args)):
        notes.append("no input takes a seed, so no random seeds were run")
        seeds = 0
    if nonfinite and not any(_takes_nonfinite(a) for _, a in _buffers(args)):
        notes.append("no input is generated floating point, so no NaN or Inf was added")
        nonfinite = 0
    pairs = [{"inputs": "yours"}]
    pairs += [{"seed": (start + i) % (1 << 31)} for i in range(seeds)]
    if nonfinite:
        pairs.append({"seed": (start + seeds) % (1 << 31), "nonfinite": nonfinite})
    if len(pairs) == 1:
        return {"off": "; ".join(notes)}
    return {"pairs": pairs, "notes": notes}


# the GPU server features the further sets need (kernelbox mcp/tools/meta.py)
REFERENCE_COMPARE_CAP, NONFINITE_CAP = "run_cubin_reference_compare", "run_cubin_seed_nonfinite"


def fit(checks, *, supported, judged, stats_pinned=False):
    """``checks`` as this dispatch can run them: off when the GPU server cannot compare whole
    buffers, the compare judges no output, or the predicate pins a ULP or exact-% statistic
    (measured on read-back values, which the further sets do not bring home); without the NaN
    and Inf set when the server cannot write NaN and Inf. ``supported(cap)`` asks the server;
    ``judged`` names the outputs the compare asks the GPU to judge whole."""
    if not checks or "pairs" not in checks:
        return checks
    if not judged:
        return {"off": "no output is judged against the reference"}
    if stats_pinned:
        return {"off": "the predicate pins a ULP or exact-% statistic, which needs read-back "
                       "values"}
    if not supported(REFERENCE_COMPARE_CAP):
        return {"off": "the GPU server is older and cannot compare whole buffers"}
    pairs, notes = checks["pairs"], list(checks["notes"])
    if any(p.get("nonfinite") for p in pairs) and not supported(NONFINITE_CAP):
        pairs = [p for p in pairs if not p.get("nonfinite")]
        notes.append("no NaN and Inf set: the GPU server is older and cannot add them")
    if len(pairs) == 1:
        return {"off": "; ".join(notes)}
    return {"pairs": pairs, "notes": notes}


def variant(args, pair, *, read_back=False):
    """One input set's args: yours unchanged; a seed reseeds every seeded fill, keeping its
    distribution and salt; a NaN and Inf set also marks each generated float buffer for KernelBox's
    post-fill write (its ``seed.nonfinite``). Roles are not used: a non-const pointer is often an
    input, and a zero-filled output gets nothing. A further set reads nothing back: the GPU
    server judges it whole, and a window would only spend the dispatch's readback budget. A set
    chosen to run alone is the run's own, so with ``read_back`` it keeps the launch's readback."""
    if "seed" not in pair:
        return args
    out = [dict(a) for a in args]
    for pi, a in _buffers(out):
        if not read_back:
            a["read_back"] = 0
        if a.get("init") in _SEEDED:
            a["salt"] = fill_salt(a["init"], a, pi)
            a["seed"] = pair["seed"]
            # these digests describe the plan's seed, not this one
            a.pop("fill_digest", None)
            a.pop("fill_sha256", None)
        if pair.get("nonfinite") and _takes_nonfinite(a):
            a["nonfinite"] = {"count": pair["nonfinite"], "seed": pair["seed"],
                              "salt": a.get("salt", pi), "elem": a["elem"]}
    return out


def resolved_inputs(inputs, pair) -> list:
    """The reply's ``input.resolved`` for a chosen set: what :func:`variant` did to the args, said
    of the fills, because Logs reads the seed from here."""
    out = [dict(e) for e in inputs or () if isinstance(e, dict)]
    for e in out:
        if e.get("pattern") in _SEEDED:
            e["seed"] = pair["seed"]
    return out


def label(pair) -> str:
    if "seed" not in pair:
        return "your inputs"
    return (f"NaN and Inf (seed {pair['seed']})" if pair.get("nonfinite")
            else f"seed {pair['seed']}")


def input_set_of(only, checks, *, compare) -> dict:
    """What a run's reply and .h5 say of the inputs its values come from: the chosen set, or on a
    compare ``your inputs`` and the further sets, whose data is not saved. {} for a plain run on
    its own inputs, where there is nothing to tell apart."""
    if only:
        return dict(only, label=label(only), only=True)
    if not compare:
        return {}
    others = [label(p) for p in ((checks or {}).get("pairs") or [])[1:]]
    return {"label": label({}), **({"others": others} if others else {})}


_NOT_WHOLE = "the GPU server did not compare every element of it"


def _not_whole(rows, judged, whole) -> dict:
    """``{name: why}`` for each output in ``judged`` (``(param, name)`` pairs) the GPU server
    could not judge element by element on a set: one is judged when it was read back whole,
    judged whole on the GPU server, or equal to the last bit by its whole-buffer digests.
    ``whole`` is the run side's ``RunResult.whole_compare``."""
    by = {r.get("name"): r for r in rows}
    out = {}
    for pi, name in judged:
        r = by.get(name) or {}
        if not (r.get("compared") == "full" or r.get("whole_by") == "kernelbox"
                or (r.get("compared") == "digest+window" and r.get("identical") is True)):
            out[name] = (((whole or {}).get(pi) or {}).get("error")
                         or r.get("whole_unavailable") or _NOT_WHOLE)
    return out


def _did_not_run(r) -> str:
    """The worker's own words for a side that did not run, without the serve's guess at a cause
    (a fault, a hang), which only kernel_failed decides here; else the serve's refusal."""
    detail = getattr(r, "detail", None) or {}
    return str(detail.get("worker_error") or getattr(r, "error", None)
               or getattr(r, "reason", None) or "it did not run")


def _kernel_failed(r) -> bool:
    """The GPU server reported that the kernel's own run faulted or hung, as against a GPU
    service that ran nothing of it (a worker that did not start, a refused payload, a failed
    allocation) or a refusal after the run went fine (an unconfirmed echo, a seed disagreement),
    none of which proves anything about the kernel."""
    return mcp_result.kernel_failed(getattr(r, "mcp_result", None))


def judge(prepared, results, first_verdict, first_rows, *, judged, evaluate):
    """The compare's verdict with every input set's. A set fails when an output the GPU server
    judged whole on it fails, or the GPU server reports the kernel's run on it failed; it is not
    checked when nothing failed but some output could not be judged whole, the reference did
    not run on it, or the serve could not confirm the kernel's result; else it passes. The run passes only when the compare itself does and no further set fails, and a
    set not checked is named, never counted as a pass. The first set is the compare itself
    (``first_verdict`` on ``first_rows``); ``evaluate(left, right, rows, names)`` judges the
    others with its predicate, expecting a row for each output in ``names``."""
    checks = prepared.input_checks
    if "off" in checks:
        return dict(first_verdict, input_checks={"off": checks["off"]})
    records = []
    for i, pair in enumerate(checks["pairs"]):
        rec = dict(pair, label=label(pair))
        if i == 0:
            gaps = _not_whole(first_rows, judged, getattr(results[1], "whole_compare", None))
            ok = first_verdict.get("pass") is True
            rec.update({"pass": None if ok and gaps else ok,
                        "reasons": (list(gaps.values())[:1] if ok and gaps
                                    else list(first_verdict.get("reasons") or [])),
                        "evaluated": first_verdict.get("evaluated", {})})
            records.append(rec)
            continue
        left, right = results[2 * i:2 * i + 2]
        if not left.ok:
            # side 0 could not run on these inputs: nothing to judge the kernel against
            rec.update({"pass": None, "compare": [],
                        "reasons": ["the side it is compared against did not run on it: "
                                    + _did_not_run(left)]})
        elif not right.ok:
            failed_run = _kernel_failed(right)
            why = (("the kernel faulted or hung on it: " if failed_run else
                    "the kernel's side could not be judged: ")
                   + _did_not_run(right))
            # a kernel that faulted got no output right on this set
            rec.update({"pass": False if failed_run else None, "compare": [], "reasons": [why],
                        "evaluated": {n: {"pass": False, "why": why} for _pi, n in judged}
                        if failed_run else {}})
        else:
            # a buffer the reference takes no parameter for has no row on a set either
            binding = getattr(prepared, "reference_binding", None) or {}
            rows = compare_outputs(left, right, prepared.params, prepared.tolerances,
                                   not_sent=binding.get("not_sent") or ())
            gaps = _not_whole(rows, judged, getattr(right, "whole_compare", None))
            # judged on every output compared whole; one that could not be leaves the set
            # unchecked only when nothing else failed
            names = [n for _pi, n in judged if n not in gaps]
            v = (evaluate(left, right, [r for r in rows if r.get("name") not in gaps], names)
                 if names else {"pass": True})
            ok = v.get("pass") is True
            unjudged = [f"{n} was not judged: {why}" for n, why in gaps.items()]
            reasons = unjudged[:1] if ok and gaps else list(v.get("reasons") or [])
            # a set failed on its shape names no output: none passed on it
            evaluated = v.get("evaluated") or ({} if ok else {
                n: {"pass": False, "why": "; ".join(reasons)} for n in names})
            rec.update({"pass": None if ok and gaps else ok, "compare": rows,
                        "reasons": reasons, "unjudged": unjudged, "evaluated": evaluated})
        records.append(rec)
    failed = [r["label"] for r in records if r["pass"] is False]
    unchecked = [r["label"] for r in records if r["pass"] is None]
    verdict = dict(first_verdict)
    # the compare's own verdict stands for its pair; a further set can only fail the run
    verdict["pass"] = first_verdict.get("pass") is True and not any(
        r["pass"] is False for r in records[1:])
    verdict["reasons"] = list(first_verdict.get("reasons") or []) + [
        f"{r['label']}: {why}" for r in records[1:] if r["pass"] is False for why in r["reasons"]]
    verdict["input_checks"] = {"sets": records, "failed": failed, "unchecked": unchecked,
                               "notes": list(checks["notes"])}
    # an output passes only when it passes on every set it was judged on
    verdict["evaluated"] = {name: dict(e)
                            for name, e in (first_verdict.get("evaluated") or {}).items()}
    for name, e in verdict["evaluated"].items():
        if not e.get("skipped"):
            e["pass"] = e.get("pass") is True and all(
                r["evaluated"][name].get("pass") is True
                for r in records[1:] if name in (r.get("evaluated") or {})
                and not r["evaluated"][name].get("skipped"))
    return verdict
