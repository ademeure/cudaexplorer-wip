"""D7 gate 4: the instrumented runs' outputs against the base run's, and what each run reads back."""
from __future__ import annotations

import math
import re
from typing import List, Optional

from .. import abi as _abi
from .. import sasspatch as _sasspatch
from .model import SELF_FAULT_REPORT, KtimeError


def _tol_of(arg) -> tuple:
    """``(atol, rtol)`` the serve resolved onto the buffer spec (D7 gate 4), else exact.

    Integer outputs always compare exactly: an integer that moved by one is a changed program."""
    if not isinstance(arg, dict):
        return 0.0, 0.0
    t = arg.get("tol")
    if not isinstance(t, dict) or str(arg.get("elem") or "")[:1] in ("i", "u"):
        return 0.0, 0.0
    out = []
    for key in ("atol", "rtol"):
        try:
            v = float(t.get(key) or 0.0)
        except (TypeError, ValueError):
            v = 0.0
        out.append(v if math.isfinite(v) and v >= 0 else 0.0)
    return out[0], out[1]


def _output(res, pi: int):
    return res.outputs[pi] if pi < len(res.outputs) else None


def _is_num(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def compare_values(a, b, atol: float = 0.0, rtol: float = 0.0):
    """None when every element of ``b`` is within ``atol + rtol * |a|`` of the reference ``a``.

    NaN equals NaN: the worker decodes read-backs as floats, and k_dvid's 0/0 lane refused
    while both runs agreed. Else ``{count, n, max_abs, max_rel, non_finite, first}``, or
    ``{"length": [len(a), len(b)]}`` for a missing side or a length mismatch."""
    if a is None or b is None:
        if a is b:
            return None
        return {"length": [None if a is None else len(a), None if b is None else len(b)]}
    if len(a) != len(b):
        return {"length": [len(a), len(b)]}
    if a == b:
        # one C pass for the common verdict
        return None
    count, non_finite, max_abs, max_rel, first = 0, 0, 0.0, None, []
    for i, (x, y) in enumerate(zip(a, b)):
        if x == y:
            continue
        d = rel = None
        if _is_num(x) and _is_num(y):
            if math.isnan(x) and math.isnan(y):
                continue
            d = abs(x - y)
            if not math.isfinite(d):      # NaN against a number, +inf vs -inf
                d = None
            elif d <= atol + rtol * abs(x):
                continue
            else:
                # a zero or subnormal reference makes the share unbounded, never absent
                try:
                    rel = d / abs(x) if x else math.inf
                except OverflowError:
                    rel = math.inf
        count += 1
        if d is None:
            non_finite += 1
        else:
            max_abs = max(max_abs, d)
            if rel is not None:
                max_rel = rel if max_rel is None else max(max_rel, rel)
        if len(first) < 3:
            first.append({"index": i, "base": x, "other": y})
    if not count:
        return None
    return {"count": count, "n": len(a), "max_abs": max_abs,
            "max_rel": max_rel, "non_finite": non_finite, "first": first}


def _same_values(a, b) -> bool:
    """Exact equality where NaN equals NaN."""
    return compare_values(a, b) is None


def _fmt(v) -> str:
    if v is None:
        return "n/a"
    if isinstance(v, str):      # a sanitized non-finite ("Infinity", "NaN")
        return v
    return f"{v:.4g}"


def _diff_words(d: dict, other: str = "instrumented") -> str:
    """One ``compare_values`` record in words."""
    if "length" in d:
        la, lb = d["length"]
        return f"read-back length {lb} against the base's {la}"
    s = (f"{d['count']} of {d['n']} element(s), max abs diff {_fmt(d['max_abs'])}")
    if d.get("max_rel") is not None:
        s += f" (max rel {_fmt(d['max_rel'])})"
    if d.get("non_finite"):
        s += f", {d['non_finite']} NaN/inf against a number"
    if d.get("first"):
        s += ", first at " + "; ".join(
            f"[{f['index']}] base {f['base']!r} vs {other} {f['other']!r}"
            for f in d["first"][:3])
    return s


#: The gate's closing sentence for an attributable difference; non-timing callers pass their own.
GATE_TAIL = (" — the instrumentation changed the program's numbers; "
             "refusing to report timing over a wrong kernel")


def _gate_message(mismatches: list, details: list, tail: Optional[str] = None) -> str:
    """The refusal in words: the triples, then per param what differs against the tolerance."""
    head = (f"instrumented output differs from the base run on {len(mismatches)} (shard, param, "
            f"how) triple(s): {mismatches[:6]}")
    parts = []
    for name, pi, how in mismatches[:3]:
        if how == "digest missing":
            parts.append(f"param {pi} ({name}): one run returned a whole-buffer sha256 and the "
                         f"other did not, so the tail past the read-back head is unjudged")
        if how == "sha256":
            parts.append(f"param {pi} ({name}): the whole-buffer sha256 differs from the base "
                         f"run's while the read-back head matches, so the difference lies past "
                         f"the head (if this output legitimately varies run to run, e.g. float "
                         f"atomics, name the indices to compare with ktime_compare on that "
                         f"buffer: it skips the whole-buffer digest)")
    for d in details[:3]:
        parts.append(f"param {d['param']} ({d['label']}): {_diff_words(d)} beyond "
                     f"atol={d['atol']:g} rtol={d['rtol']:g}")
    return head + " — " + "; ".join(parts) + (GATE_TAIL if tail is None else tail)


#: elements of each buffer the gate reads back when the caller named none
GATE_HEAD = 16


#: a packed member gets a gate head only this close to its group's base: the group returns one
#: inline prefix, up to its farthest read member
GATE_PACK_HEAD_MAX_OFFSET = 1 << 20


def whole_sha256(out: Optional[dict]) -> Optional[str]:
    """The sha256 of an output's whole buffer, or None: the worker's digest, else a head
    return's ``full`` reference when it covers the whole buffer (a capped ``full`` holds only a
    prefix and never counts)."""
    if not isinstance(out, dict):
        return None
    d = (out.get("digest") or {}).get("sha256")
    if d:
        return d
    full = out.get("full") or {}
    width = _abi.ELEM_BYTES.get(out.get("elem"))
    n = out.get("count")
    if (full.get("sha256") and width and isinstance(n, int) and full.get("nbytes") == n * width):
        return full["sha256"]
    return None


def gated_args(args_spec: List[dict]) -> List[dict]:
    """``args_spec`` with every plain buffer read back for the numeric gate.

    A buffer with no ``read_back`` reads its first GATE_HEAD elements and every plain buffer
    asks for its whole-buffer digest, so ``--args`` captures are judged too. ``ktime_compare``
    buffers and measured page_side tables stay as they are. A packed member has no digest of its
    own: it gets a head only within GATE_PACK_HEAD_MAX_OFFSET of its group, else the gate names
    it ``not_read``."""
    from .. import page_side as _page_side
    out = []
    for a in args_spec:
        if _page_side.is_table(a):
            out.append(a)
            continue
        if (isinstance(a, dict) and a.get("kind") == "buffer" and isinstance(a.get("pack"), dict)
            and "ktime_compare" not in a and not int(a.get("read_back") or 0)):
            off = int(a["pack"].get("offset", 0) or 0)
            if off <= GATE_PACK_HEAD_MAX_OFFSET:
                b = dict(a)
                b["read_back"] = min(int(b.get("count") or 0), GATE_HEAD)
                out.append(b)
                continue
        if (not isinstance(a, dict) or a.get("kind") != "buffer"
                or isinstance(a.get("pack"), dict) or "ktime_compare" in a):
            out.append(a)
            continue
        b = dict(a)
        if not int(b.get("read_back") or 0):
            b["read_back"] = min(int(b.get("count") or 0), GATE_HEAD)
            # a head nobody asked for rides inline, nothing staged
            b["glimpse_only"] = True
        b["digest"] = True
        out.append(b)
    return out


def discarded_args(args_spec: List[dict]) -> List[dict]:
    """The args of a discarded warm-up launch: the same buffers, nothing read back.

    The runner reads a warm-up for ``ok`` only; its outputs pushed an 8-run plan past the
    readback budget (tma_ring, sm_120a)."""
    from .. import page_side as _page_side
    out = []
    for a in args_spec:
        if (isinstance(a, dict) and a.get("kind") == "buffer" and not _page_side.is_table(a)
            and int(a.get("read_back") or 0)):
            b = dict(a, read_back=0)
            for k in ("digest", "glimpse_only", "ktime_compare"):
                b.pop(k, None)
            out.append(b)
            continue
        out.append(a)
    return out


def _exact(a: dict) -> bool:
    """Bit-exact compare: only then do equal whole-buffer digests stand for equal values."""
    return _tol_of(a) == (0.0, 0.0)


def lean_args(args_spec: List[dict]) -> List[dict]:
    """:func:`gated_args` output for runs the gate only checks for equality with the base: a
    bit-exact buffer with a digest reads back GATE_HEAD elements plus that digest.

    A buffer compared within a tolerance keeps its whole readback: a digest cannot say a tail is
    within atol/rtol."""
    out = []
    for a in args_spec:
        if (isinstance(a, dict) and a.get("kind") == "buffer" and a.get("digest") is True
            and not isinstance(a.get("pack"), dict) and "ktime_compare" not in a and _exact(a)
            and int(a.get("read_back") or 0) > GATE_HEAD):
            out.append(dict(a, read_back=GATE_HEAD, glimpse_only=True))
            continue
        out.append(a)
    return out


def _common_head(bo: dict, so: dict, digest: bool):
    """The two read-backs cut to their common head, only for a digest-judged buffer (the digest
    covers the tail)."""
    a, b = bo.get("values"), so.get("values")
    if (digest and isinstance(a, list) and isinstance(b, list) and len(a) != len(b)):
        n = min(len(a), len(b))
        return a[:n], b[:n]
    return a, b


def leg_failure(what: str, res, *, base_ok: bool, forced: bool = False) -> KtimeError:
    """The refusal for an instrumented leg's failed launch ``res`` (``what``: "the warm-up run of
    shard 0"). When the unedited kernel ran clean in the same dispatch on the same inputs, a
    device exception in the leg (a fault, a trap, a failed assert: mcp_result.device_exception)
    is most likely ktime's own: its instrumented copy did what the kernel does not, so it is
    named as the tool's failure under its own code, never as the kernel's "run failed".
    "Most likely", because a kernel with a race (bh09's atomicInc tile scheduler) can fault in
    one launch and not the next. Any other failure keeps ktime_run_failed.

    ``forced``: the build shipped a pair of the kernel's rows the scheduler could not prove
    (schedule "force"), so the copy runs a pair of rows that nothing proved keeps its order, and
    its fault is not named ktime's. It keeps ktime_run_failed with the fault's and the GPU's
    words, and schedule.forced_refusal names the unproven pairs first."""
    from .. import mcp_result
    fault = mcp_result.device_exception(res.reason) if base_ok else None
    if fault is None:
        return KtimeError("ktime_run_failed", f"{what} failed: {res.reason}", detail=res.detail)
    # the worker's own words: the reason's hint is a plain run's ("run it again with sanitize"),
    # whose kernel already ran clean here
    said = (res.detail or {}).get("worker_error") if isinstance(res.detail, dict) else None
    said = said if isinstance(said, str) and said else res.reason
    # a trap or a failed assert stops the kernel without a fault, and a trap can be the kernel's
    # own timeout, which only the slower copy reaches (item 8)
    stop = mcp_result._device_stop(res.reason)
    verb = "stopped on the GPU" if stop else "faulted on the GPU"
    if forced:
        return KtimeError(
            "ktime_run_failed",
            f"the Warp timeline's instrumented copy of the kernel {verb} in {what} ({fault}), "
            f"where the unedited kernel ran clean on the same inputs. The GPU said: {said}",
            detail=res.detail)
    unless = (", unless your kernel traps on a timeout of its own (a clock-based spin-wait, say), "
              "which the slower instrumented copy can reach when the unedited kernel does not"
              if stop == "trap" else "")
    return KtimeError(
        "ktime_instrumented_fault",
        f"the Warp timeline's instrumented copy of the kernel {verb} in {what} ({fault}), where "
        f"the unedited kernel ran clean on the same inputs. This is most likely a fault in ktime, "
        f"not in your kernel{unless}: {SELF_FAULT_REPORT} The GPU said: {said}",
        detail=res.detail)


def numeric_gate(base, shard_results, args_spec: List[dict], labels: Optional[List[str]] = None, *,
                 base_warm=None, refusal_tail: Optional[str] = None, forced: bool = False) -> dict:
    """D7 gate 4: every user output a shard returned must match the base run's within its spec's
    ``tol`` (none: bit-exact), on the read-back values and the whole-buffer sha256.

    Equal digests close coverage whatever the tolerance; different digests refuse (``sha256``)
    when the head is bit-exact and the base's own two launches agree, and when the head differs
    within a tolerance the output is judged on its head alone and listed under ``partial`` /
    ``head_only``. An output present in one run only is a mismatch. ``ktime_compare`` indices
    check only those values.

    ``base_warm`` (the discarded warm-up) is compared with the base too. An output on which the
    base's own two launches differ beyond its tolerance (a clock or latency sample, an SM id; for
    a bit-exact output, different whole-buffer digests count too) cannot be judged: every launch of that kernel writes other values, and an instrumented run is
    slower by design. Such an output is listed under ``unchecked`` (its base-to-base difference in
    ``base_self``, the first instrumented run's in ``traced``) instead of compared, and the run goes
    on; every output the base reproduces is judged as above. A difference within the tolerance is
    named in the result's ``base_self``. Raises ktime_run_failed on a differing pair. A shard run
    that failed refuses through leg_failure, which ``forced`` (schedule "force") tells that the
    build shipped an unproven pair."""
    from ..json_indent import json_sanitize
    from .. import page_side as _page_side
    compared, partial, mismatches, details = 0, [], [], []
    unchecked: dict = {}
    not_read: dict = {}
    measured: dict = {}
    head_only: dict = {}
    selected = {}
    self_memo: dict = {}

    def warm_pair(pi: int) -> tuple:
        """Param ``pi``'s output from the base's warm-up and from the base, or Nones."""
        if base_warm is None or not getattr(base_warm, "ok", False):
            return None, None
        return _output(base_warm, pi), _output(base, pi)

    def base_digests(pi: int):
        """``(warm-up digest, base digest)`` when both launches carry one."""
        wd, bd = (whole_sha256(o) for o in warm_pair(pi))
        return (wd, bd) if wd and bd else None

    def varies(pi: int, atol: float, rtol: float):
        """How the base's own two launches differ on param ``pi`` beyond its rule, or None.

        The values both launches read back decide first: when both read the whole buffer back,
        they alone decide (a digest also sees -0.0 against 0.0 or another NaN payload, which the
        gate's own rule calls equal). Past a bit-exact head the two whole-buffer digests decide,
        before any instrumented digest can match the base's by luck. For a tolerance they cannot:
        a different tail may be within it, so that output is judged on its head
        (``head_only``)."""
        rec = base_self(pi, atol, rtol)
        if rec is None and (atol, rtol) == (0.0, 0.0) and not read_whole(pi):
            bd = base_digests(pi)
            if bd is not None and bd[0] != bd[1]:
                rec = {"sha256_differs": True}
        return rec

    def read_whole(pi: int) -> bool:
        """Did both base launches read every element of param ``pi`` back?"""
        wo, bo = warm_pair(pi)
        n = (bo or {}).get("count")
        return isinstance(n, int) and all(
            isinstance((o or {}).get("values"), list) and len(o["values"]) >= n for o in (wo, bo))

    def base_self(pi: int, atol: float, rtol: float):
        """The base's two launches compared over the values both read back (a shorter read-back
        shows no variation past its end), once per (param, rule)."""
        key = (pi, atol, rtol)
        if key not in self_memo:
            wo, bo = warm_pair(pi)
            self_memo[key] = (compare_values(*_common_head(bo, wo, True), atol, rtol)
                if isinstance((wo or {}).get("values"), list)
                and isinstance((bo or {}).get("values"), list) else None)
        return self_memo[key]

    for pi, arg in enumerate(args_spec):
        if "ktime_compare" in arg:
            indices = arg["ktime_compare"]
            why = _sasspatch.ktime_compare_error(indices, arg["count"], arg.get("read_back", 0))
            if why:
                raise KtimeError("ktime_run_failed", f"param {pi}: {why}")
            selected[pi] = {"param": pi, "indices": list(indices),
                            "count": arg["count"], "excluded": arg["count"] - len(indices),
                            "read_back": arg["read_back"], "variants": []}
    for k, res in enumerate(shard_results):
        name = (labels[k] if labels and k < len(labels) else f"shard {k}")
        if not res.ok:
            raise leg_failure(f"{name} run", res, base_ok=bool(getattr(base, "ok", False)),
                              forced=forced)
        for pi in range(len(args_spec)):
            if _page_side.is_table(args_spec[pi]):
                # measured per launch on its own pages (docs/LAUNCH_PLAN.md §1.6b): named,
                # never compared
                measured.setdefault(pi, {"param": pi, "fill": args_spec[pi]["init"]})
                continue
            bo, so = _output(base, pi), _output(res, pi)
            indices = args_spec[pi].get("ktime_compare")
            if indices is not None:
                if (bo is None or so is None or not isinstance(bo.get("values"), list)
                    or not isinstance(so.get("values"), list)
                    or len(bo["values"]) != args_spec[pi]["read_back"]
                    or len(so["values"]) != args_spec[pi]["read_back"]):
                    mismatches.append((name, pi, "selected output missing or wrong readback length"))
                    continue
                compared += 1
                if not _same_values([bo["values"][i] for i in indices],
                                    [so["values"][i] for i in indices]):
                    mismatches.append((name, pi, "selected values"))
                scope = selected[pi]
                if "base_values" not in scope:
                    scope["base_values"] = json_sanitize(bo["values"])
                scope["variants"].append({"label": name, "values": json_sanitize(so["values"])})
                continue  # Whole-buffer digests include deliberately excluded values.
            if bo is None and so is None:
                sa = args_spec[pi]
                if isinstance(sa, dict) and sa.get("kind") == "buffer" and pi not in not_read:
                    # nothing came back, so nothing was compared: say so
                    not_read[pi] = {"param": pi, "why": (
                        "packed member past the gate's head window"
                        if isinstance(sa.get("pack"), dict) else "no read_back")}
                continue
            if (bo is None) != (so is None):
                mismatches.append((name, pi, "missing"))
                continue
            compared += 1
            atol, rtol = _tol_of(args_spec[pi])
            # a lean run read back a shorter head: compare the common head, the digest judges
            # the rest
            bv, sv = _common_head(bo, so, args_spec[pi].get("digest") is True)
            diff = compare_values(bv, sv, atol, rtol)
            beyond = varies(pi, atol, rtol)
            if beyond is not None:
                # the base cannot reproduce this output: a traced match would be luck
                compared -= 1
                unchecked.setdefault(pi, {
                    "param": pi, "why": "base_varies", "atol": atol, "rtol": rtol,
                    "base_self": json_sanitize(beyond),
                    "traced": {"label": name, **json_sanitize(diff or {"count": 0})}})
                continue
            if diff is not None:
                mismatches.append((name, pi, "values"))
                details.append({"label": name, "param": pi, "how": "values", "atol": atol,
                                "rtol": rtol, **diff, "base_self": base_self(pi, 0.0, 0.0)})
                continue
            bf, sf = whole_sha256(bo), whole_sha256(so)
            why = None
            srb_, brb_ = so.get("read_back"), bo.get("read_back")
            if (isinstance(srb_, int) and isinstance(brb_, int)
                    and srb_ < brb_ and not (bf and bf == sf)):
                # a lean run read back a shorter head than the base: only equal whole-buffer
                # digests close the rest; a different or missing digest refuses
                mismatches.append((name, pi, "sha256" if bf and sf else "digest missing"))
                continue
            if args_spec[pi].get("digest") is True and bool(bf) != bool(sf):
                # both runs were asked for a digest and only one brought it: the tail is unjudged
                mismatches.append((name, pi, "digest missing"))
                continue
            if bf and sf:
                if bf == sf:
                    continue                    # closed, whatever the rule
                bd = base_digests(pi)
                exact_head = compare_values(bv, sv) is None
                if bd is not None and bd[0] != bd[1]:
                    why = "base_varies"
                elif not exact_head:
                    why = "tolerance"           # differs within atol/rtol
                else:
                    mismatches.append((name, pi, "sha256"))
                    continue
            rb, n = bo.get("read_back"), bo.get("count")
            srb = so.get("read_back")
            if isinstance(rb, int) and isinstance(srb, int):
                rb = min(rb, srb)       # what BOTH runs brought back
            if isinstance(rb, int) and isinstance(n, int) and rb < n:
                coverage = (pi, rb, n)
                if coverage not in partial:
                    partial.append(coverage)
                if why is not None and pi not in head_only:
                    head_only[pi] = why
    if mismatches:
        raise KtimeError("ktime_run_failed", _gate_message(mismatches, details, refusal_tail),
                         detail={"mismatches": json_sanitize(details)})
    # the base against its own other launch, exact, for the record (unchecked outputs too)
    self_diff = {}
    for pi, arg in enumerate(args_spec):
        if (arg.get("kind") != "buffer" or pi in selected
                or _page_side.is_table(arg)):
            continue
        rec = base_self(pi, 0.0, 0.0)
        bd = base_digests(pi)
        if rec is None and not (bd is not None and bd[0] != bd[1]):
            continue
        self_diff[pi] = json_sanitize(dict(rec or {}))
        if bd is not None:
            self_diff[pi]["sha256_differs"] = bd[0] != bd[1]
    return {"compared": compared, "partial": partial,
            **({"head_only": head_only} if head_only else {}),
            **({"base_self": self_diff} if self_diff else {}),
            **({"unchecked": list(unchecked.values())} if unchecked else {}),
            **({"not_read": list(not_read.values())} if not_read else {}),
            **({"measured": list(measured.values())} if measured else {}),
            **({"selected": list(selected.values())} if selected else {})}


#: how much of the base run's printed text the document keeps
PRINTED_TEXT_CHARS = 4096


def printed_record(base, others, labels) -> Optional[dict]:
    """What the kernel printed (device printf, D13) in the base and every instrumented run, or
    None when no run captured.

    Lines compare as multisets (warp print order is the scheduler's). A difference is a warning,
    never a refusal: a printf of a clock or an address differs by design."""
    runs = [("base", base)] + [(labels[k] if k < len(labels) else f"launch {k}", r)
                               for k, r in enumerate(others)]
    got = [(label, getattr(r, "stdout", None)) for label, r in runs]
    if all(not isinstance(o, dict) for _l, o in got):
        return None

    def lines(o):
        return [ln for ln in str(o.get("text") or "").splitlines() if ln.strip()]

    b = got[0][1]
    rec = {"base": None, "runs": [], "same": None}
    if isinstance(b, dict):
        text = str(b.get("text") or "")
        rec["base"] = {"lines": len(lines(b)), "truncated": bool(b.get("truncated")),
                       "text": text[:PRINTED_TEXT_CHARS],
                       "text_truncated": len(text) > PRINTED_TEXT_CHARS}
    differ = []
    for label, o in got[1:]:
        if not isinstance(o, dict) or not isinstance(b, dict):
            rec["runs"].append({"run": label, "captured": isinstance(o, dict), "same": None})
            continue
        whole = not (o.get("truncated") or b.get("truncated"))
        same = sorted(lines(o)) == sorted(lines(b)) if whole else None
        rec["runs"].append({"run": label, "lines": len(lines(o)),
                            "truncated": bool(o.get("truncated")), "same": same})
        if same is False:
            import collections
            got_c, want_c = collections.Counter(lines(o)), collections.Counter(lines(b))
            extra = sorted((got_c - want_c).elements())
            missing = sorted((want_c - got_c).elements())
            differ.append(f"{label} printed {len(lines(o))} line(s), the base {len(lines(b))}"
                          + (f"; {len(extra)} only in {label} (first {extra[0][:160]!r})" if extra
                             else "")
                          + (f"; {len(missing)} only in the base (first {missing[0][:160]!r})"
                             if missing else ""))
    sames = [r["same"] for r in rec["runs"]]
    rec["same"] = (False if False in sames else
                   True if sames and all(x is True for x in sames) else None)
    if differ:
        rec["warning"] = ("the instrumented run printed other lines than the "
                          "base run (printf): " + "; ".join(differ[:3])
                          + ". The numeric gate judges the outputs; a printf of "
                            "a clock or an address differs by design")
    return rec


def unchecked_spread_words(u: dict) -> str:
    """How the base's own two launches differed on an ``unchecked`` output, in words."""
    bs = u.get("base_self") or {}
    if bs.get("sha256_differs") and "count" not in bs:
        how = "their whole-buffer digests differ"
    else:
        how = _diff_words(bs, "warm-up launch") if "count" in bs else "they differ"
    return f"param {u['param']}: {how}, beyond atol={u.get('atol', 0):g} rtol={u.get('rtol', 0):g}"


def unchecked_text(gate: dict) -> Optional[str]:
    """The outputs the gate left unchecked because the base kernel's own two launches differ on
    them, in words, or None. When no output was compared at all, it says the outputs are not
    verified."""
    unchecked = gate.get("unchecked") or []
    if not unchecked:
        return None
    params = ", ".join(str(u["param"]) for u in unchecked)
    spread = "; ".join(unchecked_spread_words(u) for u in unchecked[:4])
    if len(unchecked) > 4:
        spread += f"; and {len(unchecked) - 4} more"
    why = ("the base kernel's own two launches differ on them beyond the plan's tolerance, so they "
           "are run-to-run values such as a clock or latency sample, and the gate cannot tell the "
           "instrumentation's effect from the kernel's own variation")
    if not gate.get("compared"):
        return (f"outputs not verified: every output the gate reads varies run to run, so none was "
                f"checked against the base (param {params}): {why} ({spread}). The timeline "
                f"stands, but nothing shows the instrumented kernel computed what the original "
                f"does")
    return (f"output param {params} not checked: {why} ({spread}). Every other output was checked "
            f"against the base as usual")


def unchecked_fields(gate: dict) -> dict:
    """The ``base_run`` keys naming what the gate left unchecked: ``outputs_unchecked`` (each output
    with its base-to-base difference) and, when every output the gate reads varies so none was
    compared, ``outputs_verified: false``, so neither an agent nor the page reads the run as
    verified. (A run that read no output back says so through ``outputs_compared: 0`` and its
    warning, as before.)"""
    unchecked = gate.get("unchecked") or []
    if not unchecked:
        return {}
    return {"outputs_unchecked": unchecked,
            **({} if gate.get("compared") else {"outputs_verified": False})}


OUTPUT_PARAMS_MAX = 8


def outputs_line(texts) -> Optional[str]:
    """The gate's sentence about outputs it left unchecked (or none verified), found among
    ``texts`` (a run's warnings or its lens caveats), as one short line naming at most
    OUTPUT_PARAMS_MAX params, or None. Short, so a reply's brief and its top-level
    ``outputs_warning`` can carry it whole; the sentence itself keeps the spread."""
    from .warning_codes import code_warning
    if not isinstance(texts, (list, tuple)):
        return None
    for t in texts:
        code = code_warning(t).code if isinstance(t, str) else None
        if code not in ("outputs_unchecked", "outputs_unverified"):
            continue
        m = re.search(r"param ([\d, ]+)", t)
        params = [x for x in (m.group(1) if m else "").replace(",", " ").split() if x]
        ps = ", ".join(params[:OUTPUT_PARAMS_MAX]) or "?"
        if len(params) > OUTPUT_PARAMS_MAX:
            ps += f" and {len(params) - OUTPUT_PARAMS_MAX} more"
        if code == "outputs_unverified":
            return f"outputs NOT verified: every output varies run to run (param {ps})"
        return (f"output param {ps} not checked: "
                f"{'it varies' if len(params) == 1 else 'they vary'} run to run")
    return None


def gate_warning_texts(gate: dict, args_spec: List[dict]) -> List[str]:
    """What the numeric gate could not vouch for, in words; shared with the probe capture so both
    disclose the same."""
    compared = gate["compared"]
    gate_warnings: list = []
    skipped = unchecked_text(gate)
    if skipped:
        gate_warnings.append(skipped)
    elif not compared:
        # outputs_match stays true (nothing differed), but it proves nothing
        gate_warnings.append("the numeric gate compared no outputs (no buffer is read back): the "
                             "instrumented runs' outputs were not checked against the base")
    head_only = gate.get("head_only") or {}
    if gate["partial"]:
        heads = [(pi, rb, n) for pi, rb, n in gate["partial"] if pi not in head_only]
        if heads:
            gate_warnings.append("the numeric gate compared only the read-back head of "
                                 + ", ".join(f"param {pi} ({rb} of {n} elements)" for pi, rb,
                                             n in heads)
                                 + " — the worker returned no whole-buffer digest for them")
        for pi, rb, n in gate["partial"]:
            why = head_only.get(pi)
            if why == "tolerance":
                atol, rtol = _tol_of(args_spec[pi])
                gate_warnings.append(f"param {pi}: the read-back head differs within the plan's "
                                     f"tolerance (atol={atol:g} rtol={rtol:g}), so the "
                                     f"whole-buffer digest cannot judge the tail; the numeric "
                                     f"gate compared the head ({rb} of {n} elements) only")
            elif why == "base_varies":
                gate_warnings.append(f"param {pi}: the base kernel's own two launches have "
                                     f"different whole-buffer digests, so the digest cannot judge "
                                     f"the instrumented run; the numeric gate compared the head "
                                     f"({rb} of {n} elements) within the plan's tolerance only")
    nr = gate.get("not_read") or []
    if nr:
        gate_warnings.append("the numeric gate compared nothing for "
                             + ", ".join(f"param {u['param']} ({u['why']})" for u in nr)
                             + ": give it a read_back to check it")
    skipped = {u.get("param") for u in gate.get("unchecked") or []}
    for pi, rec in sorted((gate.get("base_self") or {}).items()):
        # the kernel's own variation within the tolerance; beyond it the output is unchecked,
        # and unchecked_text says so
        if pi in skipped:
            continue
        atol, rtol = _tol_of(args_spec[pi])
        if rec.get("count"):
            words = _diff_words(rec, "second launch")
        else:
            words = "the two launches' whole-buffer digests differ"
        gate_warnings.append(f"the base kernel's own output varies run to run on param {pi}: "
                             f"{words}; the numeric gate compares within the plan's atol={atol:g} "
                             f"rtol={rtol:g}")
    return gate_warnings
