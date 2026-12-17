"""Plan-only layers applied onto a resolved spec: roles, the not-judged marks, shapes and probes.

Tolerances, the two-tier cap, packs, placement, expected outputs and tensor maps are
``lineinfo_split/launch/layers.py``, which the plan reader shares; their names stay importable
from here."""
from __future__ import annotations

import math
from typing import Optional

from ... import acceptance
# Some of these names are read only by the launch package now; the run package still takes
# them from here.
from ...abi import ELEM_BYTES as _RUN_ELEM_BYTES  # noqa: F401
from ...sasspatch import (_MAX_BUF_ELEMS as _RUN_MAX_BUF_ELEMS,  # noqa: F401
                          _MAX_GEN_BUF_BYTES as _RUN_MAX_GEN_BUF_BYTES,
                          _MAX_READBACK as _RUN_MAX_READBACK, _PLACES)
from ..validate import refuse  # noqa: F401
from .base import RUN_DEFAULT_TOL, req400  # noqa: F401
# The layers plan_file shares are the launch package's (launch/layers.py), re-exported here.
from ...launch.layers import (  # noqa: F401
    apply_plan_pack, apply_plan_place,
    apply_plan_tol, apply_plan_tensor_maps, bind_plan_tensor_maps,
    load_expected as _load_expected, PLAN_SIGNATURE_MISMATCH, plan_signature_check,
    two_tier_refusal)


def _apply_plan_outputs(args_spec: list, meta: list, plan_outputs, signature=None):
    """The plan's `outputs` (a role override by name) onto meta -> refusal or None.

    Named buffers are outputs and the rest inputs, for both sides of a compare. The
    worker's read_only is untouched, and a changed role keeps the signature's as `sig_role` for the
    byte-exact exports. A name resolves through the plan's own signature when the wire carries it.
    """
    if not isinstance(plan_outputs, list):
        return None
    plan_pos = ({r.get("name"): r.get("param") for r in signature
                 if isinstance(r, dict)} if isinstance(signature, list) else {})
    by_name = {m.get("name"): pi for pi, m in enumerate(meta)}
    want, gone = set(), []
    for nm in plan_outputs:
        pi = plan_pos.get(nm, by_name.get(nm))
        if not (isinstance(pi, int) and 0 <= pi < len(args_spec)
                and args_spec[pi].get("kind") == "buffer"):
            gone.append(nm)
        else:
            want.add(pi)
    if gone:
        bufs = [m.get("name") for a, m in zip(args_spec, meta) if a.get("kind") == "buffer"]
        return req400(f"plan outputs {', '.join(map(repr, gone))}, which is "
                       "not a buffer of this kernel's current signature "
                       f"(buffers: {bufs}) — fix 'outputs' or regenerate the plan")
    for pi, (a, m) in enumerate(zip(args_spec, meta)):
        if a.get("kind") == "buffer":
            role = "output" if pi in want else "input"
            if m.get("hidden") and m.get("declared_role", role) != role:
                return req400(f"[buffers] entry {m.get('name')!r} declares role "
                              f"{m['declared_role']!r}, which disagrees with 'outputs'")
            if role != (m.get("role") or "output"):
                m["sig_role"] = m.get("role") or "output"
            m["role"] = role
    return None


def _mark_plan_not_judged(args_spec: list, meta: list, plan_wire, pinned: bool = False,
                          summary: bool = False) -> None:
    """Mark the buffers the plan judges nothing on, meta[pi]["not_judged"] = the reason.

    An output whose plan atol accepts every finite value, or one the plan reads none of. A request's
    own read_back 0 still refuses. A pin marks nothing: it judges every buffer the kernel writes.
    ``summary`` (a ``compare: "summary"`` run) judges an unread buffer all the same, on the GPU
    server, so it marks only the buffers no tolerance can fail."""
    if pinned:
        return
    plan_wire = plan_wire or {}
    tol = plan_wire.get("tol") or {}
    pargs = plan_wire.get("args") or {}
    prb = plan_wire.get("readback")
    probes = set(plan_wire.get("probes") or ())
    # a buffer with an [expected] reference is judged by it
    expected = plan_wire.get("expected") or {}
    for pi, (a, m) in enumerate(zip(args_spec, meta)):
        if a.get("kind") != "buffer" or m.get("role") == "input" \
                or m.get("name") in probes or str(pi) in expected:
            continue
        t = tol.get(str(pi))
        at = t.get("atol") if isinstance(t, dict) else None
        if acceptance.all_accepting(at):
            m["not_judged"] = (f"the plan's atol {float(at):g} accepts every finite value")
            continue
        cap = prb.get(m.get("name")) if isinstance(prb, dict) else prb
        said0 = (pargs.get(str(pi)) or {}).get("read_back") == 0 or cap == 0
        if said0 and int(a.get("read_back") or 0) == 0 and not summary:
            m["not_judged"] = "the plan reads none of it back (readback 0)"


def mark_argmax_rows(args_spec: list, meta: list) -> None:
    """For a ``compare: "summary"`` run, meta[pi]["argmax_row"] = the last extent of every buffer
    the plan shapes 2-D or more, so the GPU server also compares each row's argmax (a model's
    logits, one row a token)."""
    for a, m in zip(args_spec, meta):
        shape = a.get("shape")
        if a.get("kind") == "buffer" and isinstance(shape, list) and len(shape) >= 2:
            m["argmax_row"] = int(shape[-1])


def _apply_plan_shape(args_spec: list, meta: list, plan_shape) -> None:
    """The plan's 2-D/3-D buffer shapes onto the spec, dropping a shape whose product mismatches."""
    for k, v in (plan_shape or {}).items():
        try:
            pi = int(k)
        except (TypeError, ValueError):
            continue
        if not (0 <= pi < len(args_spec)) or args_spec[pi].get("kind") != "buffer":
            continue
        if not isinstance(v, (list, tuple)) or len(v) < 2:
            continue
        try:
            dims = [int(x) for x in v]
        except (TypeError, ValueError):
            continue
        if any(d < 1 for d in dims) or math.prod(dims) != int(args_spec[pi].get("count") or 0):
            continue
        args_spec[pi]["shape"] = dims
        meta[pi]["shape"] = dims


def _apply_plan_probe_roles(args_spec: list, meta: list, plan_wire) -> None:
    """A plan probe on a buffer the signature declares const -> role output, in place.

    The probe says the kernel writes it (a counter written through a cast), so it is an output as
    `outputs` would make it, keeping the signature's role as `sig_role`; the wire then sends it as
    role probe (mcp_exec). A plan that names its outputs decides every role itself."""
    if isinstance(plan_wire.get("outputs"), list):
        return
    by_name = {m.get("name"): pi for pi, m in enumerate(meta)
               if isinstance(m, dict) and pi < len(args_spec)}
    for nm in plan_wire.get("probes") or ():
        pi = by_name.get(nm) if isinstance(nm, str) else None
        if (pi is not None and args_spec[pi].get("kind") == "buffer"
                and not args_spec[pi].get("hidden") and not meta[pi].get("hidden")
                and meta[pi].get("role") == "input"):
            meta[pi]["sig_role"] = "input"
            meta[pi]["role"] = "output"


def _apply_bench_span(bench, args_spec: list, meta: list):
    """``bench.span`` (a buffer name, plan_eval.SPAN_KEY) resolved against this run's signature
    -> ``(bench with span {"param": index}, None)`` or ``(bench, refusal)``. The buffer becomes a
    probe, as the plan's probes do (:func:`_apply_plan_probes`, whose refusals it shares)."""
    from ...plan_eval import SPAN_KEY
    name = (bench or {}).get(SPAN_KEY) if isinstance(bench, dict) else None
    if not isinstance(name, str):
        return bench, None
    pi = next((pi for pi, m in enumerate(meta) if isinstance(m, dict) and m.get("name") == name
               and m.get("sig_role") == "input"), None)
    if pi is not None:
        # a plan probe made this pointer to const an output; the plan check refuses it for a span
        return bench, req400(f"bench.span {name!r} is a pointer to const, and each CTA writes its "
                             "stamps there: declare it unsigned long long* (span_param)")
    err = _apply_plan_probes(args_spec, meta, [name])
    if err is not None:
        return bench, err
    pi = next(pi for pi, m in enumerate(meta) if isinstance(m, dict) and m.get("name") == name)
    if args_spec[pi].get("elem") not in ("u64", "i64"):
        return bench, req400(f"bench.span {name!r} holds {args_spec[pi].get('elem')} elements, "
                             "and the stamps are 64-bit integers: declare it unsigned long long* "
                             "(span_param)")
    return dict(bench, **{SPAN_KEY: {"param": pi}}), None


def capture_probes(plan_wire: dict, bench) -> list:
    """The buffer names a compare's capture check takes as probes: the plan's, and the buffer a
    request's ``bench.span`` names, before _apply_bench_span marks it."""
    span = bench.get("span") if isinstance(bench, dict) else None
    return list(plan_wire.get("probes") or ()) + ([span] if isinstance(span, str) else [])


def span_ref_order_refusal(bench, ref_order):
    """The refusal of a resolved ``bench.span`` ``{"param": index}`` beside a compare reference
    whose parameters are in another order, or None: both sides take one benchmark block, so the
    span's buffer must sit at one index in both. The reference's position j holds this run's
    parameter ``ref_order[j]`` (ref_signature.ref_spec)."""
    span = bench.get("span") if isinstance(bench, dict) else None
    if ref_order is None or not isinstance(span, dict):
        return None
    order = list(ref_order)
    if span["param"] in order and order.index(span["param"]) == span["param"]:
        return None
    return req400(f"bench.span's buffer is parameter {span['param']} here and another in the "
                  "reference, whose parameters are in another order: compare without bench.span "
                  "(span_param)")


def pre_reference_refusal(bench, *, version_id=None):
    """The refusal of ``bench.pre`` beside a saved state's cubin, or None: a compare against a
    saved reference, or a ``version_id`` run, would launch the saved state's
    own function of that symbol, whose parameters nothing checks (a C++ name carries their types,
    never the order the function uses them in). A compare of a patch runs this build's function
    on both sides."""
    if not (isinstance(bench, dict) and bench.get("pre") is not None):
        return None
    if version_id is not None:
        return req400(f"bench.pre runs a function of this build, and version_id {version_id} "
                      "would run the saved state's own function of that name unchecked: time "
                      "the saved state without bench.pre, or check it out first (pre_params)")
    return req400("bench.pre runs a function of this build, and a compare against a saved "
                  "reference would run the reference's own function of that name unchecked: "
                  "compare a patch, or compare without bench.pre (pre_params)")


def _apply_bench_pre(cfg, name, base, nthreads, body, bench, args_spec: list, meta: list):
    """``bench.pre`` (plan_eval.PRE_KEY), the function run before every timed launch, resolved in
    this build -> ``(bench with pre {symbol, n_params, grid?, block?, smem?}, None)`` or
    ``(bench, refusal)``. Its parameters must be the kernel's first ones, by name and kind, because
    it is launched on the kernel's arguments."""
    from ...plan_eval import PRE_KEY
    pre = bench.get(PRE_KEY) if isinstance(bench, dict) else None
    if not isinstance(pre, dict) or "symbol" in pre:
        return bench, None
    from .entry import serve_entry_args
    _entry, symbol, pspec, pmeta, _dims, err = serve_entry_args(
        cfg, name, base, pre["function"], nthreads, body.get("dims"), stage="bench.pre")
    if err is not None:
        return bench, err

    def sig(spec, names):
        # a scalar's type decides its bytes on the wire, so it must match too
        return [(m.get("name"), a.get("kind"), a.get("ctype")) for a, m in zip(spec, names)
                if not a.get("hidden") and not m.get("hidden")]
    mine, kernel = sig(pspec, pmeta), sig(args_spec, meta)
    if any(kind == "param_bytes" for _n, kind, _t in kernel[:len(mine)]):
        return bench, req400(f"bench.pre {pre['function']!r}: the kernel's parameters are a "
                             "captured parameter buffer, which a pre-phase cannot share "
                             "(pre_params)")
    if mine != kernel[:len(mine)]:
        return bench, req400(f"bench.pre {pre['function']!r} takes {[n for n, *_ in mine]}, which "
                             f"are not the kernel's first parameters ({[n for n, *_ in kernel]}), "
                             "by name, kind and scalar type: it runs on the kernel's arguments "
                             "(pre_params)")
    return dict(bench, **{PRE_KEY: dict({k: v for k, v in pre.items() if k != "function"},
                                        symbol=symbol, n_params=len(mine))}), None


def _apply_plan_probes(args_spec: list, meta: list, plan_probes):
    """The plan's `probes` (buffer names) onto the spec as probe: true -> refusal or None.

    Names resolve against this run's signature, so a reorder keeps the probe on its buffer. A
    request can still pack one (refused here) or bring its own expected (_probe_expected_refusal).
    """
    by_name = {m.get("name"): pi for pi, m in enumerate(meta)
               if isinstance(m, dict) and pi < len(args_spec)}
    for nm in plan_probes or ():
        pi = by_name.get(nm) if isinstance(nm, str) else None
        if pi is None or args_spec[pi].get("kind") != "buffer":
            bufs = [m.get("name") for a, m in zip(args_spec, meta) if a.get("kind") == "buffer"]
            return req400(f"plan probes {nm!r}, which is not a buffer of this kernel's current "
                           f"signature (buffers: {bufs}) — fix 'probes' or regenerate the plan")
        if meta[pi].get("role") == "input":
            fix = ("probe a buffer parameter the kernel writes, since a [buffers] row is one it "
                   "only reads" if args_spec[pi].get("hidden") or meta[pi].get("hidden") else
                   "a pointer to const is a probe unless the plan's 'outputs' leaves it out, so "
                   f"add {nm!r} to 'outputs' or drop 'outputs'")
            return req400(f"plan probes {nm!r}, which this kernel's current signature only reads "
                           "(role input): a probe is a buffer the kernel writes (probe_on_input). "
                           f"What works: {fix}")
        pk = args_spec[pi].get("pack")
        if isinstance(pk, dict) and pk.get("group") is not None:
            return req400(f"{nm!r} is a probe but this run packs it into group {pk['group']!r}: a "
                           "pack group is ONE buffer, so a probe needs a buffer of its own "
                           "(probe_conflict)")
        args_spec[pi]["probe"] = True
        meta[pi]["probe"] = True
    return None


def probe_names(args_spec: list, meta: list) -> list:
    return [meta[pi].get("name") for pi, a in enumerate(args_spec)
            if isinstance(a, dict) and a.get("probe") and pi < len(meta)]


PROBE_NOTE = ("probe buffers (the plan's `probes`) are read back and returned as any output, but "
              "their values change every launch: the benchmark's check launch left them out, and "
              "no verdict (expected, compare, same_as, outcome) counts them as verified")


def probe_block(args_spec: list, meta: list, bench) -> Optional[dict]:
    """reply.probes (LAUNCH_PLAN.md §1.11) or None: the probe buffers, and if bench skipped them."""
    names = probe_names(args_spec, meta)
    if not names:
        return None
    out = {"buffers": names, "verified": False, "note": PROBE_NOTE}
    v = bench.get("verify") if isinstance(bench, dict) else None
    if isinstance(v, dict) and isinstance(v.get("ignored_probes"), list):
        out["bench_check"] = "ignored"
    elif isinstance(v, dict) and v.get("skipped"):
        out["bench_check"] = "check skipped"
    elif isinstance(bench, dict):
        # the worker took role probe but did not echo it: never claim the check left them out
        out["bench_check"] = "no echo"
    else:
        out["bench_check"] = "not benchmarked"
    return out


def _probe_expected_refusal(args_spec: list, meta: list, expected_map):
    bad = [meta[pi].get("name") for pi in (expected_map or {})
           if 0 <= pi < len(args_spec) and args_spec[pi].get("probe")]
    if bad:
        return req400(f"{bad} are probes (never verified) and this run gives them an expected "
                       "reference: drop one (probe_conflict)")
    return None


def plan_args_renamed(meta: list, plan_wire) -> dict:
    """{"plan_args_renamed": [...]} when the plan names some parameters otherwise, else {}."""
    renamed, _why = plan_signature_check(meta or [], plan_wire)
    return {"plan_args_renamed": renamed} if renamed else {}
