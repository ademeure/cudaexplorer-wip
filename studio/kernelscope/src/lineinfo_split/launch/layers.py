"""The plan's layers onto a resolved spec: tolerances, the two-tier buffer cap, packs,
placement, tensor maps and expected outputs.

The serve's other plan layers (role overrides, shapes, probes) are serve/run/plan_layers.py."""
from __future__ import annotations

import math

from ..abi import ELEM_BYTES as _RUN_ELEM_BYTES
from ..sasspatch import (_MAX_BUF_ELEMS as _RUN_MAX_BUF_ELEMS,
                         _MAX_GEN_BUF_BYTES as _RUN_MAX_GEN_BUF_BYTES, _PLACES)
from .args import cap_to_buffer
from .base import RUN_DEFAULT_TOL
from .inputs import _load_h5_seed, run_selection_of, whole_rerun
from .refusal import req400, refuse


def load_expected(cfg, expected_spec, args_spec: list, meta: list):
    """Plan `expected` -> ({param: {bytes, atol, rtol}}, [names], None) or (None, None, refusal).

    The h5 seed loader's confinement and conversion, then an exact element match:
    the worker compares whole buffers."""
    if not expected_spec:
        return {}, [], None
    if not isinstance(expected_spec, dict):
        return None, None, req400("'expected' must be an object {parameter-index: {path, dataset, "
                                   "atol, rtol}}")
    out, names = {}, []
    for k, spec in expected_spec.items():
        try:
            pi = int(k)
        except (TypeError, ValueError):
            return None, None, req400(f"expected key {k!r} must be a parameter index")
        if not (0 <= pi < len(args_spec)) or args_spec[pi]["kind"] != "buffer":
            return None, None, req400(f"expected[{pi}] is not a buffer parameter of this kernel")
        if not isinstance(spec, dict) or not spec.get("path") or not spec.get("dataset"):
            return None, None, req400(f"expected[{pi}] needs path + dataset")
        a = args_spec[pi]
        h5info: dict = {}
        raw, n, err = _load_h5_seed(cfg, {"path": spec["path"], "dataset": spec["dataset"]}, a,
                                    f"expected[{pi}]", h5info, size_code="h5_count_mismatch")
        if err is not None:
            return None, None, err
        whole = run_selection_of(h5info, n) if n != a["count"] else None
        if whole is not None:
            # A run's saved preview: the count advice would shrink a correct buffer. The fix is a
            # pick that covers the buffer, with "full" past the run's budget (inputs.whole_rerun).
            return None, None, req400(
                f"expected for {meta[pi]['name']!r}: dataset {spec['dataset']!r} of "
                f"{spec['path']!r} is a run's preview, {n} of its {whole} values. " + whole_rerun(
                    h5info, a["count"], "the reference kernel",
                    "point [expected] at that run's .h5"), code="h5_count_mismatch")
        if n != a["count"]:
            return None, None, req400(
                f"expected for {meta[pi]['name']!r} has {n} elements but the "
                f"buffer holds {a['count']} — give the plan's args[{meta[pi]['name']!r}] "
                "the same count as its expected array", code="h5_count_mismatch")
        atol = spec.get("atol", 1e-5)
        rtol = spec.get("rtol", 1e-5)
        for lab, v in (("atol", atol), ("rtol", rtol)):
            if isinstance(v, bool) or not isinstance(v, (int, float)) \
                    or not math.isfinite(v) or v < 0:
                return None, None, req400(f"expected[{pi}].{lab} must be a finite number >= 0")
        out[pi] = {"bytes": raw, "atol": float(atol), "rtol": float(rtol)}
        set_row = spec.get("set_row")
        if set_row is not None:
            if isinstance(set_row, bool) or not isinstance(set_row, int) or set_row < 1 \
                    or n % set_row:
                return None, None, req400(
                    f"expected[{pi}].set_row must be a whole number of elements per row that divides "
                    f"the buffer's {n} (got {set_row!r})")
            out[pi]["set_row"] = int(set_row)
        packed = isinstance(a.get("pack"), dict)
        if a["elem"] == "bf16" or packed or set_row is not None:
            # Judged on the host: bf16 rides an int16 worker spec (atol/rtol would mean
            # nothing there), a packed member shares one output with its group while the
            # worker compares whole buffers, and the worker compares element by element where
            # set_row judges each row as a set. Either way the readback is the whole buffer.
            # read whole, as far as one buffer brings back: the verdict judges the values that
            # came back (its numel), and a later cut to the run's budget takes this buffer last
            # (serve/run/readback.py cut_to_budget). A run is never refused for its size.
            a["read_back"] = meta[pi]["read_back"] = a["count"]
            cap_to_buffer(a, meta[pi])
            meta[pi]["read_back_host_judged"] = True
            out[pi]["host"] = True
        # JSON-safe, no bytes: the run-h5 writer and the output pane read it, and the readback
        # preview sizes the file's ref_* by the dataset's dtype
        args_spec[pi]["expected"] = {"path": spec["path"], "dataset": spec["dataset"],
                                     "atol": float(atol), "rtol": float(rtol), "count": int(n),
                                     "dtype": h5info.get("dtype"),
                                     **({"set_row": int(set_row)} if set_row is not None else {})}
        names.append(meta[pi]["name"])
    return out, names, None


def _plan_tol_num(v) -> float:
    """A plan-layer tolerance; bad ones were refused upstream, so anything unusable is default."""
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return RUN_DEFAULT_TOL
    f = float(v)
    return f if math.isfinite(f) and f >= 0 else RUN_DEFAULT_TOL


def apply_plan_tol(args_spec: list, meta: list, plan_tol) -> dict:
    """Per-buffer tolerance by parameter index: the plan's `tol` for the buffer, else the default.

    Kept on args_spec and meta so the verdict, the record and the .h5 agree."""
    out = {}
    for pi, a in enumerate(args_spec):
        if a.get("kind") != "buffer" or meta[pi].get("role") == "input":
            continue
        t = (plan_tol or {}).get(str(pi))
        if not isinstance(t, dict):
            t = {}
        ent = {"atol": _plan_tol_num(t.get("atol")), "rtol": _plan_tol_num(t.get("rtol"))}
        a["tol"] = ent
        meta[pi]["tol"] = ent
        out[pi] = ent
    return out


def two_tier_refusal(args_spec: list, meta: list, caps=None):
    """Per-buffer caps once inits are final: elements for real data, bytes for regenerated fills."""
    for pi, a in enumerate(args_spec):
        if a.get("kind") != "buffer":
            continue
        n = int(a.get("count") or 0)
        if a.get("init") == "bytes":
            if n > _RUN_MAX_BUF_ELEMS:
                return req400(
                    f"args[{pi}] ({meta[pi].get('name')!r}): {n} elements of real data is over the "
                    f"{_RUN_MAX_BUF_ELEMS}-element per-buffer cap (value-carrying buffers ship "
                    "their bytes; only worker-generated fills may use the byte budget)")
        else:
            nb = n * _RUN_ELEM_BYTES.get(a.get("elem"), 8)
            gen = (caps or {}).get("gen_bytes", _RUN_MAX_GEN_BUF_BYTES)
            if nb > gen:
                return req400(
                    f"args[{pi}] ({meta[pi].get('name')!r}): {n} elements is {nb} bytes, over the "
                    f"generated-fill byte cap {gen} (KSCOPE_MAX_GEN_BUF_BYTES)")
    return None


def apply_plan_pack(args_spec: list, meta: list, plan_pack, plan_packs):
    """The plan's pack layout onto the final spec -> a note, or None.

    The request may have resized a member since evaluation, so each group is re-checked and one that
    no longer fits is dropped with a note. A request's own args[i].pack outranks the plan's binding.
    """
    if not isinstance(plan_pack, dict) or not plan_pack:
        return None
    groups: dict = {}
    for k, v in plan_pack.items():
        try:
            pi = int(k)
        except (TypeError, ValueError):
            continue
        if not (0 <= pi < len(args_spec)) \
                or args_spec[pi].get("kind") != "buffer" \
                or not isinstance(v, dict):
            continue
        if args_spec[pi].get("pack"):
            continue  # the request bound this one itself
        g, off = v.get("group"), v.get("offset")
        if not isinstance(g, str) or not g or isinstance(off, bool) \
                or not isinstance(off, int) or off < 0:
            continue
        groups.setdefault(g, []).append((pi, off))
    notes = []
    for g, members in sorted(groups.items()):
        gb = int(((plan_packs or {}).get(g) or {}).get("bytes") or 0)
        why = None
        if gb < 1:
            why = f"group {g!r} is not in the plan's packs table"
        else:
            spans = []
            for pi, off in members:
                eb = _RUN_ELEM_BYTES.get(args_spec[pi].get("elem"), 8)
                n = int(args_spec[pi].get("count") or 0)
                end = off + n * eb
                if off % eb:
                    why = (f"{meta[pi].get('name')!r}: offset {off} is not "
                           f"a multiple of the element size {eb}")
                    break
                if end > gb:
                    why = (f"{meta[pi].get('name')!r}: offset {off} + {n} elements = byte {end} "
                           f"runs past the group's {gb} bytes (a request override resized it?)")
                    break
                spans.append((off, end, pi))
            if why is None:
                spans.sort()
                for (o1, e1, p1), (o2, e2, p2) in zip(spans, spans[1:]):
                    if o2 < e1:
                        why = (f"{meta[p1].get('name')!r} and {meta[p2].get('name')!r} overlap "
                               f"(bytes {o1}..{e1} vs {o2}..{e2})")
                        break
        if why is not None:
            notes.append(f"plan pack group {g!r} dropped — {why}; its buffers run unpacked")
            continue
        for pi, off in members:
            ent = {"group": g, "offset": int(off), "bytes": gb}
            args_spec[pi]["pack"] = ent
            meta[pi]["pack"] = dict(ent)
    return "; ".join(notes) or None


def apply_plan_place(args_spec: list, meta: list, plan_place):
    """The plan's per-buffer die-side placement onto the spec -> refusal or None.

    Unlike shape and pack, an invalidated placement refuses: dropping it would
    attribute the measured number to a side the buffer never had."""
    for k, v in (plan_place or {}).items():
        try:
            pi = int(k)
        except (TypeError, ValueError):
            return req400(f"plan placement key {k!r} is not a parameter "
                           "index — regenerate the plan")
        if not (0 <= pi < len(args_spec)):
            return req400(f"plan places a buffer at index {pi}, but this run has {len(args_spec)} "
                           "parameters — regenerate the plan")
        if args_spec[pi].get("kind") != "buffer":
            return req400(f"plan places {meta[pi].get('name')!r}, which is "
                           "not a buffer in this run")
        if v not in _PLACES:
            return req400(f"plan placement {v!r} for {meta[pi].get('name')!r} is unknown — pick "
                           f"from {sorted(_PLACES)}")
        pk = args_spec[pi].get("pack")
        if isinstance(pk, dict) and pk.get("group") is not None:
            # A request pack can pack a buffer the plan placed; a group is one allocation.
            return req400(f"{meta[pi].get('name')!r} is placed {v!r} but this run packs it into "
                           f"group {pk['group']!r} — a pack group is ONE buffer, so place the "
                           "group or drop the pack")
        args_spec[pi]["place"] = v
        meta[pi]["place"] = v
    return None


# a plan whose evaluated parameters do not fit the kernel it would launch (docs/PLAN_SWEEPS.md §0)
PLAN_SIGNATURE_MISMATCH = "plan_signature_mismatch"


def _sig_row(row: dict) -> str:
    kind, elem = row.get("kind"), row.get("elem")
    return f"{row.get('name')!r} ({kind}{' ' + elem if elem else ''})"


def plan_signature_check(meta: list, plan_wire):
    """The plan's evaluated parameters against this kernel's signature -> (renamed, refusal).

    Every plan layer binds by position, so another count, or another kind or
    element type at any position, refuses. Names alone differing is a rename:
    `renamed` lists {param, plan, kernel} and the run goes on."""
    sig = (plan_wire or {}).get("signature")
    if not isinstance(sig, list):
        return [], None
    have = [m for m in meta if not m.get("hidden")]
    pid_ = (plan_wire or {}).get("plan_id") or {}
    foreign = bool(pid_.get("project")) if isinstance(pid_, dict) else False

    def mismatch(why):
        return [], refuse(
            409, "plan", PLAN_SIGNATURE_MISMATCH,
            f"the plan was evaluated for parameters {[_sig_row(r) for r in sig]}, and this kernel "
            f"has {[_sig_row(m) for m in have]}: {why}. A plan binds by position, so this would "
            "launch the kernel with another parameter's binding: nothing was built or run",
            hint=("name a plan written for this kernel's signature, or save one for it (plan "
                  "{name, function, source}; copy_from starts from another)" if foreign else
                  "re-evaluate the plan after a signature change (plan_eval {name, function}, "
                  "or save it), or send plan: false to run the signature-derived launch"),
            plan_params=sig,
            kernel_params=[{"param": i, "name": m.get("name"), "kind": m.get("kind"),
                            "elem": m.get("elem")} for i, m in enumerate(have)])
    if len(sig) != len(have):
        return mismatch(f"the plan has {len(sig)} parameters and the kernel {len(have)}")
    renamed = []
    for i, (row, m) in enumerate(zip(sig, have)):
        if row.get("param") != i:
            return mismatch(f"the plan's row {i} is parameter {row.get('param')!r}")
        if row.get("kind") != m.get("kind"):
            return mismatch(f"parameter {i} is a {row.get('kind')} in the "
                          f"plan and a {m.get('kind')} in the kernel")
        if row.get("elem") and m.get("elem") and row.get("elem") != m.get("elem"):
            return mismatch(f"parameter {i} holds {row.get('elem')} in the "
                          f"plan and {m.get('elem')} in the kernel")
        if row.get("name") != m.get("name"):
            renamed.append({"param": i, "plan": row.get("name"), "kernel": m.get("name")})
    # A name the plan gave another position moved, not renamed: (x, y) rebuilt as
    # (y, x) would bind x's fill to y.
    plan_pos = {r.get("name"): r.get("param") for r in sig}
    moved = [(r["kernel"], plan_pos[r["kernel"]], r["param"])
             for r in renamed
             if r["kernel"] in plan_pos and plan_pos[r["kernel"]] != r["param"]]
    if moved:
        return mismatch("parameters moved: " + ", ".join(
            f"{nm!r} is parameter {was} in the plan and {now} in the kernel"
            for nm, was, now in moved))
    # p<i> is the placeholder of a signature without names: not a rename.
    return [r for r in renamed if r["kernel"] != f"p{r['param']}"], None


def apply_plan_tensor_maps(args_spec: list, meta: list, plan_wire):
    """Plan [buffers] rows and tensor maps onto the spec -> (args_spec, meta, unbound, refusal).

    A [buffers] row is appended past the signature at the index the evaluation
    gave it, marked hidden, so every later layer reaches it by index. The shared
    validator checks each map against its buffer's final size."""
    plan_wire = plan_wire or {}
    _renamed, why = plan_signature_check(meta, plan_wire)
    if why is not None:
        return None, None, None, why
    hidden = plan_wire.get("buffers") or []
    maps = plan_wire.get("tensor_maps") or {}
    if not hidden and not maps and not any(a.get("kind") == "tensor_map" for a in args_spec):
        return args_spec, meta, [], None
    from rsi_core import tensormap as _tm
    from ..abi import ELEM_BYTES, READBACK_ELEMS

    def _stale(why):
        return refuse(409, "plan", "plan_stale", "the plan's evaluation does not fit this kernel: "
                                                 f"{why} — re-evaluate the plan",
                      hint="POST /api/plan_eval (or save the plan) after a signature change")
    nsig = len(args_spec)
    spec2, meta2 = list(args_spec), list(meta)
    # A changed kernel keeps a plan "fresh", so every name is checked against this
    # signature: a [buffers] entry may not shadow a parameter, and a map binds only
    # the CUtensorMap parameter it was evaluated for.
    sig_names = {m.get("name") for m in meta}
    for row in sorted(hidden, key=lambda r: int(r.get("param", -1))):
        pi, nm, elem = int(row.get("param", -1)), row.get("name"), row.get("elem")
        cnt, role = row.get("count"), row.get("role") or "input"
        if pi != len(spec2):
            return None, None, None, _stale(
                f"[buffers] entry {nm!r} was evaluated as row {pi}, but this "
                f"kernel has {nsig} parameters")
        if nm in sig_names or nm in {m.get("name") for m in meta2[nsig:]}:
            return None, None, None, _stale(
                f"[buffers] entry {nm!r} is now also a parameter (or another entry) of this kernel")
        if elem not in ELEM_BYTES or not isinstance(cnt, int) or isinstance(cnt, bool) or cnt < 1:
            return None, None, None, _stale(f"[buffers] entry {nm!r} has no element type or count")
        if role not in ("input", "output") or row.get("declared_role", role) != role:
            return None, None, None, _stale(f"[buffers] entry {nm!r} has an inconsistent role")
        rb = min(READBACK_ELEMS, cnt)
        spec2.append({"kind": "buffer", "elem": elem, "count": cnt,
                      "init": "zero", "read_back": rb, "hidden": True})
        meta2.append({"name": nm, "type": f"[buffers] {elem}", "kind": "buffer", "elem": elem,
                      "count": cnt, "read_back": rb, "lanes": 1, "role": role, "hidden": True})
        if "declared_role" in row:
            meta2[-1]["declared_role"] = role
    by_name = {m.get("name"): i for i, m in enumerate(meta2)}
    # With the evaluation's signature on the wire, a map binds by position, as every
    # other layer does; an older wire binds by name.
    sig = plan_wire.get("signature")
    plan_at = ({r.get("param"): r.get("name") for r in sig} if isinstance(sig, list) else {})
    plan_pos = ({r.get("name"): r.get("param") for r in sig} if isinstance(sig, list) else {})
    for k, ent in maps.items():
        try:
            pi = int(k)
        except (TypeError, ValueError):
            return None, None, None, _stale(f"tensor-map key {k!r}")
        if not isinstance(ent, dict) or not isinstance(ent.get("map"), dict):
            return None, None, None, _stale(f"tensor map {k!r} has no map")
        tm = ent["map"]
        if not 0 <= pi < nsig or spec2[pi].get("kind") != "tensor_map":
            return None, None, None, _stale(
                f"parameter {pi} is bound to a tensor map but is not a CUtensorMap parameter")
        if ent.get("name") != meta2[pi].get("name") and ent.get("name") != plan_at.get(pi):
            return None, None, None, _stale(
                f"the tensor map evaluated for parameter {ent.get('name')!r} "
                f"would bind parameter {pi}, {meta2[pi].get('name')!r}")
        buf = (tm or {}).get("buffer")
        t = plan_pos.get(buf) if buf in plan_pos else by_name.get(buf)
        if t is None or spec2[t].get("kind") != "buffer":
            return None, None, None, _stale(
                f"tensor map {meta2[pi].get('name')!r} reads "
                f"{(tm or {}).get('buffer')!r}, which is not a buffer here")
        if meta2[t].get("name") != buf:
            tm = dict(tm, buffer=meta2[t].get("name"))
        spec2[pi] = {"kind": "tensor_map", "buffer": t, "tensor_map": dict(tm)}
        meta2[pi] = dict(meta2[pi], buffer=tm["buffer"], tensor_map=_tm.describe(tm))
    unbound = [meta2[i].get("name") for i, a in enumerate(spec2)
               if a.get("kind") == "tensor_map" and "tensor_map" not in a]
    return spec2, meta2, unbound, None


def bind_plan_tensor_maps(args_spec: list, meta: list, plan_wire, *,
                          verb: str, dry_run: bool = False):
    """Tensor-map binding for every launching verb -> (args_spec, meta, unbound names, refusal).

    A map the plan leaves unbound refuses, in one sentence for every verb; only a
    dry run gets the names back and goes on."""
    args_spec, meta, unbound, err = apply_plan_tensor_maps(args_spec, meta, plan_wire)
    if err is not None:
        return None, None, None, err
    if unbound and not dry_run:
        return None, None, None, (409, {
            "ok": False, "stage": "plan", "code": "tensor_map_unbound",
            "verb": verb,
            "error": f"CUtensorMap parameter(s) {unbound} have no binding: a tensor map is bound "
                     "only by the launch plan (tensor_map = <buffer>, dtype, global_dim, box_dim, "
                     f"...), and {verb} launches it from that binding as a run does",
            "hint": "bind it in the plan's [args], and name its buffer under [buffers] when no "
                    "pointer parameter reaches it (plan_generate {name, function, format: "
                    "\"toml\", comments: true} lists a tensor_map row's keys)"})
    return args_spec, meta, unbound, None
