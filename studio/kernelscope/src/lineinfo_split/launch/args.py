"""A launch's ``args`` overrides (counts, read_back, scalars) and the readback budget: what each
buffer brings back, and the cut that brings a readback past a limit under it."""
from __future__ import annotations

import json
import math
from typing import Callable, Iterable

from ..abi import (ELEM_BYTES as _RUN_ELEM_BYTES,
                   READBACK_ELEMS as _READBACK_ELEMS,
                   READBACK_PICK_DOC as _READBACK_PICK_DOC,
                   READBACK_PICK_MORE as _READBACK_PICK_MORE,
                   readback_charge as _readback_charge, readback_pick as _readback_pick,
                   readback_total_bytes as _rb_budget)
from ..plan_eval import names_unknown_note
from ..sasspatch import (_MAX_BUF_ELEMS as _RUN_MAX_BUF_ELEMS,
                         _MAX_GEN_BUF_BYTES as _RUN_MAX_GEN_BUF_BYTES,
                         _MAX_READBACK as _RUN_MAX_READBACK)
from .base import _RUN_SCALAR_RANGE
from .inputs import _PLAN_FILL_KEYS, normalize_arg_keys, param_listing, total_alloc_refusal
from .refusal import req400


def _shown(v, cap: int = 80) -> str:
    """``v`` as JSON for a refusal, cut to ``cap`` characters (a bare list can be a million values)."""
    try:
        t = json.dumps(v)
    except (TypeError, ValueError):
        return "..."
    return t if len(t) <= cap else t[:cap - 3] + "..."


def _bare_arg_refusal(pi: int, v, a: dict, m: dict) -> str:
    """Why ``args`` cannot take a bare value for parameter ``pi``, naming the form it takes with
    that value in it (an agent sent ``{n: 4096}`` and read only "args[9] must be an object")."""
    name = m.get("name")
    where = f"args.{name} (parameter {pi})" if name else f"args[{pi}]"
    key = "count" if a.get("kind") == "buffer" else "value"
    return (f"{where} must be an object such as {{{key}: {_shown(v)}}}, not a bare value "
            "({count} for a buffer, {value} for a scalar)")


def _toml_value(v) -> str:
    """``v`` as a TOML inline value (a JSON-quoted string is a TOML basic string)."""
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return repr(v)
    if isinstance(v, (list, tuple)):
        return "[" + ", ".join(_toml_value(x) for x in v) + "]"
    if isinstance(v, dict):
        return "{ " + ", ".join(f"{k} = {_toml_value(x)}" for k, x in v.items()) + " }"
    return json.dumps(v if isinstance(v, str) else str(v))


def _fill_hint(name: str, cell: dict) -> str:
    """How to run a fill a run's ``args`` cannot take: fills live only in a launch plan's [args],
    so the hint gives the row the agent sent as that TOML line, less the keys only a run takes
    (a plan refuses read_back in a fill, and its pack is a group name, not a run's object)."""
    # a run's elem is a plan's dtype
    kept = {("dtype" if k == "elem" else k): v for k, v in cell.items()
            if k not in ("read_back", "pack")}
    row = f"{name} = {_toml_value(kept)}"
    # a cut row is no valid TOML, so a long one (a literal list) is named, not shown
    row = row if len(row) <= 400 else f"the {name} fill as a TOML inline table"
    return (f"run args take no fills; put {row} in the launch plan's [args] and save it with "
            "plan {name, function, source: <the whole TOML>} (add plan_name: \"fills\" to save it "
            "as a second plan and keep this one), then run {name, function} (with plan: \"fills\" "
            "for the second plan)")


def resolve_args(args_spec: list, meta: list, args_body, sides: int = 1,
                  returns_values: bool = True, readback_elements=None,
                  caps=None, gated: bool = True):
    """Apply `args` overrides (counts, read_back, scalars), then the caps -> (spec, meta, refusal).

    `sides` is how many cubins execute under this spec (2 for a compare): the
    readback budget guards the whole dispatch's result leg. `returns_values=False`
    puts no values on that leg, so the budget does not apply. Every effective
    count, value and read_back is echoed into meta.

    A `readback_elements` side of "plan" keeps the plan's count where the plan sets one, and
    saves the first READBACK_ELEMS of every other buffer on that side (the page's default). Such
    a buffer is marked `read_back_default` and is neither cut to fit here nor counted: the
    dispatch settles it (serve/run/readback.py:settle_default_window), where it either rides
    as a glimpse with the whole buffer staged, or is kept as asked and cut past the budget.

    A readback is never refused for its size: one past the per-buffer cap keeps the cap's first
    values, and one past the result leg's budget is cut to it (:func:`cut_readback`), each cut
    buffer marked ``read_back_cut``. `gated=False` with `returns_values=False` cuts nothing, so
    the readback preview can replay picks from the plan's own readback."""
    spec2 = [dict(a) for a in args_spec]
    meta2 = [dict(m) for m in meta]
    # args a cut already settled (the readback preview replays a pick from them) start again
    # from what was asked, so another pick is never marked with this one's cut
    for pi, m in enumerate(meta2):
        if "read_back_asked" in m:
            spec2[pi]["read_back"] = m["read_back"] = m.pop("read_back_asked")
        m.pop("read_back_cut", None)
    # params whose read_back the request or the plan chose; resolved args resolved again (the
    # readback preview replays a pick: serve/run/readback.py) keep those choices, while a fresh
    # signature carries no marks
    explicit_rb = {pi for pi, m in enumerate(meta2)
                   if m.get("read_back_explicit") and not m.get("read_back_selection")}
    pending = set()      # params the request left to the default window, settled at dispatch
    if args_body is not None:
        if not isinstance(args_body, dict):
            return None, None, req400(
                "'args' must be an object {parameter-index: {count} for "
                "buffers | {value} for scalars}")
        args_body, why = normalize_arg_keys(args_body, meta2)
        if why is not None:
            return None, None, req400(why)
        for k, v in args_body.items():
            pi = int(k)
            if not (0 <= pi < len(spec2)):
                return None, None, req400(
                    f"'args' index {pi} is out of range — this kernel has {len(spec2)} parameters: "
                    + param_listing(meta2))
            if not isinstance(v, dict):
                return None, None, req400(_bare_arg_refusal(pi, v, spec2[pi], meta2[pi]))
            a = spec2[pi]
            if a["kind"] == "tensor_map":
                return None, None, req400(
                    f"args[{pi}]: {meta2[pi].get('name')!r} is a CUtensorMap parameter — the "
                    "launch plan binds it (plan_generate {name, function, format: \"toml\", "
                    "comments: true} lists a tensor_map row's keys); a request cannot override it")
            if a["kind"] == "buffer":
                unknown = set(v) - {"count", "read_back", "pack", "elem"}
                if unknown:
                    fills = unknown & _PLAN_FILL_KEYS
                    return None, None, req400(
                        f"args[{pi}]: unknown keys {sorted(unknown)} — a buffer parameter accepts "
                        "'count', 'read_back', 'elem' (an element type, as a plan's dtype) and "
                        "'pack'" + (
                            "; a fill (fill, n, seed, ...) belongs to the launch plan's [args]: "
                            "plan {name, function, source}" if fills else ""),
                        hint=_fill_hint(meta2[pi].get("name") or str(pi), v) if fills else None)
                if "elem" in v:
                    # a launch plan's [args] dtype, before the count is judged in its elements
                    el = v["elem"]
                    if not isinstance(el, str) or el not in _RUN_ELEM_BYTES:
                        return None, None, req400(
                            f"args[{pi}].elem must be one of {sorted(_RUN_ELEM_BYTES)}")
                    if meta2[pi].get("elem") in _RUN_ELEM_BYTES and meta2[pi]["elem"] != el:
                        # vector pointer lanes = its bytes in the new type (float4* as f16: 8),
                        # or 1 when they do not divide
                        pb = int(meta2[pi].get("lanes") or 1) * _RUN_ELEM_BYTES[meta2[pi]["elem"]]
                        eb = _RUN_ELEM_BYTES[el]
                        meta2[pi]["lanes"] = pb // eb if pb % eb == 0 and pb >= eb else 1
                        meta2[pi]["vec_bytes"] = pb
                    a["elem"] = el
                    meta2[pi]["elem"] = el
                pk = v.get("pack")
                if pk is None and "pack" in v:
                    return None, None, req400(
                        f"args[{pi}].pack is null — omit the key, or send {{group, offset, bytes}}")
                if pk is not None:
                    # The dispatch validator enforces group bytes, overlap, alignment and capacity.
                    if not isinstance(pk, dict):
                        return None, None, req400(
                            f"args[{pi}].pack must be an object {{group, offset, bytes}}")
                    punk = set(pk) - {"group", "offset", "bytes"}
                    if punk:
                        return None, None, req400(
                            f"args[{pi}].pack: unknown keys {sorted(punk)} "
                            "(accepted: group, offset, bytes)")
                    pg = pk.get("group")
                    if not isinstance(pg, str) or not pg:
                        return None, None, req400(
                            f"args[{pi}].pack.group must be a non-empty string")
                    for fk, lo in (("offset", 0), ("bytes", 1)):
                        fv = pk.get(fk, 0 if fk == "offset" else None)
                        if isinstance(fv, bool) or not isinstance(fv, int) or fv < lo:
                            return None, None, req400(
                                f"args[{pi}].pack.{fk} must be an int >= {lo} (offsets and sizes "
                                "are stated, never computed)")
                    a["pack"] = {"group": pg, "offset": int(pk.get("offset", 0)),
                                 "bytes": int(pk["bytes"])}
                    meta2[pi]["pack"] = dict(a["pack"])
                # Presence, not truthiness: reading a null as absent would hide that it was ignored.
                for k in ("count", "read_back"):
                    if k in v and v[k] is None:
                        return None, None, req400(
                            f"args[{pi}].{k} is null — omit the key to keep "
                            "the default, or send an integer")
                n = v.get("count")
                if n is None and v.get("read_back") is None and pk is None and "elem" not in v:
                    return None, None, req400(
                        f"args[{pi}] must set 'count', 'read_back' and/or "
                        "'pack' for a buffer parameter")
                if n is not None:
                    # Permissive two-tier gate: before the input model a recipe fill (byte budget)
                    # and real data (element cap) look alike; two_tier_refusal re-runs later.
                    _cap = max(_RUN_MAX_BUF_ELEMS,
                               (caps or {}).get("gen_bytes", _RUN_MAX_GEN_BUF_BYTES)
                               // _RUN_ELEM_BYTES.get(a["elem"], 8))
                    if (not isinstance(n, int) or isinstance(n, bool) or not 1 <= n <= _cap):
                        return None, None, req400(
                            f"args[{pi}].count must be an int 1..{_cap} (elements; "
                            f"{_RUN_MAX_BUF_ELEMS} for real-data buffers — the byte budget "
                            "KSCOPE_MAX_GEN_BUF_BYTES only covers worker-generated fills)")
                    a["count"] = n
                    a["read_back"] = min(a["read_back"], n)
                    meta2[pi]["count"] = n
                    meta2[pi]["read_back"] = a["read_back"]
                    # a table's length is derived; _settle_page_side holds a stated one to it
                    a["_count_requested"] = n
                rb = v.get("read_back")
                if rb is not None:
                    if (not isinstance(rb, int) or isinstance(rb, bool) or rb < 0):
                        return None, None, req400(
                            f"args[{pi}].read_back must be an int 0..{_RUN_MAX_READBACK} (elements "
                            "captured back to the panes; 0 = skip this buffer)")
                    a["read_back"] = min(rb, a["count"])
                    meta2[pi]["read_back"] = a["read_back"]
                    # The head shrink never touches a capture the request or the plan chose.
                    meta2[pi]["read_back_explicit"] = True
                    explicit_rb.add(pi)
            else:
                if v in ({"gpu_id": True}, {"num_gpu": True}):
                    key = next(iter(v))
                    if a["ctype"] not in ("i32", "u32", "i64", "u64"):
                        return None, None, req400(f"args[{pi}]: {key} requires an integer scalar")
                    a.update(value=0, **{key: True})
                    meta2[pi].update(value=0, **{key: True})
                    continue
                unknown = set(v) - {"value"}
                if unknown:
                    return None, None, req400(
                        f"args[{pi}]: unknown keys {sorted(unknown)} — a "
                        "scalar parameter accepts only 'value', for example {value: 4096}")
                val = v.get("value")
                ct = a["ctype"]
                if ct in _RUN_SCALAR_RANGE:
                    lo, hi = _RUN_SCALAR_RANGE[ct]
                    if (not isinstance(val, int) or isinstance(val, bool) or not lo <= val <= hi):
                        return None, None, req400(
                            f"args[{pi}].value must be an int {lo}..{hi} "
                            f"for {ct} parameter {meta2[pi]['name']!r}")
                else:
                    if (not isinstance(val, (int, float))
                            or isinstance(val, bool)
                            or not math.isfinite(val)):
                        return None, None, req400(
                            f"args[{pi}].value must be a finite number for "
                            f"{ct} parameter {meta2[pi]['name']!r}")
                    val = float(val)
                a["value"] = val
                meta2[pi]["value"] = val
    if readback_elements is not None:
        # One grammar (abi.readback_pick): "plan", an element count, or a percent.
        if not isinstance(readback_elements, dict):
            return None, None, req400(f"readback_elements must be {_READBACK_PICK_DOC}")
        # A key that is not a side names one buffer, which takes its own pick (an agent in a study
        # sent {stamps: 77108} and was refused). A buffer named like a side is that side's.
        by_name = {m.get("name"): pi for pi, (a, m) in enumerate(zip(spec2, meta2))
                   if a["kind"] == "buffer" and m.get("name") not in ("inputs", "outputs")}
        unknown = sorted(str(k) for k in set(readback_elements) - {"inputs", "outputs"}
                         if k not in by_name)
        if unknown:
            return None, None, req400(
                f"readback_elements: unknown key(s) {unknown}; it is {_READBACK_PICK_DOC}: "
                f"{_READBACK_PICK_MORE}, and a side left out reads as \"plan\" (buffers: "
                f"{sorted(map(str, by_name))})" + names_unknown_note(meta2))
        # a side left out is the plan's ({"outputs": "100%"} alone was refused once)
        readback_elements = {"inputs": "plan", "outputs": "plan", **readback_elements}
        picks = {k: _readback_pick(v) for k, v in readback_elements.items()}
        bad = [k for k in readback_elements if picks[k] is None]
        if bad:
            return None, None, req400(
                f"readback_elements.{bad[0]} is {readback_elements[bad[0]]!r}; readback_elements "
                f"is {_READBACK_PICK_DOC}: {_READBACK_PICK_MORE}")
        own = {by_name[k]: k for k in readback_elements if k not in ("inputs", "outputs")}
        for pi, (a, m) in enumerate(zip(spec2, meta2)):
            if a["kind"] != "buffer":
                continue
            side = own.get(pi) or side_of(m)
            how, num = picks[side]
            if how == "plan":
                if pi not in explicit_rb and int(a.get("read_back", 0)) > 0:
                    # the window of the buffer as sized now: the signature derived its readback
                    # before a request or plan count resized it
                    a["read_back"] = m["read_back"] = min(int(a["count"]), _READBACK_ELEMS)
                    m["read_back_default"] = True
                    pending.add(pi)
                continue
            count = int(a["count"])
            rb = ((count * num + 99) // 100 if how == "pct" else min(count, num))
            a["read_back"] = m["read_back"] = rb
            m.pop("read_back_default", None)
            m["read_back_explicit"] = True
            m["read_back_selection"] = str(readback_elements[side])
            explicit_rb.add(pi)
    # the per-buffer cap holds whether or not values ride the result leg: a capture past it
    # keeps the cap's first values. One buffer never brings back more than the budget either
    # (sasspatch _buffer_readback_refusal), whatever its element size.
    if gated:
        for pi in explicit_rb:
            cap_to_buffer(spec2[pi], meta2[pi])
    err = total_alloc_refusal(spec2, meta2, caps)
    if err is not None:
        return None, None, err
    # The result leg's budget: every captured buffer of every side rides one MCP
    # response. Only when values ride: trace and NCU return none.
    # charged (abi.readback_charge): a 1-byte value counts as 2, because memory follows values
    def _rb_total():
        return (sum(a["read_back"] * _readback_charge(a["elem"])
                    for pi, a in enumerate(spec2)
                    if a["kind"] == "buffer" and pi not in pending) * max(1, sides)
                if returns_values else 0)
    budget = _rb_budget()
    if _rb_total() > budget:
        # cut to the budget in CUT_ORDER: the inputs give way before the outputs, and on each
        # side a capture nobody asked for before an asked one. A buffer the host judges against
        # an expected is read whole (launch/layers.py), so it gives way last, in the dispatch's
        # cut. A packed buffer may ride a volume return, which only the dispatch knows, so its
        # cut is the dispatch's (serve/run/readback.py cut_to_budget), and it is not counted here.
        def unpacked() -> int:
            return (sum(a["read_back"] * _readback_charge(a["elem"])
                        for pi, a in enumerate(spec2) if a["kind"] == "buffer"
                        and pi not in pending and not isinstance(a.get("pack"), dict))
                    * max(1, sides))
        cut_readback(spec2, meta2, lambda: unpacked() > budget,
                     movable=[pi for pi, a in enumerate(spec2) if a["kind"] == "buffer"
                              and pi not in pending and not isinstance(a.get("pack"), dict)
                              and not meta2[pi].get("read_back_host_judged")])
    return spec2, meta2, None


# A readback past its limit gives way in this order: the inputs first, so the outputs, which a
# run is for, keep the most, and on each side a capture nobody asked for (the signature's) before
# one the request, the plan or a pick asked for. A run is never refused for its readback size.
CUT_ORDER = (("inputs", False), ("inputs", True), ("outputs", False), ("outputs", True))


def cap_to_buffer(a: dict, m: dict) -> None:
    """Cut one buffer's capture, in place, to the most one buffer brings back: the per-buffer
    cap, and the result leg's budget at what the cut charges a value (abi.readback_charge). A cut
    is marked ``read_back_cut`` "buffer", and ``read_back_asked`` keeps what it asked."""
    cap = min(_RUN_MAX_READBACK, _rb_budget() // _readback_charge(a["elem"]))
    if int(a.get("read_back") or 0) > cap:
        m.setdefault("read_back_asked", a["read_back"])
        a["read_back"] = m["read_back"] = cap
        m["read_back_cut"] = "buffer"


def side_of(m: dict) -> str:
    """The save line's side of a buffer: "inputs" for the plan's inputs, "outputs" for the rest."""
    return "inputs" if m.get("role") == "input" else "outputs"


def largest_fit(hi: int, fits: Callable[[int], bool]) -> int:
    """The largest ``n`` in 0..hi for which ``fits(n)`` holds, 0 when none does. ``fits`` is
    monotone, because a smaller count never brings back more."""
    lo = 0
    if not fits(0):
        return 0
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if fits(mid):
            lo = mid
        else:
            hi = mid - 1
    return lo


def cut_readback(spec: list, meta: list, over: Callable[[], bool], *,
                 movable: Iterable[int]) -> None:
    """Cut the readback of the ``movable`` buffers, in place, while ``over()`` holds: each tier
    of CUT_ORDER (a side, and whether the capture was asked for) is capped at the largest count
    that brings the run under, so each of its buffers keeps at most that many first values, and
    the next tier is cut only once the one before keeps none. Each buffer cut is marked
    ``read_back_cut`` "budget", and ``read_back_asked`` keeps what it asked."""
    movable = sorted(set(movable))
    for side, explicit in CUT_ORDER:
        if not over():
            return
        asked = {pi: int(spec[pi].get("read_back") or 0) for pi in movable
                 if side_of(meta[pi]) == side
                 and bool(meta[pi].get("read_back_explicit")) == explicit
                 and int(spec[pi].get("read_back") or 0) > 0}
        if not asked:
            continue

        def cap(n: int) -> bool:
            for pi, rb in asked.items():
                spec[pi]["read_back"] = min(rb, n)
            return not over()
        cap(largest_fit(max(asked.values()), cap))
        for pi, rb in asked.items():
            if spec[pi]["read_back"] < rb:
                meta[pi].setdefault("read_back_asked", rb)
                meta[pi]["read_back"] = spec[pi]["read_back"]
                meta[pi]["read_back_cut"] = "budget"
