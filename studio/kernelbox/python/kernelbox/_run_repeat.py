"""Plan launchers, reference runs, repeat runs with their judges, and numscope
truth for run_cubin@1."""
from __future__ import annotations

import hashlib
import json
import math
import time

from typing import Any

from ._run_buffers import (
    NUMSCOPE_KEYS, _apply_output_seeds, _clone_bytes, _copy_bytes, _device_sha256, _seed_identity,
    check_numscope_truth_reference, check_numscope_truth_spec,
    numscope_truth_outputs, zero_cuda_tensors,
)
from ._run_returns import probe_outputs


def _plan_launcher(torch, session, payload, resolved, per_step, plan_vars, ni, n,
                   views_fn):
    """One closure that launches the resolved plan once, for the first run and
    every repeat alike. Returns ``(launch, reads_box)``; ``reads_box`` holds
    the last launch's module-global reads."""
    if getattr(session, 'gpu_count', 1) > 1:
        if payload.get('per_step_dispatch'):
            raise ValueError("multi-GPU plans require per_step_dispatch=false so "
                             "helper buffers survive between steps")
        # Preparing each step separately would replicate GPU zero's outputs
        # again and could join a helper that is still running in the background.
        per_step = False
    stop = payload.get("background_stop")
    if stop is not None and (not isinstance(stop, dict) or isinstance(stop.get("output"), bool)
                             or not isinstance(stop.get("output"), int)):
        raise ValueError("payload.background_stop must be {'output': <index>}")
    reads_box: dict = {}

    # global reads are keyed "name#<step>" when several steps read the symbol
    readers = _global_readers(resolved)

    def _key(name, step):
        return name if len(readers.get(name, [])) <= 1 else f"{name}#{step}"

    def launch():
        acc: dict = {}
        if per_step:
            o = None
            for i, st in enumerate(resolved):
                # same-cubin/different-func plans need the (hash, func) lookup
                session._last_cubin_hash = None
                # only step 0 clears by default, so an intermediate a later
                # step reads survives, as in run_steps(resolved)
                if i and "clear_outputs" not in st:
                    st = {**st, "clear_outputs": False}
                o = session.run_steps([st], *ni, n=n, output_vars=plan_vars)
                for nm, b in (getattr(session, "last_global_reads", None) or {}).items():
                    acc[_key(nm, i)] = b
        else:
            o = session.run_steps(resolved, *ni, n=n, output_vars=plan_vars)
            by_step = getattr(session, "last_global_reads_by_step", None)
            if by_step:
                for i, reads in by_step:
                    for nm, b in reads.items():
                        acc[_key(nm, i)] = b
            else:
                acc.update(getattr(session, "last_global_reads", None) or {})
        if stop is not None:
            views = views_fn()
            idx = int(stop["output"])
            if not (0 <= idx < len(views)):
                raise ValueError(f"payload.background_stop.output {idx} is out of range")
            if getattr(session, 'gpu_count', 1) > 1:
                session._stop_background_output(idx)
            else:
                _bytes_view(torch, views[idx]).fill_(1)
                _cuda_sync(torch)
            session.sync()
        reads_box.clear()
        reads_box.update(acc)
        return o if isinstance(o, tuple) else (o,)

    # relaunch() records the worker requests of the first launch() and
    # replays them later, so plan dispatch runs once per item. The tape holds
    # worker requests only, so a replay re-copies the inputs itself
    # (refresh_inputs) or an input a run overwrote would stay overwritten.
    # Background steps, a stop flag or a void tape keep launch().
    replayable = (stop is None and not any(st.get("background") for st in resolved)
                  and all(callable(getattr(session, m, None))
                          for m in ("tape_start", "tape_stop", "replay_tape"))
                  and (not ni or callable(getattr(session, "refresh_inputs", None))))
    tape_box = {"tape": None, "state": "untried" if replayable else "off"}

    def relaunch():
        if tape_box["state"] == "off":
            return launch()
        if tape_box["state"] == "untried":
            session.tape_start()
            try:
                o = launch()
            finally:
                tape = session.tape_stop()
            n_runs = sum(1 for e in tape if e[0] == "run") if tape else 0
            if tape and n_runs == len(resolved):
                tape_box["tape"], tape_box["state"] = tape, "recorded"
            else:
                tape_box["state"] = "off"
            return o
        refresh = {}
        if ni and per_step:
            refresh["before_run"] = lambda: session.refresh_inputs(ni)
        elif ni:
            session.refresh_inputs(ni)
        acc: dict = {}
        for ordinal, step, reads in session.replay_tape(tape_box["tape"], skip_sync=True,
                                                        **refresh):
            # per-step dispatch records every step as step 0 of its own call
            plan_i = ordinal if per_step else step
            for nm, b in reads.items():
                acc[_key(nm, plan_i)] = b
        reads_box.clear()
        reads_box.update(acc)
        return tuple(views_fn())

    launch.relaunch = relaunch
    launch.tape_state = lambda: tape_box["state"]
    return launch, reads_box


def _refs_for(ctx, idx, payload):
    """``(ctx, idx)`` when the item names or is named by a reference, else
    None so legacy callers keep the legacy call shape."""
    if ctx is None:
        return None
    names = bool(batch_reference_items(payload))
    return (ctx, idx) if (names or idx in ctx["keep"]) else None


def _kw(**kwargs):
    return {k: v for k, v in kwargs.items() if v is not None}


def _refs_keep(refs) -> bool:
    return refs is not None and refs[1] in refs[0]["keep"]


def _register_reference(refs, post, reads_box, resolved=None, os_=None,
                        unavailable=None) -> None:
    if _refs_keep(refs):
        refs[0]["references"][refs[1]] = {
            "outputs": list(post), "globals": dict(reads_box),
            # output index -> why no copy of it was kept (it did not fit)
            "unavailable": dict(unavailable or {}),
            "plan_reads": _global_read_keys(resolved),
            # a tolerance compare needs the same type on both sides
            "dtypes": None if os_ is None else [dt for dt, _ in os_]}


def check_reference_outputs(k, n_ref_outputs, judged, *,
                            label: str = "payload.repeat") -> None:
    """Reference item ``k`` must have every judged output (paired by index).
    The MCP router calls it at submit time so both layers refuse alike."""
    n = int(n_ref_outputs)
    bad = [i for i in judged if i >= n]
    if bad:
        raise ValueError(
            f"{label}.reference: item {k} has {n} output{'' if n == 1 else 's'}, "
            f"and this item judges outputs {bad}: the compare pairs the "
            "outputs by index, so list in repeat.outputs only the indices "
            "both items have")


def _resolve_reference(ref_spec, refs, judged) -> dict:
    if not isinstance(ref_spec, dict) or "item" not in ref_spec:
        raise ValueError("payload.repeat.reference must be {'item': <index of an "
                         "earlier item of this batch>}")
    k = ref_spec["item"]
    if refs is None:
        raise ValueError(f"payload.repeat.reference names batch item {k!r}, but this "
                         "payload did not run as part of a batch")
    ctx, me = refs
    if isinstance(k, bool) or not isinstance(k, int) or not (0 <= k < me):
        raise ValueError("payload.repeat.reference.item must be an EARLIER item of "
                         f"this batch (0..{me - 1}), got {k!r}")
    rec = ctx["references"].get(k)
    if rec is None:
        if k in ctx.get("failed", ()):
            raise ValueError(f"item {k} failed (see its error), so "
                             "payload.repeat.reference has none of its outputs "
                             "to compare with")
        raise ValueError(f"payload.repeat.reference: item {k} recorded no outputs "
                         "(it failed before its first run completed)")
    check_reference_outputs(k, len(rec["outputs"]), judged)
    dtypes = rec.get("dtypes")
    return {"item": k, "outputs": {i: rec["outputs"][i] for i in judged},
            "globals": rec["globals"],
            "dtypes": None if dtypes is None else {i: dtypes[i] for i in judged}}


def _note_reference_outcome(ctx, idx, result) -> None:
    """Mark item ``idx`` failed when a later item names it and it did not
    pass, so that item reports the reference failure first; and free every
    kept copy no unfinished item reads, so a reference's GPU memory is not
    held through the rest of the batch."""
    if ctx is None:
        return
    for k, waiting in (ctx.get("readers") or {}).items():
        waiting.discard(idx)
        if not waiting:            # every reader is done, even one refused before ``k`` ran
            rec = ctx["references"].pop(k, None)
            if rec is not None and rec.get("outputs"):
                zero_cuda_tensors(None, rec["outputs"], sync=True)
    if idx not in ctx["keep"]:
        return
    if isinstance(result, (str, bytes)):
        try:
            result = json.loads(result)
        except ValueError:
            result = None
    if not (isinstance(result, dict) and result.get("ok") is True):
        ctx.setdefault("failed", set()).add(idx)


def _batch_reference_targets(payloads) -> set:
    keep = set()
    for i, pl in enumerate(payloads):
        for k in batch_reference_items(pl):
            if isinstance(k, int) and not isinstance(k, bool) and 0 <= k < i:
                keep.add(k)
    return keep


def _batch_reference_outputs(payloads) -> dict:
    """``{item: output indices}`` to keep of each named item, None for all of them: a repeat or a
    numscope truth reads them all, an ``outputs[].reference`` only the output it names, so a
    reference run keeps a copy of its compared outputs and none of its inputs."""
    named: dict = {}
    for i, pl in enumerate(payloads):
        if not isinstance(pl, dict):
            continue
        for spec in (repeat_reference(pl), numscope_truth(pl)):
            k = spec.get("item") if isinstance(spec, dict) else None
            if isinstance(k, int) and not isinstance(k, bool) and 0 <= k < i:
                named[k] = None
        for spec in output_references(pl):
            k, j = spec.get("item"), spec.get("output")
            if (isinstance(k, int) and not isinstance(k, bool) and 0 <= k < i
                    and isinstance(j, int) and not isinstance(j, bool)):
                if k not in named:
                    named[k] = set()
                if named[k] is not None:
                    named[k].add(j)
    return named


def new_refs_ctx(payloads) -> dict:
    """The batch's reference bookkeeping: which items keep their first run's outputs, which of
    those outputs, and the items still to read each (its copy is freed once they are all done,
    in whatever order they finish: a group stores a refused item's result before it runs)."""
    keep_outputs = _batch_reference_outputs(payloads)
    readers: dict = {k: set() for k in keep_outputs}
    for i, pl in enumerate(payloads):
        for k in (batch_reference_items(pl) if isinstance(pl, dict) else ()):
            if k in readers and isinstance(k, int) and not isinstance(k, bool) and k < i:
                readers[k].add(i)
    return {"references": {}, "keep": set(keep_outputs), "keep_outputs": keep_outputs,
            "readers": readers}


def _kept_outputs(refs, judged) -> "set | None":
    """The output indices an item copies after its first run, None for every one: its own
    repeat's judged outputs, and what later items read of it."""
    own = set(judged or ())
    if not _refs_keep(refs):
        return own
    named = refs[0].get("keep_outputs", {}).get(refs[1])
    return None if named is None else own | named


def _reference_only(refs, payload) -> bool:
    """Whether an item keeps outputs only for later items' ``outputs[].reference``: a copy that
    does not fit then costs only those compares, never the item's own run."""
    return (payload.get("repeat") is None and _refs_keep(refs)
            and refs[0].get("keep_outputs", {}).get(refs[1]) is not None)


def reference_compares(torch, refs, outputs_norm, out, os_) -> "list | None":
    """``outputs[].reference``: every element of each named output against the same-index output
    of the earlier item's first run, judged by ``compare_tensors`` with the reference's
    tolerance. One entry per output (None where none was asked), or None when no output asked.
    A reference that cannot be compared says why in the entry's ``error`` and judges nothing;
    it never fails the run, whose own verdict stands."""
    from ._run_returns import ELEM_BYTES, compare_tensors
    specs = [o.get("reference") for o in outputs_norm]
    if not any(s is not None for s in specs):
        return None
    entries: list = []
    for i, spec in enumerate(specs):
        if spec is None:
            entries.append(None)
            continue
        k, j = spec["item"], spec["output"]
        ent = {"item": k, "output": j, "atol": spec["atol"], "rtol": spec["rtol"]}
        why = None
        rec = None
        if refs is None:
            why = "this item did not run as part of a batch, so there is no earlier item to compare with"
        elif not 0 <= k < refs[1]:
            why = "the reference item does not run before this one in the batch"
        else:
            rec = refs[0]["references"].get(k)
            if rec is None:
                why = ("the reference item failed (see its error), so it has no outputs to compare with"
                       if k in refs[0].get("failed", ()) else
                       "the reference item recorded no outputs: it failed before its first run completed")
        if why is None:
            unavailable = (rec.get("unavailable") or {}).get(j)
            ref_t = rec["outputs"][j] if j < len(rec["outputs"]) else None
            dtypes = rec.get("dtypes")
            dt, count = os_[i]
            theirs = dtypes[j] if dtypes is not None and j < len(dtypes) else None
            size = torch.empty(0, dtype=dt).element_size()
            if unavailable:
                why = unavailable
            elif ref_t is None:
                why = f"the reference item kept no copy of its outputs[{j}]"
            elif theirs is not None and theirs != dt:
                why = (f"outputs[{i}] is {str(dt).replace('torch.', '')} here and "
                       f"{str(theirs).replace('torch.', '')} in the reference item: a tolerance "
                       "compare reads both buffers as one element type")
            elif spec.get("elem") is not None and ELEM_BYTES[spec["elem"]] != size:
                why = (f"outputs[{i}] holds {size}-byte elements, so it cannot hold "
                       f"{spec['elem']}")
            elif int(ref_t.numel()) != int(count) * size:
                why = (f"outputs[{i}] has {int(count)} elements here and "
                       f"{int(ref_t.numel()) // size} in the reference item: they are compared "
                       "element by element")
        if why is None:
            try:
                t = out[i]
                exp = ref_t.view(t.dtype).reshape(t.shape)
                if exp.device != t.device:
                    exp = exp.to(t.device)
                ent.update(compare_tensors(torch, t, exp, atol=spec["atol"], rtol=spec["rtol"],
                                           elem=spec.get("elem"),
                                           argmax_row=spec.get("argmax_row")))
            except Exception as exc:  # judged nothing: the serve's verdict says why
                why = f"the compare could not run on the GPU server: {type(exc).__name__}: {exc}"[:300]
        if why is not None:
            ent.update(ok=None, error=why)
        entries.append(ent)
    return entries


def _repeat_judged(payload, outputs_norm) -> "list | None":
    """The output indices a repeat judges, or None without a repeat."""
    rep = payload.get("repeat")
    if not isinstance(rep, dict):
        return None
    probes = probe_outputs(outputs_norm)
    default = [i for i, o in enumerate(outputs_norm)
               if (o.get("return") or {}).get("mode", "inline") != "none"
               and i not in probes]
    judged = rep.get("outputs", default)
    named = [i for i in judged if i in probes] if isinstance(judged, list) else []
    if named:
        raise ValueError(
            f"payload.repeat.outputs names outputs {named}, which have role "
            "probe: a probe changes every launch, so a repeat cannot judge "
            "it; leave it out of repeat.outputs")
    return list(judged)


def _repeat_preflight(payload, outputs_norm, plan, refs) -> None:
    """Every repeat refusal that needs only the payload, before anything is
    allocated: a refusal after queued GPU work once took the shared context down."""
    judged = check_repeat_payload(payload, outputs_norm, plan)
    if judged is None:
        return
    ref = payload["repeat"].get("reference")
    if ref is not None:
        _resolve_reference(ref, refs, judged)


def _numscope_preflight(payload, outputs_norm, refs) -> "dict | None":
    """Every numscope refusal that needs only the payload and the batch,
    before a session exists. Returns ``{"item": k, "outputs": [...]}`` for a
    truth, else None. A truth item that failed before its first run costs
    only the numscope cases, not the run."""
    ns = payload.get("numscope")
    if not isinstance(ns, dict):
        return None
    unknown = sorted(set(ns) - NUMSCOPE_KEYS)
    if unknown:
        raise ValueError(f"payload.numscope has unknown keys {unknown}; "
                         f"allowed keys: {sorted(NUMSCOPE_KEYS)}")
    truth = ns.get("truth")
    if truth is None:
        return None
    check_numscope_truth_spec(truth)
    outs = numscope_truth_outputs(truth, outputs_norm)
    k = truth["item"]
    if refs is None:
        raise ValueError(f"payload.numscope.truth names batch item {k}, but "
                         "this payload did not run as part of a batch")
    ctx, me = refs
    if k >= me:
        span = f"0..{me - 1}" if me else "none here: this is the first item"
        raise ValueError("payload.numscope.truth.item must be an EARLIER item "
                         f"of this batch ({span}), got {k}")
    rec = ctx["references"].get(k)
    if rec is not None:
        check_numscope_truth_reference(k, len(rec["outputs"]), outs)
    return {"item": k, "outputs": outs}


def _numscope_truth_layout_check(torch, truth, os_, refs) -> None:
    """Truth refusals that need the resolved outputs, before any launch: each
    compared output has item k's dtype and element count."""
    if truth is None:
        return
    k = truth["item"]
    rec = refs[0]["references"].get(k)
    if rec is None:
        return
    theirs_all = rec.get("dtypes")
    for i in truth["outputs"]:
        dt, count = os_[i]
        theirs = theirs_all[i] if theirs_all is not None else None
        if theirs is not None and theirs != dt:
            def name(d):
                return str(d).replace("torch.", "")
            raise ValueError(
                f"payload.numscope.truth: outputs[{i}] is {name(dt)} here and "
                f"{name(theirs)} in item {k}: numscope compares numbers of "
                "one type")
        size = torch.empty(0, dtype=dt).element_size()
        ref_bytes = int(rec["outputs"][i].numel())
        if ref_bytes != int(count) * size:
            raise ValueError(
                f"payload.numscope.truth: outputs[{i}] has {int(count)} "
                f"elements here and {ref_bytes // size} in item {k}: numscope "
                "compares element by element")


def refuse_repeat_scratch(plan, *, label: str = "payload.repeat") -> None:
    """A repeat restores outputs, never worker scratch."""
    if _plan_addresses_scratch(plan):
        raise ValueError(f"{label} does not restore worker scratch: a "
                         "plan that hands a kernel scratch ({'ptr': 'scratch'} "
                         "or a tma_desc of kind 'scratch') cannot be repeated "
                         "from the same start state")


def check_repeat_payload(payload, outputs_norm, plan, *,
                         label: str = "payload.repeat") -> "list | None":
    """The repeat refusals that need only this item; returns the judged output
    indices, or None without a repeat. Torch-free: the router runs it at submit time."""
    if payload.get("repeat") is None:
        return None
    normalize_repeat_spec(payload["repeat"], label=label)
    judged = _repeat_judged(payload, outputs_norm)
    n = len(outputs_norm)
    if any(i >= n for i in judged):
        raise ValueError(f"{label}.outputs must be a list of output indices "
                         f"below {n} (this item has {n} "
                         f"output{'' if n == 1 else 's'}), got {judged}")
    if not judged:
        raise ValueError(f"{label} has no judged output (every return mode is "
                         "none, or repeat.outputs is empty): nothing to compare")
    refuse_repeat_scratch(plan, label=label)
    return judged


def _global_readers(steps) -> dict:
    """{symbol: [step index, ...]} of the steps that read a module global."""
    readers: dict = {}
    for i, st in enumerate(steps or []):
        for g in (st.get("globals") or []) if isinstance(st, dict) else []:
            if isinstance(g, dict) and ("read" in g or g.get("op") == "read"):
                readers.setdefault(g.get("name"), []).append(i)
    return readers


def _global_read_keys(steps) -> set:
    """The keys global reads come back under: name, or name#step when several steps read it."""
    return {name if len(idx) <= 1 else f"{name}#{i}"
            for name, idx in _global_readers(steps).items() for i in idx}


def _repeat_layout_check(torch, payload, os_, outputs_norm, refs, *, plan,
                         ni, n) -> None:
    """Repeat refusals that need the resolved outputs, before the arenas are
    allocated: every output must restore through a zero-copy view."""
    if payload.get("repeat") is None:
        return
    from ._output_buffers import _TORCH_DTYPE_TO_TYPESTR
    bad = [i for i, (dt, _) in enumerate(os_) if dt not in _TORCH_DTYPE_TO_TYPESTR]
    if bad:
        raise ValueError(f"payload.repeat needs zero-copy output dtypes; outputs {bad} "
                         "are copy-backed (bfloat16): widen them (int16 for the bytes)")
    ref = payload["repeat"].get("reference")
    if ref is None:
        return
    judged = _repeat_judged(payload, outputs_norm)
    rec = _resolve_reference(ref, refs, judged)
    if _repeat_tolerance(payload["repeat"]) is not None:
        keys = _tolerance_keys(payload["repeat"])
        _refuse_tolerance_dtypes(torch, judged, os_, keys)
        _refuse_tolerance_type_mismatch(judged, os_, rec, ref["item"], keys)
    # the globals each item's enabled steps read; the actual reads are
    # compared again after the first run
    from .launch_plan import enabled_step_specs
    theirs = refs[0]["references"][ref["item"]].get("plan_reads", set())
    mine = _global_read_keys(enabled_step_specs(plan, list(ni), n))
    if theirs != mine:
        raise ValueError(
            f"payload.repeat.reference: the reference item read module globals "
            f"{sorted(theirs)} and this item reads {sorted(mine)}; both items "
            f"must read the same symbols for the compare to cover them")
    for i in judged:
        dt, count = os_[i]
        nbytes = int(count) * torch.empty(0, dtype=dt).element_size()
        if rec["outputs"][i].numel() != nbytes:
            raise ValueError(f"payload.repeat.reference: outputs[{i}] is {nbytes} "
                             f"bytes, the reference has {rec['outputs'][i].numel()}")


def _repeat_phase(torch, session, payload, *, os_, seeds, outputs_norm, post,
                  launch, reads_box, plan, refs, _seed_resolver=None,
                  timings=None, seed_echo=None) -> dict:
    """Restore every output to its start state, then restore + relaunch
    ``runs - 1`` times and judge the bytes (_repeat_runs). ``post`` holds the
    first run's bytes per output. ``timings`` gets the loop's cost split."""
    views = session._current_outputs(os_)
    seeded = {i for i, _ in seeds}
    if timings is None:
        timings = {}

    def _same_seeds(echoes):
        # A re-written seed must be the first run's bytes: a staged file can
        # change between reads, and differing start states would pass a
        # deterministic kernel off as unstable.
        for i, _ in seeds:
            want = (seed_echo[i] if seed_echo is not None and i < len(seed_echo)
                    else None) or first_echo.setdefault(i, echoes[i])
            if _seed_identity(echoes[i]) != _seed_identity(want):
                raise ValueError(
                    f"outputs[{i}].seed changed during the repeat ("
                    f"{str(_seed_identity(want)[1])[:23]}… then "
                    f"{str(_seed_identity(echoes[i])[1])[:23]}…): the runs "
                    f"cannot start from the same state")

    first_echo: dict = {}

    def _restore(snap=None):
        if snap is None:
            for i, v in enumerate(views):
                if i not in seeded:
                    v.zero_()
            if seeds:
                echoes = _apply_output_seeds(
                    torch, views, seeds, profile={"buffers": []},
                    seed_resolver=_seed_resolver)
                _same_seeds(echoes)
        else:
            for v, sv in zip(views, snap):
                _copy_bytes(torch, v, sv)
        # The judge's compares read the views on our stream and the worker's
        # next launch writes them on its own, in another process: only a sync
        # orders the two.
        _cuda_sync(torch)
        if getattr(session, "gpu_count", 1) > 1:
            session._replicate_pending = True

    # Every output is restored before every run: a device copy from a snapshot
    # up to _MAX_REPEAT_SNAPSHOT_BYTES, else the start state written again.
    # Restoring only what the first run wrote let a rare later run's writes
    # (a race's evidence buffer) leak into every run after it.
    total = sum(v.numel() * v.element_size() for v in views)
    refuse_repeat_scratch(plan)
    rep_spec = payload["repeat"]
    if not isinstance(rep_spec, dict):
        raise ValueError("payload.repeat must be a dict")
    # probes are left out; naming one was refused at preflight
    judged = _repeat_judged(payload, outputs_norm)
    _restore()
    snapshot = ([_clone_bytes(torch, v) for v in views]
                if total <= _MAX_REPEAT_SNAPSHOT_BYTES else None)
    first_bytes = {i: post[i] for i in range(len(post))
                   if isinstance(judged, list) and i in judged
                   and post[i] is not None}
    first_globals = dict(reads_box)
    reference = None
    if rep_spec.get("reference") is not None:
        reference = _resolve_reference(rep_spec["reference"], refs,
                                       judged if isinstance(judged, list) else [])

    relaunch = getattr(launch, "relaunch", launch)
    restore_s = [0.0]

    def _run_once():
        t0 = time.monotonic()
        _restore(snapshot)
        restore_s[0] += time.monotonic() - t0
        return relaunch()

    try:
        res = _repeat_runs(
            torch, views, tuple(views), _run_once, rep_spec,
            judged_default=judged, out_specs=os_,
            first_bytes=first_bytes, reference=reference,
            first_globals=first_globals, read_globals=lambda: dict(reads_box),
            timings=timings)
    finally:
        if snapshot:
            zero_cuda_tensors(torch, snapshot, sync=True)
    timings["repeat_restore_s"] = round(restore_s[0], 4)
    timings["repeat_launch_s"] = round(
        max(0.0, timings.get("repeat_run_s", 0.0) - restore_s[0]), 4)
    timings.pop("repeat_run_s", None)
    tape_state = getattr(launch, "tape_state", None)
    if tape_state is not None:
        timings["repeat_tape"] = tape_state()
    res["restored_outputs"] = list(range(len(views)))
    return res


_MAX_REPEAT_RUNS = 10_000


_MAX_REPEAT_SNAPSHOT_BYTES = 2 << 30


def _bytes_view(torch, t):
    """Flat uint8 view: equal NaN bits compare equal, on the GPU, in one pass."""
    return t.detach().reshape(-1).contiguous().view(torch.uint8)


def _refuse_bench_with_globals(bench, steps, *, label: str = "payload") -> None:
    """The bench launchers carry neither a step's ``globals`` ops nor
    ``background``, so timing such a plan would time the wrong thing.
    Request-only: the router runs it at submit time too."""
    if bench is None:
        return
    for i, st in enumerate(steps or []):
        if isinstance(st, dict) and (st.get("globals") or st.get("background")):
            raise ValueError(f"{label}.benchmark cannot time a plan whose "
                             f"step[{i}] has globals ops or background: "
                             f"true (the timed launchers do not carry them); "
                             "drop the benchmark, or time a plan without them")


def _cuda_sync(torch) -> None:
    """Restore copies run on our stream and the worker's launch on its own;
    join before relaunching. A no-op without CUDA."""
    if torch.cuda.is_available():
        torch.cuda.synchronize()


# larger buffers compare slice by slice, keeping temporaries small
_DIFF_SLICE_BYTES = 256 << 20


def _diff_words(torch, a, b):
    """Differing 32-bit words (bytes when not a multiple of 4), as a 0-dim
    device tensor so the caller can batch the sync."""
    if a.numel() != b.numel():
        return torch.full((), max(a.numel(), b.numel()) // 4 or 1,
                          dtype=torch.int64, device=a.device)
    words = a.numel() % 4 == 0 and a.numel() > 0

    def count(x, y):
        if words:
            return (x.view(torch.int32) != y.view(torch.int32)).sum()
        return (x != y).sum()

    n = a.numel()
    if n <= _DIFF_SLICE_BYTES:
        return count(a, b)
    total = torch.zeros((), dtype=torch.int64, device=a.device)
    for lo in range(0, n, _DIFF_SLICE_BYTES):    # a multiple of 4: words stay words
        total += count(a[lo:lo + _DIFF_SLICE_BYTES], b[lo:lo + _DIFF_SLICE_BYTES])
    return total


def _diff_words_bytes(a, b) -> int:
    if a is None or b is None or len(a) != len(b):
        return max(len(a or b""), len(b or b"")) // 4 or 1
    if len(a) % 4 == 0:
        import array
        wa, wb = array.array("I", a), array.array("I", b)
        return sum(1 for x, y in zip(wa, wb) if x != y)
    return sum(1 for x, y in zip(a, b) if x != y)


# past this the flat compare buffers give way to a per-output compare
_MAX_REPEAT_FLAT_BYTES = 256 << 20


class _RepeatJudge:
    """Per-run diff counts accumulated on the device with no host sync.

    ``cells[r, 0, j]``: words of output ``judged[j]`` in run ``r`` that differ
    from the first run; ``cells[r, 1, j]``: from the reference (0 without one).
    ``readback()`` is the one host copy."""

    def __init__(self, torch, runs, judged, first, ref_out):
        self.torch = torch
        self.judged = list(judged)
        self.first = first
        self.ref_out = ref_out
        k = len(self.judged)
        dev = first[self.judged[0]].device
        self.cells = torch.zeros((runs, 2, k), dtype=torch.int64, device=dev)
        sizes = [first[i].numel() for i in self.judged]
        self.flat = (all(sz > 0 and sz % 4 == 0 for sz in sizes)
                     and sum(sizes) <= _MAX_REPEAT_FLAT_BYTES)
        if not self.flat:
            return
        # one compare against first run and reference stacked ([m, W] words),
        # then one segment sum per output
        refs = [first[i] for i in self.judged]
        if ref_out is not None:
            refs = refs + [ref_out[i] for i in self.judged]
        self.m = 2 if ref_out is not None else 1
        self.both = torch.stack([torch.cat(refs[:k]).view(torch.int32),
                                 torch.cat(refs[k:]).view(torch.int32)]
                                if self.m == 2 else
                                [torch.cat(refs).view(torch.int32)])
        self.cur = torch.empty(sum(sizes), dtype=torch.uint8, device=dev)
        self.words = [sz // 4 for sz in sizes]
        self.equal = all(w == self.words[0] for w in self.words)
        if not self.equal:
            ends = []
            acc = 0
            for w in self.words:
                acc += w
                ends.append(acc - 1)
            self.ends = torch.tensor(ends, dtype=torch.int64, device=dev)

    def judge(self, r, bufs):
        torch = self.torch
        k = len(self.judged)
        if not self.flat:
            row = self.cells[r]
            for j, i in enumerate(self.judged):
                row[0, j] = _diff_words(torch, bufs[i], self.first[i])
                if self.ref_out is not None:
                    row[1, j] = _diff_words(torch, bufs[i], self.ref_out[i])
            return
        if k == 1:
            cur = bufs[self.judged[0]]
        else:
            cur = torch.cat([bufs[i] for i in self.judged], out=self.cur)
        ne = cur.view(torch.int32).unsqueeze(0) != self.both      # [m, W]
        if self.equal:
            seg = ne.view(self.m, k, self.words[0]).sum(2)           # [m, k]
        else:
            tot = ne.cumsum(1).index_select(1, self.ends)           # [m, k]
            seg = tot.clone()
            seg[:, 1:] -= tot[:, :-1]
        self.cells[r, :self.m] = seg

    def readback(self):
        """[[unstable words per judged output], [wrong words ...]] per run."""
        return self.cells.tolist()


def _repeat_tolerance(spec) -> "tuple[float, float] | None":
    """(atol, rtol) when the reference names a tolerance or ``judge: false``,
    else None (the byte compare)."""
    ref = spec.get("reference") if isinstance(spec, dict) else None
    if not isinstance(ref, dict) or (ref.get("atol") is None
                                     and ref.get("rtol") is None
                                     and ref.get("judge") is not False):
        return None
    return float(ref.get("atol") or 0.0), float(ref.get("rtol") or 0.0)


def _repeat_report_only(spec) -> bool:
    ref = spec.get("reference") if isinstance(spec, dict) else None
    return isinstance(ref, dict) and ref.get("judge") is False


def _tolerance_keys(spec) -> str:
    """What asked for a number compare, for a refusal."""
    ref = spec.get("reference") if isinstance(spec, dict) else None
    if isinstance(ref, dict) and ref.get("atol") is None and ref.get("rtol") is None:
        return "judge: false"
    return "atol/rtol"


def _refuse_tolerance_dtypes(torch, judged, out_specs, keys="atol/rtol") -> None:
    """An integer output has no honest "within atol"."""
    if out_specs is None:
        raise ValueError(f"payload.repeat.reference {keys} needs the output "
                         "dtypes")
    for i in judged:
        dt = out_specs[i][0]
        if not getattr(dt, "is_floating_point", False):
            name = str(dt).replace("torch.", "")
            raise ValueError(
                f"payload.repeat.reference {keys} compares float outputs; "
                f"outputs[{i}] is {name}: leave it out of repeat.outputs, or "
                f"compare it in an item whose reference has no {keys}")


def _refuse_tolerance_type_mismatch(judged, out_specs, reference, item,
                                    keys="atol/rtol") -> None:
    """A tolerance reads both buffers as one element type; a reference of
    another type (or none recorded) is refused."""
    ref_types = (reference or {}).get("dtypes")
    if ref_types is None:
        raise ValueError(f"payload.repeat.reference {keys}: reference item "
                         f"{item} recorded no output types, so a tolerance "
                         f"compare cannot check them")
    for i in judged:
        mine, theirs = out_specs[i][0], ref_types.get(i)
        if theirs != mine:
            name = lambda dt: str(dt).replace("torch.", "")    # noqa: E731
            raise ValueError(
                f"payload.repeat.reference {keys}: outputs[{i}] is "
                f"{name(mine)} here and {name(theirs)} in reference item "
                f"{item}: a tolerance compare needs the same element type on "
                f"both sides (declare the same type, or drop {keys} for "
                f"the byte compare)")


_SAME_WIDTH_INT = {2: "int16", 4: "int32", 8: "int64"}


class _ToleranceJudge:
    """Per-run tolerance verdicts against the reference, on the device.

    Every float type is judged in float64, where neither difference nor bound
    overflows. An element is good when its bytes equal the reference's, or both
    are finite and ``|got - ref| <= atol + rtol * |ref|`` with a finite
    difference: NaN or inf against anything else is always bad, since an
    infinite bound would pass any rtol. Judged in slices, so the temporaries
    stay small however large the output."""

    def __init__(self, torch, runs, judged, ref_out, dtypes, atol, rtol):
        self.torch = torch
        self.judged = list(judged)
        self.ref_out = ref_out
        self.dtypes = dtypes
        self.atol, self.rtol = atol, rtol
        dev = ref_out[self.judged[0]].device
        self.cells = torch.zeros((runs, 3, len(self.judged)),
                                 dtype=torch.float64, device=dev)

    def judge(self, r, bufs):
        torch = self.torch
        for j, i in enumerate(self.judged):
            dt = self.dtypes[i]
            a_u8, b_u8 = bufs[i], self.ref_out[i]
            if a_u8.numel() == 0:
                continue
            width = torch.empty(0, dtype=dt).element_size()
            idt = getattr(torch, _SAME_WIDTH_INT[width])
            wide = torch.float64
            a_all, b_all = a_u8.view(dt), b_u8.view(dt)
            a_same, b_same = a_u8.view(idt), b_u8.view(idt)
            # slice by slice: an output may be GiBs
            step = max(1, _DIFF_SLICE_BYTES // torch.empty(0, dtype=wide).element_size())
            cell = self.cells[r, :, j]
            for lo in range(0, a_all.numel(), step):
                hi = lo + step
                a = a_all[lo:hi].to(wide)
                b = b_all[lo:hi].to(wide)
                diff = (a - b).abs_()
                babs = b.abs()
                # rtol * |inf| is inf, so without the finite mask anything
                # passed against an infinite reference
                finite = torch.isfinite(a) & torch.isfinite(b)
                good = diff <= babs * self.rtol + self.atol
                good &= finite
                # a difference past the float64 range is inf, and so may be the bound
                good &= torch.isfinite(diff)
                good |= a_same[lo:hi] == b_same[lo:hi]
                cell[0] += (~good).sum()
                del good
                diff.masked_fill_(~finite, 0.0)
                cell[1] = torch.maximum(cell[1], diff.max().to(cell.dtype))
                # |a - b| / |b| in float64, so a subnormal reference keeps its value. A difference
                # from a zero reference is an inf ratio, which report() caps, and 0 / 0 is no error.
                same = diff == 0
                rel = diff.div_(babs).masked_fill_(~finite | same, 0.0)
                cell[2] = torch.maximum(cell[2], rel.max().to(cell.dtype))

    def readback(self):
        return self.cells.tolist()

    def report(self, vals) -> dict:
        """The ``repeat.tolerance`` block from the readback."""
        n_bad, bad_runs, max_abs, max_rel = {}, {}, {}, {}
        first_bad = None
        big = 1.7976931348623157e308         # JSON has no inf
        for j, i in enumerate(self.judged):
            per_run = [int(row[0][j]) for row in vals]
            n_bad[str(i)] = max(per_run, default=0)
            bad_runs[str(i)] = sum(1 for n in per_run if n)
            max_abs[str(i)] = min(max((row[1][j] for row in vals), default=0.0), big)
            max_rel[str(i)] = min(max((row[2][j] for row in vals), default=0.0), big)
            hit = next((r for r, n in enumerate(per_run) if n), None)
            if hit is not None and (first_bad is None or hit < first_bad):
                first_bad = hit
        return {"atol": self.atol, "rtol": self.rtol,
                "ok": not any(n_bad.values()), "n_bad": n_bad,
                "bad_runs": bad_runs, "max_abs": max_abs, "max_rel": max_rel,
                "first_bad_run": first_bad}


def _repeat_runs(torch, views, out, run_once, spec, *, judged_default,
                 out_specs=None, first_bytes=None, reference=None,
                 first_globals=None, read_globals=None, timings=None):
    """Re-run a plan from the same start state and report byte stability.

    ``run_once()`` restores and relaunches, returning the new outputs.
    ``first_bytes`` must be given when ``out`` aliases the live views (the
    restore before the loop overwrote them). With a ``reference`` (an earlier
    item's first-run state) every run is also compared with it. Diff counts
    accumulate on the device with one readback at the end.

    A run differing from the first is "unstable": a schedule race for
    deterministic kernels, expected with float atomics. A run differing from
    the reference is "wrong"; wrong but equal to every other run is a
    deterministic wrong schedule, not a race."""
    if not isinstance(spec, dict):
        raise ValueError("payload.repeat must be a dict")
    runs = spec.get("runs", 1)
    if isinstance(runs, bool) or not isinstance(runs, int) \
            or not (1 <= runs <= _MAX_REPEAT_RUNS):
        raise ValueError(f"payload.repeat.runs must be an int in 1..{_MAX_REPEAT_RUNS}")
    judged = spec.get("outputs", judged_default)
    if not isinstance(judged, list) or any(
            isinstance(i, bool) or not isinstance(i, int) or not (0 <= i < len(out))
            for i in judged):
        raise ValueError("payload.repeat.outputs must be a list of output indices")
    if not judged:
        raise ValueError("payload.repeat has no judged output (every return mode is "
                         "none, or repeat.outputs is empty): nothing to compare")
    if out_specs is not None:
        from ._output_buffers import _TORCH_DTYPE_TO_TYPESTR
        bad = [i for i, (dt, _) in enumerate(out_specs) if dt not in _TORCH_DTYPE_TO_TYPESTR]
        if bad:
            raise ValueError(f"payload.repeat needs zero-copy output dtypes; outputs {bad} "
                             "are copy-backed (bfloat16): widen them (int16 for the bytes)")
    if first_bytes is None:
        first = {i: _bytes_view(torch, out[i]).clone() for i in judged}
    else:
        missing = [i for i in judged if i not in first_bytes]
        if missing:
            raise ValueError(f"payload.repeat: no first-run bytes for outputs {missing}")
        first = {i: first_bytes[i] for i in judged}
    want_digests = spec.get("digests") is True
    ref_out = None
    ref_glob: dict = {}
    if reference is not None:
        ref_out = reference["outputs"]
        ref_glob = reference.get("globals") or {}
        for i in judged:
            if i not in ref_out:
                raise ValueError(f"payload.repeat.reference: no reference bytes for output {i}")
            if ref_out[i].numel() != first[i].numel():
                raise ValueError(f"payload.repeat.reference: outputs[{i}] is "
                                 f"{first[i].numel()} bytes, the reference has "
                                 f"{ref_out[i].numel()}")
    tolerance = _repeat_tolerance(spec) if reference is not None else None
    if tolerance is not None:
        keys = _tolerance_keys(spec)
        _refuse_tolerance_dtypes(torch, judged, out_specs, keys)
        _refuse_tolerance_type_mismatch(judged, out_specs, reference,
                                        reference.get("item"), keys)
    first_globals = dict(first_globals or {})
    if reference is not None and set(ref_glob) != set(first_globals):
        raise ValueError(
            f"payload.repeat.reference: the reference item read module globals "
            f"{sorted(ref_glob)} and this item reads {sorted(first_globals)}; "
            f"both items must read the same symbols for the compare to cover them")
    if timings is None:
        timings = {}
    digests = {i: [] for i in judged} if want_digests else None
    gstats = {name: {"nbytes": len(b), "sha256": hashlib.sha256(b).hexdigest(),
                     "unstable_runs": 0, "unstable_words": 0,
                     "wrong_runs": 0, "wrong_words": 0, "first_run_wrong_words": 0}
              for name, b in first_globals.items()}
    # a run's outputs are judged before its globals, so merging takes the smaller run
    gmarks = {"first_unstable": None, "first_wrong": None}

    def _judge_globals(r, greads):
        for name, st in gstats.items():
            g = greads.get(name)
            if r > 0 and g != first_globals.get(name):
                st["unstable_runs"] += 1
                st["unstable_words"] += _diff_words_bytes(g or b"", first_globals.get(name) or b"")
                if gmarks["first_unstable"] is None:
                    gmarks["first_unstable"] = r
            if name in ref_glob and g != ref_glob[name]:
                dwg = _diff_words_bytes(g or b"", ref_glob[name])
                st["wrong_runs"] += 1
                st["wrong_words"] += dwg
                if r == 0:
                    st["first_run_wrong_words"] = dwg
                if gmarks["first_wrong"] is None:
                    gmarks["first_wrong"] = r

    def _digest(bufs):
        if digests is not None:
            for i in judged:
                # in slices: a judged output is never copied to host whole on each repeat
                digests[i].append(_device_sha256(bufs[i])[:16])

    judge = _RepeatJudge(torch, runs, judged, first, ref_out)
    tjudge = (_ToleranceJudge(torch, runs, judged, ref_out,
                              {i: out_specs[i][0] for i in judged}, *tolerance)
              if tolerance is not None else None)
    try:
        run_s = judge_s = 0.0
        t0 = time.monotonic()
        judge.judge(0, first)
        if tjudge is not None:
            tjudge.judge(0, first)
        _digest(first)
        _judge_globals(0, first_globals)
        judge_s += time.monotonic() - t0
        for r in range(1, runs):
            t0 = time.monotonic()
            out2 = run_once()
            t1 = time.monotonic()
            run_s += t1 - t0
            if not isinstance(out2, tuple):
                out2 = (out2,)
            bufs = {i: _bytes_view(torch, out2[i]) for i in judged}
            judge.judge(r, bufs)
            if tjudge is not None:
                tjudge.judge(r, bufs)
            _digest(bufs)
            greads = dict(read_globals() or {}) if read_globals is not None else {}
            _judge_globals(r, greads)
            judge_s += time.monotonic() - t1
        t0 = time.monotonic()
        vals = judge.readback()
        tvals = tjudge.readback() if tjudge is not None else None
    finally:
        judge_tensors = [
            getattr(judge, "cells", None),
            getattr(judge, "both", None),
            getattr(judge, "cur", None),
            getattr(judge, "ends", None),
            getattr(tjudge, "cells", None) if tjudge is not None else None,
        ]
        zero_cuda_tensors(torch, judge_tensors, sync=True)
    timings["repeat_readback_s"] = round(time.monotonic() - t0, 4)
    timings["repeat_run_s"] = round(run_s, 4)
    timings["repeat_judge_s"] = round(judge_s, 4)

    unstable = {i: 0 for i in judged}
    unstable_words = {i: 0 for i in judged}
    wrong = {i: 0 for i in judged}
    wrong_words = {i: 0 for i in judged}
    wrong_words_runs = {i: [] for i in judged}    # per run; returned with digests
    marks = {"first_unstable": None, "first_wrong": None}
    for r in range(runs):
        for j, i in enumerate(judged):
            un, dw = int(vals[r][0][j]), int(vals[r][1][j])
            if un:
                unstable[i] += 1
                unstable_words[i] += un
                if marks["first_unstable"] is None:
                    marks["first_unstable"] = r
            wrong_words_runs[i].append(dw)
            if dw:
                wrong[i] += 1
                wrong_words[i] += dw
                if marks["first_wrong"] is None:
                    marks["first_wrong"] = r
    for key in marks:
        cands = [m for m in (marks[key], gmarks[key]) if m is not None]
        marks[key] = min(cands) if cands else None
    res: dict[str, Any] = {
        "runs": runs, "judged": judged,
        "unstable_runs": {str(i): c for i, c in unstable.items()},
        "unstable_words": {str(i): c for i, c in unstable_words.items()},
        "first_unstable_run": marks["first_unstable"],
        "stable": not any(unstable.values())
                  and not any(g["unstable_runs"] for g in gstats.values())}
    if reference is not None:
        res["reference"] = {"item": reference.get("item")}
        report_only = _repeat_report_only(spec)
        if report_only:
            res["reference"]["judge"] = False
        ref_spec = spec.get("reference") or {}
        if tolerance is not None and (ref_spec.get("atol") is not None
                                      or ref_spec.get("rtol") is not None):
            res["reference"].update(atol=tolerance[0], rtol=tolerance[1])
        res["wrong_runs"] = {str(i): c for i, c in wrong.items()}
        res["wrong_words"] = {str(i): c for i, c in wrong_words.items()}
        # the FIRST run's wrong words: a race shows a clean first run and wrong later ones
        res["first_run_wrong_words"] = {str(i): w[0] for i, w in wrong_words_runs.items()}
        if want_digests:
            res["wrong_words_runs"] = {str(i): w for i, w in wrong_words_runs.items()}
        res["first_wrong_run"] = marks["first_wrong"]
        res["wrong"] = any(wrong.values()) or any(g["wrong_runs"] for g in gstats.values())
        if tjudge is not None:
            # with a tolerance, `wrong` and first_wrong_run follow it for the
            # outputs; the word counts above still count differing bytes, and
            # global reads (no element type) stay byte-exact
            res["tolerance"] = tjudge.report(tvals)
            res["wrong"] = (not res["tolerance"]["ok"]
                            or any(g["wrong_runs"] for g in gstats.values()))
            cands = [m for m in (res["tolerance"]["first_bad_run"],
                                 gmarks["first_wrong"]) if m is not None]
            res["first_wrong_run"] = min(cands) if cands else None
        if report_only:
            # stats only: no verdict key, so no reader takes a pass or fail from it
            del res["wrong"], res["first_wrong_run"]
            tol = res["tolerance"]
            del tol["ok"]
            tol["judged"] = False
            res["note"] = (
                f"not judged: repeat.reference.judge is false, so the compare "
                f"with item {reference.get('item')} only reports stats "
                f"(tolerance n_bad at atol {tolerance[0]:g}, rtol "
                f"{tolerance[1]:g}, max_abs, max_rel; wrong_runs and "
                f"wrong_words count differing bytes); ok does not follow it")
    if gstats:
        res["globals"] = gstats
    if digests is not None:
        res["digests"] = {str(i): d for i, d in digests.items()}
    return res


def normalize_repeat_spec(rep_spec, *, label: str = "payload.repeat") -> dict:
    """Shape check of ``repeat``; the MCP layer calls it, so both layers refuse alike."""
    if not isinstance(rep_spec, dict):
        raise ValueError(f"{label} must be a dict")
    runs = rep_spec.get("runs", 1)
    if isinstance(runs, bool) or not isinstance(runs, int) \
            or not (1 <= runs <= _MAX_REPEAT_RUNS):
        raise ValueError(f"{label}.runs must be an int in 1..{_MAX_REPEAT_RUNS}")
    out = {"runs": runs}
    if "outputs" in rep_spec:
        outs = rep_spec["outputs"]
        if not isinstance(outs, list) or any(
                isinstance(i, bool) or not isinstance(i, int) or i < 0 for i in outs):
            raise ValueError(f"{label}.outputs must be a list of output indices")
        out["outputs"] = list(outs)
    if rep_spec.get("reference") is not None:
        ref = rep_spec["reference"]
        if not isinstance(ref, dict) or isinstance(ref.get("item"), bool) \
                or not isinstance(ref.get("item"), int) or ref["item"] < 0:
            raise ValueError(f"{label}.reference must be {{'item': <index of an "
                             "earlier item of this batch>}}")
        extra = set(ref) - {"item", "atol", "rtol", "judge"}
        if extra:
            raise ValueError(f"{label}.reference: unknown keys {sorted(extra)} "
                             "(it takes item, atol, rtol, judge)")
        out["reference"] = {"item": ref["item"]}
        if "judge" in ref:
            if not isinstance(ref["judge"], bool):
                raise ValueError(f"{label}.reference.judge must be true or "
                                 f"false, got {ref['judge']!r}")
            # true is the default and dropped, so an older worker reads the payload
            if ref["judge"] is False:
                out["reference"]["judge"] = False
        if ref.get("atol") is not None or ref.get("rtol") is not None:
            for key in ("atol", "rtol"):
                v = ref.get(key, 0.0)
                v = 0.0 if v is None else v
                if isinstance(v, bool) or not isinstance(v, (int, float)) \
                        or not math.isfinite(v) or v < 0:
                    raise ValueError(f"{label}.reference.{key} must be a finite "
                                     f"number >= 0, got {v!r}")
                out["reference"][key] = float(v)
    if rep_spec.get("digests") is not None:
        if not isinstance(rep_spec["digests"], bool):
            raise ValueError(f"{label}.digests must be a bool")
        out["digests"] = rep_spec["digests"]
    unknown = set(rep_spec) - {"runs", "outputs", "reference", "digests"}
    if unknown:
        raise ValueError(f"{label}: unknown keys {sorted(unknown)}")
    return out


def repeat_reference(payload):
    """The raw ``repeat.reference`` spec of a payload or echo, or None."""
    rep = payload.get("repeat") if isinstance(payload, dict) else None
    return rep.get("reference") if isinstance(rep, dict) else None


def numscope_truth(payload):
    """The raw ``numscope.truth`` spec of a payload or echo, or None."""
    ns = payload.get("numscope") if isinstance(payload, dict) else None
    return ns.get("truth") if isinstance(ns, dict) else None


def batch_reference_items(payload) -> list:
    """The item indices a payload names in this batch (repeat.reference and
    numscope.truth): edges the batch must keep within one worker call."""
    out = []
    for spec in (repeat_reference(payload), numscope_truth(payload), *output_references(payload)):
        if isinstance(spec, dict) and "item" in spec:
            out.append(spec["item"])
    return out


def output_references(payload) -> list:
    """The raw ``outputs[].reference`` specs of a payload, in output order."""
    outs = payload.get("outputs") if isinstance(payload, dict) else None
    return [o["reference"] for o in (outs if isinstance(outs, list) else ())
            if isinstance(o, dict) and o.get("reference") is not None]


def _plan_addresses_scratch(plan) -> bool:
    """Does the plan hand a kernel worker scratch (ptr or tma_desc)?"""
    plan = plan if isinstance(plan, dict) else {}
    for st in plan.get("steps") or []:
        for prm in (st.get("params") or []) if isinstance(st, dict) else []:
            if not isinstance(prm, dict):
                continue
            tma = prm.get("tma_desc")
            if prm.get("ptr") == "scratch" or (
                    isinstance(tma, dict) and tma.get("kind") == "scratch"):
                return True
    return False


def _coop_launch_count(session) -> int:
    """Cooperative RUN requests the session sent, counted where the wire flag
    is written: a positive delta around an item is a real cooperative launch."""
    return int(getattr(session, "_cooperative_launch_count", 0) or 0)


def _plan_with_item_cooperative(plan: dict, payload: dict) -> dict:
    """Fold the item-level ``cooperative`` flag into every step that does not
    name its own, refusing a folded step's bytes image. Returns ``plan``
    itself when the item does not ask."""
    coop = payload.get("cooperative", False)
    if not isinstance(coop, bool):
        raise ValueError(
            f"payload.cooperative must be a bool, got "
            f"{type(coop).__name__}={coop!r}")
    if not coop:
        return plan
    out = dict(plan)
    out["steps"] = [
        step if "cooperative" in step else {**step, "cooperative": True}
        for step in plan.get("steps") or []
    ]
    from .launch_plan import refuse_cooperative_param_bytes
    for i, step in enumerate(out["steps"]):
        if step["cooperative"] is True:
            refuse_cooperative_param_bytes(step.get("params"), label=f"step[{i}].params")
    return out


def _remap_plan(plan: dict, entries: list[int]) -> dict:
    """Deep copy with each step's local kernel index mapped to its entry slot
    in the shared session (bounds-checked in ``_group_key``)."""
    remapped = json.loads(json.dumps(plan))
    for step in remapped["steps"]:
        step["kernel"] = int(entries[int(step["kernel"])])
    return remapped
