"""The serve's side of ktime's probe capture (``capture_mode: "probe"``).

``ktime_ops._ktime_impl`` resolves launch, arguments and cubin as for every mode,
then :func:`capture` recompiles the artifact's source with each ``__mark__`` as a
real event store (ktime/probe_source.py), runs it beside the original on one GPU
(ktime/probe.py) and returns a ``kernelscope/ktime@1`` document. The numbers
describe the recompiled kernel, and every headline says so.
"""
from __future__ import annotations

import hashlib
import os
import threading
from rsi_core import forksafe
import time
from collections import OrderedDict
from typing import Optional, Tuple

from .. import operation_budget as budget_clock, versions
from ..ktime import probe as _probe
from ..ktime.driver.cubin_io import static_smem_bytes
from ..ktime.model import KtimeError
from ..operation_budget import ToolFailure

# of the total budget, what the rerun after a fault or a hang leaves for the partial capture
# it keeps when it cannot finish (that capture's document, its record and the op's own reads after)
RERUN_RESERVE_S = 30.0

PROBE_KEYS = frozenset({"events", "warps_per_cta", "ctas"})
# planner keys the probe build cannot take: refused by name, never ignored
SASS_KNOBS = ("points", "loops", "homes", "wait_shape", "exit_yield", "store_width",
              "store_cache", "ring_bytes", "log_overflow", "log_k", "max_registers",
              "max_shards", "register_mode", "ur_capture", "latency", "timebase", "settle_ns",
              "persistent", "quick", "warps")


def validate(body: dict) -> Tuple[Optional[dict], Optional[str]]:
    """``(probe request, refusal)``: the ``probe`` object's values and the
    SASS-level keys it cannot take."""
    given = [k for k in SASS_KNOBS if k in body and body[k] not in (None, False)]
    if given:
        return None, (f"capture_mode 'probe' recompiles the source and has no "
                      f"SASS-level planner: {', '.join(given)} "
                      f"{'does' if len(given) == 1 else 'do'} not apply. Send "
                      f"probe {{events, warps_per_cta, ctas}} to choose what is "
                      f"recorded, or drop capture_mode for the SASS-level capture")
    if body.get("patch_id") not in (None, 0):
        return None, ("capture_mode 'probe' recompiles the artifact's SOURCE, so "
                      "it cannot time a SASS patch (patch_id): use patch_id 0, or "
                      "the SASS-level capture")
    raw = body.get("probe")
    if raw is None:
        return {}, None
    if not isinstance(raw, dict):
        return None, "'probe' must be an object {events, warps_per_cta, ctas}"
    unknown = sorted(set(raw) - PROBE_KEYS)
    if unknown:
        return None, (f"'probe' has unknown key(s) {unknown}; it takes events "
                      f"(events per recorded warp, default {_probe.DEFAULT_EVENTS}), "
                      f"warps_per_cta (default {_probe.DEFAULT_WARPS_PER_CTA}) and "
                      f"ctas (the first N CTAs; default: as many as keep the buffer "
                      f"under {_probe.DEFAULT_MAX_BYTES >> 20} MiB)")
    out = {}
    for key in PROBE_KEYS & set(raw):
        v = raw[key]
        if isinstance(v, bool) or not isinstance(v, int) or v < 1:
            return None, f"probe.{key} must be a positive integer (got {v!r})"
        out[key] = v
    return out, None


def _source_text(cfg, name: str):
    """``(source bytes, path)``: the original source a probe build compiles (``<file>.orig`` when a
    marked twin was kept), read from the source ``path`` names."""
    from .patches import _find_source
    path = _find_source(cfg, name)
    if path is None:
        raise KtimeError("ktime_probe_source",
                         f"artifact {name!r} has no source on this serve: the probe "
                         "capture recompiles the source (kernel_new / propose_version "
                         "{name, source} builds one)")
    orig = path + ".orig"
    with open(orig if os.path.exists(orig) else path, "rb") as f:
        return f.read(), path                # bytes: the transform decodes them 1:1


# What probe mode's source check kept (its __sass__ blocks) of each text it passed, by the sha256
# of the bytes it read, the source name and the file label, so a warm worker answers a later
# request on the same bytes without a transform, whose mark loop grows with the square of the
# file's marks. The transform reads nothing else (no file, no environment), and a memo in memory
# needs no code identity, so the key holds every input
# and no read set is needed. That is also why it needs no per-op reset: no other op could get
# another verdict for the same key. A refusal is never kept (section 9), and a row or __trace__
# refusal comes before the mark loop, so it costs a scan.
_KEPT: "OrderedDict[Tuple[str, str, str], int]" = OrderedDict()
_KEPT_MAX = 64
_KEPT_LOCK = forksafe.fresh(threading.Lock())


def kept_blocks(cfg, name: str, function: str) -> int:
    """Probe mode's own check of the source a capture of kernel ``function`` (its source name)
    would compile: probe_source.transform of the text source_of reads, without the build lock,
    the build record or a compile -> the __sass__ blocks it keeps; a refusal raises
    ``ktime_probe_source``. It does not find a build whose timed kernel reaches none of the
    source's blocks, which only inline SASS's patch of the probe build does (D16)."""
    from ..ktime import probe_source
    text, path = _source_text(cfg, name)
    label = os.path.basename(path)
    key = (hashlib.sha256(text).hexdigest(), function, label)
    with _KEPT_LOCK:
        kept = _KEPT.get(key)
        if kept is not None:
            _KEPT.move_to_end(key)
            return kept
    kept = probe_source.transform(text, function=function, file_label=label).blocks
    with _KEPT_LOCK:
        _KEPT[key] = kept
        while len(_KEPT) > _KEPT_MAX:
            _KEPT.popitem(last=False)
    return kept


def source_of(cfg, name: str, function: str):
    """``(source bytes, src_dir, nvcc_flags, arch, label, base)`` of the original
    source (``<file>.orig`` when a marked twin was kept) and its build record."""
    from .. import nvtools
    from ..clang_setup import defines_to_flags
    from ..launch.records import recorded_build, recorded_defines
    from .buildmemo import defines_of
    from .nvcc_policy import validate_flags
    text, path = _source_text(cfg, name)
    flags, arch = [], None
    try:
        art = versions.read_artifact(cfg.data_dir, name)
        if isinstance(art.get("nvcc_flags"), list):
            flags = [str(x) for x in art["nvcc_flags"]]
        arch = art.get("arch")
    except (OSError, ValueError):
        pass
    # The flags and the record may have come from an imported pack, and nvcc runs a
    # program a flag such as -ccbin names and a define's value through a shell. So the probe
    # compiles with the flags this serve's policy passes, without the recorded defines' -D, and
    # with the -D of each recorded define the define check passes, as a build makes them.
    build = recorded_build(cfg.data_dir, name)
    clean, why = validate_flags(defines_of(build, flags)[0],
                                policy=getattr(cfg, "nvcc_flags_policy", None),
                                label="the artifact's nvcc_flags")
    try:
        # each comma list of the build's flags one option per path, as its command lines had it, before the probe
        # moves a path into its copy of the tree or adds its own (nvtools.split_search_lists), so a path of the
        # server's stays one path
        flags = nvtools.split_search_lists(clean or []) + defines_to_flags(recorded_defines(build))
    except ValueError as e:
        why = why or str(e)
    if why is not None:
        # one remedy for every case, an old build's raw -D among them: the probe compiles what the
        # kernel's last build recorded; a reason that ends its own sentence (PTXAS_VERBOSE_WHY) keeps one period
        why = why.rstrip().rstrip(".")
        raise KtimeError("ktime_probe_source", f"{why}. Build this kernel again, with flags and defines "
                         "this serve accepts: the probe compiles what the last build recorded.")
    base = os.path.splitext(os.path.basename(path))[0]
    return text, os.path.dirname(os.path.abspath(path)), flags, arch, \
        os.path.basename(path), base


def _bound_source(cfg, name: str, function: str, workdir: Optional[str] = None,
                  held: Optional[str] = None):
    """``source_of`` plus, for a tree build copied into ``workdir``, the main's place in the copy
    and the includes -> ``(..., beside, includes)``. All under the build lock, so no build
    rewrites the tree between the read and the copy. The base cubin on disk must still be
    ``held``, the sha256 of the base the request's gate judged and the probe is timed against,
    and the tree must be the one that base was built from, which a build that failed after
    rewriting it is not (serve/tree_record.py). ``workdir`` None copies nothing, for a
    plan that compiles nothing."""
    from ..verify import tree_copy
    from . import patches, tree_record
    from ..items import buildlock
    from .buildmemo import source_build
    with buildlock.build_lock(cfg.data_dir, name):
        text, src_dir, flags, art_arch, label, base = source_of(cfg, name, function)
        main = os.path.join(src_dir, label)
        root, dirs, _defines = source_build(cfg.workdir, cfg.data_dir, name, main)
        cubin = patches._find_cubin(cfg, name)
        disk = patches._sha256_file(cubin) if cubin else None
        if held is not None and disk != held:
            raise KtimeError(
                "ktime_probe_source",
                f"{name}'s base cubin is no longer the one this request's gate held: a build "
                "landed in between, so the probe would compile its source beside the old base",
                detail={"cause": "built_in_between", "held_cubin_sha256": held,
                        "base_cubin_sha256": disk, "hint": "run again"})
        if root is None:
            # the single source, or the .orig twin source_of read, must be the one the base was
            # built from, and so must the files its build read beside it, which the
            # probe reads from a copy made here, under the lock
            twin = main + ".orig"
            read = twin if os.path.exists(twin) else main
            rels = tree_record.beside(cfg.workdir, name)
            if rels is not None and workdir is not None:
                os.makedirs(workdir, exist_ok=True)
                copy, why = tree_record.private_copy(read, workdir, rels)
                if why is not None:
                    raise KtimeError("ktime_probe_source", why)
                flags, why = tree_record.flags_into_copy(flags, src_dir, copy)
                if why is not None:
                    raise KtimeError("ktime_probe_source", why)
                src_dir = copy
                why = tree_record.source_moved(cfg.workdir, name,
                                               os.path.join(copy, os.path.basename(read)),
                                               held or disk)
            else:
                why = tree_record.source_moved(cfg.workdir, name, read, held or disk)
            if why is None and read == main and tree_record.lists(cfg.workdir, name, twin):
                # the user's text, marks and all, is gone (a restore that dropped it), and the
                # rewritten source would probe with none of its marks
                why = f"{os.path.basename(twin)} is missing"
        else:
            why = tree_record.moved(cfg.workdir, name, root, held or disk)
        if why is not None:
            from .expect_version import source_not_built
            _status, refusal = source_not_built(cfg.workdir, name, why, root is None, hint=(
                f"build {name} again (project_build for a project target, recompile "
                "otherwise), which writes its source again and records what it reads"))
            raise KtimeError("ktime_probe_source", refusal["error"],
                             detail={"cause": "tree_not_built", "hint": refusal["hint"]})
        if root is None:
            return text, src_dir, flags, art_arch, label, base, None, ()
        dest = os.path.join(workdir, "tree") if workdir is not None else root
        # a raw -I into the live tree reads the copy too, and a relative one refuses, plan_only
        # included
        flags, why = tree_record.flags_into_copy(flags, root, dest)
        if why is not None:
            raise KtimeError("ktime_probe_source", why)
        if workdir is None:
            return text, src_dir, flags, art_arch, label, base, None, ()
        try:
            # beside the main in a copy of its tree, as the build compiled it
            beside, includes = tree_copy(root, main, dirs, dest)
        except OSError as e:
            raise KtimeError("ktime_probe_source",
                             f"cannot copy the source tree of {name!r} for the probe build: {e}")
    return text, src_dir, flags, art_arch, label, base, beside, includes


def source_name(function: str, symbol: Optional[str]) -> str:
    """The kernel's source name: ``function`` when plain, else the resolved
    symbol's demangled name without parameters or template scope."""
    if not symbol or symbol == function and not function.startswith("_Z"):
        return function
    from .. import entries
    dm = entries.demangle([symbol]).get(symbol, symbol)
    if dm == symbol:
        return function
    parsed = entries.parse_demangled(dm)
    if parsed is None:
        return function
    return str(parsed["qualified_name"]).split("::")[-1]


def dry_plan(cfg, name: str, function: str, grid, block, req: dict, arch: str,
             readback_bytes: Optional[int] = None, held: Optional[str] = None,
             original: Optional[Tuple[bytes, str, dict]] = None) -> dict:
    """The ``plan_only`` answer: the transform and the layout it would record (no compile, no GPU),
    of the source the capture would compile. ``original``, the base cubin, its symbol and the
    launch, adds where each warp's event count would live (``count_home``: the rules that need
    no compile; the shared build's own check may still send it to global memory)."""
    from ..ktime import probe_source
    text, _d, flags, art_arch, label, _b, _beside, _inc = _bound_source(cfg, name, function,
                                                                         held=held)
    ps = probe_source.transform(text, function=function, file_label=label)
    plan = _probe.plan_for(grid, block, sites=ps.sites, **req)
    why = _probe.plan_refusal(plan)
    if why:
        raise KtimeError("ktime_selection", why)
    over = _probe.budget_refusal(plan, readback_bytes)
    if over is not None:
        raise over
    out = {"mode": "probe", "perturbed": True, "kernel": function, "arch": arch,
           "sites": ps.sites, "events": plan.events,
           "warps_per_cta": plan.warps_per_cta, "ctas": plan.max_blocks,
           "recorded_warps": plan.slices, "buffer_bytes": plan.nbytes,
           "nvcc_flags": flags, "note": _probe.PERTURBED_NOTE}
    if original is not None:
        cubin_bytes, symbol, launch = original
        why = _probe.count_home(arch=art_arch or arch, nvcc_flags=flags,
                                static_bytes=static_smem_bytes(cubin_bytes, symbol),
                                launch=launch, sass_blocks=ps.blocks > 0)
        out["count_home"] = {"home": "global" if why else "shared", "why": why}
    return out


def capture(cfg, *, name: str, function: str, symbol: str, arch: str,
            cubin_bytes: bytes, launch: dict, args_spec: list, gpu_type: str,
            req: dict, timeout_s: float, readback_bytes: Optional[int],
            l2_start: Optional[str], workdir: str, board_bound: bool = False,
            held: Optional[str] = None, launches: Optional[list] = None):
    from ..ktime import probe_source
    grid, block = launch["grid"], launch["block"]
    t0 = time.monotonic()
    src_fn = source_name(function, symbol)
    plan = _probe.plan_for(grid, block, **req)
    pre = _probe.refusals_before_dispatch(args_spec, plan, readback_bytes)
    if pre is not None:
        raise pre
    # ``held``: the base cubin the gate judged, which runs beside the probe
    text, src_dir, flags, art_arch, label, base, beside, includes = _bound_source(
        cfg, name, src_fn, workdir, held)

    def build(shared: bool, where: str = workdir):
        return _probe.compile_probe(
            text, function=src_fn, src_dir=src_dir, workdir=where,
            arch=art_arch or arch, nvcc_flags=flags, plan=plan, file_label=label,
            base_name=base, includes=includes, source=beside, shared_count=shared)

    def run(probe_cubin: bytes, comp: dict) -> dict:
        return _probe.run_probe(
            base_cubin=cubin_bytes, probe_cubin=probe_cubin, symbol=symbol,
            probe_symbol=comp["symbol"], launch=launch, args_spec=args_spec, plan=plan,
            gpu_type=gpu_type, arch=arch, eval_timeout_s=float(timeout_s),
            readback_bytes=readback_bytes, l2_start=l2_start, board_bound=board_bound,
            launches=launches)

    # each warp counts its events in shared memory where that leaves the launch as it is
    # (count_home, then shared_count_check on the build), and otherwise in global memory as
    # before. A shared-count build that fails to build or fails its check is built again with the
    # global count; one that faults, hangs, fails its launch or changes the outputs while the
    # original kernel ran clean is built and run once more with it, so the shared count adds no
    # failure. A fault or hang the original kernel shares is the kernel's, so it is not rerun.
    base_static = static_smem_bytes(cubin_bytes, symbol)
    blocks = probe_source.transform(text, function=src_fn, file_label=label).blocks
    global_why = _probe.count_home(arch=art_arch or arch, nvcc_flags=flags,
                                   static_bytes=base_static, launch=launch, sass_blocks=blocks > 0)
    tried_shared = global_why is None
    if tried_shared:
        try:
            probe_cubin, ps, comp = build(True)
        except KtimeError as e:
            global_why = f"the build with the count in shared memory failed ({e})"
        else:
            try:
                global_why = _probe.shared_count_check(
                    probe_cubin, comp["cubin"], comp["symbol"], base_cubin=cubin_bytes,
                    base_symbol=symbol, arch=art_arch or arch, launch=launch)
            except KtimeError as e:
                global_why = f"the check of the build with the count in shared memory failed ({e})"
    if global_why is not None:
        probe_cubin, ps, comp = build(False)
        if tried_shared:
            global_why += "; it was compiled again with the count in global memory"
    build_s = time.monotonic() - t0
    t1 = time.monotonic()
    first = len(launches) if launches is not None else 0
    rerun = None                      # (what the shared-count build did, why), then its cost
    try:
        res = run(probe_cubin, comp)
        f = res.get("fault")
        if f and comp["count_home"] == "shared" and f.get("base_ok"):
            did = "faulted" if f.get("trigger", "error") == "error" else "hung"
            rerun = (did, str(f["error"]))
    except KtimeError as e:
        if comp["count_home"] != "shared" or (e.detail or {}).get("path_specific") != "probe":
            raise
        res, rerun = None, ("failed", str(e))
    compile_s = run_s = unfinished = None
    if rerun is not None:
        kept = (res, probe_cubin, ps, comp, list(launches[first:]) if launches is not None else [])
        if launches is not None:
            del launches[first:]
        t2 = time.monotonic()
        # A fault's or hang's partial capture, what the probe gave before, must outlive the rerun,
        # so the rerun runs in the total budget less what that capture's document and record need.
        left = budget_clock.left()
        end = None if left is None or kept[0] is None else t2 + left - RERUN_RESERVE_S
        if end is not None and end <= t2:
            unfinished = (f"the {left:.0f} s left of the total budget is under the "
                          f"{RERUN_RESERVE_S:.0f} s the kept capture needs, so it did not start")
        else:
            try:
                with budget_clock.scope(deadline=end):
                    try:  # in a folder of its own, so the shared build's files stay as they were
                        probe_cubin, ps, comp = build(False, os.path.join(workdir, "global-count"))
                    finally:
                        compile_s = time.monotonic() - t2
                    res = run(probe_cubin, comp)
                    run_s = time.monotonic() - t2 - compile_s
            except (KtimeError, ToolFailure, OSError) as e:  # a refusal, a tool, the budget, a socket
                if kept[0] is None:   # a failed launch or gate leaves no capture to keep
                    raise
                unfinished = str(e)[:300]
        if unfinished is not None:
            res, probe_cubin, ps, comp, mine = kept
            if launches is not None:
                launches[first:] = mine
        rerun += ({"compile_s": None if compile_s is None else round(compile_s, 3),
                   "run_s": None if run_s is None else round(run_s, 3)},)
        global_why = (f"the build with the count in shared memory {rerun[0]} ({rerun[1][:400]}); "
                      + ("it ran again with the count in global memory, as the probe did before"
                         if unfinished is None else
                         f"its run again with the count in global memory did not finish "
                         f"({unfinished}), so this is the shared-count build's capture"))
    build_ms = int(round((build_s + (compile_s or 0)) * 1000))
    run_ms = int(round((time.monotonic() - t1 - (compile_s or 0)) * 1000))
    fault = res.get("fault")
    try:
        doc = _probe.build_document(res["decoded"], plan, arch=arch, function=function,
                                    overhead=res["overhead"])
    except KtimeError as e:
        if not fault or e.code != "ktime_selection":
            raise
        # a faulted capture whose warps all filled their slices: keep the prefixes, marked
        import dataclasses
        dec = res["decoded"]
        doc = _probe.build_document(
            dataclasses.replace(dec, warps=[dataclasses.replace(w, capped=False)
                                            for w in dec.warps]),
            plan, arch=arch, function=function, overhead=res["overhead"])
        doc["warnings"].append(
            f"every recorded warp filled its {plan.events}-event slice before the "
            f"fault: the timeline is each warp's FIRST {plan.events} events, not its "
            f"last; a larger probe.events shows where they were at the fault")
    if fault:
        # a faulted or hung launch: the partial capture with each warp's position
        doc["fault"] = _probe.fault_section(res["decoded"], plan, run=fault["run"],
                                            error=fault["error"],
                                            trigger=fault.get("trigger", "error"))
        doc["fault"]["base_ok"] = fault.get("base_ok")
        summ = doc.setdefault("summary", {})
        summ["headline"] = (_probe.fault_headline(doc["fault"])
                            + (f". {summ['headline']}" if summ.get("headline") else ""))
    for key in ("base_run", "run_provenance", "operation_timeouts", "l2_start"):
        if res.get(key) is not None:
            doc[key] = res[key]
    # what the numeric gate could not vouch for, in the engine's words
    for w in res.get("warnings") or []:
        doc["warnings"].append(w)
    if res.get("l2_note"):
        doc["warnings"].append(res["l2_note"])
    doc["probe"]["compile"] = comp
    doc["probe"]["source"] = {"file": label, "function": src_fn, "sites": ps.sites}
    doc["probe"]["count_home"] = {"home": comp["count_home"], "why": global_why,
                                  "rerun": rerun[2] if rerun else None}
    if rerun is not None:
        # a person sees this where they see the capture: first in the headline, and coded
        summ = doc.setdefault("summary", {})
        said = (f"This capture ran with each warp's event count in global memory, because the "
                f"build that keeps it in shared memory {rerun[0]} ({rerun[1][:200]}), so each "
                f"mark is slower, because it waits for an atomic add in global memory"
                if unfinished is None else
                f"This capture is the build that keeps each warp's event count in shared "
                f"memory, which {rerun[0]}; its run again with the count in global memory did "
                f"not finish ({unfinished[:200]})")
        summ["headline"] = said + (f". {summ['headline']}" if summ.get("headline") else "")
    if unfinished is not None:
        doc["warnings"].append(f"the probe kept the capture of the build that counts each warp's "
                               f"events in shared memory: {global_why}")
    elif comp["count_home"] == "global" and tried_shared:
        # a rerun, or a shared-count build that did not compile or failed its check
        doc["warnings"].append(f"the probe counted each warp's events in global memory, not "
                               f"shared memory: {global_why}")
    return doc, build_ms, run_ms
