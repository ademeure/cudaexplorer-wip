"""Launch geometry, run options, the resolved plan's rows and [param_bytes]: plan_resolve's last stages."""
from __future__ import annotations

import re
from typing import Optional

import numpy as np

from rsi_core import io as _rio

from .plan_eval import (DEFAULT_BENCH, PLAN_BENCH_KEYS, FILL_RULES, PAGE_SIDE_FILLS, SCHEMA, SPAN_KEY,
                        SPAN_RECORD_WORDS, PlanError, _dims3, _own_import, _places_map, _probes_set,
                        _prod, _tol, _tol_map, bench_timed, bench_wire, split_bench)
from .plan_task import _resolve_task

# an SM arch name's shape once canonical: two or three digits and an optional a. A GPU reports no f arch, so a lock on
# one would match no GPU; sm_100f is read as sm_100a (rsi_core ARCH_ALIAS), as before.
_SM_ARCH = re.compile(r"sm_[1-9][0-9]{1,2}a?")


def _allowed_arches_of(state: dict) -> Optional[list]:
    """The plan's ``allowed_arches``: canonical SM arch list that locks GPU runs, or None."""
    raw = state.get("allowed_arches")
    if raw is None:
        return None
    if not isinstance(raw, (list, tuple)) or not raw:
        raise PlanError("contract",
                        "'allowed_arches' must be a non-empty list of SM architecture names such as ['sm_100a', 'sm_103a']",
                        code="bad_allowed_arches")
    from rsi_core.arches import canonical_arch
    out: list = []
    for item in raw:
        # any well-formed SM arch name, not only the arches sass-isa has schemas for: sm_87 or sm_121 is a GPU too
        arch = canonical_arch(item, alias=True, suffixes="af") if isinstance(item, str) else None
        if arch is None or not _SM_ARCH.fullmatch(arch):
            raise PlanError("contract",
                            f"'allowed_arches' must be a non-empty list of SM architecture names such as ['sm_100a', 'sm_103a'] (got {item!r})",
                            code="bad_allowed_arches")
        if arch not in out:
            out.append(arch)
    return out


def _resolve_launch(rx) -> None:
    if rx.pb_rec is not None:
        _take_captured_geometry(rx)
    state = rx.state
    rx.grid = _dims3(state.get("grid"), "'grid'", allow_symbol=True)
    rx.block = _dims3(state.get("block"), "'block'")
    _check_launch_caps(rx.grid, rx.block, rx.dims_res)
    rx.smem = state.get("smem", state.get("shmem"))
    if rx.smem is not None:
        _check_smem_cap(rx.smem, rx.dims_res)
    rx.gpu = state.get("gpu", state.get("gpu_type"))
    if rx.gpu is not None and (not isinstance(rx.gpu, str) or not rx.gpu.strip()):
        raise PlanError("contract", "'gpu' must be a GPU-catalog label string")
    rx.allowed_arches = _allowed_arches_of(state)
    if rx.allowed_arches and rx.gpu:
        from rsi_core.arches import canonical_arch
        raw_arch = _own_import("lineinfo_split.launch.gpu").in_tree_sm_arch(rx.gpu)
        gpu_arch = canonical_arch(raw_arch, alias=True) if raw_arch else None
        if gpu_arch and gpu_arch not in rx.allowed_arches:
            raise PlanError("contract",
                            f"'gpu' {rx.gpu!r} ({gpu_arch}) is not in allowed_arches {rx.allowed_arches}",
                            code="gpu_arch_locked")
    from .plan_eval import resolve_gpu_count
    try:
        rx.gpu_count = resolve_gpu_count(state, implied=any(
            r.get("gpu_id") or r.get("num_gpu") for r in rx.res.values()))
    except ValueError as e:
        raise PlanError("contract", str(e)) from None
    if rx.gpu_count != 1 and rx.pb_rec is not None:
        raise PlanError("contract", "multi-GPU cannot rebase opaque captured parameter buffers")
    rx.h5_every_gpu = h5_every_gpu_of(state, rx.gpu_count, rx.notes)
    rx.cooperative = state.get("cooperative", False)
    if not isinstance(rx.cooperative, bool):
        raise PlanError("contract",
                        "'cooperative' must be true or false (true = a cooperative grid launch, which is "
                        "what grid.sync() needs; the whole grid must fit on the GPU at once)")
    if rx.cooperative and rx.pb_rec is not None:
        raise PlanError("contract",
                        "'cooperative' = true next to [param_bytes]: the driver refuses the param-buffer ABI "
                        "for cooperative kernels (cooperative_param_bytes)", code="cooperative_param_bytes")
    rx.exec_side = exec_table(state.get("exec"))
    if rx.exec_side is not None and rx.gpu_count != 1:
        raise PlanError("contract", "[exec] runs the launch on one GPU's locality domain, so it cannot go "
                                    "with gpu_count or multi_gpu (exec_multi_gpu)", code="exec_multi_gpu")
    rx.cluster = _resolve_cluster(rx)
    # [exec] with a cluster is the server's call: one whose worker checks the cluster fits the
    # domain's SMs takes it, and an older one is refused by name where the run item is built
    # (mcp_exec, exec_cluster)
    if why := cluster_grid_error(rx.cluster, rx.grid):
        raise PlanError("contract", f"'cluster': {why} (cluster_grid)", code="cluster_grid")
    from . import launch_attrs
    rx.launch_attrs = launch_attrs.resolve(rx)
    if rx.exec_side is not None and rx.launch_attrs and (
            "l2_window" in rx.launch_attrs or "l2_persist_bytes" in rx.launch_attrs):
        raise PlanError("contract", "[exec] with l2_window or l2_persist_bytes is refused for now: the "
                                    "persisting L2 on one domain's green context is unproven on silicon "
                                    "(exec_side_l2)", code="exec_side_l2")


def exec_table(value) -> Optional[dict]:
    """The plan's ``[exec]`` table -> ``{"side": 0|1|"any", "supplemental"?: true, "sm_count"?: N,
    "coschedule"?: N}`` or None. ``side`` runs the launch on that locality domain's SMs (one die
    of a B200 or B300), or on every domain's guaranteed SMs for "any", sent as the run item's
    ``exec_side``; ``supplemental = true`` adds the domain's supplemental SMs
    (``exec_supplemental``); ``sm_count`` runs it on that many of them (``exec_sm_count``) and
    ``coschedule`` sets the split's coscheduledSmCount (``exec_coschedule``). The counts follow
    cuDevSmResourceSplit's rules (cuda.h 13.5), so a value the driver would refuse refuses here
    by name."""
    if value is None:
        return None
    if not isinstance(value, dict) or set(value) - EXEC_KEYS or "side" not in value:
        raise PlanError("contract", "[exec] must be a table with side = 0, 1 or \"any\" and, "
                                    "optionally, supplemental = true, sm_count = N and coschedule = N "
                                    f"(keys {sorted(EXEC_KEYS)})", code="exec_table")
    side, supplemental = value["side"], value.get("supplemental", False)
    if isinstance(side, bool) or side not in (0, 1, "any"):
        raise PlanError("contract", f"[exec] side must be 0 or 1, the locality domain (one die of a B200 or "
                                    f"B300) whose SMs run the launch, or \"any\" for every domain's "
                                    f"guaranteed SMs, got {side!r}", code="exec_table")
    if not isinstance(supplemental, bool):
        raise PlanError("contract", f"[exec] supplemental must be true or false, got {supplemental!r}",
                        code="exec_table")
    if side == "any" and supplemental:
        raise PlanError("contract", "[exec] side = \"any\" takes every domain's guaranteed SMs, and "
                                    "supplemental = true adds one domain's extras: drop supplemental, or "
                                    "name the side (exec_any_supplemental)", code="exec_any_supplemental")
    out = {"side": side, **({"supplemental": True} if supplemental else {})}
    for key in ("sm_count", "coschedule"):
        n = value.get(key)
        if n is None:
            continue
        if isinstance(n, bool) or not isinstance(n, int) or n < 2 or n % 2 or (key == "coschedule" and n > 32):
            raise PlanError("contract", f"[exec] {key} must be an even count of SMs, at least 2"
                                        f"{' and at most 32' if key == 'coschedule' else ''}, as the "
                                        f"driver's split takes it, got {n!r} (exec_{key})", code=f"exec_{key}")
        out[key] = n
    if out.get("sm_count", 0) % out.get("coschedule", 1):
        raise PlanError("contract", f"[exec] sm_count {out['sm_count']} is not a multiple of coschedule "
                                    f"{out['coschedule']}, which the driver's split needs (exec_coschedule)",
                        code="exec_coschedule")
    return out


def _take_captured_geometry(rx) -> None:
    rec, row = rx.pb_rec, rx.pb_row
    took = []
    for k, got, cap in (("grid", rx.state.get("grid"), rec.get("grid")),
                        ("block", rx.state.get("block"), rec.get("block")),
                        ("smem", rx.state.get("smem", rx.state.get("shmem")), rec.get("smem_dynamic"))):
        if got is None:
            rx.state = dict(rx.state, **{k: (list(cap) if k != "smem" else int(cap or 0))})
            took.append(k)
            continue
        norm = (list(got) + [1] * (3 - len(got)) if isinstance(got, (list, tuple)) else got)
        if k != "smem" and isinstance(got, int) and not isinstance(got, bool):
            norm = [got, 1, 1]
        if norm != (list(cap) if k != "smem" else int(cap or 0)):
            raise PlanError("contract", f"'{k}' = {got!r}, and launch {row['launch']} was captured with {k} "
                                        f"{cap!r}: a replay launches the captured geometry (drop the key, or "
                                        f"capture a launch with the geometry you want) "
                                        f"(launch_geometry_mismatch)", code="launch_geometry_mismatch")
    if took:
        rx.notes.append(f"{', '.join(took)} from launch {row['launch']} (the captured launch)")
    rx.notes.extend(replay_attr_notes(rec.get("attrs")))


def _resolve_cluster(rx):
    stated = rx.state.get("cluster")
    rec = rx.pb_rec
    cluster = None
    if stated is not None:
        cluster = check_cluster(stated)
        cap_cl = ((rec or {}).get("attrs") or {}).get("cluster_dim")
        if rec is not None and list(cap_cl or [1, 1, 1]) != cluster:
            rx.notes.append(f"cluster {cluster} differs from the captured {cap_cl or [1, 1, 1]}")
    elif rec is not None and (rec.get("attrs") or {}).get("cluster_dim"):
        cluster = check_cluster((rec.get("attrs") or {})["cluster_dim"], "the captured cluster_dim")
        rx.notes.append(f"cluster {cluster} from launch {rx.pb_row['launch']}")
    if cluster == [1, 1, 1]:
        cluster = None
    if rec is not None and stated is not None:
        comp = ((rx.job.get("import_launch") or {}).get("compiled_cluster") or {}).get(rec.get("symbol"))
        if comp is not None and list(comp) != (cluster or [1, 1, 1]):
            raise PlanError("contract",
                            f"'cluster' = {stated!r}, and the cubin already requires cluster {list(comp)} "
                            f"for {rec.get('symbol')!r}: a replay launches the compiled cluster, so drop the "
                            f"key (cluster_conflict)", code="cluster_conflict")
    return cluster


def _span_param(rx) -> None:
    """``bench.span`` names the buffer parameter each CTA writes its %globaltimer stamps into
    (docs/LAUNCH_PLAN.md "Span timing"): 64-bit integers the kernel writes, a record of
    SPAN_RECORD_WORDS words for each CTA when the grid is a number here. It becomes a probe,
    because its stamps change every launch."""
    name = (rx.bench or {}).get(SPAN_KEY)
    if name is None:
        return
    what = f"bench.span {name!r}"
    pi = rx.by_name.get(name)
    if pi is None or rx.params[pi]["kind"] != "buffer" or rx.params[pi].get("hidden"):
        bufs = [rx.params[i]["name"] for i in rx.bufs if not rx.params[i].get("hidden")]
        raise PlanError("contract", f"{what} is not a buffer parameter of this kernel (buffers: "
                                    f"{bufs}) (span_param)", code="span_param")
    if rx.roles.get(pi) != "output" or rx.params[pi].get("role") == "input":
        raise PlanError("contract", f"{what} is an input here (a pointer to const, or left out of "
                                    "'outputs'), and each CTA writes its stamps there: declare it "
                                    "unsigned long long* (span_param)", code="span_param")
    elem = rx.params[pi].get("elem")
    if elem not in ("u64", "i64"):
        raise PlanError("contract", f"{what} holds {elem} elements, and the stamps are 64-bit "
                                    "integers: declare it unsigned long long* (span_param)",
                        code="span_param")
    if rx.gpu_count != 1:
        raise PlanError("contract", f"{what}: a span reads GPU 0's records, and the plan runs on "
                                    f"gpu_count {rx.gpu_count!r} (span_param)", code="span_param")
    grid = (_geom_expr_ints(rx.grid, rx.dims_res, "grid") if isinstance(rx.grid, str) else rx.grid)
    count = rx.res[pi].get("count")
    if grid is not None and all(isinstance(g, int) for g in grid) and count is not None:
        need = SPAN_RECORD_WORDS * _prod(grid)
        if count < need:
            raise PlanError("contract", f"{what} holds {count} words, and the grid's {_prod(grid)} "
                                        f"CTAs write {need} ({SPAN_RECORD_WORDS} each) (span_param)",
                            code="span_param")
    rx.probes.add(pi)


def h5_every_gpu_of(state: dict, gpu_count, notes: list) -> bool:
    """The plan's ``h5_every_gpu``: whether a run's .h5 also holds every buffer as each GPU held
    it (docs/LAUNCH_PLAN.md "Multiple GPUs in one process"). It needs a count the run can size
    the copies by before it starts, so ``gpu_count = "auto"`` (or a GPU constant with no count)
    refuses; on one GPU it changes nothing, and a note says so."""
    v = state.get("h5_every_gpu")
    if v is None:
        return False
    if not isinstance(v, bool):
        raise PlanError("contract", "'h5_every_gpu' must be true or false (true = the run .h5 also "
                                    "holds every buffer as each GPU held it, <name>_0 to "
                                    "<name>_<N-1>)")
    if not v:
        return False
    if gpu_count == "auto":
        raise PlanError("contract", "'h5_every_gpu' needs an explicit gpu_count (2 to 8): the run "
                                    "sizes the .h5's copy per GPU before it starts, and \"auto\" "
                                    "leaves the count to the server", code="h5_every_gpu_count")
    if gpu_count == 1:
        notes.append("'h5_every_gpu' changes nothing on one GPU: the run .h5 holds GPU zero's "
                     "buffers either way")
        return False
    return True


def _resolve_options(rx) -> None:
    state = rx.state
    rx.atol, rx.rtol = _tol(state, "atol"), _tol(state, "rtol")
    rx.tol_by_name = _tol_map(state.get("tol"), rx.by_name, rx.params, rx.roles, rx.out_idx, rx.atol, rx.rtol)
    rx.places = _places_map(state.get("places"), rx.by_name, rx.params)
    rx.probes = _probes_set(state.get("probes"), rx.by_name, rx.params, rx.roles,
                            positional=state.get("inputs") is not None or (
                                state.get("outputs") is not None and not rx.outputs_names),
                            named_outputs=bool(rx.outputs_names))
    if state.get("task") is not None:
        rx.task = _resolve_task(state.get("task"), params=rx.params, by_name=rx.by_name, roles=rx.roles,
                                dims_res=rx.dims_res, outputs_order=state.get("outputs"),
                                counts={pi: r.get("count") for pi, r in rx.res.items()})
        rx.notes.append(f"[task] {rx.task['name']!r}: a kbox climb / bench "
                        "task; a serve runs its launch only")
    implied: list = []
    phased: list = []
    timed: list = []
    rx.bench = _bench_of(state, implied, phased, timed)
    # the table's `timed = false`: plain runs leave the bench out (serve/run/resolve.py)
    rx.bench_timed = not timed or timed[0]
    # Power's phases from a table that also holds Perf's settings
    rx.bench_phased = phased[0] if phased else None
    # the keys bench_wire added that the plan's table did not name (a phased table's power
    # "raw"), so a run whose Timing tab says phased_timing "off" can take them out again
    rx.bench_implied = implied
    _span_param(rx)
    if (trace := state.get("trace")) is not None:
        if not isinstance(trace, dict):
            raise PlanError("contract", "'trace' must be {'warp': N|-1} or {'warps': a set of warps}")
        if trace.get("warps") is not None:
            # a set of warps, in the trace request's words (warp_select.py); the launch is checked
            # when the trace runs, as a request's set is
            from . import warp_select
            if "warp" in trace:
                raise PlanError("contract", "trace takes warp (one global warp index, -1 = all warps) "
                                            "or warps (a set), not both")
            try:
                warp_select.parse(trace["warps"])
            except warp_select.WarpSelectError as e:
                raise PlanError("contract", f"trace.warps: {e}") from None
            rx.trace = {"warps": trace["warps"]}
        else:
            w = -1 if trace.get("warp", 0) == "all" else trace.get("warp", 0)
            if isinstance(w, bool) or not isinstance(w, int) or w < -1:
                raise PlanError("contract", "trace.warp must be an int >= -1 (-1 = all warps)")
            rx.trace = {"warp": w}
    rx.readback = _caps_of(rx, "readback")
    rx.saved = _caps_of(rx, "saved")
    kc = state.get("ktime_compare", {})
    if not isinstance(kc, dict) or ("ktime_compare" in state and not kc):
        raise PlanError("contract", "ktime_compare must name buffers and nonempty index lists")
    if kc:
        from .sasspatch import ktime_compare_error
        for nm, indices in kc.items():
            if nm not in rx.by_name or rx.params[rx.by_name[nm]]["kind"] != "buffer":
                raise PlanError("contract", f"ktime_compare[{nm!r}]: not a buffer parameter")
            cap = (rx.readback.get(nm) if isinstance(rx.readback, dict) else rx.readback)
            if why := ktime_compare_error(indices, rx.res[rx.by_name[nm]]["count"], cap, deferred_count=True):
                raise PlanError("contract", f"ktime_compare[{nm!r}]: {why}")
    rx.ktime_compare = kc
    rx.capture = state.get("capture")
    if rx.capture is not None and rx.capture not in ("both", "outputs"):
        raise PlanError("contract", "'capture' must be \"both\" or \"outputs\" (inputs keep a glimpse; "
                                    "nothing is staged or fetched for them)")
    rx.save_h5 = bool(state.get("save_h5", True))
    rx.timeout = state.get("timeout")
    if rx.timeout is not None:
        try:
            rx.timeout = float(rx.timeout)
        except (TypeError, ValueError):
            raise PlanError("contract", "'timeout' must be a number (s)")
    rx.ref, rx.ref_launch = _plan_ref(state, rx.dims_res)


def _plan_ref(state: dict, dims_res: dict):
    """The plan's ``ref`` and ``ref_launch``: the build run {compare: true} judges this kernel against
    when the request names no side 0 of its own, and that build's own launch. They are only the defaults
    of the run's ``ref`` and ``ref_launch`` (serve/run/prepare.py). ``ref`` takes a version id only
    (another kernel's too), since a plan outlives a patch stack's numbers."""
    ref, rl = state.get("ref"), state.get("ref_launch")
    if ref is None:
        if rl is not None:
            raise PlanError("contract", "'ref_launch' is the launch of the plan's ref: set ref = \"v_…\" too")
        return None, None
    from .versions import is_version_id
    if not isinstance(ref, str) or not is_version_id(ref):
        raise PlanError("contract", f"'ref' must be a saved version's id (\"v_\" and 24 hex): the build "
                                    f"run {{compare: true}} checks this kernel's outputs against (got {ref!r})")
    if rl is None:
        return ref, None
    if not isinstance(rl, dict) or not rl or set(rl) - {"grid", "block", "shmem", "smem"}:
        raise PlanError("contract", "'ref_launch' is { grid, block, shmem } (any of them): the ref's own "
                                    "launch, where a key left out is this plan's")
    if "smem" in rl and "shmem" in rl:
        raise PlanError("contract", "'ref_launch': 'smem' and 'shmem' are one key: give one")
    out = {k: _dims3(rl[k], f"'ref_launch.{k}'", allow_symbol=k == "grid")
           for k in ("grid", "block") if k in rl}
    if isinstance(out.get("grid"), list) and isinstance(out["grid"][0], str):
        raise PlanError("contract", "'ref_launch.grid' takes numbers or a dims expression, not "
                                    "num_sms, which only the plan's own grid may name")
    if (sm := rl.get("shmem", rl.get("smem"))) is not None:
        out["shmem"] = sm
    try:
        _check_launch_caps(out.get("grid"), out.get("block"), dims_res)
        if sm is not None:
            _check_smem_cap(sm, dims_res)
    except PlanError as e:
        raise PlanError("contract", f"'ref_launch': {e}") from None
    return ref, out


def _bench_of(state: dict, implied: Optional[list] = None, phased_out: Optional[list] = None,
              timed_out: Optional[list] = None):
    """The plan's Perf benchmark block, or None. Its Power phases, judged here, go
    on ``phased_out`` for a run that asks for phased timing (plan_eval.split_bench), and a table's
    ``timed`` switch, which the block never carries, goes on ``timed_out``."""
    bench = state.get("bench", state.get("benchmark"))
    if bench is True:
        return dict(DEFAULT_BENCH)
    if bench in (False, None):
        return None
    if isinstance(bench, dict):
        try:
            timed, bench = bench_timed(bench)
        except ValueError as exc:
            raise PlanError("contract", str(exc)) from exc
        if timed_out is not None:
            timed_out.append(timed)
        table, phased = split_bench(bench)
        try:
            wired = bench_wire(table, implied=implied)
            if phased is not None:
                bench_wire({"phased": phased})
        except ValueError as exc:
            raise PlanError("contract", str(exc)) from exc
        if phased is not None and phased_out is not None:
            phased_out.append(phased)
        return wired
    raise PlanError("contract", f"'bench' must be a bool or a table of {list(PLAN_BENCH_KEYS)}")


# What each per-buffer count key caps: ``readback`` the elements a run returns, ``saved`` the leading
# values of each output the run's .h5 keeps when the plan wants more than the "Saved outputs" setting
# (serve/run_h5.py saved_caps), the plan author's choice.
_CAP_WORDS = {"readback": "max elements returned", "saved": "leading values of each output the run's .h5 keeps"}


def _count_cap(v, what: str, words: str, dims_res: dict, point):
    if isinstance(v, str) and not isinstance(v, bool):
        from .abi import DimError, eval_dim
        try:
            v = eval_dim(v, dims_res)
        except (DimError, ZeroDivisionError) as e:
            raise PlanError("contract", f"{what} {v!r}: {e} (name it under 'dims')")
    if isinstance(v, bool) or not isinstance(v, int) or v < 0:
        raise PlanError("contract", f"{what} must be an int >= 0 or a dims expression ({words}"
                        + (f"; at shape {point!r} it is {v!r}" if point else f"; it is {v!r}") + ")")
    return int(v)


def _caps_of(rx, key: str):
    """The plan's ``key`` (``readback`` or ``saved``): one count for every buffer, a table
    { name = N } of per-buffer counts, or None. A count may be a dims expression."""
    words = _CAP_WORDS[key]
    caps = rx.state.get(key)
    if isinstance(caps, dict):
        for nm, v in caps.items():
            if nm not in rx.by_name or rx.params[rx.by_name[nm]]["kind"] != "buffer":
                raise PlanError("contract", f"{key}[{nm!r}]: not a buffer parameter of this kernel")
        return {str(k): _count_cap(v, f"{key}[{k!r}]", words, rx.dims_res, rx.point) for k,
                v in caps.items()}
    if isinstance(caps, str):
        return _count_cap(caps, f"'{key}'", words, rx.dims_res, rx.point)
    if caps is not None and (isinstance(caps, bool) or not isinstance(caps, int) or caps < 0):
        raise PlanError("contract", f"'{key}' must be an int >= 0 ({words} per buffer) or a "
                                    "table { name = N } of per-buffer counts")
    return caps


def _ships_by_h5(r: dict) -> bool:
    return r["array"] is not None and not r.get("recipe")


def _write_inputs_h5(rx, src_hash: str) -> bool:
    if not rx.out_h5 or not (any(_ships_by_h5(r) for r in rx.res.values()) or rx.expected_arr):
        return False
    try:
        # after the plan ran, so never an h5py beside it
        h5py = _own_import("h5py")
    except ModuleNotFoundError:
        raise PlanError("write", f"h5py is not installed {rx.job.get('h5py_where') or 'on the serve host'}; "
                                 f"plan arrays cannot be shipped")
    except ImportError as e:
        # an h5py beside the plan, refused
        raise PlanError("write", f"{e}; plan arrays cannot be shipped")
    # derived from the plan, so 0644 and unflushed; h5py writes the temp by name. The evaluation's
    # own product, which the next one makes again: housekeeping, nobody's edit of the kernel
    # (serve/kernel_marks.py)
    with _rio.unwatched(), _rio.atomic_path(rx.out_h5, mode=0o644, fsync=False) as tmp:
        with h5py.File(tmp, "w") as f:
            f.attrs["schema"] = SCHEMA
            f.attrs["plan_sha256"] = src_hash
            for pi, r in rx.res.items():
                if _ships_by_h5(r):
                    f.create_dataset(rx.params[pi]["name"], data=_shaped(r["array"], r.get("shape")))
            for pi, arr in rx.expected_arr.items():
                sh = rx.expected_shape.get(pi) or rx.res[pi].get("shape")
                f.create_dataset("ref_" + rx.params[pi]["name"], data=_shaped(arr, sh))
    return True


def _shaped(arr: np.ndarray, shape) -> np.ndarray:
    return arr.reshape(shape) if shape and int(arr.size) == _prod(shape) else arr


def _resolved_row(rx, pi: int) -> dict:
    p, r = rx.params[pi], rx.res[pi]
    ent = {"param": pi, "name": p["name"], "kind": p["kind"], "elem": p.get("elem"), "role": rx.roles.get(pi)}
    if p.get("elem_override"):
        ent.update(elem_override=True, sig_elem=p.get("sig_elem"))
    if p.get("hidden"):
        ent["hidden"] = True
        if "declared_role" in p:
            ent["declared_role"] = p["declared_role"]
    if p["kind"] == "tensor_map":   # its binding only: the rest of the row is a buffer's
        ent["tensor_map"] = dict(r["tensor_map"])
        return ent
    if p["kind"] != "buffer":
        if r["value"] is not None:
            ent["value"] = r["value"]
        for key in ("gpu_id", "num_gpu"):
            if r.get(key):
                ent[key] = True
        if p.get("tag"):
            ent["tag"] = True          # an empty tag struct: no value to bind (plan_wire.stale_reasons)
        return ent
    if r["count"] is not None:
        ent["count"] = int(r["count"])
    if r.get("recipe"):
        ent["fill"] = dict(r["recipe"])
        if r.get("fill_digest"):
            ent["fill_digest"] = r["fill_digest"]
    elif r["array"] is not None:
        ent["fill"] = {"pattern": "h5", "path": rx.h5_rel, "dataset": p["name"], "source": r["fill"]}
    elif r["fill"] is not None:
        ent["fill"] = r["fill"]
    cap = (rx.readback.get(p["name"]) if isinstance(rx.readback, dict) else rx.readback)
    if cap is not None:
        ent["read_back"] = int(min(cap, r["count"] or cap))
    if p["name"] in rx.ktime_compare:
        ent["ktime_compare"] = list(rx.ktime_compare[p["name"]])
    if r.get("pack"):
        ent["pack"] = dict(r["pack"])
    if (place := rx.places.get(p["name"])) is not None:
        if r.get("pack"):
            raise PlanError("contract", f"places[{p['name']!r}]: {p['name']!r} is a member of pack "
                                        f"group {r['pack']['group']!r}, and a group is ONE buffer — place "
                                        f"the whole group, not a member")
        ent["place"] = place
    if pi in rx.probes:
        why = ("it has an [expected] reference" if pi in rx.expected_arr or pi in rx.expected_ref
               else f"it is a member of pack group {r['pack']['group']!r} (a group is ONE buffer: probe a "
                    f"buffer of its own)" if r.get("pack")
               else "it is a page_side/side_hash table the worker fills"
               if isinstance(r.get("fill"), dict) and r["fill"].get("pattern") in PAGE_SIDE_FILLS else None)
        if why:
            raise PlanError("contract", f"probes: {p['name']!r}: {why}; a probe changes every launch and is "
                                        f"never verified (probe_conflict)", code="probe_conflict")
        ent["probe"] = True
    if sh := r.get("shape") or rx.expected_shape.get(pi):
        ent["shape"] = [int(x) for x in sh]
    if rx.roles.get(pi) == "output":
        ent["tol"] = dict(rx.tol_by_name[p["name"]])
    if pi in rx.expected_arr:
        ent["expected"] = {"path": rx.h5_rel, "dataset": "ref_" + p["name"], "atol": ent["tol"]["atol"],
                           "rtol": ent["tol"]["rtol"]}
    elif pi in rx.expected_ref:
        ent["expected"] = dict(rx.expected_ref[pi], atol=ent["tol"]["atol"], rtol=ent["tol"]["rtol"])
    return ent


def _resolved_plan(rx, src_hash: str, fmt: str, header: Optional[dict], args_out: list,
                   wrote_h5: bool) -> dict:
    resolved = {"schema": SCHEMA, "hash": src_hash, "format": fmt, "grid": rx.grid, "block": rx.block,
                "shmem": rx.smem, "dims": rx.dims, "gpu_type": rx.gpu,
                **({"allowed_arches": list(rx.allowed_arches)}
                   if getattr(rx, "allowed_arches", None) else {}),
                "args": args_out, "bench": rx.bench,
                # this evaluator refuses an unbound scalar (plan_resolve._require_scalars)
                "scalars_bound": True,
                "trace": rx.trace, "atol": rx.atol, "rtol": rx.rtol, "readback": rx.readback,
                "capture": rx.capture, "save_h5": rx.save_h5, "timeout": rx.timeout, "notes": rx.notes,
                "cooperative": rx.cooperative,
                # only when the plan names it, so every other plan resolves as before
                **({"saved": rx.saved} if rx.saved is not None else {}),
                **({"exec": dict(rx.exec_side)} if rx.exec_side is not None else {}),
                # like plan_file's resolver: a plan that never asked for GPUs keeps its old shape
                **({"gpu_count": rx.gpu_count}
                   if rx.gpu_count != 1 or "gpu_count" in rx.state else {}),
                **({"gpu_count_explicit": True} if rx.state.get("gpu_count") == 1 else {}),
                **({"multi_gpu": rx.state["multi_gpu"]} if "multi_gpu" in rx.state else {}),
                # as the plan says it, so a conversion keeps it; h5_every_gpu_on says whether it acts
                **({"h5_every_gpu": rx.state["h5_every_gpu"]} if "h5_every_gpu" in rx.state else {}),
                **({"h5_every_gpu_on": True} if rx.h5_every_gpu else {}),
                "h5": rx.h5_rel if wrote_h5 else None,
                "has_expected": bool(rx.expected_arr or rx.expected_ref), "outputs": rx.outputs_names,
                "fill_rules": FILL_RULES}
    if getattr(rx, "bench_implied", None):
        resolved["bench_implied"] = list(rx.bench_implied)
    if getattr(rx, "bench_phased", None) is not None:
        resolved["bench_phased"] = rx.bench_phased
    if rx.bench is not None and getattr(rx, "bench_timed", True) is False:
        # the table keeps its settings for timed runs, and a plain run leaves them out
        resolved["bench_timed"] = False
    # the bench table as the plan wrote it: the page's Perf and power controls show these values
    table = rx.state.get("bench", rx.state.get("benchmark"))
    if isinstance(table, dict):
        resolved["bench_table"] = table
    if isinstance(rx.job.get("sweep_info"), dict):
        resolved["sweep"] = rx.job["sweep_info"]
    if rx.shape_info is not None:
        resolved.update(shape_name=rx.shape_info["shape"], shapes=list(rx.shape_info["shapes"]),
                        shape_role={k: rx.shape_info[k] for k in ("target", "check", "note")})
    if rx.task is not None:
        resolved["task"] = rx.task
    if header and header.get("name"):
        resolved["header"] = {"name": str(header["name"]), "sha256": header.get("sha256")}
    if rx.packs:
        resolved["packs"] = rx.packs
    if rx.pb_row is not None:
        resolved["param_bytes"] = rx.pb_row
    if rx.cluster is not None:
        resolved["cluster"] = rx.cluster
    if rx.launch_attrs:
        resolved["launch_attrs"] = rx.launch_attrs
    if rx.ref is not None:
        resolved["ref"] = rx.ref
        if rx.ref_launch:
            resolved["ref_launch"] = rx.ref_launch
    if rx.defines is not None and (rx.defines.cpp or rx.defines.sass_table):
        # docs/PLAN_DEFINES.md: a plan without defines keeps its old shape, and "sass" is there exactly
        # when the plan has a [sass_defines] table, an empty one included
        # "sass_point": the [sass_defines] names this point's shape table or [sweep] key set, which a sweep
        # may run on a variant of the inline SASS apply (docs/PLAN_DEFINES.md §5.2)
        point = (rx.shape_info or {}).get("sass")
        resolved["defines"] = {"cpp": dict(rx.defines.cpp),
                               **({"sass": dict(rx.defines.sass)} if rx.defines.sass_table else {}),
                               **({"sass_point": list(point)} if point else {})}
    return resolved


def _write_resolved_json(path: str, resolved: dict) -> None:
    # derived from the plan, so 0644 and unflushed; housekeeping, as the inputs file is
    with _rio.unwatched():
        _rio.atomic_write_json(path, resolved, indent=1, sort_keys=True, mode=0o644, fsync=False)


PARAM_BYTES_KEYS = frozenset({"launch", "patches", "not_pointer_tables"})
EXEC_KEYS = frozenset({"side", "supplemental", "sm_count", "coschedule"})
PATCH_KEYS = frozenset({"at", "buffer", "offset"})
MAX_CLUSTER_CTAS = 16
_DROPPED_ATTRS = ("cluster_scheduling_policy", "priority", "mem_sync_domain", "mem_sync_domain_map",
                  "preferred_smem_carveout", "access_policy_window", "portable_cluster_size_mode",
                  "nvlink_util_centric_scheduling")
# dropped attributes the plan's own launch keys can set (launch_attrs.py)
_PLAN_KEY_OF = {"cluster_scheduling_policy": "cluster_policy", "access_policy_window": "l2_window",
                "portable_cluster_size_mode": "portable_cluster_size",
                "preferred_smem_carveout": "smem_carveout"}
_REFUSED_ATTRS = ("launch_completion_event", "programmatic_event", "device_updatable_kernel_node")


def _pb_refuse(code: str, msg: str):
    raise PlanError("contract", f"[param_bytes]: {msg} ({code})", code=code)


def check_cluster(v, what: str = "'cluster'"):
    if not (isinstance(v, (list, tuple)) and len(v) == 3
            and all(isinstance(x, int) and not isinstance(x, bool) and x >= 1 for x in v)):
        raise PlanError("contract", f"{what} must be [x, y, z] of ints >= 1", code="bad_cluster")
    if (n := v[0] * v[1] * v[2]) > MAX_CLUSTER_CTAS:
        raise PlanError("contract", f"{what} {list(v)} is {n} CTAs per cluster; CUDA allows at most "
                                    f"{MAX_CLUSTER_CTAS}", code="bad_cluster")
    return [int(x) for x in v]


def cluster_grid_error(cluster, grid) -> Optional[str]:
    if not cluster or not grid:
        return None
    return next((f"grid {list(grid)} is not a multiple of the cluster {list(cluster)} on axis {'xyz'[ax]}"
                 for ax, (g, c) in enumerate(zip(grid, cluster)) if isinstance(g, int) and g % c), None)


def replay_attr_notes(attrs: dict) -> list:
    notes = []
    attrs = attrs if isinstance(attrs, dict) else {}
    for k in _REFUSED_ATTRS:
        if attrs.get(k):
            raise PlanError("contract", f"the launch sets {k!r}, which a "
                            "replay cannot honour", code="bad_attr")
    if attrs.get("cooperative") in (1, True):
        raise PlanError("contract", "the launch was cooperative; v1 cannot replay a cooperative kernel "
                                    "through its parameter buffer (the driver refuses the param-buffer ABI "
                                    "for cooperative launches)", code="cooperative_param_bytes")
    pc = attrs.get("preferred_cluster_dim")
    if pc is not None and list(pc) != list(attrs.get("cluster_dim") or []):
        notes.append(f"preferred_cluster_dim {pc} replayed as the plan's preferred_cluster, unless "
                     "the plan states its own")
    if attrs.get("programmatic_stream_serialization") in (1, True):
        notes.append("programmatic_stream_serialization dropped: a single replayed launch has no "
                     "predecessor, so griddepcontrol.wait returns at once")
    if dropped := [k for k in _DROPPED_ATTRS if attrs.get(k) is not None]:
        keys = [f"{_PLAN_KEY_OF[k]} for {k}" for k in dropped if k in _PLAN_KEY_OF]
        notes.append(f"launch attribute(s) {dropped} dropped: timing hints, and both compare sides drop them"
                     + (f"; the plan's own launch keys set them ({', '.join(keys)})" if keys else ""))
    return notes


def resolve_param_bytes(pb, job: dict, params: list, res: dict, by_name: dict, elem_bytes: dict):
    import base64
    lid, rec = _pb_launch_record(pb, job.get("import_launch"))
    try:
        blob = base64.b64decode(rec.get("param_bytes") or "", validate=True)
    except (ValueError, TypeError):
        _pb_refuse("bad_param_bytes", f"launch {lid}'s param_bytes is not base64")
    cap_bufs = {b["name"]: b for b in rec.get("buffers") or []
                if isinstance(b, dict) and isinstance(b.get("name"), str)}
    sites = {int(p["at"]): p for p in rec.get("patches") or []}
    npt = _pb_pointer_tables(pb, rec, lid)
    raw = pb.get("patches")
    if not isinstance(raw, list):
        _pb_refuse("bad_param_bytes", "patches must be a list of {at, buffer, offset?}")
    rows, bound, seen = [], set(), set()
    for k, p in enumerate(raw):
        what = f"patches[{k}]"
        if not isinstance(p, dict):
            _pb_refuse("bad_param_bytes", f"{what} must be a table")
        if unknown := sorted(set(p) - PATCH_KEYS):
            _pb_refuse("unknown_key", f"{what}: unknown key(s) {unknown} (known: {sorted(PATCH_KEYS)})")
        at = p.get("at")
        if isinstance(at, bool) or not isinstance(at, int) or at not in sites:
            _pb_refuse("patch_site_unknown", f"{what}: at = {at!r} is not an address site of launch {lid} "
                                             f"(sites: {sorted(sites)}); a plan may re-point an address, "
                                             f"never overwrite another parameter byte")
        if at in seen:
            _pb_refuse("patch_duplicate", f"{what}: site {at} is bound twice")
        seen.add(at)
        site = sites[at]
        nm = p.get("buffer")
        pi = by_name.get(nm) if isinstance(nm, str) else None
        if pi is None or params[pi]["kind"] != "buffer":
            _pb_refuse("patch_buffer_unknown", f"{what}: buffer {nm!r} is not a [buffers] entry "
                                               f"({[q['name'] for q in params if q['kind'] == 'buffer']})")
        off = p.get("offset", site.get("offset", 0))
        if isinstance(off, bool) or not isinstance(off, int) or off < 0:
            _pb_refuse("bad_param_bytes",
                       f"{what}: offset must be an int >= 0 (omitted = the captured offset)")
        cap = cap_bufs.get(site.get("buffer")) or {}
        reach = int(cap.get("bytes", 0)) - int(site.get("offset", 0))
        cnt = res[pi].get("count") or params[pi].get("count")
        nbytes = int(cnt) * elem_bytes.get(params[pi]["elem"], 8) if cnt else 0
        if off < int(site.get("offset", 0)) or nbytes - off < reach:
            _pb_refuse("buffer_too_small",
                       f"{what}: the kernel may reach {site.get('offset', 0)} byte(s) before site {at}'s "
                       f"address and {reach} from it (captured allocation {site.get('buffer')!r}, "
                       f"{cap.get('bytes')} bytes); {nm!r} ({nbytes} bytes) at offset {off} cannot hold that")
        align = int(site.get("align", 1))
        if off % align:
            _pb_refuse("patch_misaligned", f"{what}: offset {off} is not a multiple of the captured "
                                           f"alignment {align} (the replayed address must keep the captured "
                                           f"alignment: TMA, divisibility and assumed_align depend on it)")
        rows.append({"at": at, "buffer": nm, "offset": off, "kind": site.get("kind", "ptr"), "align": align,
                     "reach": reach, "captured_buffer": site.get("buffer"),
                     "captured_offset": int(site.get("offset", 0))})
        bound.add(pi)
    if missing := sorted(set(sites) - seen):
        _pb_refuse("patch_unbound",
                   f"launch {lid}'s address site(s) {missing} are not bound: every captured address must be "
                   f"re-pointed, or the kernel reads the capture's stale addresses")
    rows.sort(key=lambda r: r["at"])
    row = {"launch": lid, "size": len(blob), "bytes_b64": base64.b64encode(blob).decode(),
           "symbol": rec.get("symbol"), "cubin_sha256": rec.get("cubin_sha256"),
           "params": [{"offset": int(q["offset"]), "bytes": int(q["bytes"])} for q in rec.get("params")
                      or []], "patches": rows}
    if npt:
        row["not_pointer_tables"] = sorted(npt)
    from .sasspatch import (WORKER_STEP_PARAMS, param_bytes_rows,
                            param_rows_over_cap_msg, worker_step_params_limit)
    if (n := param_bytes_rows(row)) > WORKER_STEP_PARAMS:
        _pb_refuse("param_rows_over_cap", f"launch {lid}: "
                   + param_rows_over_cap_msg(n, len(rows), worker_step_params_limit()))
    return row, rec, bound


def _pb_launch_record(pb, ctx):
    if not isinstance(ctx, dict):
        _pb_refuse("param_bytes_not_import", "only an imported kernel has a captured launch to replay; this "
                                             "kernel's parameters come from its signature ([args])")
    if not isinstance(pb, dict):
        _pb_refuse("bad_param_bytes", "must be a table {launch, patches, not_pointer_tables?}")
    if unknown := sorted(set(pb) - PARAM_BYTES_KEYS):
        _pb_refuse("unknown_key", f"unknown key(s) {unknown} (known: {sorted(PARAM_BYTES_KEYS)})")
    lid = pb.get("launch")
    launches = ctx.get("launches") or {}
    if not isinstance(lid, str) or lid not in launches:
        _pb_refuse("unknown_launch", f"launch {lid!r} is not a stored launch of this artifact (stored: "
                                     f"{list(ctx.get('order') or sorted(launches))})")
    rec = launches[lid]
    base = ctx.get("base_cubin_sha256")
    if rec.get("cubin_sha256") != base:
        _pb_refuse("plan_stale",
                   f"launch {lid} was captured on cubin {str(rec.get('cubin_sha256'))[:16]}…, not on this "
                   f"artifact's current base cubin {str(base)[:16]}…: a rebuild is a new base and needs its "
                   f"own capture (run the DSL once with the capture on, then regenerate the plan)")
    if (sym := ctx.get("symbol")) is not None and rec.get("symbol") != sym:
        _pb_refuse("launch_other_kernel",
                   f"launch {lid} is of kernel {rec.get('symbol')!r}, and this plan is for {sym!r}")
    kparams = ctx.get("kparams")
    if isinstance(kparams, dict):
        want_layout = kparams.get(rec.get("symbol"))
        got_layout = [{"offset": int(p["offset"]), "bytes": int(p["bytes"])} for p in rec.get("params") or []]
        if want_layout is None or got_layout != want_layout:
            _pb_refuse("plan_stale", f"launch {lid}'s parameter layout is "
                       "not the base cubin's KPARAM_INFO for its kernel")
    if rec.get("unresolved"):
        sites = [u.get("at") for u in rec["unresolved"]]
        _pb_refuse("unmapped_pointer", f"launch {lid} holds device address(es) the capture could not size, "
                                       f"at parameter byte(s) {sites}; nothing can re-point them")
    return lid, rec


def _pb_pointer_tables(pb: dict, rec: dict, lid: str) -> list:
    npt = pb.get("not_pointer_tables", [])
    if not isinstance(npt, list) or not all(isinstance(x, str) for x in npt):
        _pb_refuse("bad_param_bytes", "not_pointer_tables must be a list of buffer names")
    tables = {t.get("buffer"): t for t in rec.get("pointer_tables") or [] if isinstance(t, dict)}
    if stray := sorted(set(npt) - set(tables)):
        _pb_refuse("bad_param_bytes", f"not_pointer_tables names {stray}, which launch {lid} did not list as "
                                      f"pointer tables ({sorted(tables)})")
    if open_tables := [t for nm, t in tables.items() if nm not in npt]:
        _pb_refuse("pointer_table", "these buffers hold values that are live device addresses (a table of "
                                    "pointers would replay stale addresses): "
                   + "; ".join(f"{t.get('buffer')!r} ({t.get('hits')} hits, first at byte offsets "
                               f"{list(t.get('first') or [])[:4]})" for t in open_tables)
                   + ". After checking they are coincidences in random data, list them in not_pointer_tables")
    return npt


def _geom_expr_ints(v: str, dims_res: dict, key: str) -> list:
    from .abi import DimError, eval_dim_csv
    try:
        vals = eval_dim_csv(v, dims_res)
    except DimError as e:
        raise PlanError("contract", f"{key!r} {v!r}: {e} (name it under 'dims')")
    if not 1 <= len(vals) <= 3 or any(x < 1 for x in vals):
        raise PlanError("contract", f"{key!r} must be an int or 1-3 ints (got {v!r} = {vals})")
    return vals + [1] * (3 - len(vals))


def _check_launch_caps(grid, block, dims_res: dict) -> None:
    from .sasspatch import block_over_cap, grid_over_axis_cap, threads_over_cap
    g = (_geom_expr_ints(grid, dims_res, "grid") if isinstance(grid, str) else grid)
    b = (_geom_expr_ints(block, dims_res, "block") if isinstance(block, str) else block)
    if g is not None and (over := grid_over_axis_cap(g)):
        raise PlanError("contract", f"'grid': {over}")
    if b is not None and (over := block_over_cap(b)):
        raise PlanError("contract", f"'block': {over}")
    if g is not None and b is not None and not isinstance(g[0], str) and (over := threads_over_cap(g, b)):
        raise PlanError("contract", f"'grid' x 'block': {over}")


def _check_smem_cap(smem, dims_res: dict) -> None:
    from .sasspatch import shmem_over_cap
    val = smem
    if isinstance(smem, str):
        from .abi import DimError, eval_dim
        try:
            val = int(eval_dim(smem, dims_res))
        except DimError as e:
            raise PlanError("contract", f"'smem' {smem!r}: {e} (name it under 'dims')")
    if over := shmem_over_cap(val):
        raise PlanError("contract", f"'smem': {over}")
