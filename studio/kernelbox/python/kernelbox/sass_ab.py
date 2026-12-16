"""Guarded edit -> A/B benchmark of two cubins (`kbox sass ab`). nvdisasm must accept both, every
output buffer must match byte-exact or the timings are withheld (rc 1), and rounds alternate so drift
hits both. Each timed round runs in a fresh KernelSession, so a fresh worker and CUDA context, which
loads the two cubins in that round's run order: where the driver loads a module can make a kernel up
to 0.5 % slower whatever its code (llama1b-mk LEDGER runs 245 to 248 on an RTX PRO 6000), so loading
both once would bias the A/B against the cubin loaded second. ``--remote`` / ``--boundary`` run the
same contract behind a KernelBox MCP boundary. No torch import, so plan building is testable without
CUDA.

It runs on a GPU, so it lives in KernelBox beside cubin_run and remote_run rather than in the
SASS editor (kerneltools.sassedit). The kernelbox package lends the verb to the editor's command
line through kerneltools.sass_verbs; ``kernelbox.ab_bench`` re-exports this module."""
from __future__ import annotations

def _se_api():
    from kerneltools import sassedit
    return sassedit

import argparse
import base64
import contextlib
import copy
import hashlib
import os
import sys
import tempfile
import time
from kernelbox.cubin_run import make_plan, parse_buffers_args, parse_dims


def add_ab_args(p: argparse.ArgumentParser) -> None:
    """Register the `ab` arguments; launch flags follow cubin_run's CLI, edit sugar the verbs it
    delegates to."""
    p.epilog = ("This command compares output bytes exactly. For numeric tolerances, "
                "use the atol and rtol fields of expected in the run_cubin MCP tool.")
    p.add_argument("baseline", help="baseline cubin path")
    p.add_argument("patched", nargs="?", default=None,
                   help="patched cubin path (omit when deriving via --edit/--control)")
    p.add_argument("--kernel", default=None,
                   help="kernel function name (launch + edit target; default: "
                        "the plan's kernel with --plan-file, else 'kernel')")
    p.add_argument("--grid", default=None, help="X or X,Y,Z (default 1, or the plan's)")
    p.add_argument("--block", default=None, help="X or X,Y,Z (default 1024, or the plan's)")
    p.add_argument("--smem", type=int, default=None, help="default 0, or the plan's")
    p.add_argument("--buf", action="append", default=[], metavar="NAME:DWORDS",
                   help="declare a zeroed device buffer (repeatable); ALL buffers are compared")
    p.add_argument("--args", default="",
                   help="comma list: buffer names / ints / floats; with --remote also "
                        "@args.json or a JSON list: the run_cubin@1 args_spec "
                        "(lineinfo-split ktime --args), typed and seeded buffers")
    from kernelbox import plan_args as _pa
    _pa.add_flags(p)  # --plan-file / --shape / --source: with --remote
    p.add_argument("--iters", type=int, default=None,
                   help="timed iterations per cubin (default 100; local only: the remote "
                        "benchmark is time-based, see --benchtime)")
    p.add_argument("--warmup", type=int, default=10, help="warmup launches per cubin (default 10)")
    p.add_argument("--rounds", type=int, default=4,
                   help="interleaved A/B rounds the iterations are split across (default 4; "
                        "even and at most --iters for the local A/B)")
    p.add_argument("--timeout-s", dest="timeout_s", type=float, default=None,
                   help="per-dispatch worker timeout in seconds (--remote: the per-launch "
                        "watchdog, eval_timeout_s)")
    p.add_argument("--json", action="store_true", help="emit machine-readable JSON (for LLMs/scripts)")
    r = p.add_argument_group(
        "remote", "run on the GPU behind a KernelBox MCP boundary (a host with no GPU): "
                  "the same gate and interleaving, two run_cubin_batch calls")
    r.add_argument("--remote", action="store_true",
                   help="run across the KernelBox MCP boundary (KBOX_MCP_BOUNDARY, else "
                        "the registry default); --boundary implies it")
    from kernelbox import remote_run as _rr
    _rr.add_boundary_args(r, priority_default=None)
    r.add_argument("--benchtime", type=float, default=None,
                   help="seconds of timed launches per round and cubin (default %g)"
                        % _rr.DEFAULT_BENCHTIME_S)
    _rr.add_l2_args(r)
    _rr.add_timing_args(r)
    r.add_argument("--promote", type=float, default=None, metavar="MIN_SPEEDUP",
                   help="also run the climb promotion test on the timed rounds: keep "
                        "patched only if the 99%% lower bound of its paired speedup "
                        "exceeds MIN_SPEEDUP (e.g. 1.02) and no guard tripped "
                        "(remote_run.promote_verdict; needs --rounds >= 4)")
    # edit sugar, applied --insert, --delete, --edit, then --control; indices name the layout at that
    # point
    p.add_argument("--insert", action="append", nargs=2, metavar=("IDX", "SASS"), default=None,
                   help="derive patched: INSERT one SASS instruction before IDX (length-changing; "
                        "repeatable, applied FIRST, in order; branches auto-retargeted; control "
                        "words from sass_sched unless --stall/--wait-mask/--wr-barrier/--rd-barrier "
                        "pin them; delegates to the `insert` resize core)")
    p.add_argument("--delete", action="append", type=int, metavar="IDX", default=None,
                   help="derive patched: DELETE instruction IDX (length-changing; repeatable, "
                        "applied after --insert, before --edit; branches auto-retargeted; "
                        "delegates to the `delete` resize core)")
    p.add_argument("--edit", action="append", nargs=2, metavar=("IDX", "SASS"), default=None,
                   help="derive patched: replace instruction IDX by SASS text (repeatable, applied in order; "
                        "delegates to the `text` edit core incl. --auto-stall)")
    p.add_argument("--control", type=int, default=None, metavar="IDX",
                   help="derive patched: edit instruction IDX's control fields "
                        "(--stall/--yield/--wr-barrier/--rd-barrier/--wait-mask/--reuse; "
                        "delegates to the `control` edit core; applied after any --edit)")
    from kerneltools.sassedit import add_edit_args
    add_edit_args(p, text=True, control=True, hazard=True)


def build_specs(a):
    """Two cubin_run plans for one session, identical but for step[0].kernel: 0 (baseline) and 1
    (patched)."""
    buffers, args = parse_buffers_args(a.buf, a.args)
    if not buffers:
        raise ValueError("ab needs at least one --buf NAME:DWORDS (outputs are what gets compared)")
    spec_a = make_plan(kernel=a.kernel, grid=parse_dims(a.grid), block=parse_dims(a.block),
                       smem=a.smem, buffers=buffers, args=args)
    spec_b = copy.deepcopy(spec_a)
    spec_b["plan"]["steps"][0]["kernel"] = 1
    return spec_a, spec_b


def _nvdisasm_gate(data):
    return _se_api().oracle_gate_bytes(data)


def derive_patched(a, workdir):
    """Apply the edit sugar to the baseline and return the patched cubin's path in ``workdir``, through
    the edit cores (their oracle gate, auto-stall, carry-over). Raises ValueError when an edit is
    refused."""
    api = _se_api()
    edit_control, edit_text = api.edit_control, api.edit_text
    edit_delete, edit_insert = api.edit_delete, api.edit_insert
    cur, step = a.baseline, 0
    for idx, sass in (a.insert or ()):
        step += 1
        out = os.path.join(workdir, "edit%d.cubin" % step)
        if edit_insert(cur, int(idx), [sass], out, kernel=a.kernel,
                       stall=a.stall, yield_=a.yield_, wr_barrier=a.wr_barrier,
                       rd_barrier=a.rd_barrier, wait_mask=a.wait_mask,
                       allow_hazard=a.allow_hazard):
            raise ValueError(f"--insert {idx} rejected (see error above)")
        cur = out
    for idx in (a.delete or ()):
        step += 1
        out = os.path.join(workdir, "edit%d.cubin" % step)
        if edit_delete(cur, idx, out, kernel=a.kernel, allow_hazard=a.allow_hazard):
            raise ValueError(f"--delete {idx} rejected (see error above)")
        cur = out
    for idx, sass in (a.edit or ()):
        step += 1
        out = os.path.join(workdir, "edit%d.cubin" % step)
        if edit_text(cur, int(idx), sass, out, kernel=a.kernel, arch=a.arch,
                     stall=a.stall, auto_stall=a.auto_stall,
                     stall_mode=a.stall_mode, allow_hazard=a.allow_hazard):
            raise ValueError(f"--edit {idx} rejected (see nvdisasm error above)")
        cur = out
    if a.control is not None:
        step += 1
        out = os.path.join(workdir, "edit%d.cubin" % step)
        if edit_control(cur, a.control, out, kernel=a.kernel, stall=a.stall,
                        yield_=a.yield_, wr_barrier=a.wr_barrier,
                        rd_barrier=a.rd_barrier, wait_mask=a.wait_mask,
                        reuse=a.reuse, allow_hazard=a.allow_hazard):
            raise ValueError(f"--control {a.control} rejected (see nvdisasm error above)")
        cur = out
    return cur


def compare_outputs(outs_a, outs_b):
    """Byte-exact comparison of every output buffer (name -> int32 CPU tensor): (all_match, [per-buffer
    reports])."""
    import torch
    if not outs_a or outs_a.keys() != outs_b.keys():
        raise ValueError("the two runs must return the same nonempty set of output buffers")
    reports, match = [], True
    for name, ta in outs_a.items():
        tb = outs_b[name]
        # Tensor equality broadcasts a short result and promotes unlike element types.
        if ta.dtype != torch.int32 or tb.dtype != torch.int32 or not ta.numel() or ta.numel() != tb.numel():
            raise ValueError(f"buffer {name!r} must contain the same positive number of int32 words in both runs")
        neq = ta.reshape(-1) != tb.reshape(-1)
        n_diff = int(neq.sum())
        reports.append({"name": name, "dwords": int(ta.numel()),
                        "n_diff_dwords": n_diff,
                        "first_diff": int(neq.nonzero()[0].item()) if n_diff else None})
        match = match and n_diff == 0
    return match, reports


def interleave_chunks(iters, rounds):
    """Split ``iters`` timed iterations into per-round chunk sizes (>=1 each)."""
    if iters <= 0:
        raise ValueError(f"--iters must be > 0, got {iters}")
    rounds = max(1, min(int(rounds), iters))
    base, rem = divmod(iters, rounds)
    return [base + (1 if r < rem else 0) for r in range(rounds)]


def _snapshot(out, bufs):
    """run_steps output -> {buffer: CPU int32 copy}: the session's device views are overwritten by the
    next launch."""
    if not isinstance(out, tuple):
        out = (out,)
    if len(out) != len(bufs):
        raise ValueError(f"the run returned {len(out)} buffers for {len(bufs)} declared")
    result = {}
    for b, tensor in zip(bufs, out):
        if tensor is None or tensor.numel() != b["dwords"]:
            raise ValueError(f"buffer {b['name']!r} did not return its declared {b['dwords']} words")
        result[b["name"]] = tensor.detach().to("cpu", copy=True)
    return result


def _bench_interleaved(open_session, *, iters, warmup, rounds, warnings):
    """Interleaved A/B timed rounds, so drift hits both cubins; the benchmark policy is the session's
    (_prepare_bench_launchers, _bench_timed_loop). ``open_session()`` returns ``(session, (steps_a,
    steps_b), n)`` on a fresh session. Each round opens one and closes it after: the worker loads a
    module on its first launch and keeps it until it exits, so the round's warmup loads both cubins
    in the round's run order, and over an even number of rounds each cubin is loaded first as often
    as second. At least one warmup launch per cubin keeps the module load out of the timed samples.
    A failed close of the last round's session is appended to ``warnings`` (_close_round).
    Returns (times_a_ms, times_b_ms)."""
    times = [[], []]
    chunks = interleave_chunks(iters, rounds)
    for r, chunk in enumerate(chunks):
        # alternate the order within a round: repeating A/B only shortens the drift distance, it does not
        # cancel the bias
        order = (0, 1) if r % 2 == 0 else (1, 0)
        session, steps, n = open_session()
        try:
            launchers = session._prepare_bench_launchers([steps[k] for k in order], n=n,
                                                         warmup=max(1, warmup))
            for k, launch_once in zip(order, launchers):
                got, _ = session._bench_timed_loop(
                    launch_once, iters=chunk, benchtime=None, l2_flush=1,
                    l2_flush_per_iter=1, wall_time=False)
                times[k].extend(got)
        except BaseException:
            _close_quietly(session)
            raise
        why = _close_round(session, more=r + 1 < len(chunks))
        if why is not None:
            warnings.append("the last timed round's session: %s" % why)
    return times[0], times[1]


def _close_quietly(session):
    try:
        session.close()
    except Exception:
        pass


def _close_round(session, *, more):
    """Close a session -> None, or what went wrong. A session that did not close cleanly may leave
    its worker and CUDA context alive, which could perturb a later round, so when ``more`` rounds
    follow it raises and the A/B stops (rc 2). After the last one nothing is left to protect, so the
    caller keeps the timings and reports the failure as a warning."""
    try:
        session.close()
    except Exception as e:
        why = "its close failed (%s: %s)" % (type(e).__name__, e)
    else:
        poisoned = getattr(session, "_poisoned", None)
        if not isinstance(poisoned, str):
            return None
        # _poisoned names either a worker that outlived its kill or an arena free that failed
        what = ("its worker did not exit" if getattr(session, "_undead_proc", None) is not None
                else "its device memory was not freed")
        why = "%s: %s" % (what, poisoned)
    if more:
        raise RuntimeError("%s, so no further round is timed" % why)
    return why


def _execute(a, base_bytes, patch_bytes, spec_a, spec_b):
    """The GPU half (split out so tests can fake it): correctness runs and compare on one session, then
    timing when allowed, each round on a session of its own (_bench_interleaved)."""
    from kernelbox.dev import KernelSession
    from kernelbox.launch_plan import resolve_plan
    from kernelbox._bench_format import _format_bench_result

    bufs = spec_a["buffers"]
    out_specs = [f"int32;n={b['dwords']}" for b in bufs]
    n_ctx = max([b["dwords"] for b in bufs], default=1)
    kw = dict(kernel_source=[bytes(base_bytes), bytes(patch_bytes)],
              func_name=[a.kernel, a.kernel], outputs=out_specs)
    if a.timeout_s is not None:
        kw["timeout"] = a.timeout_s

    def open_session():
        session = KernelSession(**kw)
        try:
            ni, os_, n, _, _, _, _ = session._resolve_inputs_and_outputs((), n=n_ctx)
            session._ensure_persistent_layout(list(ni), os_, n,
                                              scratch_mib=session._user_scratch_mib)
            steps = (resolve_plan(spec_a["plan"], session, [], os_, n),
                     resolve_plan(spec_b["plan"], session, [], os_, n))
        except BaseException:
            _close_quietly(session)
            raise
        return session, steps, n

    session, (steps_a, steps_b), n = open_session()
    try:
        outs_a = _snapshot(session.run_steps(steps_a, n=n), bufs)
        outs_b = _snapshot(session.run_steps(steps_b, n=n), bufs)
        match, reports = compare_outputs(outs_a, outs_b)
    except BaseException:
        _close_quietly(session)
        raise
    warnings = []
    # the timed rounds follow only on a match
    why = _close_round(session, more=match)
    if why is not None:
        warnings.append("the correctness runs' session: %s" % why)
    res = {"match": match, "buffers": reports}
    if match:
        ta, tb = _bench_interleaved(open_session, iters=a.iters, warmup=a.warmup,
                                    rounds=a.rounds, warnings=warnings)
        res["baseline"] = _format_bench_result(ta)
        res["patched"] = _format_bench_result(tb)
    if warnings:
        res["warnings"] = warnings
    return res


def _one_gpu(results):
    """The GPU every result ran on; two GPUs raise RemoteRunError (that A/B would compare devices)."""
    from kernelbox import remote_run as rr
    uuids = {rr.gpu_of(r).get("uuid") for r in results} - {None}
    if len(uuids) > 1:
        raise rr.RemoteRunError(
            "run", "the items ran on different GPUs (%s): an A/B needs one "
            "device; pin one with --gpu-type or a single-GPU boundary"
            % ", ".join(sorted(uuids)))
    for r in results:
        g = rr.gpu_of(r)
        if g.get("uuid"):
            return g
    return rr.gpu_of(results[0])


def _sm_clocks(results):
    vals = []
    for r in results:
        cur = ((r.get("gpu") or {}).get("clocks_mhz") or {}).get("current") or {}
        if isinstance(cur.get("sm"), (int, float)):
            vals.append(cur["sm"])
    return (min(vals), max(vals)) if vals else None


def _execute_remote(a, base_bytes, patch_bytes, launch):
    """The remote half, in at most two ``run_cubin_batch`` calls; failures raise RemoteRunError.
    Correctness: [A, B] from one launch, seed echoes agreeing, every output's full-buffer sha256
    compared (with ``repeat``, each launched twice, and B compared to A's bytes on the GPU). Timing,
    only on a match: alternating rounds of time-based benchmarks whose outputs must hash as before,
    all on one GPU; the verdict is remote_run.paired_verdict over the rounds."""
    from kernelbox import remote_run as rr

    rr.output_returns(launch, head=0)  # the full-buffer hashes only
    fa, _ = rr.target_fields(base_bytes, kernel=a.kernel, label="baseline")
    fb, _ = rr.target_fields(patch_bytes, kernel=a.kernel, label="patched")
    # one A/B is one step of its caller: both calls declare it (whole_step)
    remote = rr.Remote(a.boundary, priority=a.priority, gpu_type=a.gpu_type,
                       timeout_s=a.call_timeout_s, prog="kbox sass ab",
                       whole_step=a.whole_step)
    try:
        return _remote_ab(a, remote, fa, fb, launch)
    finally:
        remote.close()


def _prepare_ab_dither(items_a, items_b, floor_item, bench, caps, a, remote_info, rr):
    """Prepare phase-dithered A/B/floor items and null-twin metadata when enabled."""
    if not rr.dithers(bench, flag=getattr(a, "dither", True)):
        return None, items_a, items_b, floor_item
    from kernelbox import phase_dither as pd
    if caps.get("run_cubin_bench_samples") is True:
        # the samples themselves: the estimator fences every far one
        for it in (items_a, items_b, floor_item):
            it["benchmark"]["samples"] = True
    plain = {"A": items_a, "B": items_b}
    try:
        items_a, ref_item = pd.prepare(items_a)
        dcubin = _dither_cubin_of(items_a, pd)
        items_b = pd.dither_item(items_b, cubin=dcubin)
        floor_item = pd.dither_item(floor_item)
    except pd.DitherError as e:
        remote_info["not_dithered"] = str(e)
        return None, items_a, items_b, floor_item
    dith = {
        "reference": ref_item,
        "twins": {},
        "twin_of": {},
        # each arm's null twin (the same launch with no work), so the report gives the kernel alone
        "configs": {("baseline" if arm == "A" else "patched"): pd.launch_configs(it)
                    for arm, it in plain.items()},
    }
    try:
        for arm, it in plain.items():
            key = pd.twin_key(it)
            dith["twin_of"][arm] = key
            if key not in dith["twins"]:
                dith["twins"][key] = pd.null_twin_item(it, cubin=dcubin)
    except pd.DitherError as e:
        dith["twins"], remote_info["twin_error"] = {}, str(e)
    return dith, items_a, items_b, floor_item


def _plan_ab_round_order(a, dith, items_a, items_b, floor_item, remote_info):
    """Build interleaved A/B/reference/twin round order and batch items list."""
    order = []
    n_ref = max(1, min(a.rounds, 63 - 2 * a.rounds)) if dith else 0
    ref_after = {(j * a.rounds) // n_ref for j in range(n_ref)} if dith else set()
    # the twins take what room the rounds, references and floor leave
    n_tw = len(dith["twins"]) if dith else 0
    k_tw = min(n_ref, (63 - 2 * a.rounds - n_ref) // n_tw) if n_tw else 0
    if n_tw and k_tw < 1:
        remote_info["twin_error"] = ("no room in the 64-item call for the null twin "
                                     "at --rounds %d" % a.rounds)
        dith["twins"] = {}
    ref_rounds = sorted(ref_after)
    tw_after = {ref_rounds[(j * len(ref_rounds)) // k_tw] for j in range(k_tw)} \
        if k_tw >= 1 and dith["twins"] else set()
    for rnd in range(a.rounds):
        # alternate the within-round order, as the local A/B does
        order += [("A", rnd), ("B", rnd)] if rnd % 2 == 0 else [("B", rnd), ("A", rnd)]
        if rnd in ref_after:
            order.append(("R", rnd))
        if rnd in tw_after:
            order += [("T", key) for key in dith["twins"]]
    items = [copy.deepcopy(items_a if arm == "A" else items_b if arm == "B"
                           else dith["twins"][rnd] if arm == "T"
                           else dith["reference"]) for arm, rnd in order]
    items.append(floor_item)
    return order, items


def _check_arm_echoes(rr, result, item, meta, label):
    rr.check_echoes(result, item, meta)
    if "kernels" not in result:
        return  # older workers omit provenance
    kernels = result["kernels"]
    # The arm is first, followed by the phase dither when present.
    if not isinstance(kernels, list) or len(kernels) != len(item["cubins"]):
        raise rr.RemoteRunError("echo", f"the {label} item reports the wrong number of kernels")
    for k, name, cubin in zip(kernels, item["func_names"], item["cubins"]):
        if (not isinstance(k, dict) or k.get("function") != name
                or k.get("cubin_sha256") != hashlib.sha256(base64.b64decode(cubin)).hexdigest()):
            raise rr.RemoteRunError("echo", f"the {label} item does not confirm the requested cubin for {name}")


def _collect_ab_round_results(order, items, env2, meta, ha, hb, res, a, rr):
    """Collect per-round benchmarks, dither refs, twin results, and determinism checks."""
    rounds = {"A": [None] * a.rounds, "B": [None] * a.rounds}
    power = {"A": [], "B": []}  # each timed round's benchmark.power
    refs = []  # the dither alone, where dithered
    twin_res = {}  # twin key -> its null twin's benchmarks
    unchecked = []  # (cubin, round, why) of timed items no check ran on
    results2 = list(env2["results"])
    floor_res = results2.pop()
    for (arm, rnd), it, r in zip(order, items, results2):
        if arm == "R":
            refs.append(r.get("benchmark") if rr.ran(r) else None)
            continue
        if arm == "T":
            twin_res.setdefault(rnd, []).append(r.get("benchmark") if rr.ran(r) else None)
            continue
        label = "baseline" if arm == "A" else "patched"
        if not rr.ran(r):
            raise rr.RemoteRunError("run", "the %s cubin failed in timed round %d: %s"
                                    % (label, rnd, rr.item_error(r, it, env2)))
        _check_arm_echoes(rr, r, it, meta, label)
        chk = rr.timed_launch_check(r)
        if chk["ok"] is False:
            res["match"] = False
            res["verify_failed"] = {"cubin": label, "round": rnd, "why": chk["why"]}
            return res, rounds, power, refs, twin_res, unchecked, results2, floor_res
        if not chk["checked"]:
            unchecked.append((label, rnd, chk["why"]))
        want = ha if arm == "A" else hb
        got = [o.get("sha256") for o in r["outputs"]]
        if got != want:
            res["match"] = False
            res["nondeterministic"] = {
                "cubin": label, "round": rnd,
                "outputs": [m["name"] for m, g, w in zip(meta, got, want) if g != w]}
            return res, rounds, power, refs, twin_res, unchecked, results2, floor_res
        if r.get("ok") is not True:
            raise rr.RemoteRunError("run", "the %s cubin failed in timed round %d: %s"
                                    % (label, rnd, rr.item_error(r, it, env2)))
        rounds[arm][rnd] = r["benchmark"]
        power[arm].append(r["benchmark"].get("power"))
    return None, rounds, power, refs, twin_res, unchecked, results2, floor_res


def _remote_ab(a, remote, fa, fb, launch):
    from kernelbox import remote_run as rr

    meta = launch["meta"]
    caps = remote.capabilities()
    rep_a = rep_b = None
    if caps.get("run_cubin_repeat") is True:
        rep_a = {"runs": 2, "outputs": list(range(len(meta)))}
        rep_b = dict(rep_a)
        if caps.get("run_cubin_repeat_reference") is True:
            rep_b["reference"] = {"item": 0}
    pilot = None
    l2_kw = ({"l2_start": a.l2_start} if getattr(a, "l2_start", None) else
             {"l2_mode": a.l2_mode} if a.l2_mode else {})
    # launches per sample: an explicit --launches, else auto where a chain keeps the L2 start, else one
    # per pair
    want = rr.timing_options(a, caps).get("launches")
    if want == "auto":
        # a short auto benchmark on the correctness items picks the launches per sample (the larger
        # arm's)
        pilot = {"benchtime": 0.02, "warmup": 2, "launches": "auto", "verify": False,
                 **l2_kw, **rr.power_options(a, caps),
                 **({"launch_window_us": float(a.launch_window_us)}
                    if getattr(a, "launch_window_us", None) is not None else {})}
    ia = rr.make_item(fa, launch, eval_timeout_s=a.timeout_s, repeat=rep_a, benchmark=pilot)
    ib = rr.make_item(fb, launch, eval_timeout_s=a.timeout_s, repeat=rep_b, benchmark=pilot)
    # A grouping KernelBox (Modal's warm class) would run both in one CUDA context, so the patch
    # could read the local memory, registers or shared memory the baseline left and match it
    #: each asks for a session of its own where the box knows the key, and a result that
    # says it shared one is refused either way.
    rr.keep_apart([ia, ib], caps)
    env = remote.run_batch([ia, ib], **rr.exec_host_kw(launch))
    ra, rb = env["results"]
    for label, r, it in (("baseline", ra, ia), ("patched", rb, ib)):
        if not rr.ran(r):
            raise rr.RemoteRunError(
                "run", "the %s cubin failed: %s" % (label, rr.item_error(r, it, env)))
        _check_arm_echoes(rr, r, it, meta, label)
    if rr.shared_session([ra, rb]) is not None:
        raise rr.RemoteRunError(
            "echo", "the KernelBox ran the baseline and the patch in a session it shared, so the "
            "patch could have matched what the baseline left behind; redeploy the kernelbox MCP "
            "server, or run again")
    for m, sa, sb in zip(meta, ra["seeds"], rb["seeds"]):
        if sa.get("sha256") != sb.get("sha256"):
            raise rr.RemoteRunError(
                "echo", "output %s: the worker seeded the two cubins with different "
                "bytes (%s vs %s)" % (m["name"], sa.get("sha256"), sb.get("sha256")))
    gpu = _one_gpu([ra, rb])
    ha = [o.get("sha256") for o in ra["outputs"]]
    hb = [o.get("sha256") for o in rb["outputs"]]
    wrong = (rb.get("repeat") or {}).get("first_run_wrong_words") or {}
    buffers, match = [], True
    for i, m in enumerate(meta):
        # the hashes and the GPU's differing-dword count must both say equal
        nw = wrong.get(str(i))
        same = ha[i] == hb[i] and not nw
        match = match and same
        nbytes = ra["outputs"][i].get("nbytes")
        buffers.append({"name": m["name"],
                        "dwords": nbytes // 4 if isinstance(nbytes, int) else None,
                        "n_diff_dwords": 0 if same else (nw or None),
                        "first_diff": None,
                        "sha256_baseline": ha[i], "sha256_patched": hb[i]})
    unstable = {}
    for label, r in (("baseline", ra), ("patched", rb)):
        rep = r.get("repeat")
        if isinstance(rep, dict) and rep.get("stable") is False:
            unstable[label] = sorted(
                meta[int(k)]["name"] for k, v in (rep.get("unstable_runs") or {}).items() if v)
    remote_info = {"boundary": remote.name, "priority": (
                       "background" if remote.priority_sent else "token class"),
                   "whole_step": bool(remote.whole_step_sent),
                   "gpu": {k: gpu.get(k) for k in ("uuid", "device_name", "sm_arch", "num_sms")},
                   "submission_ids": [env.get("submission_id")],
                   "stability_runs": 2 if rep_a else 1,
                   "gpu_compare": bool(rep_b and "reference" in rep_b)}
    if env.get("eval_timeout_cap_s") is not None:
        remote_info["eval_timeout_cap_s"] = env["eval_timeout_cap_s"]
    res = {"match": match and not unstable, "buffers": buffers, "remote": remote_info}
    if unstable:
        res["unstable"] = unstable
    if not res["match"]:
        return res
    # A reference mismatch also sets ok=False. Report that comparison
    # above, but never infer success from matching hashes on a failed item.
    for label, r, it in (("baseline", ra, ia), ("patched", rb, ib)):
        if r.get("ok") is not True:
            raise rr.RemoteRunError(
                "run", "the %s cubin failed: %s" % (label, rr.item_error(r, it, env)))

    bench = {"benchtime": a.benchtime if a.benchtime is not None else rr.DEFAULT_BENCHTIME_S,
             "warmup": a.warmup, **l2_kw}
    timing = rr.timing_options(a, caps)
    if timing.get("launches") == "auto":
        # one N for every timed item: a chain's per-launch time depends on N, so both arms and the floor
        # use the same
        timing["launches"] = max(
            (r.get("benchmark") or {}).get("launches_per_sample") or 1 for r in (ra, rb))
    bench.update(timing)
    remote_info["launches_per_sample"] = bench.get("launches")
    items_a = rr.make_item(fa, launch, eval_timeout_s=a.timeout_s, benchmark=bench)
    items_b = rr.make_item(fb, launch, eval_timeout_s=a.timeout_s, benchmark=bench)
    # the null-kernel floor: an empty kernel on the same grid, last in the batch
    floor_item = _null_floor_item(launch, bench, a.timeout_s)
    # one launch per event pair: the phase dither runs first in every pair, and reference items time it
    # alone
    dith, items_a, items_b, floor_item = _prepare_ab_dither(
        items_a, items_b, floor_item, bench, caps, a, remote_info, rr)
    order, items = _plan_ab_round_order(a, dith, items_a, items_b, floor_item, remote_info)
    # the timed rounds too: a patch that matched alone could skip work on what the baseline
    # left and time faster
    rr.keep_apart(items, caps)
    q_before = remote.queue_snapshot()
    t_call = time.monotonic()
    env2 = remote.run_batch(items, **rr.exec_host_kw(launch))
    if rr.shared_session(env2.get("results")) is not None:
        raise rr.RemoteRunError(
            "echo", "the KernelBox ran the timed rounds in a session they shared, so a round "
            "could have read what another left; redeploy the kernelbox MCP server, or run again")
    t_end = time.monotonic()
    q_after = remote.queue_snapshot()
    since_end = time.monotonic() - t_end
    remote_info["submission_ids"].append(env2.get("submission_id"))
    if env2.get("eval_timeout_cap_s") is not None:
        remote_info["eval_timeout_cap_s"] = env2["eval_timeout_cap_s"]
    early_res, rounds, power, refs, twin_res, unchecked, results2, floor_res = (
        _collect_ab_round_results(order, items, env2, meta, ha, hb, res, a, rr))
    if early_res is not None:
        return early_res
    all_results = [ra, rb] + results2
    gpu = _one_gpu(all_results)
    remote_info["gpu"] = {k: gpu.get(k) for k in ("uuid", "device_name", "sm_arch", "num_sms")}
    clocks = _sm_clocks(all_results)
    if clocks:
        remote_info["sm_clock_mhz"] = list(clocks)
    facts = rr.gpu_facts(gpu)
    tsum = rr.timer_summary(rounds["A"][0], facts)
    quantum_ms = (tsum["quantum_us"] / 1e3) if tsum.get("quantum_us") else None
    guard = strict = None
    if dith is not None:
        from kernelbox import phase_dither as pd
        st = pd.dithered_rounds({"A": rounds["A"], "B": rounds["B"]}, refs,
                                tick_ms=quantum_ms,
                                twins={arm: twin_res.get(key) or []
                                       for arm, key in dith["twin_of"].items()}
                                if dith["twins"] else None)
        picked, guard = pd.pick(st, a.rounds)
        dith["raw_arms"] = st.get("raw_arms") or {}
        dith["own_rounds"] = st.get("own_rounds") or {}
        dith["own_median_rounds"] = st.get("own_median_rounds") or {}
        # the promotion takes only rounds no summary had to clean
        strict = pd.pick(st, a.rounds, strict=True)
        if not picked or not picked.get("A"):
            raise rr.RemoteRunError(
                "run", "the phase-dithered timing brought back no reference item "
                "(the dither alone) to subtract: rerun, or pass --no-dither")
        fell = guard.get("fallback") == "medians"
        # dither_ran: the table's layout; dithered: sub-tick (a passing guard)
        tsum["dither_ran"] = True
        tsum["dithered"] = guard.get("ok") is True
        tsum["dither"] = {"reference_us": (st["reference_ms"] or 0.0) * 1e3,
                          "reference_se_us": (st["reference_se_ms"] or 0.0) * 1e3,
                          "guard": guard,
                          "dropped_rounds": [] if fell else st["dropped_rounds"]}
        # each arm's launch gap and kernel alone, display only: verdicts read the time per launch
        split_ok = bool(st["kernel_only"]) and not fell and guard.get("ok") is True
        if split_ok:
            tsum["dither"]["launch"] = {
                arm: {k: ko[k] for k in ("kernel_only_us", "gap_us", "gap_se_us", "se_us")}
                for arm, ko in st["kernel_only"].items()}
        elif remote_info.get("twin_error") or dith["twins"]:
            tsum["dither"]["launch_error"] = remote_info.get("twin_error") or (
                "judged on medians" if fell else "the phase guard did not pass"
                if guard.get("ok") is not True else "the null twin did not run")
        note = pd.config_note(dith.get("configs") or {})
        if note:
            tsum["dither"]["launch_note"] = note
        rounds = picked
        fb_raw = (floor_res.get("benchmark") or {}) if rr.ran(floor_res) else {}
        if isinstance(fb_raw.get("mean_ms"), (int, float)):
            fe = pd.round_estimate(fb_raw, tick_ms=quantum_ms)
            fm = pd.dithered_rounds({"F": [fb_raw]}, refs, tick_ms=quantum_ms)
            per = ((fe["mean_ms"] - st["reference_ms"]) if fe["clean"] and not fell
                   and st["reference_ms"] is not None
                   else (fm["median_arms"] or {"F": [{"median_ms": fb_raw["median_ms"]}]}
                         )["F"][0]["median_ms"])
            floor_res = dict(floor_res, benchmark=dict(fb_raw, median_us=per * 1e3))
    # one timed item unchecked makes the A/B unchecked
    tsum.pop("verify_skipped", None)
    tsum["verified"] = None if unchecked else True
    if unchecked:
        tsum["verify_skipped"] = "%s round %d: %s" % unchecked[0]
    # benchmark.l2_note is per item: say which arm's time is not a DRAM figure
    tsum.pop("l2_note", None)
    for arm, label in (("A", "baseline"), ("B", "patched")):
        note = next((r["l2_note"] for r in rounds[arm]
                     if isinstance(r, dict) and r.get("l2_note")), None)
        if note:
            remote_info.setdefault("l2_note", {})[label] = str(note)
    remote_info["timer"] = tsum
    remote_info["timed_launches_checked"] = not unchecked
    floor = (floor_res.get("benchmark") or {}) if rr.ran(floor_res) else {}
    remote_info["floor"] = ({"median_us": floor.get("median_us"),
                             "kernel": rr.NULL_KERNEL_NAME}
                            if isinstance(floor.get("median_us"), (int, float)) else
                            {"error": rr.item_error(floor_res, floor_item, env2)
                             if not rr.ran(floor_res) else "no benchmark"})
    guards = {"clock": rr.clock_guard(rounds["A"], rounds["B"]),
              "contention": rr.contention_guard(
                  q_before, q_after, submission_id=env2.get("submission_id"),
                  call_s=t_end - t_call, since_end_s=since_end, envelope=env2)}
    remote_info["guards"] = guards
    # each arm's power over its timed rounds
    remote_info["power"] = {"baseline": rr.pool_power(power["A"]), "patched": rr.pool_power(power["B"])}
    # the table pools each arm; the verdict judges the paired rounds' differences (rr.paired_verdict)
    pa, pb = rr.pool_rounds(rounds["A"]), rr.pool_rounds(rounds["B"])
    v = rr.paired_verdict(rounds["A"], rounds["B"], quantum_ms=quantum_ms,
                          dithered=bool(guard and guard.get("ok") is True))
    # an arm cut in nearly every round while the other was not is slow on launches of its own,
    # so both arms are judged on every launch, as KernelScope's Compare judges them (the promotion
    # below keeps its own charge)
    # the rounds own_rounds pairs with pick's rows: its dithered means, or the medians it fell
    # back to (a summary-only server's unclean rounds), floored at the timer step as above
    judged = rounds          # the rows the call judges, which the per-round table lists
    own_rounds = (dith or {}).get("own_median_rounds" if guard and guard.get("fallback") == "medians"
                                  else "own_rounds") or {}
    if guard and own_rounds.get("A") and own_rounds.get("B"):
        from kernelbox import phase_dither as pd
        own = pd.own_launches_verdict(own_rounds["A"], own_rounds["B"], quantum_ms=quantum_ms,
                                      dithered=guard.get("ok") is True)
        if own is not None:
            v = own["verdict"]
            judged = {"A": own["a"], "B": own["b"]}
            # the table pools the rows the call judged
            pa, pb = rr.pool_rounds(own["a"]), rr.pool_rounds(own["b"])
            arm = {"a": "baseline", "b": "patched"}
            remote_info["own_launches"] = dict(own["own"], side=arm[own["own"]["side"]], mean_us={
                arm[s]: us for s, us in own["own"]["mean_us"].items()})
    v["guards_flagged"] = sorted(k for k, g in guards.items() if g.get("flagged"))
    remote_info["benchtime_s"] = bench["benchtime"]
    remote_info["l2_mode"] = rounds["A"][0].get("l2_mode")
    remote_info["l2_start"] = rounds["A"][0].get("l2_start")
    # which L2 prep made these times: a later A/B compares only with its own
    if rounds["A"][0].get("l2_prep") is not None:
        remote_info["l2_prep"] = rounds["A"][0]["l2_prep"]
    dropped = set((tsum.get("dither") or {}).get("dropped_rounds") or [])
    idx = [i for i in range(a.rounds) if i not in dropped]
    kept = {arm: dict(zip(idx, judged[arm])) for arm in ("A", "B")}
    remote_info["rounds"] = [
        {"round": rnd, "cubin": "baseline" if arm == "A" else "patched",
         **({k: kept[arm][rnd].get(k) for k in ("median_us", "min_us", "mean_us", "iters")}
            if rnd in kept[arm] else {"dropped": "more than one far outlier"})}
        for arm, rnd in order if arm in ("A", "B")]
    res.update(baseline=pa, patched=pb, verdict=v)
    if getattr(a, "promote", None) is not None:
        pr, pguard = rounds, guard
        pguards = guards
        if strict is not None and strict[0]:
            pr, pguard = strict
            # the patched arm pays for any tail its robust rows left out beyond the baseline's
            pr, charge = pd.charge_tail(pr, dith["raw_arms"], "A", "B")
            if charge:
                remote_info["tail_charge_us"] = charge * 1e3
            # the clock guard reads the rounds the promotion reads
            pguards = dict(guards, clock=rr.clock_guard(pr["A"], pr["B"]))
        res["promote"] = rr.promote_verdict(pr["A"], pr["B"],
                                            min_speedup=a.promote,
                                            quantum_ms=quantum_ms, guards=pguards,
                                            checked=not unchecked, dither=pguard)
    return res


def _dither_cubin_of(item, pd):
    if item.get("kernel_source") is not None:
        return None
    return base64.b64decode(item["cubins"][-1])


def _null_floor_item(launch, bench, eval_timeout_s):
    """The floor item: remote_run.NULL_KERNEL_SOURCE on the arms' grid, block and locality domain."""
    from kernelbox import remote_run as rr
    st = launch["plan"]["steps"][0]
    item = {"kernel_source": rr.NULL_KERNEL_SOURCE, "func_names": [rr.NULL_KERNEL_NAME],
            "plan": {"steps": [{"kernel": 0, "grid": list(st["grid"]),
                                "block": list(st["block"]), "smem": 0,
                                "params": [{"ptr": "output", "idx": 0}],
                                "clear_outputs": False}]},
            "outputs": [{"spec": "int32;n=1", "seed": {"fill": "zeros"},
                         "return": {"mode": "none"}}],
            "n": 1, "benchmark": dict(bench), **rr.exec_fields(launch)}
    if eval_timeout_s is not None:
        item["eval_timeout_s"] = float(eval_timeout_s)
    return item


def verdict(stats_a, stats_b):
    """Median speedup (baseline/patched) and a noise verdict: |mean delta| against the summed 95%
    confidence intervals of the two means."""
    med_a, med_b = stats_a["median_ms"], stats_b["median_ms"]
    mean_a, mean_b = stats_a["mean_ms"], stats_b["mean_ms"]
    noise = stats_a.get("mean_ci95_ms", 0.0) + stats_b.get("mean_ci95_ms", 0.0)
    return {"speedup_median": (med_a / med_b) if med_b else float("inf"),
            "delta_median_ms": med_a - med_b, "delta_mean_ms": mean_a - mean_b,
            "noise_ms": noise, "within_noise": abs(mean_a - mean_b) < noise}


def _schedule_lines(schedules):
    return "\n".join(f"{side} schedule: {v['line']}" for side, v in schedules.items())


def _report(a, res):
    """Render the result and pick the exit code: 0 ok, 1 outputs mismatched and timings withheld."""
    from kernelbox._bench_format import _fmt_time
    api = _se_api()

    refused = not res["match"]
    if refused:
        api.note_error(ValueError("A/B OUTPUT MISMATCH — timings withheld"))
    if "remote" in res:
        return _report_remote(a, res)
    if "baseline" in res and "patched" in res:
        res["verdict"] = verdict(res["baseline"], res["patched"])
    if a.json:
        out = dict(res, ok=not refused, refused_timings=refused,
                   iters=a.iters, warmup=a.warmup,
                   rounds=len(interleave_chunks(a.iters, a.rounds)))
        api.emit_json(out)
        return 1 if refused else 0

    for w in res.get("warnings") or ():
        api.emit_msg("warning: %s" % w, file=sys.stderr)
    if res["match"]:
        api.emit_msg("outputs MATCH across %d buffer(s) (byte-exact)" % len(res["buffers"]))
    else:
        api.emit_msg("A/B OUTPUT MISMATCH — timings withheld "
              "(a 'faster' kernel with wrong outputs is not faster)")
    api.emit_msg(_schedule_lines(res["schedule_verdicts"]))
    for r in res["buffers"]:
        if r["n_diff_dwords"]:
            api.emit_msg("  %s: %d/%d dwords differ (first at [%d])" % (
                r["name"], r["n_diff_dwords"], r["dwords"], r["first_diff"]))
    if refused:
        return 1
    if "baseline" in res:
        for label, st in (("baseline", res["baseline"]), ("patched ", res["patched"])):
            api.emit_msg("%s: min=%s  median=%s  mean=%s  (%d iters)" % (
                label, _fmt_time(st["min_ms"]), _fmt_time(st["median_ms"]),
                _fmt_time(st["mean_ms"]), st["iters"]))
        v = res["verdict"]
        caveat = ""
        if v["within_noise"]:
            caveat = ("  [WITHIN NOISE: |mean delta| %.1fus < summed ci95 %.1fus"
                      " — treat as parity]" % (abs(v["delta_mean_ms"]) * 1000,
                                               v["noise_ms"] * 1000))
        api.emit_msg("speedup (baseline/patched, median): %.4fx%s" % (v["speedup_median"], caveat))
    return 0


def own_launches_line(own: dict) -> str:
    """The report's line for an arm slow on launches of its own: why the verdict counts every
    launch."""
    m = own.get("mean_us") or {}
    return ("judged on every launch: the %s arm's far launches are its own (cut in %d of %d rounds, "
            "the other arm's in %d), %+.3f us per launch once counted%s" % (
                own["side"], own["rounds"], own["of"], own["other_rounds"], own["cost_us"],
                "; per launch over every launch: baseline %.3f us, patched %.3f us" % (
                    m["baseline"], m["patched"]) if "baseline" in m and "patched" in m else ""))


def _report_remote(a, res):
    """The remote form of _report, with the same exit codes."""
    from kernelbox.remote_run import fmt_time as _fmt_time
    api = _se_api()

    refused = not res["match"]
    if refused:
        api.note_error(ValueError("A/B OUTPUT MISMATCH — timings withheld"))
    rm = res["remote"]
    if a.json:
        api.emit_json(dict(res, ok=not refused, refused_timings=refused, iters=None,
                           benchtime=rm.get("benchtime_s"), warmup=a.warmup,
                           rounds=a.rounds))
        return 1 if refused else 0
    g = rm["gpu"]
    gpu_line = "gpu: %s · %s (%s, %s SMs) · %s · %s line" % (
        g.get("uuid") or "uuid ?", g.get("device_name") or "?", g.get("sm_arch") or "?",
        g.get("num_sms") or "?", rm.get("boundary"), rm.get("priority"))
    if rm.get("sm_clock_mhz"):
        lo, hi = rm["sm_clock_mhz"]
        gpu_line += " · sm clock %g MHz" % lo if lo == hi else " · sm clock %g-%g MHz" % (lo, hi)
    footer = _schedule_lines(res["schedule_verdicts"]) + "\n" + gpu_line
    if refused and res.get("verify_failed"):
        vf = res["verify_failed"]
        api.emit_msg("A/B verdict: REFUSED: the %s cubin, timed round %d: %s"
              % (vf["cubin"], vf["round"], vf["why"]))
        api.emit_msg(footer)
        return 1
    if refused:
        why = ("the outputs differ" if not (res.get("unstable") or res.get("nondeterministic"))
               else "a cubin's outputs change from run to run, so byte-exact cannot judge it")
        api.emit_msg("A/B verdict: REFUSED: %s; timings withheld (a 'faster' kernel with wrong "
              "outputs is not faster)" % why)
        for r in res["buffers"]:
            if r["sha256_baseline"] != r["sha256_patched"] or r["n_diff_dwords"]:
                n = r["n_diff_dwords"]
                api.emit_msg("  %s: %s (sha256 %s vs %s)" % (
                    r["name"], ("%d/%s dwords differ" % (n, r["dwords"])) if n is not None
                    else "differs", r["sha256_baseline"][:12], r["sha256_patched"][:12]))
        for label, names in (res.get("unstable") or {}).items():
            api.emit_msg("  %s: outputs %s differ between two launches from the same inputs"
                  % (label, ", ".join(names) or "?"))
        nd = res.get("nondeterministic")
        if nd:
            api.emit_msg("  %s: outputs %s changed in timed round %d" % (
                nd["cubin"], ", ".join(nd["outputs"]), nd["round"]))
        api.emit_msg(footer)
        return 1
    v, pa, pb = res["verdict"], res["baseline"], res["patched"]
    delta = _fmt_time(abs(v["delta_mean_ms"]))
    if v["call"] == "INCONCLUSIVE":
        head = "INCONCLUSIVE: %s (paired mean delta %s)" % (v["inconclusive"], delta)
    else:
        noise = "%s %s noise %s (%s)" % (delta, "<=" if v["within_noise"] else ">",
                                         _fmt_time(v["noise_ms"]), v["noise_method"])
        head = ("PARITY: |paired mean delta| " + noise if v["call"] == "PARITY" else
                "patched %s: |paired mean delta| %s" % (v["call"], noise))
    dithered = bool((rm.get("timer") or {}).get("dither_ran"))
    word = "per-launch" if dithered else "median"
    speed = ("%s speedup %.4fx" % (word, v["speedup_median"])
             if v["speedup_median"] is not None else "%s speedup ?" % word)
    flagged = v.get("guards_flagged") or []
    api.emit_msg("A/B verdict: %s; %s (%s -> %s)%s" % (
        head, speed, _fmt_time(pa["median_ms"]), _fmt_time(pb["median_ms"]),
        " [FLAGGED by the %s guard%s: see GUARD below]" % (
            " and ".join(flagged), "s" if len(flagged) > 1 else "") if flagged else ""))
    if dithered:
        # a dithered sample's min is the dither's: only the mean is the kernel's
        api.emit_msg("          %-24s %-8s %s" % ("per launch ± ci95", "samples", "rounds"))
        for label, st in (("baseline", pa), ("patched", pb)):
            api.emit_msg("%-9s %-24s %-8d %d" % (
                label, "%s ± %s" % (_fmt_time(st["mean_ms"]), _fmt_time(st["mean_ci95_ms"])),
                st["iters"], st["rounds"]))
        dr = ((rm.get("timer") or {}).get("dither") or {}).get("dropped_rounds")
        if dr:
            api.emit_msg("dropped rounds %s: an item held more than one far outlier "
                  "(time another context took)" % ", ".join(map(str, dr)))
        own = rm.get("own_launches")
        if own:
            api.emit_msg(own_launches_line(own))
    else:
        api.emit_msg("          %-10s %-10s %-22s %-8s %s" % ("median", "min", "mean ± ci95",
                                                      "iters", "rounds"))
        for label, st in (("baseline", pa), ("patched", pb)):
            api.emit_msg("%-9s %-10s %-10s %-22s %-8d %d" % (
                label, _fmt_time(st["median_ms"]), _fmt_time(st["min_ms"]),
                "%s ± %s" % (_fmt_time(st["mean_ms"]), _fmt_time(st["mean_ci95_ms"])),
                st["iters"], st["rounds"]))
    rs = [x for x in v["round_speedups"] if x is not None]
    if rs:
        api.emit_msg("per-round speedup: %s" % " ".join("%.4f" % x for x in rs))
    for line in _timing_lines(res):
        api.emit_msg(line)
    for label, note in (rm.get("l2_note") or {}).items():
        api.emit_msg("WARNING (%s): %s" % (label, note))
    if "power" in rm:
        from kernelbox import remote_run as rr
        for label in ("baseline", "patched"):
            pw = rm["power"].get(label)
            line = rr.power_line(pw)
            if isinstance(pw, dict) and pw.get("rounds"):
                line = ("median of %d rounds' means: " % pw["rounds"]) + line
            api.emit_msg("power (%s): %s" % (label, line))
    api.emit_msg("outputs MATCH across %d buffer(s) (byte-exact: full-buffer sha256, equal seeds%s)"
          % (len(res["buffers"]), ", each cubin stable over 2 launches"
             if rm.get("stability_runs") == 2 else ""))
    if rm.get("eval_timeout_cap_s") is not None:
        api.emit_msg("watchdog: the server capped eval_timeout_s to %g s per launch (background "
              "caller)" % rm["eval_timeout_cap_s"])
    api.emit_msg(footer)
    return 0


def _timing_lines(res):
    from kernelbox import remote_run as rr
    rm, v = res["remote"], res["verdict"]
    out = []
    tsum = dict(rm.get("timer") or {})
    if tsum:
        out.append("timer: " + rr.timer_line(tsum))
    if v.get("within_quantum"):
        out.append("tie: the paired difference is within one timer step (%s per launch): "
                   "the timer cannot split these arms" % rr.fmt_time(v["quantum_ms"]))
    d = tsum.get("dither") or {}
    ln = d.get("launch") or {}
    if ln:
        fm = rr.fmt_time
        out.append("split: kernel alone %s; launch gap %s (each arm's null twin: its "
                   "launch with no work, less the dither alone); the verdict and the "
                   "promotion read the time per launch, the kernel plus its gap" % (
                       ", ".join("%s %s ± %s" % (lab, fm(ln[arm]["kernel_only_us"] / 1e3),
                                                 fm(1.96 * ln[arm]["se_us"] / 1e3))
                                 for arm, lab in (("A", "baseline"), ("B", "patched"))
                                 if arm in ln),
                       ", ".join("%s %s ± %s" % (lab, fm(ln[arm]["gap_us"] / 1e3),
                                                 fm(1.96 * ln[arm]["gap_se_us"] / 1e3))
                                 for arm, lab in (("A", "baseline"), ("B", "patched"))
                                 if arm in ln)))
    elif d.get("launch_error"):
        out.append("split: launch gap not measured (%s)" % d["launch_error"])
    if d.get("launch_note"):
        gaps = ""
        if "A" in ln and "B" in ln:
            gaps = ("; their launches cost %s and %s: the per-launch verdict "
                    "includes the difference, %s" % (
                        rr.fmt_time(ln["A"]["gap_us"] / 1e3),
                        rr.fmt_time(ln["B"]["gap_us"] / 1e3),
                        rr.fmt_time((ln["B"]["gap_us"] - ln["A"]["gap_us"]) / 1e3)))
        out.append("LAUNCH: %s%s" % (d["launch_note"], gaps))
    fl = rm.get("floor") or {}
    if isinstance(fl.get("median_us"), (int, float)):
        base = res["baseline"]["median_ms"] * 1e3
        note = (" · the arms are within 3x of it: the time is mostly launch cost"
                if base < 3 * fl["median_us"] else "")
        out.append("floor: an empty kernel on the same grid takes %s per launch%s"
                   % (rr.fmt_time(fl["median_us"] / 1e3), note))
    elif fl.get("error"):
        out.append("floor: the null-kernel item failed: %s" % fl["error"])
    for name, g in (rm.get("guards") or {}).items():
        if g.get("flagged"):
            out.append("GUARD %s: %s" % (name, g.get("why")))
        elif not g.get("available", True):
            out.append("guard %s: unavailable (%s)" % (name, g.get("why")))
    pr = res.get("promote")
    if pr:
        out.append("promote (min %.4gx, %d fresh rounds): %s: %s" % (
            pr["min_speedup"], pr["rounds"], "KEEP patched" if pr["promote"]
            else "do not keep", pr.get("why")))
    return out


def _ab_launch(a, remote, baseline_path):
    """Validate the launch. Only a plan needs to read the baseline to resolve the symbol."""
    from kernelbox import remote_run as _rr
    if remote:
        if a.iters is not None:
            raise ValueError("--iters is local only: the remote benchmark is time-based "
                             "(--benchtime seconds per round and cubin)")
        if a.benchtime is not None and not 0 < a.benchtime <= 10:
            raise ValueError("--benchtime must be in (0, 10] seconds")
        if 2 * a.rounds + 2 > 64:
            raise ValueError("--rounds %d needs %d batch items (two per round, the "
                             "null-kernel floor and a phase-dither reference); the "
                             "server takes 64" % (a.rounds, 2 * a.rounds + 2))
        if a.promote is not None and (a.promote < 1.0 or a.rounds < 4):
            raise ValueError("--promote needs a minimum speedup >= 1.0 and --rounds >= 4 "
                             "(the 99% bound needs four fresh rounds)")
        try:  # fail fast on launch-shape errors, before any file or GPU work
            _rr.parse_launches(a.launches)
            if a.launch_window_us is not None and not 10 <= a.launch_window_us <= 100000:
                raise _rr.RemoteRunError("spec", "--launch-window-us must be in [10, 100000]")
            # a KernelScope TOML plan: the baseline is the target, --source names its parameters; flags
            # outrank the plan
            pl = _rr.plan_launch(a, baseline_path() if a.plan_file else a.baseline, cooperative_ok=False)
            if pl is not None:
                _rr.print_plan_notes(pl)
                if any(sh.get("expected_names") for sh in pl["doc"]["shapes"]):
                    _se_api().emit_msg("plan: its [expected] is not used: an A/B compares "
                                       "the two cubins' outputs byte for byte", file=sys.stderr)
                # the cubin symbol plan-args resolved --kernel to
                a.kernel = pl["symbol"] or a.kernel
                launch = _rr.launch_from_plan(pl)
            else:
                launch = _rr.launch_from_cli(a.buf, a.args, grid=a.grid or "1",
                                             block=a.block or "1024",
                                             smem=a.smem or 0)
        except _rr.RemoteRunError as e:
            raise ValueError(str(e)) from None
    else:
        given = [flag for flag, v in (("--benchtime", a.benchtime), ("--l2-mode", a.l2_mode),
                                      ("--l2-start", a.l2_start),
                                      ("--gpu-type", a.gpu_type), ("--priority", a.priority),
                                      ("--call-timeout", a.call_timeout_s),
                                      ("--launches", a.launches),
                                      ("--launch-window-us", a.launch_window_us),
                                      ("--promote", a.promote),
                                      ("--no-verify", None if a.verify else True),
                                      ("--no-dither", None if a.dither else True),
                                      ("--no-whole-step", None if a.whole_step else True))
                 if v is not None]
        if given:
            raise ValueError("%s only apply with --remote / --boundary" % ", ".join(given))
        if _rr.is_args_spec(a.args):
            raise ValueError("an args_spec (--args @file or a JSON list) needs --remote; "
                             "the local A/B takes --buf NAME:DWORDS with a comma --args")
        plan_given = [f for f, v in (("--plan-file", a.plan_file), ("--shape", a.shape),
                                     ("--source", a.source)) if v]
        if plan_given:
            raise ValueError("%s %s --remote: the local A/B takes --buf "
                             "NAME:DWORDS with a comma --args"
                             % (", ".join(plan_given),
                                "needs" if len(plan_given) == 1 else "need"))
        a.grid = a.grid or "1"
        a.block = a.block or "1024"
        a.smem = 0 if a.smem is None else a.smem
        a.kernel = a.kernel or "kernel"
        if a.iters is None:
            a.iters = 100
        spec_a, spec_b = build_specs(a)  # fail fast on launch-shape errors
        if a.rounds % 2 or a.iters < a.rounds:
            # each round loads both cubins anew in its run order, so only an even number of
            # rounds, each timing at least one launch, loads each first as often as second
            raise ValueError("--rounds must be even and at most --iters (%d) for the local A/B, "
                             "so each cubin is loaded first in as many rounds as second; got %d"
                             % (a.iters, a.rounds))
        interleave_chunks(a.iters, a.rounds)

    if a.kernel is None:
        a.kernel = "kernel"
    return launch if remote else (spec_a, spec_b)


def cmd_ab(a):
    sugar = (bool(a.edit) or a.control is not None or bool(a.insert) or bool(a.delete))
    if a.patched and sugar:
        raise ValueError("give either a patched cubin OR --edit/--control sugar, not both")
    if not a.patched and not sugar:
        raise ValueError("nothing to compare: give a patched cubin or --edit/--control")
    if a.reuse is not None and a.control is None:
        # --reuse is consumed only by --control; anywhere else it would be dropped silently
        raise ValueError("--reuse only affects the --control sugar; give --control IDX or drop --reuse")
    if a.warmup < 0:
        raise ValueError(f"--warmup must be >= 0, got {a.warmup}")
    if a.rounds < 1:
        raise ValueError(f"--rounds must be >= 1, got {a.rounds}")
    from kernelbox import remote_run as _rr
    remote = a.remote or a.boundary is not None
    api = _se_api()
    need_path = sugar or (remote and a.plan_file)
    workdir = tempfile.TemporaryDirectory(prefix="kbox_ab_") if need_path else contextlib.nullcontext()
    with workdir as td:
        # Builds may publish the same path again between planning, editing and
        # checking the pair. Give path-only consumers one copy of the A bytes.
        base_bytes = None

        def baseline_path():
            nonlocal base_bytes
            path = os.path.join(td, "baseline.cubin")
            if base_bytes is None:
                base_bytes = api.read_cubin_file(a.baseline)
                with open(path, "wb") as f:
                    f.write(base_bytes)
            return path

        launch = _ab_launch(a, remote, baseline_path)
        if a.patched:
            patched_path = a.patched
        else:
            edit = copy.copy(a)
            edit.baseline = baseline_path()
            # the edit verbs narrate on stdout; under --json stdout must stay pure JSON
            ctx = (api.stdout_to_stderr() if a.json else contextlib.nullcontext())
            with ctx:
                patched_path = derive_patched(edit, td)
        if base_bytes is None:
            base_bytes = api.read_cubin_file(a.baseline)
        patch_bytes = api.read_cubin_file(patched_path)
        for label, path, data in (("baseline", a.baseline, base_bytes), ("patched", patched_path, patch_bytes)):
            bad = _nvdisasm_gate(data)
            if bad:
                reason = "could not check" if isinstance(bad, api.GateNotRun) else "rejects"
                hint = ("\nFor an unverified trial, inspect kbox run with your saved cubin, "
                        "the same launch arguments and --dry-run. A trial can hang or compute wrong results."
                        if label == "patched" and a.patched else "")
                return api.refuse_msg(f"error: nvdisasm {reason} the {label} cubin ({path}) — "
                                      f"refusing to run:\n{bad}{hint}", rc=2, file=sys.stderr)
    # Use the exact bytes that passed the gates, including a patch derived in the temporary directory.
    schedules = {"baseline": _rr.schedule_verdict(base_bytes), "patched": _rr.schedule_verdict(patch_bytes)}
    if remote:
        try:
            res = _execute_remote(a, base_bytes, patch_bytes, launch)
        except _rr.RemoteRunError as e:  # rc 2, like any failed execution
            if a.json:
                api.emit_json(dict(e.to_payload(), schedule_verdicts=schedules))
            else:
                api.emit_msg(_schedule_lines(schedules), file=sys.stderr)
            api.refuse_msg("error: A/B execution failed [%s] — %s" % (e.stage, e), rc=2, file=sys.stderr)
            if e.hint:
                api.emit_msg("hint: %s" % e.hint, file=sys.stderr)
            return 2
    else:
        try:
            res = _execute(a, base_bytes, patch_bytes, *launch)
        except Exception as e:  # GPU-side failure -> rc 2; rc 1 means only "mismatch, timings refused"
            if a.json:
                api.emit_json({"ok": False, "error": f"{type(e).__name__}: {e}", "schedule_verdicts": schedules})
            else:
                api.emit_msg(_schedule_lines(schedules), file=sys.stderr)
            return api.refuse_msg("error: A/B execution failed — %s: %s" % (type(e).__name__, e),
                                  rc=2, file=sys.stderr)
    res["schedule_verdicts"] = schedules
    return _report(a, res)
