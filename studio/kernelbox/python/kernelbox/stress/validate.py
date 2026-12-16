"""The stress-validation matrix runner, transport-free: ``remote`` is a ``Remote`` or any object
with ``run_batch(items)`` and ``call(tool, args)``, so a fake can test it.

Per (shape, variant) the reference build runs once (repeat 2: its own determinism), then the
candidate is judged bitwise against it on the device (``repeat.reference.item``); half_nz uses
the stamped reference and the proven-noise plan. A wrong word, unstable run, failed launch,
unproven noise or two GPU uuids in one call fails closed. Calls are self-contained (own
references, own occupancy census), so they may land on different GPUs. ``variants`` are
``make_item(cubin_bytes, func_name, smem_dyn) -> (item, meta)`` builders of one launch's
run_cubin item (cubins, func_names, plan with the kernel step last, outputs, n); the runner sets
``repeat`` and wraps the plan for noise."""
from __future__ import annotations

import base64
import copy
import re
import time

from kernelbox import remote_run as rr
from . import plan as pl
from . import record as rec

MAX_VARIANTS = 4
# Conservative per-launch seconds to size calls before the first measurement.
PER_LAUNCH_S_QUIET = 5e-4
PER_LAUNCH_S_NOISE = 8e-3
CALL_BUDGET_S = 90.0            # under the server's 120 s gpu_task_timeout
CENSUS_SPIN_NS = 2_000_000
# The first chunk is a probe this small, so a wrong guess cannot commit a call that
# overruns the server timeout.
PROBE_LAUNCHES = 128


class StressError(Exception):
    pass


def _split_even(total, k):
    base, extra = divmod(total, k)
    return [base + (1 if i < extra else 0) for i in range(k)]


def _next_chunk(remaining, per_launch_s, repeat_cap, budget_s, noise):
    """The next chunk of proven launches, bounded by the remaining work, the repeat cap and the
    call budget; for noise both bounds apply to ``noise_runs(chunk)``."""
    by_time = max(1, int(budget_s / max(per_launch_s, 1e-9)))
    if not noise:
        return max(1, min(remaining, repeat_cap, by_time))
    # noise_runs(c) ~ 1.1*c + 1: invert both caps.
    cap_by_reps = max(1, int((repeat_cap - 1) / 1.1))
    time_by_reps = max(1, int((by_time - 1) / 1.1))
    return max(1, min(remaining, cap_by_reps, time_by_reps))


def _b64(data) -> str:
    return base64.b64encode(bytes(data)).decode("ascii")


def _call_device(results, plan_arch=None, plan_sms=None):
    """The one GPU every result of a call ran on (``{uuid, name, sm_arch, num_sms, driver,
    sm_mhz}``). Fails closed on a missing uuid, a second uuid, or an arch or SM count other than
    the plan's. A call never spans two GPUs (E0517); calls may differ."""
    dev: dict = {}
    sms = []
    for r in results:
        g = rr.gpu_of(r)
        u = g.get("uuid")
        if not u:
            # A result without its device cannot be tied to the others.
            raise StressError("a result carries no GPU uuid: the verdict cannot establish that "
                              "every launch of a call ran on one device")
        if dev.get("uuid") and u != dev["uuid"]:
            raise StressError("one call's results came from two GPUs (%s, %s): a verdict needs "
                              "one device per call" % (dev["uuid"], u))
        # Every result is checked, no last-writer-wins.
        if plan_arch and g.get("sm_arch") != plan_arch:
            raise StressError("GPU %s reports arch %r, the shapes were planned for %s"
                              % (u, g.get("sm_arch"), plan_arch))
        if isinstance(plan_sms, int) and g.get("num_sms") != plan_sms:
            raise StressError("GPU %s reports %r SMs, the shapes were planned for %d"
                              % (u, g.get("num_sms"), plan_sms))
        dev.update({"uuid": u, "name": g.get("device_name"), "sm_arch": g.get("sm_arch"),
                    "num_sms": g.get("num_sms"), "driver": _driver_of(g)})
        cur = (g.get("clocks_mhz") or {}).get("current") or {}
        sm = cur.get("sm")
        if isinstance(sm, (int, float)) and not isinstance(sm, bool):
            sms.append(sm)
    dev["sm_mhz"] = [min(sms), max(sms)] if sms else None
    return dev


def _gpu_summary(devices):
    """The record's ``gpu`` block: ``uuid`` when every call ran on one GPU (else None),
    ``uuids`` in first-seen order, ``per_call``."""
    uuids = list(dict.fromkeys(d["uuid"] for d in devices))
    names = list(dict.fromkeys(d.get("name") for d in devices if d.get("name")))
    lo = [d["sm_mhz"][0] for d in devices if d.get("sm_mhz")]
    hi = [d["sm_mhz"][1] for d in devices if d.get("sm_mhz")]
    drivers = list(dict.fromkeys(d.get("driver") for d in devices if d.get("driver")))
    first = devices[0] if devices else {}
    return {"uuid": uuids[0] if len(uuids) == 1 else None, "uuids": uuids,
            "name": names[0] if len(names) == 1 else (names or None),
            "driver": drivers[0] if len(drivers) == 1 else (drivers or None),
            "sm_mhz": [min(lo), max(hi)] if lo else None,
            "num_sms": first.get("num_sms"), "sm_arch": first.get("sm_arch"),
            # bound95 pools every call's launches, whatever the GPU.
            "launches_by_uuid": {u: sum(d.get("launches") or 0 for d in devices
                                        if d["uuid"] == u) for u in uuids},
            "per_call": [{"call": i, "kind": d.get("kind"), "uuid": d["uuid"],
                          "name": d.get("name"), "sm_mhz": d.get("sm_mhz"),
                          "launches": d.get("launches")}
                         for i, d in enumerate(devices)]}


def _driver_of(g) -> str | None:
    """The driver version from a result's gpu dict; the server reports none today, so None."""
    for k in ("driver", "driver_version", "cuda_driver_version"):
        v = g.get(k)
        if v:
            return str(v)
    cm = g.get("clocks_mhz")
    if isinstance(cm, dict):
        for k in ("driver", "driver_version"):
            if cm.get(k):
                return str(cm[k])
    return None


def _echo_ok(rep, reps, judged, want_reference):
    """The echo checks beyond rr.check_echoes: runs match and judged outputs carry wrong_runs
    and unstable_runs. None when ok, else the reason."""
    if not isinstance(rep, dict):
        return "no repeat echoed"
    if rep.get("runs") != reps:
        return "runs=%s asked %d" % (rep.get("runs"), reps)
    if sorted(int(j) for j in rep.get("judged") or []) != sorted(judged):
        return "judged %s asked %s" % (rep.get("judged"), judged)
    if not isinstance(rep.get("unstable_runs"), (dict, int)):
        return "no unstable_runs"
    if want_reference and not isinstance(rep.get("wrong_runs"), (dict, int)):
        return "no wrong_runs"
    return None


def _per(rep, key, idx):
    v = rep.get(key)
    if isinstance(v, dict):
        v = v.get(str(idx), v.get(idx))
    return v if isinstance(v, int) and not isinstance(v, bool) else None


def _make_cell(variant, cubin, kernel, smem_dyn):
    item, meta = variant(bytes(cubin), kernel, smem_dyn)
    item = copy.deepcopy(item)
    # The runner owns repeat and return modes: the sha256 alone, nothing paged home.
    for o in item.get("outputs") or ():
        o["return"] = {"mode": "none"}
    return item, list(meta)


def _quiet_ref(variant, ref_cubin, ref_kernel):
    item, meta = _make_cell(variant, ref_cubin, ref_kernel, 0)
    item["repeat"] = {"runs": 2, "outputs": list(range(len(meta)))}
    return item, meta


def _quiet_unsafe(variant, cand_cubin, cand_kernel, smem_dyn, runs, ref_index):
    item, meta = _make_cell(variant, cand_cubin, cand_kernel, smem_dyn)
    item["repeat"] = {"runs": runs, "outputs": list(range(len(meta))),
                      "reference": {"item": ref_index}}
    return item, meta


def _noise_ref(variant, ref_cubin, ref_kernel, pdef):
    item, meta = _make_cell(variant, ref_cubin, ref_kernel, 0)
    item["repeat"] = {"runs": 2, "outputs": list(range(len(meta)))}
    _, proof = pl.stamp(item, pdef)
    return item, meta, proof


def _noise_unsafe(variant, cand_cubin, cand_kernel, smem_dyn, runs, ref_index, pdef, mod_b64):
    item, meta = _make_cell(variant, cand_cubin, cand_kernel, smem_dyn)
    item["repeat"] = {"runs": runs, "outputs": list(range(len(meta))),
                      "reference": {"item": ref_index}}
    cell_steps = list(item["plan"]["steps"])
    _, proof, census = pl.attach(item, pdef, mod_b64, cell_steps)
    return item, meta, proof, census


def _ref_echo(rep, ref_index):
    """None when the result says it compared against ``ref_index``."""
    got = (rep.get("reference") or {}).get("item") if isinstance(rep.get("reference"), dict) else None
    if isinstance(got, bool) or got != ref_index:
        return "compared against item %r, asked %r" % (got, ref_index)
    return None


def _globals_bad(rep):
    """(wrong, unstable) runs over the module-global reads judged beside the outputs
    (``repeat.globals``); a malformed entry is one wrong run."""
    wrong = unst = 0
    g = rep.get("globals")
    if g is None:
        return 0, 0
    if not isinstance(g, dict):
        return 1, 0
    for v in g.values():
        if not isinstance(v, dict):
            wrong += 1
            continue
        for key in ("wrong_runs", "unstable_runs"):
            x = v.get(key, 0)
            if isinstance(x, bool) or not isinstance(x, int) or x < 0:
                x = 1
            if key == "wrong_runs":
                wrong += x
            else:
                unst += x
    return wrong, unst


def _judge_quiet(res, n_cell, reps, ref_index):
    rep = res.get("repeat")
    bad = _echo_ok(rep, reps, list(range(n_cell)), want_reference=True) or _ref_echo(rep, ref_index)
    if bad:
        return {"echo": bad}
    for i in range(n_cell):
        if _per(rep, "wrong_runs", i) is None or _per(rep, "unstable_runs", i) is None:
            return {"echo": "output %d has no wrong/unstable count" % i}
    gw, gu = _globals_bad(rep)
    wrong = sum(_per(rep, "wrong_runs", i) for i in range(n_cell)) + gw
    unst = sum(_per(rep, "unstable_runs", i) for i in range(n_cell)) + gu
    # The server's own verdict flags must agree with the counts.
    if rep.get("wrong") is True and wrong == 0:
        wrong = 1
    if rep.get("stable") is False and unst == 0:
        unst = 1
    return {"ok": wrong == 0 and unst == 0, "wrong": wrong, "unstable": unst, "runs": reps}


def _judge_noise(res, ref_res, n_cell, reps, proof, pdef, chunk, ref_index):
    rep = res.get("repeat")
    bad = _echo_ok(rep, reps, list(range(n_cell)) + [proof], want_reference=True)
    if bad:
        return {"echo": bad}
    for i in range(n_cell):
        if _per(rep, "wrong_runs", i) is None or _per(rep, "unstable_runs", i) is None:
            return {"echo": "output %d has no wrong/unstable count" % i}
    pf = pl.check_proof(res, pdef, ref_res, proof, min_proven=chunk, ref_index=ref_index)
    gw, gu = _globals_bad(rep)
    # The proof output makes repeat.wrong/stable true by design (run 0 is never proven): read only
    # per-output and per-global counts.
    wrong = sum(_per(rep, "wrong_runs", i) for i in range(n_cell)) + gw
    unst = sum(_per(rep, "unstable_runs", i) for i in range(n_cell)) + gu
    ok = wrong == 0 and unst == 0 and pf.get("proven")
    return {"ok": bool(ok), "wrong": wrong, "unstable": unst, "runs": reps,
            "proven": pf.get("proven_runs"), "proof": pf,
            "why": None if ok else (pf.get("why") if not pf.get("proven") else "wrong/unstable")}


def _probe_expected(shape_plan, L, arch):
    """The CTAs/SM the occupancy model predicts for occ_probe at the shape's footprint, and
    whether every SM should reach it. The probe has its own registers, so the census checks the
    driver's placement and carveout; the cell's register limit is exact arithmetic."""
    lim = pl.limits(arch)
    nr = pl.noise_resources(arch)
    free = dict(lim)
    if L["noise"]:
        nuse = pl.cta_use(pl.NOISE_BLOCK, nr["noise"]["regcount"], nr["noise"]["smem_static"])
        free = pl.take(free, nuse, L["noise"]["noise_ctas_per_sm"])
    puse = pl.cta_use(shape_plan["block"], nr["occ_probe"]["regcount"],
                      shape_plan.get("static_smem", 0) + L["smem_dyn"])
    fit = pl.fits(puse, free)
    gtot = shape_plan.get("grid_total") or 0
    per = -(-gtot // shape_plan["num_sms"]) if gtot else fit
    return min(fit, per), fit * shape_plan["num_sms"] <= gtot
def _census_item(mod_b64, block, smem_dyn, num_sms, target_k, pdef=None, grid_total=None):
    """An occ_probe item measuring the max CTAs of ``(block, smem_dyn)`` per SM. With
    ``pdef`` it runs inside the proven-noise plan, after a warm-up launch so lazy loading
    does not delay it, and its run-0 proof words say whether the overlap held. Returns
    ``(item, peak_out, proof_out)``."""
    probe = lambda grid, spin: {  # noqa: E731
        "kernel": 0, "grid": [grid, 1, 1], "block": [int(block), 1, 1], "smem": int(smem_dyn),
        "clear_outputs": False,
        "params": [{"ptr": "output", "idx": 0}, {"ptr": "output", "idx": 1},
                   {"scalar": "int32", "value": spin}]}
    outs = [{"spec": "int32;n=%d" % pl.CENSUS_WORDS, "seed": {"fill": "zeros"},
             "return": {"mode": "none"}},
            {"spec": "int32;n=%d" % pl.CENSUS_WORDS, "seed": {"fill": "zeros"},
             "return": {"mode": "inline", "max_bytes": 4 * pl.CENSUS_WORDS}}]
    # Fill every SM past the target, never past the shape's own grid.
    grid = num_sms * (target_k + 2)
    if grid_total:
        grid = min(grid, int(grid_total))
    item = {"cubins": [mod_b64], "func_names": ["occ_probe"], "n": pl.CENSUS_WORDS,
            "outputs": outs, "eval_timeout_s": 30.0,
            "plan": {"steps": [probe(grid, CENSUS_SPIN_NS)]}}
    if pdef is None:
        return item, 1, None
    buf, flag, census, proof = pl._outs(len(outs))
    item["cubins"] += [mod_b64, mod_b64]
    item["func_names"] += ["noise", "gate"]
    item["outputs"] = outs + pl.noise_outputs()
    arm, noise, g0, g1 = pl.proof_steps(pdef, 1, 2, buf, flag, census, proof)
    item["plan"] = {"steps": [probe(1, 0), arm, noise, g0, probe(grid, CENSUS_SPIN_NS), g1]}
    item["background_stop"] = {"output": flag}
    item["per_step_dispatch"] = False
    return item, 1, proof


def _census_read(r, num_sms, model, pdef, peak_out, proof_out):
    """The census result -> {measured_max_ctas_per_sm, min, sms_seen, model, agrees} or
    {"error"}; a noise census that missed the overlap is an error."""
    if not rr.ran(r):
        return {"error": str(r.get("error") or "the census launch failed")[:200], "model_ctas_per_sm": model}
    if pdef is not None:
        w = pl.output_words(r, proof_out)
        if w != pl.expected_words(pdef):
            return {"error": "the noise census run 0 missed the overlap: %s"
                    % "; ".join(pl.explain(w, pdef))[:200], "model_ctas_per_sm": model}
    head = (pl.output_words(r, peak_out) or [])[:num_sms]
    if not head:
        return {"error": "no census words", "model_ctas_per_sm": model}
    out = {"measured_max_ctas_per_sm": max(head), "min": min(head),
           "sms_seen": sum(1 for x in head if x), "model_ctas_per_sm": model}
    out["agrees"] = out["measured_max_ctas_per_sm"] == model and out["min"] == model
    return out


_RETRY_RE = re.compile(r"Retry after ([0-9.]+)\s*s")


def _run_batch_retrying(remote, items, max_attempts=6):
    """``remote.run_batch(items)``, retried only on a refusal proving nothing ran (a rate limit
    with ``Retry after N s``). Timeouts and other errors never retry: the launches may be
    running. Returns ``(env, retries)``."""
    for attempt in range(max_attempts):
        try:
            # no host_sm_count: a stress item never carries [exec] (launch_from_args_spec)
            return remote.run_batch(items), attempt
        except rr.RemoteRunError as e:
            msg = str(e)
            m = _RETRY_RE.search(msg)
            # Only the server's rate-limit refusal proves nothing ran.
            refused = (m and getattr(e, "stage", None) == "mcp-tool"
                       and "Rate limit exceeded" in msg)
            if not refused or attempt == max_attempts - 1:
                raise
            time.sleep(float(m.group(1)) + 0.5)
    raise StressError("unreachable")


def validate(remote, variants, *, candidate, candidate_kernel, candidate_posture,
             reference, reference_kernel, reference_posture, below_contract,
             shape_plan, launches_per_shape, law_digest=None, pairs=None,
             per_launch_quiet=PER_LAUNCH_S_QUIET, per_launch_noise=PER_LAUNCH_S_NOISE,
             call_budget_s=CALL_BUDGET_S, repeat_cap=9999, census=True, tool=None):
    """Run the matrix -> a record (``record.build_record``) saying PASSED, FAILED or REFUSED;
    StressError only for setup mistakes. One call per (shape, round) carries every variant's
    (reference, candidate) pair and the shape's census, so no verdict pairs two calls. The first
    round is a small probe; later ones are sized from the measured per-launch time."""
    import hashlib
    variants = list(variants)
    if not variants:
        raise StressError("no input variants: the matrix needs at least one")
    n_var = min(len(variants), MAX_VARIANTS)
    cand_b, ref_b = bytes(candidate), bytes(reference)
    cand_sha = hashlib.sha256(cand_b).hexdigest()
    ref_sha = hashlib.sha256(ref_b).hexdigest()
    arch = shape_plan.get("arch", pl.DEFAULT_ARCH)
    num_sms = shape_plan["num_sms"]
    needs_mod = census or any(L["noise"] for L in shape_plan["launches"])
    mod_b64 = _b64(pl.module_bytes(arch)) if needs_mod else None

    devices: list = []          # each call's GPU, in call order
    cost = {"gpu_s": 0.0, "wall_s": 0.0, "calls": 0, "retries": 0, "per_call": []}
    shapes_out: dict = {}
    census_out: dict = {}
    verdict, why = "clean", None

    def _run(items, kind, launched):
        t0 = time.monotonic()
        env, retries = _run_batch_retrying(remote, items)
        wall = time.monotonic() - t0
        res = env.get("results")
        if not isinstance(res, list) or len(res) != len(items):
            raise StressError("run_batch returned %s results for %d items"
                              % (len(res) if isinstance(res, list) else None, len(items)))
        dev = _call_device(res, arch, num_sms)
        dev["kind"] = kind
        dev["launches"] = launched
        devices.append(dev)
        gpu_s = sum(float((r.get("timings") or {}).get("repeat_s")
                          or (r.get("timings") or {}).get("backend_s") or 0.0) for r in res)
        cost["gpu_s"] += gpu_s
        cost["wall_s"] += wall
        cost["calls"] += 1
        cost["retries"] += retries
        cost["per_call"].append({"kind": kind, "items": len(items), "launches": launched,
                                 "wall_s": round(wall, 3), "gpu_s": round(gpu_s, 3)})
        return env, res

    def _fail(shape, msg):
        nonlocal verdict, why
        if verdict != "REFUSED":
            verdict = "FAILED"
        if why is None:
            why = "%s: %s" % (shape, msg)

    def _refuse(msg):
        nonlocal verdict, why
        verdict, why = "REFUSED", msg

    try:
        for L in shape_plan["launches"]:
            names = L["names"]
            tag = "+".join(names)
            smem_dyn = L["smem_dyn"]
            pdef = L["noise"]
            noise = pdef is not None
            rem = _split_even(launches_per_shape, n_var)
            est = per_launch_noise if noise else per_launch_quiet
            measured = False
            wrong_tot = unst_tot = proven_tot = attempted = 0
            shape_ok = True
            # Every call carries the census: items are judged at their own GPU's occupancy.
            census_on = census and verdict != "REFUSED"
            # A grouping KernelBox (Modal's warm class) would run a reference and its candidate
            # in one CUDA context, so a candidate that dropped a barrier or a spill store could
            # read what the reference left and come out clean: each asks for a session
            # of its own where the box knows the key, and a call whose results say they shared
            # one fails.
            caps = getattr(remote, "capabilities", None)
            caps = caps() if callable(caps) else {}
            while shape_ok and any(r > 0 for r in rem):
                active = [vi for vi in range(n_var) if rem[vi] > 0]
                # Active variants share the call's time.
                per = _next_chunk(max(rem[vi] for vi in active), est * len(active),
                                  repeat_cap, call_budget_s, noise)
                if not measured:
                    # A small probe first: the per-launch cost is unknown.
                    per = min(per, PROBE_LAUNCHES)
                items, batch, launched = [], [], 0
                for vi in active:
                    c = min(per, rem[vi])
                    rem[vi] -= c
                    attempted += c
                    ri = len(items)
                    if noise:
                        reps = pl.noise_runs(c)
                        ref_item, _m, ref_proof = _noise_ref(variants[vi], ref_b, reference_kernel, pdef)
                        u_item, u_meta, u_proof, _c = _noise_unsafe(
                            variants[vi], cand_b, candidate_kernel, smem_dyn, reps, ri, pdef, mod_b64)
                        launched += reps
                    else:
                        reps, ref_proof, u_proof = c, None, None
                        ref_item, _m = _quiet_ref(variants[vi], ref_b, reference_kernel)
                        u_item, u_meta = _quiet_unsafe(variants[vi], cand_b, candidate_kernel,
                                                       smem_dyn, c, ri)
                        launched += c
                    ref_item, u_item = dict(ref_item), dict(u_item)
                    rr.keep_apart([ref_item, u_item], caps)
                    items += [ref_item, u_item]
                    batch.append((ri, c, reps, u_meta, ref_proof, u_proof))
                c_idx = None
                if census_on:
                    probe_k, probe_full = _probe_expected(shape_plan, L, arch)
                    c_item, peak_out, proof_out = _census_item(
                        mod_b64, shape_plan["block"], shape_plan.get("static_smem", 0) + smem_dyn,
                        num_sms, probe_k, pdef, shape_plan.get("grid_total"))
                    c_idx = len(items)
                    items.append(c_item)
                try:
                    env, res = _run(items, tag, launched)
                except rr.RemoteRunError as e:
                    _fail(tag, "call failed: %s" % e)
                    shape_ok = False
                    break
                shared = rr.shared_session(res[:len(batch) * 2])
                if shared is not None:
                    _fail(tag, "the KernelBox ran item %d in a session it shared with others, so a "
                          "candidate could have read what its reference left; redeploy the "
                          "kernelbox MCP server" % shared)
                    shape_ok = False
                    break
                if c_idx is not None:
                    cz = _census_read(res[c_idx], num_sms, probe_k, pdef, peak_out, proof_out)
                    cz["uuid"] = devices[-1]["uuid"]
                    if tag not in census_out:
                        census_out[tag] = dict(cz, cell_model_ctas_per_sm=L["cell_ctas_per_sm"],
                                               per_call=[])
                    census_out[tag]["per_call"].append(
                        {k: cz.get(k) for k in ("uuid", "measured_max_ctas_per_sm", "min",
                                                "agrees", "error") if k in cz})
                    if "error" in cz or not cz.get("agrees"):
                        # The headline shows the call that broke.
                        census_out[tag] = dict(cz, cell_model_ctas_per_sm=L["cell_ctas_per_sm"],
                                               per_call=census_out[tag]["per_call"])
                    # The census is the occupancy evidence: an error or disagreement refuses.
                    if "error" in cz:
                        _refuse("%s: the occupancy census failed: %s" % (tag, cz["error"]))
                        shape_ok = False
                        break
                    if cz["measured_max_ctas_per_sm"] != probe_k or (
                            probe_full and cz["min"] != probe_k):
                        _refuse("%s: the census measured %s-%s CTAs/SM of the shape's footprint, "
                                "the model %d" % (tag, cz["min"], cz["measured_max_ctas_per_sm"],
                                                  probe_k))
                        shape_ok = False
                        break
                for ri, c, reps, u_meta, ref_proof, u_proof in batch:
                    rr_ref, rr_u = res[ri], res[ri + 1]
                    if not rr.ran(rr_ref) or not _ref_stable(rr_ref, items[ri]):
                        _refuse("%s reference is not stable or failed" % tag)
                        shape_ok = False
                        break
                    if noise and pl.check_ref(rr_ref, pdef, ref_proof) is not None:
                        _refuse("%s stamped reference does not carry the plan stamp" % tag)
                        shape_ok = False
                        break
                    if not rr.ran(rr_u):
                        _fail(tag, "candidate launch failed: %s" % rr.item_error(rr_u, items[ri + 1], env))
                        shape_ok = False
                        break
                    j = (_judge_noise(rr_u, rr_ref, len(u_meta), reps, u_proof, pdef, c, ri) if noise
                         else _judge_quiet(rr_u, len(u_meta), c, ri))
                    if "echo" in j:
                        _refuse("%s echo: %s" % (tag, j["echo"]))
                        shape_ok = False
                        break
                    wrong_tot += j["wrong"]
                    unst_tot += j["unstable"]
                    proven_tot += (j.get("proven") or 0) if noise else c
                    if not j["ok"]:
                        _fail(tag, j.get("why") or "wrong=%d unstable=%d" % (j["wrong"], j["unstable"]))
                        shape_ok = False
                # Adapt the estimate from this call's GPU time.
                m = cost["per_call"][-1]["gpu_s"] / launched if launched else 0
                if m > 0:
                    est = m if not measured else 0.5 * est + 0.5 * m
                    measured = True
            entry = {"warps_per_smsp": round(L["cell_warps_per_smsp"], 3),
                     "ctas_per_sm": L["cell_ctas_per_sm"], "launches": attempted,
                     "wrong": wrong_tot, "unstable": unst_tot, "ok": shape_ok,
                     "grid_bound": L["grid_bound"], "limited_by": L["limited_by"],
                     "smem_dyn": smem_dyn}
            if noise:
                entry.update(noise_ctas_per_sm=pdef["noise_ctas_per_sm"],
                             noise_grid=pdef["noise_grid"], proven_launches=proven_tot)
                if not shape_ok and wrong_tot == 0 and unst_tot == 0 and proven_tot == 0:
                    # Outputs clean on every run but no launch proved the overlap: seen when the
                    # cell needs more shared memory than the noise leaves (STRESS.md). Fail closed.
                    entry["diagnosis"] = ("outputs clean, overlap UNPROVEN: the noise was gone "
                                          "before the cell ended on every run (a cell needing "
                                          "more shared memory than the noise leaves available)")
            if tag in census_out:
                entry["census"] = census_out[tag]
            for n in names:
                shapes_out[n] = dict(entry, name=n, covers=names)
        # Dropped shapes, from the plan.
        for name, info in (shape_plan.get("shapes") or {}).items():
            if "dropped" in info:
                shapes_out.setdefault(name, {"name": name, "dropped": info["dropped"]})
    except StressError as e:
        _refuse(str(e))

    if not devices and verdict == "clean":
        _refuse("no GPU uuid in any result")
    if verdict == "clean" and why is None:
        why = "all shapes bitwise clean"
    gpu_final = _gpu_summary(devices)
    if gpu_final.get("driver") is None:
        gpu_final["driver_note"] = ("the server does not report a driver version "
                                    "(no field in run_cubin gpu/clocks); a KernelBox deploy that "
                                    "adds one would")
    cost["gpu_s"] = round(cost["gpu_s"], 3)
    cost["wall_s"] = round(cost["wall_s"], 3)
    return rec.build_record(
        verdict=verdict, why=why, below_contract=below_contract,
        candidate_posture=candidate_posture, reference_posture=reference_posture,
        launches_per_shape=launches_per_shape, shapes=shapes_out, gpu=gpu_final,
        cubin_sha256=cand_sha, reference_sha256=ref_sha, cost=cost,
        law_digest=law_digest, pairs=pairs, tool=tool,
        fixed_block=shape_plan.get("fixed_block", True),
        census=census_out or None)


def _ref_stable(res, item) -> bool:
    """The reference ran what was asked and every judged value held across its runs."""
    rep = res.get("repeat") if isinstance(res, dict) else None
    want = item.get("repeat") or {}
    if not isinstance(rep, dict) or rep.get("stable") is not True:
        return False
    if _echo_ok(rep, want.get("runs"), list(want.get("outputs") or []), want_reference=False):
        return False
    if any((_per(rep, "unstable_runs", i) or 0) for i in want.get("outputs") or []):
        return False
    return _globals_bad(rep)[1] == 0
