"""``kbox climb validate``: stress-validate the kept incumbent, once.

A below-contract schedule (``sched(nvidia_mimicry+rows)`` or ``sched(hardware)``) ships only after one
stress validation of the kept candidate, never per try; other builds validate the same way. The matrix
(``kernelbox.stress``: 1, 2, 4 warps per SMSP, full occupancy, half beside proven noise, 2,000
launches per shape or 15,000 with ``--max-trust``) is judged bitwise on the device against
``ultrasafe`` of a floor-vouched build: the source's safe twin for an unverified schedule, else
the incumbent itself. ``deterministic = false`` tasks refuse (a tolerance compare misses stale
accumulators) unless ``--force``. Evidence goes to the journal and the incumbent; a clean
validation never clears ``below_contract``."""
from __future__ import annotations

import hashlib
import os
import time

from kernelbox.climb import build as bd
from kernelbox.climb import variants as va
from kernelbox.climb.task import TaskError, launch_of

DEFAULT_LAUNCHES = 2000
MAX_TRUST_LAUNCHES = 15000
MAX_VARIANTS = 4
# Marker kinds whose source has a safe twin.
TWIN_KINDS = ("below_contract", "exact_pinned_audit", "forced")
UNPROVEN = ("the task is not deterministic (deterministic = false): the stress "
            "check compares bitwise, and a tolerance compare is blind to a stale "
            "accumulator read; run under --force, so nothing it says is proven")


def _grid_ctas(grid) -> int:
    n = 1
    for d in grid:
        n *= int(d)
    return n


def pick_shape(task, cand_launch, name=None):
    """``name``, else the target shape with the most CTAs (full occupancy needs the grid)."""
    if name:
        return task.shape(name)
    shapes = [task.shape(n) for n in task.targets] or list(task.shapes)
    return max(shapes, key=lambda s: _grid_ctas(launch_of(s, cand_launch, task.num_sms)["grid"]))


def reference_of(cl, task, cid: int, c: dict, cand) -> tuple:
    """``(reference cubin, posture words)``: ultrasafe of the safe twin for a marked
    build, else of the incumbent."""
    from kernelbox.stress.ultrasafe import ultrasafe
    u = c.get("unverified_schedule")
    if u:
        src = os.path.join(cl.wd.cand_dir(cid), "source.cu")
        if not os.path.isfile(src):
            raise ValueError(f"#{cid} has no source to build its safe twin from")
        out = os.path.join(cl.wd.cand_dir(cid), "validate", "twin.cubin")
        os.makedirs(os.path.dirname(out), exist_ok=True)
        for stale in (out, out + ".json"):
            if os.path.exists(stale):
                os.unlink(stale)
        # the incumbent's own math: a twin of other math computes other outputs
        ok, log, _ = cl.tc.inline_sass(src, out, task.arch, safe_twin=True,
                                       math_flags=c.get("nvcc_flags"))
        if not ok:
            raise ValueError("its safe twin (every block in %s, spans dropped) does not build: "
                             % bd.SAFE_TWIN_MODE + log.split("\n  reason")[0][:800])
        try:
            with open(out, "rb", opener=bd.nofollow) as f:
                twin = f.read()
        except OSError as e:
            raise ValueError(f"its safe twin cannot be read without following a link ({e})") from e
        marker, mode = bd.read_sass_report(out + ".json", twin)
        if marker is not None:
            raise ValueError("its safe twin is not verified either: "
                             + bd.marker_summary(marker))
        if mode != bd.SAFE_TWIN_MODE:
            # the twin is the reference only in nvidia_mimicry: a report naming another preset
            # describes another build
            raise ValueError("its safe twin was built in %r, not %s (its report's sched.mode)"
                             % (mode, bd.SAFE_TWIN_MODE))
        from kerneltools import sassedit as _se_api
        from rsi_core.idwalk import Unusable     # kerneltools imports rsi_core, so it is here too
        try:
            # both lookups: another process may record the twin between them
            if not _se_api.verdict_verified(twin):
                raise ValueError("its safe twin is not verified either: "
                                 + _se_api.verdict_line(_se_api.cubin_verdict(twin)))
        except Unusable as e:     # libidwalk missing or stale: refused with its fix, never a traceback
            raise ValueError("its safe twin's verdict cannot be read: %s" % e) from None
        base, words = twin, ("ultrasafe(the %s twin: spans and force dropped)"
                             % bd.SAFE_TWIN_MODE)
    else:
        base, words = cand.cubin, "ultrasafe(the incumbent itself)"
    return ultrasafe(base, task.entry), words


def run(cl, *, unsafe: bool = False, max_trust: bool = False, launches: int | None = None,
        force: bool = False, shape: str | None = None) -> dict:
    """Validate the incumbent of ``cl`` (a core.Climber); the journal record."""
    from kernelbox.climb import core
    from kernelbox.stress import plan as spl
    from kernelbox.stress import record as srec
    from kernelbox.stress import shapes as sshapes
    from kernelbox.stress import validate as sval
    n = int(launches or (MAX_TRUST_LAUNCHES if max_trust else DEFAULT_LAUNCHES))
    with cl.wd.lock():
        state = cl.wd.load()
        inc = state.get("incumbent")
        if inc is None:
            raise core.ClimbError("init did not finish in this workdir", exit_code=core.EXIT_REFUSED)
        task = cl._snapshot_task(state)
        c = state["cands"][str(inc)]
        u = c.get("unverified_schedule")
        t0 = time.monotonic()
        rec = {"kind": "validate", "id": inc, "note": c.get("note", ""),
               "launches_per_shape": n}
        if not task.check.deterministic and not force:
            raise core.ClimbError(f"not validated: {UNPROVEN.split(': run')[0]}. "
                                  "--force runs it, labelled unproven",
                                  exit_code=core.EXIT_REFUSED)
        if u and not unsafe:
            raise core.ClimbError(
                f"#{inc} carries an UNVERIFIED schedule ({', '.join(u.get('kinds') or [u['kind']])}): "
                "--unsafe validates it (the label stays: a clean validation never "
                "clears it)", exit_code=core.EXIT_REFUSED)
        if u and u.get("kind") not in TWIN_KINDS:
            raise core.ClimbError(
                f"#{inc}: {bd.marker_summary(u)}; its reference cannot be built "
                "(no source whose schedule a floor check vouches for)",
                exit_code=core.EXIT_REFUSED)
        cand = cl._cand(state, inc)
        try:
            ref, ref_words = reference_of(cl, task, inc, c, cand)
            shp = pick_shape(task, c.get("launch") or {}, shape)
            ln = launch_of(shp, c.get("launch") or {}, task.num_sms)
        except (ValueError, TaskError, bd.BuildError) as e:
            raise core.ClimbError(f"not validated: {e}", exit_code=core.EXIT_REFUSED) from None
        res = spl.cell_resources(cand.cubin, task.entry)
        plan = sshapes.plan_shapes(ln["block"][0] * ln["block"][1] * ln["block"][2],
                                   ln["grid"], res["regcount"], res["smem_static"],
                                   ln["smem"], task.num_sms, arch=task.arch)
        n_var = min(MAX_VARIANTS, len(shp.variants(task.check)))

        def variant(vi):
            vplan = va.plan_variant(shp, vi, task.check, state["secret"])

            def make_item(cubin, _func, smem_dyn):
                one = core.Cand(-1, bytes(cubin), c.get("launch") or {}, cand.kind)
                return cl._item(task, shp, one, vplan, dict(ln, smem=int(smem_dyn)))
            return make_item

        # A marked build is below a floor somewhere: never guaranteed.
        posture = (", ".join(u.get("kinds") or [u["kind"]]) if u else
                   bd.canonical_mode(c.get("sched_mode"))
                   or ("ptxas" if cand.kind == "cu" else cand.kind))
        ev = sval.validate(
            cl.remote(), [variant(vi) for vi in range(n_var)],
            candidate=cand.cubin, candidate_kernel=task.entry, candidate_posture=posture,
            reference=ref, reference_kernel=task.entry, reference_posture=ref_words,
            below_contract=bool(u),
            shape_plan=plan, launches_per_shape=n,
            law_digest=(u or {}).get("law_digest"), pairs=(u or {}).get("pairs"))
        cl.close()
        ev["shape"] = shp.name
        ev["reference_sha256"] = hashlib.sha256(ref).hexdigest()
        if not task.check.deterministic:
            ev["unproven"] = UNPROVEN
        ev["label"] = srec.label(ev) + (" [UNPROVEN: non-deterministic task]"
                                        if ev.get("unproven") else "")
        rec.update(validation=ev, verdict=ev.get("verdict"),
                   wall_s=round(time.monotonic() - t0, 2))
        state["cands"][str(inc)]["validation"] = summary(ev)
        # The evidence cache keyed by sha (sassedit.verdict): every lookup sees it, but it
        # never makes the cubin verified.
        from kerneltools import sassedit as _se_api
        _se_api.record_stress(cand.cubin, summary(ev))
        cl.wd.save(state)
        cl.wd.append(rec)
        return rec


def summary(ev: dict) -> dict:
    """The incumbent's concise copy of a validation (the journal keeps it all)."""
    keep = ("kind", "guaranteed", "verdict", "why", "candidate_posture", "reference_posture",
            "launches_per_shape", "bound95", "gpu", "cubin_sha256", "reference_sha256",
            "law_digest", "pairs", "when", "shape", "unproven", "label")
    out = {k: ev[k] for k in keep if k in ev}
    out["shapes"] = {name: {k: s.get(k) for k in ("launches", "wrong", "unstable",
                                                   "warps_per_smsp", "ctas_per_sm", "proven_launches")
                            if k in s}
                     for name, s in (ev.get("shapes") or {}).items()}
    out["cost"] = {k: (ev.get("cost") or {}).get(k) for k in ("gpu_s", "wall_s", "calls")}
    return out


def line(v: dict | None, u: dict | None) -> str | None:
    """The incumbent's validation in one line, or for a below-contract incumbent what to run."""
    if v:
        return "validated: " + str(v.get("label") or v.get("verdict"))
    if u:
        return ("NOT validated: a build below the contract ships only after `kbox "
                "climb validate --unsafe` (2,000 launches per shape; --max-trust 15,000)")
    return None
