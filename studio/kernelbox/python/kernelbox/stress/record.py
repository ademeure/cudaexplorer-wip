"""The stress-validation record and its one-line label. Posture-neutral: it carries the caller's
posture strings and sets ``guaranteed: false`` only for a below-contract candidate; the law
digest and lowered pairs pass through unchanged."""
from __future__ import annotations

import datetime
import os
import subprocess


def now_iso() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def git_sha(path=None) -> str | None:
    """The repo's HEAD sha for the ``tool`` field, or None."""
    try:
        r = subprocess.run(["git", "rev-parse", "HEAD"],
                           cwd=path or os.path.dirname(os.path.abspath(__file__)),
                           capture_output=True, text=True, timeout=5)
        return r.stdout.strip() or None if r.returncode == 0 else None
    except Exception:  # noqa: BLE001
        return None


def build_record(*, verdict, why, below_contract, candidate_posture, reference_posture,
                 launches_per_shape, shapes, gpu, cubin_sha256, reference_sha256,
                 cost, law_digest=None, pairs=None, tool=None, fixed_block=True,
                 census=None):
    """The validation record; ``shapes`` maps each name to warps/SMSP, CTAs/SM, launches, wrong,
    unstable and (half_nz) proven launches."""
    n = int(launches_per_shape) if launches_per_shape else 0
    rec = {
        "kind": "below_contract" if below_contract else "stress_validation",
        "guaranteed": False if below_contract else None,
        "verdict": verdict,
        "why": why,
        "candidate_posture": candidate_posture,
        "reference_posture": reference_posture,
        "launches_per_shape": n,
        "bound95": (3.0 / n) if n else None,
        "shapes": shapes,
        "gpu": gpu,
        "cubin_sha256": cubin_sha256,
        "reference_sha256": reference_sha256,
        "law_digest": law_digest,
        "pairs": pairs,
        "cost": cost,
        "fixed_block": fixed_block,
        "when": now_iso(),
        "tool": tool if tool is not None else git_sha(),
    }
    if census is not None:
        rec["census"] = census
    if not below_contract:
        # No guarantee field for a build that is not below contract.
        rec.pop("guaranteed")
    return rec


def label(record: dict) -> str:
    """One line for humans and agents."""
    v = record.get("verdict")
    n = record.get("launches_per_shape") or 0
    shapes = record.get("shapes") or {}
    n_shapes = len(shapes)
    gpu = record.get("gpu") or {}
    uuids = [u for u in (gpu.get("uuids") or []) if isinstance(u, str)]
    if isinstance(gpu.get("uuid"), str):
        uuid = "GPU " + gpu["uuid"][:8]
    elif len(uuids) > 1:
        # Self-contained calls spread over several GPUs.
        uuid = "%d GPUs (%s)" % (len(uuids), ", ".join(u[:8] for u in uuids[:4])
                                 + (", ..." if len(uuids) > 4 else ""))
    else:
        uuid = "GPU uuid ?"
    drv = gpu.get("driver")
    drv_s = ("driver %s" % drv) if drv else "driver unknown"
    cub = (record.get("cubin_sha256") or "")[:8] or "?"
    bound = record.get("bound95")
    bound_s = ("%.2g/launch" % bound) if bound else "no bound"
    lead = ("BELOW CONTRACT, not guaranteed" if record.get("kind") == "below_contract"
            else "%s build" % (record.get("candidate_posture") or "stress"))
    if v == "clean":
        return ("%s: %d shapes x %d launches clean (95%% bound %s) on %s %s; cubin %s"
                % (lead, n_shapes, n, bound_s, uuid, drv_s, cub))
    if v == "FAILED":
        return "%s: FAILED — %s (%s; cubin %s)" % (lead, record.get("why") or "a shape failed", uuid, cub)
    return "%s: REFUSED — %s" % (lead, record.get("why") or "could not validate")
