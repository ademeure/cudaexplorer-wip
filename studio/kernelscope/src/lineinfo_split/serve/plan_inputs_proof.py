"""A record of the bytes of a TOML plan's inputs file that the workspace rules removed, so the evaluation that draws it
again is checked against it (serve/space_rules.py, "plan inputs"; the maintainer via the maintainer).

A TOML plan's ``<stem>.inputs.h5`` holds the buffers KernelScope drew for it and its stated expected arrays, all made
again from the plan's text under today's fill rules. Its rows carry no fill digest, so before the rules remove it they
write ``<stem>.inputs.sha256`` beside it: the sha256 of the plan text it was drawn for, and per dataset its dtype,
shape and the sha256 of its bytes. While it waits the plan is stale (serve/plan_wire.py:stale_reasons), so the next
Run evaluates it again. Only one place calls :func:`check`, where every caller hears its refusal:
serve/plan_lookup.py:_evaluate_in_place, a Run's evaluation or any other request's that evaluates in place (a shape's
plan_eval, a program save, a ktime check), which stops once when the same text drew other bytes. Every other evaluation
(the Evaluate button, a build's refresh of an in-file plan, a save) leaves the record, so the plan stays stale and the
next Run checks it (a build's refresh, and the page's Evaluate
button, took the record and showed no word). The check removes the record either way, so the Run after a refusal goes
ahead with the new bytes.
"""

from __future__ import annotations

import hashlib
import json
import os
from typing import Optional

from rsi_core import io as _rio

_H5 = ".h5"
RECORD_SUFFIX = ".inputs.sha256"


def record_path(h5_path: str) -> str:
    """``<stem>.inputs.h5`` -> ``<stem>.inputs.sha256``."""
    return h5_path[:-len(_H5)] + ".sha256"


def _digests(h5_path: str) -> dict:
    """``{plan_sha256, datasets: {name: "<dtype>|<shape>|<sha256>"}}`` of an inputs file; raises when it holds
    anything but plain datasets or cannot be read whole."""
    import h5py
    import numpy as np
    out = {}
    with h5py.File(h5_path, "r") as f:
        plan = f.attrs.get("plan_sha256")
        for name in sorted(f):
            ds = f[name]
            if not isinstance(ds, h5py.Dataset):
                raise ValueError(f"{name} is not a dataset")
            arr = np.ascontiguousarray(ds[()])
            out[name] = (f"{arr.dtype.str}|{list(arr.shape)}|"
                         + hashlib.sha256(arr.reshape(-1).view(np.uint8)).hexdigest())
    plan = plan.decode() if isinstance(plan, bytes) else plan
    return {"plan_sha256": str(plan) if plan is not None else None, "datasets": out}


def record(h5_path: str) -> bool:
    """Write the record of ``h5_path``'s bytes beside it; False (and nothing written) when the file cannot be read
    whole, so the file stays. A record already waiting for the same plan text is kept as it is: it holds the bytes of
    the file first removed, which no Run has checked yet, and an evaluation made since another way must be checked
    against those, not recorded over them. One of another plan text is replaced, since
    the check drops it unread."""
    try:
        now = _digests(h5_path)
    except Exception:   # noqa: BLE001 — a file that cannot be read whole stays
        return False
    if os.path.lexists(record_path(h5_path)) and _recorded_plan(h5_path) == now["plan_sha256"]:
        return True
    try:
        body = json.dumps(now, sort_keys=True).encode()
        # housekeeping, like the evaluation's own files: nobody's edit of the kernel (serve/kernel_marks.py)
        with _rio.unwatched(), _rio.atomic_path(record_path(h5_path), mode=0o644, fsync=True) as tmp:
            with open(tmp, "wb") as fh:
                fh.write(body)
        return True
    except Exception:   # noqa: BLE001 — any file the rules cannot record stays
        return False


def _recorded_plan(h5_path: str):
    """The plan text's sha256 the waiting record of ``h5_path`` is for, or a value no file holds when it cannot be read."""
    try:
        with open(record_path(h5_path), "rb") as fh:
            rec = json.loads(fh.read())
        return rec.get("plan_sha256") if isinstance(rec, dict) else object()
    except (OSError, ValueError):
        return object()


def check(h5_path: str) -> Optional[str]:
    """After an evaluation that drew ``h5_path`` again, under the plan's lock: None when no record waits for it, the
    plan text changed since (its new bytes are another plan's), or the bytes are the same as the removed file's; else
    why they differ. The record is removed either way."""
    rec_path = record_path(h5_path)
    try:
        with open(rec_path, "rb") as fh:
            rec = json.loads(fh.read())
    except FileNotFoundError:
        return None
    except (OSError, ValueError):
        rec = None
    try:
        now = _digests(h5_path) if isinstance(rec, dict) and os.path.exists(h5_path) else None
    except Exception:   # noqa: BLE001 — an inputs file the evaluation just wrote that cannot be read: compared as none
        now = {"plan_sha256": rec.get("plan_sha256"), "datasets": {}}
    finally:
        try:
            os.unlink(rec_path)
        except FileNotFoundError:
            pass
    if now is None or rec.get("plan_sha256") != now["plan_sha256"]:
        return None
    was, got = rec.get("datasets") or {}, now["datasets"]
    if was == got:
        return None
    differ = sorted(k for k in set(was) | set(got) if was.get(k) != got.get(k))
    return (f"the plan's inputs were removed from this idle kernel to save space, and drawing them again from the same "
            f"plan text gave other bytes in {', '.join(differ)} (the kernel's signature or the evaluator changed since), "
            f"so this run stopped rather than measure other inputs unsaid. The plan's evaluation now holds the new "
            f"inputs, and the next run uses them")
