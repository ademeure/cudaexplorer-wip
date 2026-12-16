"""POST /api/readback_preview: what the next run of a kernel saves in its .h5, executing nothing.

The page's save line (webui/outputpane_insass.js) draws from this answer alone: each buffer's
count, what comes back with the run and what its .h5 holds, the .h5's bytes, the result leg's
bytes against the budget, what was cut to fit it, and the same for every choice of the save
settings. The answer comes from the run's own steps
(run/prepare.py prepare_launch as a dry query, then run/readback.py, the dispatch's readback),
so it cannot disagree with the run. A refusal of the launch itself is a 200 answer, as
/api/launch_preview answers.
"""
from __future__ import annotations

from typing import Tuple

from .run.prepare import prepare_launch
from .run.readback import readback_answer
from ..launch.refusal import req400
from ..abi import READBACK_PICK_DOC, READBACK_PICK_MORE
from .validate import _OpConfig, _req_name

# the run keys a preview passes to prepare_launch: what decides the launch and its readback
# (side 0's ref_launch and a cooperative launch leave side 1's readback as it is)
_FORWARDED = ("name", "function", "patch_id", "version_id", "compare", "ref", "expected", "plan", "shape",
              "dims", "args", "input", "grid", "block", "shmem", "gpu_type", "stored_launch",
              "capture", "readback", "readback_storage", "readback_elements")
# own_gpu: the page's runs go to Your Modal GPU, whose relayed reply crosses Modal's web front, so the
# answer is under that budget (abi.readback_total_bytes), as the run will be
READBACK_PREVIEW_KEYS = frozenset(_FORWARDED + ("own_gpu",))
# prepare refuses this for the readback alone (a compare needs its outputs), so the preview still
# answers every choice
_READBACK_CODES = ("compare_capture_off",)
PLAN = {"inputs": "plan", "outputs": "plan"}


def _picks(body: dict):
    """The request's readback_elements with both sides named -> (picks, None) or (None, refusal)."""
    sel = body.get("readback_elements")
    if sel is None:
        sel = {}
    if not isinstance(sel, dict):
        return None, req400(f"readback_elements must be {READBACK_PICK_DOC}: {READBACK_PICK_MORE}")
    picks = {"inputs": "plan", "outputs": "plan", **{k: str(v) for k, v in sel.items()}}
    return picks, None


def _base(cfg: _OpConfig, request: dict, context=None):
    """The launch with "plan" on both sides and no readback gates -> (prepared, refusal): every
    pick is replayed from it, and the replay runs those gates itself (run/readback.py:replay), so
    a plan whose own readback is over the budget still answers for the picks on screen."""
    return prepare_launch(cfg, dict(request, dry_run=True, readback_elements=dict(PLAN)),
                          query=True, context=context, readback_gates=False)


def _answer_refusal(refusal) -> Tuple[int, dict]:
    out = dict(refusal[1])
    out["ok"] = False
    out["preview"] = True
    out.setdefault("stage", "preview")
    return 200, out


def _op_readback_preview(cfg: _OpConfig, body: dict) -> Tuple[int, dict]:
    """What the next run saves in its .h5 for these run settings (each buffer, the .h5's size, the result leg against its budget, what was cut to fit it, and every choice of the save settings); nothing runs."""
    from .. import abi
    own = body.get("own_gpu")
    if own is not None and not isinstance(own, bool):
        return req400("own_gpu must be true or false", "bad_own_gpu")
    # the run is relayed to the person's own Modal GPU, under Modal's budget unless the server set its own;
    # like a dry run, the preview reads KernelBox's capabilities only from cache and asks it nothing
    with abi.readback_budget((abi.READBACK_TOTAL_BYTES or abi.READBACK_MODAL_BYTES) if own else None), \
            abi.caps_from_cache():
        return _answer(cfg, body)


def _answer(cfg: _OpConfig, body: dict) -> Tuple[int, dict]:
    name, nerr = _req_name(body)
    if nerr is not None:
        return nerr
    picks, err = _picks(body)
    if err is not None:
        return err
    request = {k: body[k] for k in _FORWARDED if k in body}
    # A request that names no picks runs with its derived captures, not as "plan" (serve/run/
    # prepare.py:_launch_arguments), so the run as asked is prepared the same way, and every
    # choice is replayed from the plan's own readback.
    named = body.get("readback_elements") is not None
    if named:
        request["readback_elements"] = dict(picks)
    prepared, refusal = prepare_launch(cfg, dict(request, dry_run=True), query=True)
    if refusal is not None and refusal[1].get("code") not in _READBACK_CODES:
        return _answer_refusal(refusal)
    base = None
    if refusal is not None or picks != PLAN or not named:
        base, b_refusal = _base(cfg, request)
        if b_refusal is not None:
            if prepared is None:
                return _answer_refusal(refusal)
            # the picks on screen prepared: answered without the plan's own choice
            base = None
    src = prepared if prepared is not None else base
    pending = list(getattr(src.resolution, "plan_pending", None) or ())
    return 200, {"ok": True, "stage": "preview", "preview": True, "name": src.subject.name,
                 "function": src.function,
                 # the plan's last evaluation stands in: a run evaluates it first
                 **({"plan_pending": pending} if pending else {}),
                 # a bound run .h5 dataset whose whole buffer the run waits for (inputs.h5_loads)
                 **({"h5_pending": src.h5_pending} if src.h5_pending else {}),
                 **readback_answer(prepared, base, picks if named else None)}
