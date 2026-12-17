"""Wait for the runnable inline-SASS patch without holding its lane. Node 0 is
the marker twin and never dispatches, so a run that names no patch, refused for
it, retries once a patch can arrive: admitted patch or build ops, phase-B
markers, a recent build. An explicit patch_id 0 names the twin and never waits.
KSCOPE_PATCH_WAIT_S bounds the wait (0 disables it); KSCOPE_PATCH_WAIT_GRACE_S
covers the gap between the build reply and the editor's patch POST. Every retry
re-enters the twin gate, and a timeout runs nothing.
"""
from __future__ import annotations

import json
import math
import os
import time
from types import SimpleNamespace
from typing import Callable, Optional, Tuple

WAITING_OPS = frozenset(("sassrun", "profile", "ktime", "sass_trace"))
PATCH_OPS = frozenset(("inline_sass",))
BUILD_OPS = frozenset(("recompile", "recompile_upgrade"))

_DEFAULT_WAIT_S = 120.0
_DEFAULT_GRACE_S = 5.0
_POLL_S = 0.1

FLAG = "retry_after_patch"


def _knob(raw: str, default: float) -> float:
    raw = (raw or "").strip()
    if not raw:
        return default
    try:
        v = float(raw)
    except ValueError:
        return default
    return v if math.isfinite(v) and v >= 0 else default


def wait_s() -> float:
    return _knob(os.environ.get("KSCOPE_PATCH_WAIT_S", ""), _DEFAULT_WAIT_S)


def grace_s() -> float:
    return _knob(os.environ.get("KSCOPE_PATCH_WAIT_GRACE_S", ""),
                 _DEFAULT_GRACE_S)


def strip(payload):
    if isinstance(payload, dict) and FLAG in payload:
        payload = dict(payload)
        payload.pop(FLAG, None)
    return payload


def _flagged(payload) -> bool:
    return isinstance(payload, dict) and payload.get(FLAG) is True


def _name_of(body) -> Optional[str]:
    if not isinstance(body, dict):
        return None
    raw = body.get("name")
    if raw is not None and not isinstance(raw, str):
        return None
    from .validate import _sanitize_name
    return _sanitize_name(raw or "")


def wants_wait(op_name: str, body, payload) -> bool:
    """A flagged run refusal, except explicit phase_a whose client handles it."""
    return (op_name in WAITING_OPS and _name_of(body) is not None
            and body.get("phase_a") is not True
            and _flagged(payload))


def _producers(srv, name: str, me: Optional[dict]) -> Tuple[bool, bool]:
    from .validate import _sanitize_name
    patch = build = False
    with srv._pending_lock:
        recs = [r for r in srv._pending.values() if r is not me]
    for rec in recs:
        nm = rec.get("name")
        if not isinstance(nm, str) or _sanitize_name(nm) != name:
            continue
        op = rec.get("op")
        patch = patch or op in PATCH_OPS
        build = build or op in BUILD_OPS
    return patch, build


def _built_at(srv, name: str) -> Optional[float]:
    from .. import versions
    best = None
    for path in (lambda: os.path.join(srv.workdir, name, name + ".cubin"),
                 lambda: versions.artifact_path(srv.data_dir, name)):
        try:
            t = os.stat(path()).st_mtime
        except OSError:
            continue
        best = t if best is None else max(best, t)
    return best


class _Watch:
    """Spend build grace only until this request has seen a patch."""

    def __init__(self):
        self.saw_patch = False

    def coming(self, srv, name: str, me: Optional[dict]) -> Optional[str]:
        """Why a patch is on its way (words for the status line), or None."""
        from . import phased
        patch, build = _producers(srv, name, me)
        if patch:
            self.saw_patch = True
            return "the inline-SASS patch"
        if build:
            return "the build and its inline-SASS patch"
        try:
            if phased.read_pending(srv.workdir, name) is not None:
                return "the build and its inline-SASS patch"
        except Exception:
            pass
        if not self.saw_patch:
            t = _built_at(srv, name)
            if t is not None and 0 <= time.time() - t < grace_s():
                return "the inline-SASS patch"
        return None


def _cancelled(areq) -> bool:
    return bool(isinstance(areq, dict) and (areq.get("cancelled_by_id")
                                            or areq.get("cancelled_by")))


def timeout_payload(name: str, waited_s: float, what: str) -> dict:
    return {
        "ok": False, "stage": "timeout", "code": "patch_wait_timeout",
        "name": name,
        "error": (f"Nothing ran: waited {waited_s:.0f} s for {what} of "
                  f"{name!r} and it has not landed. Run again once it "
                  "lands; the build's status line says where it is.")}


def _no_patch(body) -> bool:
    return (body.get("patch_id") is None
            and not body.get("compare") and body.get("ref") is None)


def _pending_blocks(srv, name: str) -> int:
    from . import phased
    try:
        marker = phased.read_pending(srv.workdir, name)
    except Exception:
        return 0
    if not isinstance(marker, dict):
        return 0
    n = marker.get("inline_sass_blocks")
    if isinstance(n, int) and not isinstance(n, bool):
        return n
    from .run import pending_inline_sass_blocks
    return pending_inline_sass_blocks(
        SimpleNamespace(workdir=srv.workdir, data_dir=srv.data_dir), name)


def pending_twin(srv, op_name: str, body, gate, actor=""):
    """``gate``, an upgrade_pending refusal, or the marker twin's refusal for an explicit
    patch_id 0 when the pending build has __sass__ blocks, since that build's p0 is the twin.
    Its route, "send no patch_id", waits for that build only for a plain run: a compare, a ref, a
    look (version_id) or a run held to the state on screen (expect_version) keeps upgrade_pending,
    whose hint, but for a look, names in ``actor``'s door's words the run or profile to send once the
    build has landed: no patch_id and no compare, since the landing itself pins or clears the reference."""
    name = _name_of(body)
    pid = body.get("patch_id") if name is not None else None
    if (op_name not in WAITING_OPS or type(pid) is not int or pid != 0
            or body.get("version_id") is not None or (gate[1] or {}).get("names") != [name]):
        return gate
    blocks = _pending_blocks(srv, name)
    if blocks <= 0:
        return gate
    if _no_patch(dict(body, patch_id=None)) and body.get("expect_version") is None:
        from .run import pending_twin_refusal
        return pending_twin_refusal(name, blocks)
    from . import phased
    why = "since its patch 0 is the inline-SASS marker twin, which cannot run"
    verb = "run" if op_name == "sassrun" else op_name          # the op the caller sent
    if str(actor or "").startswith("human:"):
        return gate[0], dict(gate[1], hint=f"Once the build has landed, {verb} its inline SASS apply, {why}.")
    fn = body.get("function")           # a request with no function is no request to print
    req = (f"{verb} {{name: {json.dumps(name)}, function: {json.dumps(fn)}}}" if isinstance(fn, str) and fn
           else f"the {verb}")
    return gate[0], dict(gate[1], hint=phased.upgrade_hint(
        name, phased.read_pending(srv.workdir, name) or {}, then=f"send {req} with no patch_id, {why}"))


def waits_on(srv, op_name: str, body, code: int, payload) -> bool:
    """Can an arriving patch change this refusal? A flagged twin, a pending
    inline build, or a p0 run blocked by its patch lane; never compare runs."""
    if wants_wait(op_name, body, payload):
        return True
    name = _name_of(body)
    if (op_name not in WAITING_OPS or name is None
            or body.get("phase_a") is True or not _no_patch(body)
            or not isinstance(payload, dict) or payload.get("ok") is not False):
        return False
    stage = payload.get("stage")
    if stage == "upgrade_pending" and payload.get("names") == [name]:
        return _pending_blocks(srv, name) > 0
    if stage == "busy" and code == 409:
        return _producers(srv, name, None)[0] and _blocks(srv, name) > 0
    return False


def _blocks(srv, name: str) -> int:
    """The build of record's inline block count; ordinary kernels never wait for p0."""
    try:
        from .run import inline_sass_block_count
        return inline_sass_block_count(
            SimpleNamespace(workdir=srv.workdir, data_dir=srv.data_dir), name)
    except Exception:
        return 0


def _apply_on_top(srv, name: str) -> bool:
    try:
        from .patches import _load_patches
        from .run.gates import promoted_patch_id
        # what an absent patch_id now runs: the apply, or the runnable edit on top of it
        return promoted_patch_id(_load_patches(srv.workdir, name)) is not None
    except Exception:
        return False


def await_patch(srv, areq, op_name: str, body: dict,
                first: Tuple[int, dict],
                redo: Callable[[dict], Tuple[int, dict]],
                deadline: Optional[float] = None,
                journal: Optional[Callable[[int, dict], None]] = None,
                sleep: Callable[[float], None] = time.sleep
                ) -> Tuple[int, dict]:
    """Wait without holding a lane, then redo the full dispatch, honoring
    deadline and cancellation. With no producer seen, retry at most once if the
    cause moved meanwhile."""
    code, payload = first

    def end_with(c, p):
        if _flagged(p):
            p = strip(p)
            if journal is not None:
                journal(c, p)
        return c, p

    if not waits_on(srv, op_name, body, code, payload):
        return end_with(code, payload)
    limit = wait_s()
    if limit <= 0:
        return end_with(code, payload)
    name = _name_of(body)
    t0 = time.monotonic()
    end = t0 + limit if deadline is None else min(t0 + limit, deadline)
    watch = _Watch()
    free_redo = True
    while True:
        what = watch.coming(srv, name, areq)
        if what is None:
            # no producer: at most one retry for a cause that already moved
            if not free_redo or (_flagged(payload)
                                 and not _apply_on_top(srv, name)):
                return end_with(code, payload)
            free_redo = False
        else:
            shown = None
            while what is not None:
                if what != shown:
                    srv.admit_stage(areq, f"waiting for {what} of {name!r} "
                                          "(patch 0 is the marker twin)")
                    shown = what
                if _cancelled(areq):
                    return 409, {"ok": False, "stage": "cancelled",
                                 "code": "cancel_id", "killed": False,
                                 "error": "cancelled while it waited for "
                                          "the inline-SASS patch; nothing ran"}
                now = time.monotonic()
                if now >= end:
                    p = timeout_payload(name, now - t0, what)
                    if journal is not None:
                        journal(504, p)
                    return 504, p
                sleep(min(_POLL_S, end - now))
                what = watch.coming(srv, name, areq)
            now = time.monotonic()
            if now >= end:                  # never ask again past the bound
                p = timeout_payload(name, now - t0, shown)
                if journal is not None:
                    journal(504, p)
                return 504, p
        code, payload = redo(dict(body))
        if not waits_on(srv, op_name, body, code, payload):
            return end_with(code, payload)
