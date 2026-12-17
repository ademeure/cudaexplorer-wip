"""Where a ktime batch runs, in the reader's words: phases, refusals and the base-only probe."""
from __future__ import annotations

import os
from typing import List, Optional

from .. import mcp_exec, mcp_result, operation_budget as budget_clock, public_gpu, saved_endpoint, stages
from .model import KtimeError
from rsi_core import mcp as _mcp


#: A separate, bounded base-only probe after an aggregate dispatch timeout.
HANG_PROBE_TIMEOUT_S = 30.0


class Where:
    """Where a batch goes, in the reader's words (docs/GPU_BACKENDS.md).

    ``name`` is the boundary name, ``backend`` its catalog's ``gpu_backend``. Only Modal has
    containers, a spawn and a placement probe; the legacy deployment with no catalog is Modal."""

    def __init__(self, name: Optional[str], backend: Optional[str],
                 endpoint: Optional[str] = None):
        self.name = name
        self.backend = backend
        self.endpoint = endpoint

    @classmethod
    def current(cls) -> "Where":
        """The boundary the next call goes to; never raises, never probes."""
        from .. import kbox_client
        name = backend = endpoint = None
        try:
            name = _mcp.current_boundary_name()
            endpoint = _mcp.endpoint_url()
            cached = kbox_client.cached_probe()
            cat = (cached or {}).get("gpu_catalog") if isinstance(cached, dict) else None
            gb = (cat or {}).get("gpu_backend")
            backend = gb if isinstance(gb, str) and gb else None
        except Exception:                                # noqa: BLE001
            pass
        return cls(name, backend, endpoint)

    @property
    def is_modal(self) -> bool:
        if self.backend is not None:
            return self.backend == "modal"
        return self.name is None            # legacy single endpoint = Modal

    @property
    def display(self) -> str:
        if self.name:
            return self.name
        return "Modal" if self.is_modal else "the boundary"

    @property
    def admitted_phase(self) -> str:
        """The phase of a held, unplaced batch: Modal queues it, a box runs it."""
        return f"queued on {self.display}" if self.is_modal else f"on {self.display}"

    def record(self) -> dict:
        """The provenance fields, for the ``kernelscope/ktime@1`` document: the endpoint by its
        digest, never its URL (saved_endpoint.py)."""
        out = {"boundary": self.name} if self.name is not None else {}
        out.update(saved_endpoint.fields(self.endpoint))
        if self.backend is not None:
            out["gpu_backend"] = self.backend
        return out


def _is_local_box(where: "Where") -> bool:
    """Positive evidence of a box running KernelBox's local backend, the only one with the
    grouped session executor: its catalog says ``local``, or, with no cached probe, its endpoint
    is loopback or private."""
    if where.backend is not None:
        return where.backend == "local"
    if where.is_modal:                       # the legacy single endpoint
        return False
    try:
        from urllib.parse import urlparse
        import ipaddress
        host = urlparse(where.endpoint or "").hostname or ""
        if host in ("localhost", "127.0.0.1", "::1"):
            return True
        return ipaddress.ip_address(host).is_private
    except ValueError:
        return False


def _session_lane(where: "Where") -> Optional[bool]:
    """The ``session`` opt-in: True on a box (one worker, one CUDA context: 1.74 s -> 0.27 s for
    six 1 ms launches on B300), else None; ``KTIME_SESSION_LANE=0`` turns it off for an A/B."""
    if not _is_local_box(where):
        return None
    raw = os.environ.get("KTIME_SESSION_LANE", "1").strip().lower()
    return None if raw in ("0", "off", "no", "false") else True


class BoundaryProgress:
    """The boundary's batch states as ktime phases (docs/KTIME_PLAN.md D12).

    A new phase name closes the previous one (``stages.progress``), so the phases tile the wait;
    the same name only refreshes the words. The words name the boundary the user selected: a
    batch on a dedicated box is never said to be on Modal."""

    def __init__(self, n_runs: int, gpu_type: str, where: Optional[Where] = None):
        self.n_runs = n_runs
        self.gpu_type = gpu_type
        self.where = where or Where.current()
        self.phase: Optional[str] = None
        self.seen: List[str] = []
        self.last: Optional[dict] = None

    def words(self, st: dict) -> tuple:
        """-> (phase, sub) for one status dict."""
        status = str(st.get("status") or "")
        m = st.get("modal") or {}
        q = st.get("gpu_queue") or {}
        n, g = self.n_runs, self.gpu_type
        # one launch (a hang capture, a trace) is not "1 launches"
        launches = f"{n} launch{'' if n == 1 else 'es'}"
        w = self.where
        who = w.display
        held = w.admitted_phase
        if status == "gpu_importing":
            return ("GPU image importing",
                    str(st.get("message") or "KernelBox's GPU image is still importing")
                    + f"; {launches} on {g} {'starts' if n == 1 else 'start'} once it is in")
        if status == "queued":
            ahead = q.get("waiting")
            sub = f"{launches} on {g}: waiting for a GPU slot on {who}"
            if isinstance(ahead, int):
                sub += f" ({ahead} waiting)"
            return "queued", sub
        if status == "admitted":
            if w.is_modal:
                return held, f"sending the batch to {who} ({g})"
            return held, f"{who} took the batch: {launches} on its {g}"
        if status == "queued_on_modal":
            return (held,
                    f"{m.get('backlog', '?')} ahead on {m.get('runners', '?')} {g} container(s)")
        if status == "starting":
            return ("container starting", f"{who} has no {g} container up; booting one")
        if status == "on_modal":
            if w.is_modal:
                return held, "sent; placement not known yet"
            return held, f"{who} took the batch: {launches} on its {g}"
        if status == "running":
            how = f"placed on a {g}" if w.is_modal else f"on {who}'s {g}"
            return "running", f"{launches}, {how}"
        if status == "collecting":
            return "reading back", f"{who} collects the result"
        if status == "dispatching":
            return ("dispatching", f"{launches} on {g}: one blocking "
                    f"call to {who} (the server lists no submit_cubin_batch)")
        return None, None

    def __call__(self, st) -> None:
        if not isinstance(st, dict):
            return
        self.last = st
        phase, sub = self.words(st)
        if phase is None:
            return                     # finished / failed: the runner speaks
        if phase != self.phase:
            self.phase = phase
            self.seen.append(phase)
            stages.progress(phase, sub)
        else:
            stages.progress_update(sub)


def _never_placed_words(batch: dict, gpu_type: str, where: Optional[Where] = None) -> str:
    """Why a batch no GPU container was seen for waited, in the reader's words."""
    w = where or Where.current()
    who = w.display
    st = str(batch.get("status") or "")
    m = batch.get("modal") or {}
    q = batch.get("gpu_queue") or {}
    hist = [h.get("state") for h in batch.get("history") or [] if isinstance(h, dict)]
    last = next((h for h in reversed(hist) if h not in ("finished", "failed", "cancelled")), st)
    if st == "starting" or (last == "on_modal" and int(m.get("runners") or 0) == 0):
        if w.is_modal:
            return f"{who} had no {gpu_type} container up (cold, or no capacity)"
        return f"{who} did not place the batch on its {gpu_type}"
    if st == "queued_on_modal" or last == "on_modal":
        return (f"it sat behind {m.get('backlog', '?')} input(s) on "
                f"{m.get('runners', '?')} {gpu_type} container(s) on {who}")
    if st == "gpu_importing" or last == "gpu_importing":
        return f"{who}'s GPU image was still importing (a fresh install)"
    if last in ("queued",):
        return (f"it waited in {who}'s admission queue ({q.get('waiting', '?')} waiting)")
    if last == "admitted":
        if w.is_modal:
            return f"the {who} spawn did not return"
        return f"{who} took the batch but did not return it"
    return f"last state {st}"


def _warm_up_refusal(warm, base_cubin: bytes, build, launch: dict, args_spec: List[dict],
                     gpu_type: str, eval_timeout_s: float,
                     where: Optional[Where] = None) -> KtimeError:
    """The warm-up's failure as a refusal, never inferring a hang: the deadline covers admission
    and every launch, and a failed probe does not show that any kernel ran."""
    where = where or Where.current()
    reason = str(warm.reason or "")
    waiting = (warm.detail.get("waiting") if isinstance(warm.detail, dict) else None)
    batch = waiting.get("batch") if isinstance(waiting, dict) else None
    stage = warm.detail.get("stage") if isinstance(warm.detail, dict) else None
    hold = mcp_result.not_sent(reason)
    if hold is not None:
        # the breaker held the batch on this client: no deadline was hit, no probe can tell
        detail = dict(warm.detail) if isinstance(warm.detail, dict) else {}
        detail["not_sent"] = hold
        sid = batch.get("submission_id") if isinstance(batch, dict) else None
        if sid:
            # the batch went out and a later poll was held: the client asked for a cancel
            detail["not_sent"] = dict(hold, submitted=sid)
            return KtimeError("ktime_run_failed",
                              f"the ktime batch {sid} was submitted, then a later call to "
                              f"KernelBox was held on this client and not sent: "
                              f"{mcp_result.not_sent_text(hold)}; the client asked KernelBox to "
                              f"cancel the batch. MCP said: {reason}", detail=detail)
        return KtimeError("ktime_run_failed",
                          f"the ktime batch was not sent: {mcp_result.not_sent_text(hold)}. MCP "
                          f"said: {reason}", detail=detail)
    if not mcp_result.is_deadline(reason, batch, stage=stage):
        # a failed assert() prints (vprintf) before the launch stops with CUDA 710
        out = getattr(warm, "stdout", None)
        said = (str(out.get("text") or "").strip() if isinstance(out, dict) else "")
        detail = warm.detail
        if said:
            detail = dict(warm.detail) if isinstance(warm.detail, dict) else {}
            detail["printed"] = said[-2000:]
        return KtimeError("ktime_run_failed",
                          f"the warm-up run of the base kernel failed: {reason}"
                          + (f". The kernel printed: {said[-600:]}" if said else ""),
                          detail=detail)
    detail = {"hang": "unknown", "launch": launch,
              "batch": {"state": "timeout", "timeout_s": eval_timeout_s,
                        "reason": reason, "detail": warm.detail}}
    text = (f"the ktime batch exceeded its {eval_timeout_s:g} s dispatch "
            f"deadline at grid {launch.get('grid')} block {launch.get('block')}. ")
    if isinstance(batch, dict) and batch.get("status"):
        # the async boundary said where the deadline hit: a never-placed batch is the pool's
        # wait; one that ran gets the base-only probe
        detail["batch"]["boundary"] = batch
        tl = batch.get("timeline") or {}
        verdict = waiting.get("verdict")
        detail["verdict"] = verdict
        if verdict == "running":
            text += (f"The boundary placed the batch on a GPU after "
                     f"{float(tl.get('submit_to_placed_s') or 0):.1f} s and it ran "
                     f"{float(tl.get('placed_to_finished_s') or 0):.1f} s without finishing: the "
                     f"kernel or an instrumented shard hangs, or the batch needs more time. ")
        elif verdict not in ("queued", "unplaced"):
            # no placement facts: the base-only probe is the evidence
            text += (f"The batch was on {where.display} for "
                     f"{float(batch.get('elapsed_s') or 0):.0f} s and its "
                     f"placement is not known ({where.display}'s placement "
                     f"probe did not answer), so whether it ran is not known. ")
        else:
            detail["probe"] = {"state": "skipped_never_placed"}
            detail["verdict"] = "pool_busy"
            text += (f"No GPU container was seen for the batch in "
                     f"{float(batch.get('elapsed_s') or 0):.0f} s: "
                     f"{_never_placed_words(batch, gpu_type, where)}. The GPU pool looked cold "
                     f"or short of this GPU type, so the kernel is the less likely cause, though "
                     f"the batch may still have run; retry later or choose another gpu_type. ")
    elif isinstance(waiting, dict) and waiting:
        # elapsed time or a shared queue snapshot proves no admission: add no work
        detail["probe"] = {"state": "skipped_admission_unknown"}
        text += ("The boundary did not establish request admission; the base probe was skipped to "
                 "avoid adding work. This does not establish whether this request executed. Retry "
                 "after checking the queue, or reduce the selected capture work. ")
    if "probe" not in detail and public_gpu.public():
        # a public serve holds a press to its kind's limit, and the probe is a second dispatch
        # with its own deadline, so a hang would hold the shared GPU twice as long
        detail["probe"] = {"state": "skipped_public_limit"}
        text += "This shared server holds a press to its GPU limit, so no base-only probe ran. "
    if "probe" not in detail:
        detail["probe"], said = _base_probe(base_cubin, build, launch, args_spec,
                                            gpu_type, eval_timeout_s)
        text += said
    return KtimeError("ktime_run_failed", text + f"MCP said: {reason}", detail=detail)


def _base_probe(base_cubin: bytes, build, launch: dict, args_spec: List[dict],
                gpu_type: str, eval_timeout_s: float) -> tuple:
    """The bounded base-only probe after a deadline -> (probe, the sentence saying what it
    showed)."""
    probe = {}
    try:
        timeout = budget_clock.left(min(HANG_PROBE_TIMEOUT_S, float(eval_timeout_s)))
        probe["timeout_s"] = timeout
        results = mcp_exec.run_cubin_batch_mcp(
            [(base_cubin, build.function, launch, list(args_spec))],
            gpu_type=gpu_type, eval_timeout_s=timeout, readback_storage="auto")
        if len(results) != 1 or type(results[0].ok) is not bool:
            raise ValueError("base probe returned an invalid result")
        alone = results[0]
        probe.update(reason=alone.reason, detail=alone.detail)
        stage = (alone.detail.get("stage") if isinstance(alone.detail, dict) else None)
        probe["state"] = ("completed" if alone.ok else "not_sent"
                          if mcp_result.not_sent(alone.reason) else "timeout"
                          if mcp_result.is_deadline(alone.reason, stage=stage) else "refused")
    except budget_clock.BudgetExpired:
        probe["state"] = "skipped_total_deadline" if not probe else "total_deadline"
    except Exception as exc:  # A diagnostic failure cannot replace the batch error.
        probe.update(state="unavailable", reason=f"{type(exc).__name__}: {exc}")
    said = {"skipped_total_deadline": "The total budget expired before a diagnostic could be "
                                      "dispatched. ",
            "total_deadline": "The total budget expired during the diagnostic; its outcome is "
                              "unknown. ",
            "completed": "The uninstrumented base completed in a separate probe. The original "
                         "batch may need more time, or an instrumented launch may be stalled; "
                         "this probe cannot distinguish them. ",
            "timeout": "The base-only probe also exceeded its dispatch deadline. Admission delay "
                       "and kernel execution remain unresolved. ",
            "refused": "The base-only probe was refused; it provides no evidence that the kernel "
                       "ran. ",
            "not_sent": "The base-only probe was not sent (the client holds new calls for a while "
                        "after a boundary failure); it provides no evidence either way. ",
            "unavailable": "The base-only probe was unavailable; no kernel-hang diagnosis is "
                           "supported. "}[probe["state"]]
    said += "Check the launch and queue; try a smaller capture or a longer dispatch budget. "
    return probe, said


def batch_gpu_uuids(provenance: list) -> list:
    """Each launch's GPU UUID in ONE dispatch (None where it sent none); refuses when two
    launches name different chips, whose clocks cannot be compared. Pass
    one dispatch's launches only, because two dispatches (ktime/probe.py's capture and its
    overhead control) may land on two boards, and the refusal says KernelBox split a batch."""
    uuids = [(p.get("gpu") or {}).get("uuid") for p in provenance]
    if len({u for u in uuids if isinstance(u, str) and u}) > 1:
        raise KtimeError("ktime_run_failed",
                         "the ktime batch reports different GPU UUIDs: its launches ran on "
                         "different GPUs, so their clocks cannot be compared. Fix: run it again; "
                         "if it repeats, the KernelBox server is splitting one batch across GPUs: "
                         "report it", detail={"gpu_uuids": uuids})
    return uuids


def batch_same_gpu(uuids: list):
    """True when every launch named its chip; None when an echo is missing (never a pass)."""
    return True if uuids and all(isinstance(u, str) and u for u in uuids) else None
