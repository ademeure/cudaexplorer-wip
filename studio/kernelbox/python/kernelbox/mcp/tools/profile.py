"""Nsight Compute profiling: ``profile_cubin`` and ``profile_cubin_batch``, their
dispatch, the echo gates and the report store (inline, artifact or volume-staged
``.ncu-rep``). Item validation is ``profile_items``.

On Modal a caller this server trusts, by the decision a run takes (``run_tools.resolve_posture``
with no posture asked: the caller's own lane), profiles on the warm TrustedGpu, which cleans up
after each batch (kernelbox._warm_profile_guard); every other caller profiles on the single-use
OneOffGpuEvaluator, by the route and with the options it always had. The tools take no posture
argument, and no item key changes the lane."""
import asyncio
import functools
import logging
import os
import re
import time
import uuid
from typing import Annotated

from pydantic import Field, StrictInt, StrictStr

from kernelbox.review_render import find_report_suffix
from kernelbox.volume_gate import GATE, VolumeBusy
from kernelbox.ncu_run import check_param_rows as _check_param_rows
from kernelbox.ncu_run import cooperative_echo_gate as _cooperative_echo_gate
from kernelbox.ncu_run import smem_carveout_echo_gate as _smem_carveout_echo_gate
from kernelbox.ncu_run import payload_tma_bindings as _payload_tma_bindings

from kernelbox.mcp import auth
from kernelbox.mcp import cpu_pool
from kernelbox.mcp import ephemeral_stores
from kernelbox.mcp import pending
from kernelbox.mcp import profile_items
from kernelbox.mcp import limits
from kernelbox.mcp import sched
from kernelbox.mcp import gpu_queue
from kernelbox.mcp import usage_log
from kernelbox.mcp import validate
from kernelbox.mcp.profile_items import (_MAX_NCU_INLINE_REPORT_BYTES, _MAX_NCU_REPORT_BYTES,
                                         _MAX_PROFILE_CUBIN_ITEMS, _validate_profile_cubin_item)
from kernelbox.mcp.tools import artifacts as artifact_tools
from kernelbox.mcp.tools import run as run_tools
from kernelbox.mcp.tools.registry import tool

log = logging.getLogger("kbox.mcp")

_PROFILE_GPU_TYPE = Field(description="A GPU label from gpu_catalog (default: the server's).")
_PROFILE_GPU_TASK_TIMEOUT = Field(description=validate.PROFILE_GPU_TASK_TIMEOUT_DESCRIPTION)
_STORE_ARTIFACT = Field(description="Store a returned .ncu-rep as an artifact (default true).")

# Every result must echo the frame its worker applied, the default included
# (_apply_frame_echo_gate): "cache_control none" numbers taken with flushed
# caches would look fine.
_NCU_DEFAULT_FRAME = (("cache_control", "all"), ("replay_mode", "kernel"))
_NCU_REPORT_ID_RE = re.compile(r"^[0-9a-f]{8,32}$")


def profiling_unavailable(st) -> "str | None":
    """Why this deployment cannot profile (KBOX_PROFILING_UNAVAILABLE), or None.
    The fast package ships no ncu, so it has a reason even without the knob."""
    why = (getattr(st.settings, "profiling_unavailable", "") or "").strip()
    if not why and getattr(st.settings, "package", "") == "fast":
        from kernelbox.release_package import FAST_PROFILING_UNAVAILABLE
        why = FAST_PROFILING_UNAVAILABLE
    return why or None


def profile_admin_only_here() -> bool:
    """Whether profiling needs an admin token here: only on a local-GPU server whose ncu runs as
    root through sudo (KBOX_NCU_SUDO=1, ``_ncu_profile.ncu_sudo_on_this_host``), where the worker
    that reads the caller's cubin runs as root too. Elsewhere any tier profiles: on Modal since
    2026-10-07 and on a local-GPU server since 2026-10-29 (ruling: admin-only NCU was an outdated
    rule). A local server's ncu runs under the profiler supervisor, which honours cancellation and
    the dispatch cap, and a standard caller's dispatch budget and limits stay bounded as
    run_cubin's (``_dispatch_profile_cubin``; raising them stays admin-only). The capabilities,
    kbox_orient's profiling note and the refusal below all read this one switch."""
    if auth._is_admin():
        return False
    from kernelbox.mcp.tools.build import _backend_local_compile
    if not _backend_local_compile():
        return False
    from kernelbox._ncu_profile import ncu_sudo_on_this_host
    return ncu_sudo_on_this_host()


def _refuse_profile_for_standard_here() -> None:
    if profile_admin_only_here():
        log.warning("tier: local profile rejected for agent=%s",
                    auth.agent_id_var.get())
        raise PermissionError(
            "profile_cubin is admin-only on this server: its Nsight Compute "
            "runs as root through sudo (KBOX_NCU_SUDO=1), and so does the "
            "worker that reads your cubin. Any tier may profile on a Modal "
            "deployment or a server whose ncu does not run as root. Here: "
            "time the kernel with run_cubin's benchmark, or use KernelScope's "
            "ktime and sass_trace")


def _refuse_if_unavailable(st) -> None:
    why = profiling_unavailable(st)
    if why:
        raise RuntimeError(
            "profiling is not available on this KernelBox deployment: "
            f"{why.rstrip('.')}. "
            "Time the kernel with run_cubin's benchmark instead, or use a "
            "deployment whose server_status shows no "
            "capabilities.profile_unavailable")


# The GPU types whose host refused ncu's clock lock lately (st.clock_lock_refused, in this router's
# memory only and never stored). An untrusted Modal NCU profile runs in a single-use container, and a
# trusted one's warm container may be new, so the worker's own memory
# (ncu_capture.clock_lock_recently_refused) seldom sees a second profile, and each default profile
# would pay for a locked attempt the host refuses. A refusal is learned only from a profile
# that tried the lock, so the memory lapses an hour after the last real refusal and the next profile
# tries again. A restart forgets it, and the first profiles then try the lock as before.
def _clock_key(gpu_type: "str | None") -> str:
    """One key per GPU: an omitted type is the backend's default GPU, and spellings fold."""
    asked, _backend = run_tools._asked_gpu_type(gpu_type)
    return str(asked or "").strip().upper()


def _mark_clock_refused_earlier(st, payloads: list, gpu_type: "str | None",
                                now: "float | None" = None) -> list:
    """The payloads to send: a default-clock item is told to skip the locked attempt while its GPU
    type's refusal is remembered (ncu_run reads clock_lock_refused_earlier). An item that names its
    clock_control is never touched, and the caller's dicts are never changed."""
    from kernelbox.ncu_capture import CLOCK_LOCK_REFUSAL_TTL_S
    at = st.clock_lock_refused.get(_clock_key(gpu_type))
    now = time.monotonic() if now is None else now
    if at is None or now - at >= CLOCK_LOCK_REFUSAL_TTL_S:
        return payloads
    return [dict(p, clock_lock_refused_earlier=True)
            if isinstance(p, dict) and "clock_control" not in p else p for p in payloads]


def _learn_clock_refusals(st, results: list, gpu_type: "str | None",
                          now: "float | None" = None) -> None:
    """Learns from an item whose own locked attempt was refused (report.clock.lock_refused), a
    named frame's included (a batch's explicit base refusal taught nothing), and never
    from one that skipped the attempt, so the memory lapses."""
    from kernelbox.ncu_capture import CLOCK_LOCK_REFUSAL_TTL_S
    now = time.monotonic() if now is None else now
    for r in results:
        rep = r.get("report") if isinstance(r, dict) else None
        clock = rep.get("clock") if isinstance(rep, dict) else None
        if isinstance(clock, dict) and clock.get("lock_refused") is True:
            st.clock_lock_refused[_clock_key(gpu_type)] = now
    # lapsed entries go
    for k in [k for k, at in st.clock_lock_refused.items() if now - at >= CLOCK_LOCK_REFUSAL_TTL_S]:
        del st.clock_lock_refused[k]


def _hold_person_profiles(st, payloads: list[dict]) -> "list | None":
    """Hold a person-tier caller's profile ``timeout_s`` to the call ceiling
    ``KBOX_MCP_PERSON_GPU_CALL_MAX_S``, in place, the 60 s and 180 s defaults included (every validated
    payload carries its timeout_s). -> per payload ``{"limit_s", "kind": "profile", "call_s",
    "clamped"}`` for the item's result, or None for any other tier. A personal install's one GPU runs
    one job at a time for everyone, and one person's 240 s profile made every other person wait.
    None too where no call ceiling holds (sched.person_call_ceiling: on Modal)."""
    ceiling = sched.person_call_ceiling(st)
    if ceiling is None:
        return None
    limits = []
    for pl in payloads:
        clamped = pl["timeout_s"] > ceiling
        if clamped:
            pl["timeout_s"] = ceiling
        limits.append({"limit_s": ceiling, "kind": "profile", "call_s": ceiling,
                       "clamped": clamped})
    return limits


async def _dispatch_profile_cubin(st, payloads: list[dict], *,
                                  gpu_type: str | None,
                                  gpu_task_timeout_s, tool: str,
                                  submission_id: str | None = None,
                                  posture: str = "untrusted",
                                  posture_meta: dict | None = None) -> dict:
    """-> the run_cubin envelope shape. ``posture`` must be the server-authorized one
    (``_execute_profile``)."""
    await sched.person_kernels_stay_on_device()     # before the rate charge: nothing would run
    limits._check_rate_limit(st)  # after validation
    submission_id = submission_id or uuid.uuid4().hex[:12]
    agent = auth.agent_id_var.get()
    person_limits = _hold_person_profiles(st, payloads)
    # NCU replay is slow: 240 s per item (items run serially), unless overridden.
    if gpu_task_timeout_s is None:
        timeout = max(validate._gpu_task_timeout(st), 240.0 * max(1, len(payloads)))
        if not auth._is_admin():
            # A standard caller is bounded like run_cubin; raising it stays admin-only.
            timeout = min(timeout, validate._gpu_task_timeout(st))
        # On Modal the GPU Function stops the call at its own timeout whatever
        # the budget, so the budget stops there too.
        fn_cap = st.settings.gpu_function_timeout_s
        if fn_cap is not None:
            timeout = min(timeout, float(fn_cap))
    else:
        timeout = validate._coerce_gpu_task_timeout_override(st, gpu_task_timeout_s)
    # Budget + placement must fit Modal's HTTP request cap, or Modal cuts the
    # request with no words (a 2-item batch was cut at 630 s).
    cap = sched.blocking_budget_cap_s(st)
    if cap is not None:
        timeout = min(timeout, cap)
    # a person's whole call, every item's setup launches, capture and retries included
    timeout, call_ceiling = sched.person_call_timeout(st, timeout)
    log.info("%s agent=%s sid=%s n=%d gpu_type=%s%s", tool, agent, submission_id,
             len(payloads), gpu_type or "<default>", auth._client_log_suffix())
    desc = {"tool": tool, "submission_id": submission_id, "items": len(payloads)}
    # Only a trusted profile names a posture, here and to the backend, so an untrusted one keeps
    # the plain call. A trusted one names its warm pool, as a run does, so a stop of that pool
    # finds its row (mcp/pool_stop.py).
    extra = {"posture": "trusted"} if posture == "trusted" else {}
    if extra:
        desc.update(gpu_type=gpu_type, **extra)
    desc_token = gpu_queue._gpu_job_desc_var.set(desc)
    # Queued and running, the job keeps every staged blob it names from eviction.
    from kernelbox.mcp.tools import blobs as blob_tools
    staged = blob_tools.hold(st, payloads)
    t0 = time.monotonic()
    try:
        from kernelbox.backends import get_gpu
        gpu = get_gpu()
        # The backend's deadline is the queue's budget.
        results, queue_wait = await sched._run_with_gpu(st,
            functools.partial(
                run_tools._gpu_eval_callable(gpu, "profile_cubin_batch"),
                timeout=sched.backend_wait_s(st, timeout)),
            _mark_clock_refused_earlier(st, payloads, gpu_type), gpu_type=gpu_type,
            timeout=timeout, **extra)
    except Exception as exc:
        duration = time.monotonic() - t0
        usage_log.record_failure(st, tool, exc, end_s=duration, gpu_type=gpu_type,
                                 posture=posture)
        cut = (sched.person_call_cut(exc, call_ceiling, "profile")
               if call_ceiling is not None and isinstance(exc, sched.EvaluationTimeout) else None)
        limits.record_call(st, agent, submission_id, tool, ok=False,
                           duration_s=duration, error=str(cut or exc))
        if cut is not None:
            raise cut from exc
        raise
    finally:
        blob_tools.release(st, staged)
        gpu_queue._gpu_job_desc_var.reset(desc_token)
    duration = time.monotonic() - t0
    if not isinstance(results, list):
        results = [results]
    run_tools._stamp_person_limits(results, person_limits)
    # Before ``ok`` is derived. Results pair positionally with payloads, so a
    # list of the wrong length cannot be paired at all and is refused whole.
    if len(results) == len(payloads):
        _learn_clock_refusals(st, results, gpu_type)
        for _r, _payload in zip(results, payloads):
            _apply_setup_echo_gate(_r, _payload)
            _apply_frame_echo_gate(_r, _payload)
            _cooperative_echo_gate(_r, _payload)
            _smem_carveout_echo_gate(_r, _payload)
            _apply_param_image_gate(_r, _payload)
            _apply_tma_desc_gate(_r, _payload)
            validate._page_side_result_gate(_r, _payload)
    else:
        has_setup = any(isinstance(p, dict) and p.get("setup")
                        for p in payloads)
        for _r in results:
            if isinstance(_r, dict) and _r.get("ok") is True:
                _r["ok"] = False
                if has_setup:
                    _r["error"] = (
                        f"the backend returned {len(results)} result(s) for "
                        f"{len(payloads)} profile item(s), so no result can be "
                        "matched to the `setup` plan it was sent with — this "
                        "profile cannot be attributed to a prepared state")
                    _r["error_type"] = "SetupNotConfirmed"
                    _r["error_stage"] = "setup"
                else:
                    _r["error"] = (
                        f"the backend returned {len(results)} result(s) for "
                        f"{len(payloads)} profile item(s), so no result can be "
                        "matched to the item it measured")
                    _r["error_type"] = "ResultCountMismatch"
                    _r["error_stage"] = "dispatch"
    ok = run_tools._stamp_batch_results(results, gpu_type)
    run_tools._log_result_gpu(tool, submission_id, results, gpu_type)
    envelope = run_tools._batch_envelope(
        results, ok=ok, submission_id=submission_id, agent=agent,
        duration=duration, queue_wait=queue_wait)
    if posture_meta:
        envelope.update(posture_meta)
    run_tools._record_result(st, agent, submission_id, tool,
                   ok=ok, duration_s=duration)
    log.info("%s done sid=%s ok=%s %.2fs", tool, submission_id, ok, duration)
    return envelope


def _apply_setup_echo_gate(result: object, payload: dict) -> None:
    """Fail a success whose ``setup`` plan the worker did not confirm running
    (``report.setup``). A worker predating setup plans profiles against
    uninitialised state and still says ok; a capability flag cannot catch it,
    since clients cache that probe across redeploys."""
    steps = len(payload.get("setup") or [])
    if (steps <= 0 or not isinstance(result, dict)
            or result.get("ok") is not True):
        return
    rep = result.get("report")
    why = None
    if not isinstance(rep, dict):
        why = (f"this request sent {steps} unprofiled `setup` launch(es) but "
               "the worker returned no 'report' echo, so there is no evidence "
               "they ran")
    elif not isinstance(rep.get("setup"), dict):
        why = (f"this request sent {steps} unprofiled `setup` launch(es) but "
               "the worker returned no 'report.setup' echo — it predates "
               "setup plans, so it DROPPED them and profiled the kernel "
               "against device state nothing initialised")
    elif type(rep["setup"].get("steps")) is not int \
            or rep["setup"]["steps"] != steps:
        # Exact ints: True == 1 and 1.0 == 1 would pass a plain comparison.
        why = (f"the worker ran {rep['setup'].get('steps')!r} setup "
               f"launch(es); this request sent {steps} — the profile does not "
               "describe the prepared state it was asked for")
    elif rep["setup"].get("ok") is not True:
        # Only an explicit True confirms.
        why = ("the worker did not CONFIRM the setup plan ran "
               f"(report.setup.ok={rep['setup'].get('ok')!r}, and only an "
               "explicit true is a confirmation) yet returned a profile "
               "anyway: those numbers may describe a kernel that ran against "
               "state its own preparation never finished writing")
    if why is None:
        return
    result["ok"] = False
    result["error"] = why
    result["error_type"] = "SetupNotConfirmed"
    result["error_stage"] = "setup"


def _apply_param_image_gate(result: object, payload: dict) -> None:
    """Fail a success whose ``report.param_image`` is not the layout
    ``check_param_rows`` computes for the same byte-image rows."""
    if not isinstance(result, dict) or result.get("ok") is not True \
            or not isinstance(payload, dict):
        return
    sizes = {b["name"]: 4 * b["dwords"]
             for b in payload.get("buffers") or []}
    want = _check_param_rows(list(payload.get("args") or []), sizes,
                             label="args")
    if want is None:
        return
    rep = result.get("report")
    got = rep.get("param_image") if isinstance(rep, dict) else None
    # exact ints only: True == 1 and 1.0 == 1 would pass a plain ==
    if isinstance(got, dict) and set(got) == set(want) and all(
            type(got[k]) is int and got[k] == want[k] for k in want):
        return
    result["ok"] = False
    result["error"] = (
        f"this request sent a byte image ({want['size']} bytes, "
        f"{want['ptrs']} address rows) but the worker's report.param_image "
        f"is {got!r}: nothing confirms it packed those bytes, so the profile "
        "may describe another launch")
    result["error_type"] = "ParamImageNotConfirmed"


def _apply_tma_desc_gate(result: object, payload: dict) -> None:
    """Fail a success whose ``report.tma_desc_maps`` is not the tensor maps
    the payload binds (step, kind, buffer, offset)."""
    if not isinstance(result, dict) or result.get("ok") is not True \
            or not isinstance(payload, dict):
        return
    want = _payload_tma_bindings(payload)
    if not want:
        return
    rep = result.get("report")
    got = rep.get("tma_desc_maps") if isinstance(rep, dict) else None
    if isinstance(got, list) and len(got) == len(want) and all(
            isinstance(g, dict) and set(g) == set(w)
            and all(type(g[k]) is type(w[k]) and g[k] == w[k] for k in w)
            for g, w in zip(got, want)):
        return
    result["ok"] = False
    result["error"] = (
        f"this request sent {len(want)} tensor map(s) {want} but the "
        f"worker's report.tma_desc_maps is {got!r}: nothing confirms it "
        "encoded them against those buffers, so the profile may describe "
        "another launch")
    result["error_type"] = "TmaDescNotConfirmed"


def _apply_frame_echo_gate(result: object, payload: dict) -> None:
    """Fail a success whose echoed cache_control, replay_mode or l2_start is
    not the frame asked for (see _NCU_DEFAULT_FRAME)."""
    if not isinstance(result, dict) or result.get("ok") is not True:
        return
    rep = result.get("report")
    rep = rep if isinstance(rep, dict) else {}
    from rsi_core.l2_policy import NCU_L2_START_OF
    frame = [(key, payload.get(key, default)) for key, default in _NCU_DEFAULT_FRAME]
    frame.append(("l2_start", NCU_L2_START_OF.get(frame[0][1])))
    for key, want in frame:
        got = rep.get(key)
        if got == want:
            continue
        result["ok"] = False
        result["error"] = (
            f"this request asked for {key}={want!r} but the worker "
            + ("returned no report." + key + " echo — it predates the field, "
               "so nothing confirms the frame these numbers were taken in; "
               "redeploy the worker"
               if got is None else
               f"says it ran {key}={got!r}; the numbers describe that frame, "
               "not the one asked for"))
        result["error_type"] = "ProfileFrameNotConfirmed"
        result["error_stage"] = "profile"
        return


def _adopt_volume_report(st, report: dict) -> "str | None":
    """Read a volume-staged .ncu-rep into ``report['data_b64']``. -> the staged
    path (the caller reclaims it once the artifact is durable), or None with
    the problem on ``report['error']``: the metrics are still worth returning.

    The GPU result is untrusted: the name must be exactly the hex id plus a
    report extension, the read is capped, and the bytes must match the
    manifest's length and sha256. This server's mount is a snapshot from its
    boot, so ``st.ncu_report_reload_hook`` reloads the volume."""
    import base64
    import hashlib
    import stat as _stat
    rid = report.get("report_id")
    if not isinstance(rid, str) or not _NCU_REPORT_ID_RE.fullmatch(rid):
        report["error"] = f"volume-staged report has a bad id {rid!r}"
        return None
    raw_name = str(report.get("stored_name") or "")
    # Identity, not a prefix: a short id is a prefix of another submission's name.
    if raw_name not in {rid + e for e in (".ncu-rep", ".ncu-repz")}:
        report["error"] = (
            f"volume-staged report name {raw_name!r} does not match its id")
        return None
    name = raw_name
    # Both manifest fields are required: else a hostile result skips the check by omitting them.
    want_n, want_sha = report.get("file_bytes"), report.get("sha256")
    if type(want_n) is not int or want_n < 0 \
            or not isinstance(want_sha, str) \
            or not re.fullmatch(r"[0-9a-f]{64}", want_sha):
        report["error"] = (
            "volume-staged report has no usable manifest (file_bytes must be "
            "an int and sha256 a 64-char lowercase hex digest); refusing to "
            "adopt bytes nothing can be checked against")
        return None
    path = os.path.join(st.ncu_report_dir, name)

    def _read_once():
        # A hostile evaluator on the same volume could plant a symlink (O_NOFOLLOW)
        # or a FIFO that would hang this server on open (O_NONBLOCK + S_ISREG).
        # Inside the task-store gate, and each reload below outside it (volume_gate.py).
        with GATE.inside():
            fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW
                         | getattr(os, "O_NONBLOCK", 0))
            try:
                fst = os.fstat(fd)
                if not _stat.S_ISREG(fst.st_mode):
                    raise OSError("staged report is not a regular file")
                with os.fdopen(fd, "rb", closefd=True) as fh:
                    # One byte over proves it is over; the claimed length is untrusted.
                    return fh.read(_MAX_NCU_REPORT_BYTES + 1)
            except BaseException:
                try:
                    os.close(fd)
                except OSError:
                    pass
                raise

    # The container's commit races the function result, so one reload often
    # still sees the old snapshot (three B200 full profiles lost their report
    # that way): poll until KBOX_NCU_REPORT_WAIT_S. Only ENOENT is retried;
    # anything else is a decision, not a race.
    import errno as _errno
    deadline = time.monotonic() + st.settings.ncu_report_wait_s
    t_start = time.monotonic()
    reloads, delay = 0, 0.25
    while True:
        try:
            raw = _read_once()
            break
        except VolumeBusy as exc:            # the gate's named refusal, kept as the report's error
            report["error"] = f"could not read the staged report at {path}: {exc}"
            return None
        except OSError as exc:
            # The first reload is unconditional: a budget of 0 still buys it.
            if getattr(exc, "errno", None) != _errno.ENOENT \
                    or st.ncu_report_reload_hook is None \
                    or (reloads and time.monotonic() >= deadline):
                waited = time.monotonic() - t_start
                report["error"] = (
                    f"the GPU staged the report on the volume but this server "
                    f"cannot read it back at {path}: "
                    f"{type(exc).__name__}: {exc}"
                    + (f" (waited {waited:.1f}s over {reloads} volume "
                       f"reload(s) for the container's commit to land; raise "
                       f"KBOX_NCU_REPORT_WAIT_S to wait longer)"
                       if reloads else ""))
                return None
        if reloads:
            time.sleep(max(0.0, min(delay, deadline - time.monotonic())))
            delay = min(delay * 2, 2.0)
        try:
            st.ncu_report_reload_hook()
        except Exception as rexc:            # noqa: BLE001 — a failure, not a race
            report["error"] = (
                f"could not reload the task-store volume to see the "
                f"staged report: {type(rexc).__name__}: {rexc}")
            return None
        reloads += 1
    if reloads:
        report["adopt_reloads"] = reloads
        report["adopt_wait_s"] = round(time.monotonic() - t_start, 3)
    if len(raw) > _MAX_NCU_REPORT_BYTES:
        report["error"] = (
            f"volume-staged report exceeds {_MAX_NCU_REPORT_BYTES} bytes; "
            "refusing to load it into the server")
        return None
    got_sha = hashlib.sha256(raw).hexdigest()
    if len(raw) != want_n or got_sha != want_sha:
        report["error"] = (
            f"volume-staged report does not match its manifest "
            f"({len(raw)} bytes/{got_sha[:16]} vs {want_n}/"
            f"{str(want_sha)[:16]})")
        return None
    report["data_b64"] = base64.b64encode(raw).decode("ascii")
    report["encoding"] = "b64"
    report["encoded_bytes"] = len(report["data_b64"])
    return path


# The store's cap for one profile's report artifact: the base64 of the largest report (_MAX_NCU_REPORT_BYTES,
# 50 MiB, is 66.7 MiB) plus room for its metrics and metadata. Every other kind keeps the store's own 32 MiB.
_MAX_NCU_ARTIFACT_BYTES = 72 * 1024 * 1024


def _drop_oversized_inline(report: dict, why: str, fix: str, *, store_failed: bool = False) -> None:
    """A report that is not stored stays in the reply as base64. Up to the inline ceiling (24 MiB) that is what
    an inline report costs anyway; a larger volume report (up to 50 MiB, 67 MiB of text) would swell the reply
    of every item in a batch, so it leaves with the reason and what to do.

    Its size is the report file's, so compression never tips a report that fits: a zlib copy of an
    incompressible report is a little larger. The worker supplies file_bytes, so the payload bounds it: plain
    base64 is the file itself, and zlib grows nothing by more than 1/512.

    Left out by store_artifact false, it is omitted as the inline read omits one (size, limit, reason). Left out
    by a store that refused it, the store's failure is the reason, so it goes in error, after any error already
    there, and the serve says the report could not be read rather than that it was too big."""
    data = report.get("data_b64")
    if data is None:
        return
    if not isinstance(data, str):                         # worker-supplied: only base64 text is a report
        report.pop("data_b64")
        _add_error(report, "report data_b64 is not base64 text; dropped it")
        return
    decoded = len(data) * 3 // 4
    size = report.get("file_bytes")
    if isinstance(size, bool) or not isinstance(size, int) or size < 0:
        size = decoded
    slack = _MAX_NCU_INLINE_REPORT_BYTES // 512 if report.get("encoding") == "zlib+b64" else 0
    size = max(size, decoded - slack)
    if size <= _MAX_NCU_INLINE_REPORT_BYTES:
        return
    report.pop("data_b64")
    reason = (f"the report is {size / (1 << 20):.1f} MiB, over the {_MAX_NCU_INLINE_REPORT_BYTES >> 20} MiB a "
              f"reply carries inline, and {why}: {fix}")
    if store_failed:
        _add_error(report, reason)
    else:
        report["omitted"] = {"reason": reason, "bytes": size, "max_bytes": _MAX_NCU_INLINE_REPORT_BYTES}


def _add_error(report: dict, error: str) -> None:
    """Put ``error`` after any error already there: the first one says why the profile failed."""
    earlier = report.get("error")
    report["error"] = f"{earlier}; {error}" if earlier else error


def _refuse_report(report: dict, error: str) -> None:
    """A report this server will not read or store: the reason joins report.error, and the payload leaves the
    reply when it is over the inline ceiling, as an unstored report's does."""
    _add_error(report, error)
    _drop_oversized_inline(report, "it could not be stored", "profile again", store_failed=True)


def _store_profile_cubin_report(st, result: dict, *, owner: str,
                                submission_id: str,
                                store_artifact: bool,
                                want_sink: str = "inline") -> None:
    """Move a returned .ncu-rep out of the reply into the artifact store, in the
    ``{"ncu": {"report_b64": ...}}`` shape scripts/kbox_mcp_artifact.py exports."""
    report = result.get("report")
    if not isinstance(report, dict):
        return
    staged_path = None
    if report.get("sink") == "volume" and report.get("available"):
        # ``sink`` is worker-supplied: an unsolicited "volume" must not send
        # the server looking for a file.
        if want_sink != "volume":
            _refuse_report(report, "the worker reported a volume-staged report for a request that asked for "
                                   f"report_sink={want_sink!r}; refusing to read it")
            return
        staged_path = _adopt_volume_report(st, report)
    if not report.get("data_b64"):
        return
    if not store_artifact:
        _drop_oversized_inline(report, "store_artifact is false",
                               "profile with store_artifact true (the default) to keep it as an artifact, or "
                               "profile fewer sections or fewer launches")
        return
    encoding = report.get("encoding", "b64")
    # Worker-supplied: only the two encodings, and really base64.
    data_b64 = report.get("data_b64")
    if not isinstance(data_b64, str):
        _refuse_report(report, "report data_b64 is not base64 text; refusing to store it")
        return
    if encoding not in ("b64", "zlib+b64"):
        _refuse_report(report, f"report encoding {encoding!r} is not one of ['b64', 'zlib+b64']; "
                               "refusing to store it")
        return
    try:
        import base64 as _b64mod
        _b64mod.b64decode(data_b64, validate=True)
    except Exception as exc:                              # noqa: BLE001
        _refuse_report(report, f"report data_b64 is not valid base64: {exc}")
        return
    ncu_payload: dict = {
        "filename": report.get("filename") or "profile.ncu-rep",
        "bytes": report.get("file_bytes"),
        "encoding": encoding,
        "profile": report.get("profile"),
        "set": report.get("set"),
        "sections": report.get("sections"),
    }
    # A zlib report gets its own key, so an older exporter cannot write it to disk as a corrupt .ncu-rep.
    key = "report_b64" if encoding == "b64" else "report_zlib_b64"
    ncu_payload[key] = report["data_b64"]
    try:
        artifact = artifact_tools._write_artifact_json(st,
            owner=owner,
            kind="ncu_profile",
            label=f"profile_cubin:{submission_id}",
            payload={
                "submission_id": submission_id,
                "kernel_name": result.get("kernel_name"),
                "metrics": result.get("metrics"),
                "summary": result.get("summary"),
                "gpu": result.get("gpu"),
                "ncu": ncu_payload,
            },
            max_bytes=_MAX_NCU_ARTIFACT_BYTES,
        )
    except Exception as exc:                              # noqa: BLE001 — the inline copy stays, up to 24 MiB
        log.warning("profile_cubin: report artifact store raised: %s", exc)
        artifact = {"stored": False,
                    "error": f"{type(exc).__name__}: {exc}"}
    report["artifact"] = artifact
    if not artifact.get("stored"):
        _drop_oversized_inline(report, f"the artifact store did not take it ({artifact.get('error')})",
                               "profile fewer sections or fewer launches, or re-run once the store takes it",
                               store_failed=True)
    if artifact.get("stored"):
        report.pop("data_b64", None)
        # The tool first: an MCP-only agent has no repo script. ncu 2026.3
        # writes .ncu-repz, which Nsight refuses under the .ncu-rep name.
        aid = artifact["id"]
        suffix = find_report_suffix({"ncu": ncu_payload})
        report["export_hint"] = (
            f"artifact_read('{aid}') returns the stored JSON a page at a time "
            "(offset, max_bytes; up to "
            f"{artifact_tools._MAX_ARTIFACT_READ_BYTES >> 20} MiB a call) until eof. Join the "
            f"pages, then base64-decode payload.ncu.{key}"
            + (" and zlib-inflate the result" if key == "report_zlib_b64" else "")
            + f", then save it as {aid}{suffix} and open it in Nsight Compute.")
        if staged_path:
            # Only now: the artifact owns the bytes.
            try:
                with GATE.inside():
                    os.unlink(staged_path)
            except (OSError, VolumeBusy) as exc:          # noqa: BLE001
                report["volume_cleanup_error"] = (
                    f"{type(exc).__name__}: {exc}")
            else:
                # An unlink is local to this mount until a commit, and the
                # blob GC scanning this mount could never sweep it afterwards.
                if st.artifact_post_write_hook is not None:
                    try:
                        st.artifact_post_write_hook()
                    except Exception as exc:              # noqa: BLE001
                        report["volume_cleanup_error"] = (
                            f"reclaimed but not committed: "
                            f"{type(exc).__name__}: {exc}")


# An optional None is omitted: the validator checks cache_control and l2_start
# for explicit conflicting requests.
_PROFILE_ITEM_FIELDS = (
    "cubins", "func_names", "buffers", "args", "grid", "block", "smem",
    "metrics", "launch_count", "measure_clock", "replay_mode", "profile",
    "sections", "return_report", "report_compression", "report_sink",
)
_PROFILE_OPTIONAL_FIELDS = (
    "timeout_s", "setup", "clock_control", "cache_control", "l2_start",
    "report_max_bytes", "cooperative", "smem_carveout",
)


def _admit_profile(st, priority, wait_s) -> None:
    """The admission checks."""
    _refuse_if_unavailable(st)
    auth._submit_priority_var.set(validate._priority_arg(priority))
    _refuse_profile_for_standard_here()
    pending.admit(st, wait_s)


async def _execute_profile(st, payloads, *, gpu_type, gpu_task_timeout_s,
                           store_artifact, wait_s, single, tool_t0, warnings=None):
    """``warnings``: per item, what the item asked for that the profile does not do
    (profile_items.item_warnings), added to that item's result."""
    tool_name = "profile_cubin" if single else "profile_cubin_batch"
    # The caller's own lane, decided here, in the caller's request, as a run's is: no posture is
    # asked, so a trusted caller (resolve_posture) gets the warm class and everyone else the
    # single-use one, and the echo ({"posture": "trusted"}) is given to trusted callers only.
    posture, posture_meta = run_tools.resolve_posture(st, None)
    # its call in the line for a place, named only now that it is valid (gpu_queue.async_set_line_call)
    await gpu_queue.async_set_line_call(
        tool_name, payloads, gpu_type, cpu_pool=getattr(st, "cpu_pool", None))

    async def body(submission_id):
        envelope = await _dispatch_profile_cubin(
            st, payloads, gpu_type=gpu_type,
            gpu_task_timeout_s=gpu_task_timeout_s, tool=tool_name,
            submission_id=submission_id, posture=posture, posture_meta=posture_meta)
        results = envelope.get("results") or []
        if single:
            result = results[0] if results else {
                "ok": False, "error": "empty result from GPU backend: the profile "
                                      "came back with no result; retry, and check "
                                      "server_status if it repeats",
                "error_type": "RuntimeError"}
            for key in ("submission_id", "duration_s", "queue_wait_s", "agent"):
                result[key] = envelope[key]
            result.update(posture_meta)
            results = [result]
        for i, result in enumerate(results):
            # by position only when every item has its own result (a count mismatch matches none)
            if (isinstance(result, dict) and warnings and len(results) == len(payloads)
                    and i < len(warnings) and warnings[i]):
                had = result.get("warnings")
                result["warnings"] = (had if isinstance(had, list) else []) + list(warnings[i])
            if isinstance(result, dict):
                await asyncio.to_thread(
                    _store_profile_cubin_report, st, result,
                    owner=envelope["agent"],
                    submission_id=(envelope["submission_id"] if single else
                                   f"{envelope['submission_id']}#{i}"),
                    store_artifact=store_artifact,
                    want_sink=(payloads[i].get("report_sink", "inline")
                               if i < len(payloads) else "inline"))
        # from the tool's entry to the stored reports; NCU replays each kernel under its own
        # instrumentation, so the call has no GPU-active time
        run_tools._stamp_time_split(envelope, envelope.get("results") or [],
                                    total_s=time.monotonic() - tool_t0,
                                    queue_wait=envelope.get("queue_wait_s") or 0.0,
                                    kernel_time=False)
        usage_log.record_op(st, tool_name, envelope, envelope.get("results") or [],
                            gpu_type=gpu_type, posture=posture)
        if single:
            run_tools.copy_time_split(envelope, results[0])
        return results[0] if single else envelope

    return await pending.run_blocking(
        st, tool_name, body, wait_s=wait_s, n_items=len(payloads),
        gpu_type=gpu_type)


def _prepare_profile_items(st, raw_items: list[dict], gpu_type: "str | None",
                           *, tool: str, labels: tuple[str, ...]) -> list[dict]:
    payloads = [
        _validate_profile_cubin_item(st, it, label=lbl)
        for it, lbl in zip(raw_items, labels, strict=True)
    ]
    ephemeral_stores.check(st, tool, payloads)
    for pl, lbl in zip(payloads, labels, strict=True):
        validate._refuse_page_side_without_l2_sides(pl, lbl, gpu_type)
    return payloads


@tool(name="profile_cubin", structured_output=True)
async def profile_cubin_tool(st,
                             cubins: Annotated[list[str | dict], Field(
                                 description="Exactly ONE cubin: base64, or a "
                                             "staged ref {file, sha256} or "
                                             "{data_z64, sha256}. For several "
                                             "kernels use profile_cubin_batch.")],
                             func_names: Annotated[list[str], Field(
                                 description="Exactly ONE kernel symbol, as named in "
                                             "the cubin.")],
                             buffers: Annotated[list[dict] | None, Field(
                                 description="Device buffers [{name, dwords, seed?, "
                                             "place?, measured_on?}] (at most 32; dwords "
                                             "is the size in 4-byte words), zero-filled "
                                             "unless seeded.")] = None,
                             args: Annotated[list | None, Field(
                                 description="Kernel arguments in order: a buffer "
                                             "name, an int (int32), a float (float32), "
                                             "{scalar: dtype, value}, or a byte "
                                             "image: {bytes: b64} gaps and {ptr: "
                                             "buffer, offset} addresses, or a "
                                             "{tma_desc: {...}} tensor map. A bool "
                                             "is refused.")] = None,
                             grid: Annotated[int | list[int], Field(
                                 description="Grid dims: an int or 1-3 positive "
                                             "ints (default 1).")] = 1,
                             block: Annotated[int | list[int], Field(
                                 description="Block dims: an int or 1-3 positive "
                                             "ints (product <= 1024; default "
                                             "256).")] = 256,
                             smem: Annotated[int, Field(
                                 description="Dynamic shared memory in bytes, "
                                             "0..233472 (228 KiB).")] = 0,
                             metrics: Annotated[list[str] | None, Field(
                                 description="Raw ncu metric names (<= 64); default: a "
                                             "SpeedOfLight set plus sm__cycles_active "
                                             "min/avg/max and DRAM bytes.")] = None,
                             launch_count: Annotated[int, Field(
                                 description="How many launches ncu profiles, "
                                             "1..1024 (default 1).")] = 1,
                             timeout_s: Annotated[float | None, Field(
                                 description="Worker timeout in seconds covering "
                                             "every replay pass, 1..300 (default "
                                             "60 s; 180 s for a section set or "
                                             "sections).")] = None,
                             setup: Annotated[list[dict] | None, Field(
                                 description="UNprofiled launches of OTHER kernels of "
                                             "the cubin, run first in order: "
                                             "[{func, grid, block, smem, args}], "
                                             "at most 8. func must not be the "
                                             "profiled kernel (ncu matches "
                                             "launches by name).")] = None,
                             clock_control: Annotated[str | None, Field(
                                 description="'base' (default: ncu pins the SM base "
                                             "clock; where the host refuses the lock, "
                                             "an unnamed default runs at 'none' and "
                                             "summary_header says so), 'boost' (pins "
                                             "boost; an older ncu refuses it) or "
                                             "'none' (clocks float, as in an "
                                             "unprofiled run).")] = None,
                             gpu_type: Annotated[str | None, _PROFILE_GPU_TYPE] = None,
                             gpu_task_timeout_s: Annotated[float | None, _PROFILE_GPU_TASK_TIMEOUT] = None,
                             # Keyword-only, so a positional caller's gpu_type never lands on them.
                             *,
                             measure_clock: Annotated[bool, Field(
                                 description="Also collect the counters "
                                             "report.clock.ghz is derived from "
                                             "(default true; false = the old "
                                             "collection).")] = True,
                             profile: Annotated[str, Field(
                                 description="'metrics' (default) or an ncu section "
                                             "set: sol, kbox, basic, detailed, full, "
                                             "full_no_pm (full without the PM "
                                             "sampling timelines, which make a long "
                                             "kernel's report large), roofline.")] = "metrics",
                             sections: Annotated[list[str] | None, Field(
                                 description="Extra ncu section names (at most 64, "
                                             "e.g. 'SpeedOfLight'), merged onto "
                                             "the profile's.")] = None,
                             return_report: Annotated[bool, Field(
                                 description="Keep the raw .ncu-rep (stored as an "
                                             "artifact unless store_artifact is "
                                             "false).")] = False,
                             report_max_bytes: Annotated[int | None, Field(
                                 description="Largest .ncu-rep to return (default 16 "
                                             "MiB; at most 50 MiB on the volume "
                                             "sink, 24 MiB inline).")] = None,
                             report_compression: Annotated[str, Field(
                                 description="'none' (default) or 'zlib' for an inline "
                                             "report.")] = "none",
                             report_sink: Annotated[str, Field(
                                 description="'inline' (default) or 'volume' (Modal: "
                                             "the only way a report over ~1.5 MB "
                                             "survives).")] = "inline",
                             store_artifact: Annotated[bool, _STORE_ARTIFACT] = True,
                             priority: Annotated[str | None, run_tools._PRIORITY] = None,
                             cache_control: Annotated[str | None, Field(
                                 description="'all' (default: caches flushed and "
                                             "invalidated before every replay pass) or "
                                             "'none' (each pass starts from the "
                                             "previous pass's cache state).")] = None,
                             l2_start: Annotated[str | None, Field(
                                 description="cache_control as the L2 start state: "
                                             "'invalidated' (= all) or 'none'; "
                                             "kbox_help('l2_start').")] = None,
                             replay_mode: Annotated[str, Field(
                                 description="'kernel', the only ncu replay mode this "
                                             "runner supports.")] = "kernel",
                             cooperative: Annotated[bool | None, Field(
                                 description="true launches the profiled kernel "
                                             "cooperatively, as grid.sync() needs; the "
                                             "grid must be co-resident.")] = None,
                             smem_carveout: Annotated[StrictInt | StrictStr | None, Field(
                                 description="the preferred shared-memory carveout on every "
                                             "launch: 0..100 (% of the maximum shared memory) "
                                             "or 'max_l1', 'max_shared', 'default'; echoed in "
                                             "report.smem_carveout.")] = None,
                             wait_s: Annotated[float | None, run_tools._WAIT_S] = None
                             ) -> dict[str, object]:
    """Nsight-Compute-profile ONE pre-built cubin (b64) on a chosen
    gpu_type; any tier, not on every deployment (capabilities.profile_cubin;
    its profile_unavailable says why). Without it: run_cubin's
    benchmark, KernelScope's ktime and sass_trace, or (unless
    profile_unavailable is set) its profile tool. A compact SpeedOfLight
    metric set by default or raw ncu metric names via 'metrics'. Returns the raw
    metrics (null where NCU gave none, named in
    absent_metrics), the friendly summary and a
    summary_header stating the frame: SM clock (clock_control 'base'
    default; measure_clock, default true, measures its GHz), cache_control
    ('all' default: flushed before every replay pass; 'none') and
    replay_mode ('kernel'). Slow (NCU replay): it may answer {pending:
    true, submission_id}; batch_result collects it. kbox_help('profile_cubin'): sets, setup launches, raw reports, what NCU
    cannot see."""
    tool_t0 = time.monotonic()          # the call's total_s starts here
    _admit_profile(st, priority, wait_s)
    gpu_type = validate._coerce_open_gpu_type(gpu_type)
    values = locals()
    item = {key: values[key] for key in _PROFILE_ITEM_FIELDS}
    item.update((key, values[key]) for key in _PROFILE_OPTIONAL_FIELDS
                if values[key] is not None)
    payloads = await run_tools._offload_if_large(
        st, cpu_pool.approx_payload_bytes(item),
        _prepare_profile_items, st, [item], gpu_type,
        tool="profile_cubin", labels=("profile_cubin",))

    return await _execute_profile(
        st, payloads, gpu_type=gpu_type,
        gpu_task_timeout_s=gpu_task_timeout_s, store_artifact=store_artifact,
        wait_s=wait_s, single=True, tool_t0=tool_t0)


@tool(name="profile_cubin_batch", structured_output=True)
async def profile_cubin_batch_tool(st,
                                   items: Annotated[list[dict], Field(
                                       description="profile_cubin-shaped items (1..8), "
                                                   "profiled one after another in one "
                                                   "dispatch; one invalid item "
                                                   "rejects the whole batch.")],
                                   gpu_type: Annotated[str | None, _PROFILE_GPU_TYPE] = None,
                                   gpu_task_timeout_s: Annotated[float | None, _PROFILE_GPU_TASK_TIMEOUT] = None,
                                   *,                # see profile_cubin_tool
                                   store_artifact: Annotated[bool, _STORE_ARTIFACT] = True,
                                   priority: Annotated[str | None, run_tools._PRIORITY] = None,
                                   wait_s: Annotated[float | None, run_tools._WAIT_S] = None
                                   ) -> dict[str, object]:
    """Batch form of profile_cubin (Nsight Compute); any tier, not on every
    deployment (capabilities.profile_cubin_batch; kbox_help('profile_cubin')):
    N profile_cubin-shaped items
    (cubins/func_names/buffers/args/grid/block/smem/metrics/launch_count/timeout_s/setup/clock_control/measure_clock/cache_control/l2_start/replay_mode)
    in ONE GPU dispatch (serial on one worker; at most 8 items, because
    NCU replay is slow). Whole-batch reject on any
    invalid item; a per-item NCU failure returns that item's error result
    without aborting the rest. Ordered per-item results, same shape as
    profile_cubin's. An item's return_report=True stores THAT item's raw
    .ncu-rep as its own artifact (store_artifact=False keeps it inline
    instead). See kbox_help('profile_cubin'). A long run may answer
    {pending: true, submission_id} (wait_s); batch_result collects it."""
    tool_t0 = time.monotonic()          # the call's total_s starts here
    _admit_profile(st, priority, wait_s)
    if not isinstance(items, list) or not items:
        raise ValueError("items must be a non-empty list of profile_cubin-"
                         "shaped dicts; for one kernel call profile_cubin")
    if len(items) > _MAX_PROFILE_CUBIN_ITEMS:
        raise ValueError(
            f"items too long: {len(items)} > {_MAX_PROFILE_CUBIN_ITEMS} "
            "(NCU replay is slow, so one batch profiles at most "
            f"{_MAX_PROFILE_CUBIN_ITEMS} kernels); split it into several "
            "calls")
    gpu_type = validate._coerce_open_gpu_type(gpu_type)
    size_est = (cpu_pool.INLINE_THRESHOLD_BYTES
                if len(items) >= 3
                else cpu_pool.approx_payload_bytes(items))
    labels = tuple(f"items[{i}]" for i in range(len(items)))
    payloads = await run_tools._offload_if_large(
        st, size_est, _prepare_profile_items, st, items, gpu_type,
        tool="profile_cubin_batch", labels=labels)

    return await _execute_profile(
        st, payloads, gpu_type=gpu_type,
        gpu_task_timeout_s=gpu_task_timeout_s, store_artifact=store_artifact,
        wait_s=wait_s, single=False, tool_t0=tool_t0,
        warnings=[profile_items.item_warnings(it) for it in items])
