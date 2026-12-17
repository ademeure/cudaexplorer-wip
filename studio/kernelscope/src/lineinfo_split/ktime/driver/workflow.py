"""The kernelbox workflow batches that build the shards, and the scheduler baseline."""
from __future__ import annotations

import concurrent.futures
import contextlib
import contextvars
import json
import os
import re
import subprocess
import sys
import time
from typing import Dict, List, Optional

from rsi_core.sched_records import dependency_rows

from ... import operation_budget as budget_clock, stages
from .. import membound as membound_mod
from .. import plan as plan_mod
from .. import pristine as pristine_mod
from ..model import rows_list, KtimeError
from .cubin_io import syscall_offsets


def _without_operator_lines(stderr: str) -> str:
    """The batch process's stderr minus ``sass_sched:`` operator lines, which go to the
    operator stream. Steps run inside kernelbox recordings, so these came from no step and
    must never reach an agent's refusal."""
    keep, ops = [], []
    for line in stderr.splitlines(keepends=True):
        (ops if line.startswith("sass_sched: ") else keep).append(line)
    if ops:
        err = sys.stderr
        stream = getattr(err, "operator_stream", None) or err
        try:
            stream.write("".join(l if l.endswith("\n") else l + "\n" for l in ops))
            stream.flush()
        except (OSError, ValueError):  # a closed stream: the lines are only a log
            pass
    return "".join(keep)


# Stage budget per shard batch: base plus per-row seconds, capped. The exact floor audit grows
# with the function (the Llama-3.2-1B megakernel's 8,442-row lifetime shard took over 30
# minutes). KTIME_STAGE_BUDGET_S sets it outright, up to a week (past it a wait overflows).
STAGE_BUDGET_BASE_S = 1800
STAGE_BUDGET_PER_ROW_S = 0.6
STAGE_BUDGET_MAX_S = 4 * 3600
STAGE_BUDGET_KNOB_MAX_S = 7 * 24 * 3600


def _stage_knob():
    """``(seconds, the value as set)`` of KTIME_STAGE_BUDGET_S, or None when it is unset; any value
    but a positive number of seconds up to a week refuses."""
    raw = os.environ.get("KTIME_STAGE_BUDGET_S")
    if not raw:
        return None
    try:
        secs = float(raw)
    except ValueError:
        secs = 0.0
    if not (0 < secs <= STAGE_BUDGET_KNOB_MAX_S):
        raise KtimeError("ktime_selection",
                         f"KTIME_STAGE_BUDGET_S={raw!r} is not a number of seconds between 0 "
                         f"and {STAGE_BUDGET_KNOB_MAX_S} (a week); unset it for the default "
                         f"(it scales with the function's rows)")
    return secs, raw


def _stage_budget(rows: int, shards: int = 1):
    """``(seconds, why)`` of one batch building ``shards`` shards of a ``rows``-row function."""
    shards = max(1, int(shards or 1))
    each = f"{shards} shards of " if shards > 1 else ""
    knob = _stage_knob()
    if knob is not None:
        return knob[0], (f"KTIME_STAGE_BUDGET_S={knob[1]}, for {each}a {rows or 0}-row function")
    secs = min(STAGE_BUDGET_MAX_S,
               max(STAGE_BUDGET_BASE_S, STAGE_BUDGET_PER_ROW_S * (rows or 0) * shards))
    return secs, (f"{each}a {rows or 0}-row function: max({STAGE_BUDGET_BASE_S}, "
                  f"{STAGE_BUDGET_PER_ROW_S:g} s per row per shard), at most "
                  f"{STAGE_BUDGET_MAX_S}; KTIME_STAGE_BUDGET_S sets it")


# THE BUILD BUDGET: the seconds ktime's host-side build may take, counted from the start of its
# planning through every shard batch and every rebuild a retry starts (THE LATE WAIT off, repair, degrade,
# force). Each shard batch starts only with budget left and is stopped when the budget runs out, and the
# refusal names the step it stopped in; a retry stops before it plans once the budget is spent
# (check_build_budget), and a stop in the duration shard leaves the measured shards standing, with the
# overhead modelled, as any failure of that shard does. The stage budget above bounds one batch; this bounds the batches of a
# whole build, so a build whose batches cannot finish says so in minutes, not hours. Planning counts against
# the budget but is not stopped by it: it ends under the request's deadline as before, and the next batch
# then starts only with budget left. A person who gives a slow build more time with KTIME_STAGE_BUDGET_S gives
# it to the whole build too.
# Measured on the host's CPU (2026-12-06, the box shared with other jobs) on the maintainer's 7,649-row Llama-3.2-1B
# megakernel: the lifetime capture built in 71 s, each direct build of its jump-table twin took 57-144 s, and
# its direct build without jump tables had not finished shard 0 after 510 s on main, about 160 s of which
# the reported case's first row removes and about 270 s of which is the scheduler's vouch. So 0.1 s per row (765 s
# here) lets that build finish, with room, and stops a build that runs past twice its measured time.
BUILD_BUDGET_BASE_S = 120
BUILD_BUDGET_PER_ROW_S = 0.1
# A batch's progress line says which step it is in and for how long, this often.
BUILD_HEARTBEAT_S = 15.0
_STEP_WORDS = {"dump": "reading its SASS", "edit": "inserting ktime's rows",
               "apply-project": "the scheduler of record's fill and proof"}


class _BuildClock:
    """When the outermost build started, and the most rows any of its batches has named (a hang capture's
    batch names its function's rows like any other, and one that names none never lowers the budget)."""

    def __init__(self):
        self.t0, self.rows = time.monotonic(), 0

    def spent(self) -> float:
        return time.monotonic() - self.t0


_BUILD: contextvars.ContextVar = contextvars.ContextVar("ktime_build_clock", default=None)


@contextlib.contextmanager
def build_clock():
    """Start the build budget's clock for the outermost build (builder._schedules). A nested build runs on
    the outer one's clock, so the dual copy's single-copy fallback and every retry share one budget."""
    if _BUILD.get() is not None:
        yield
        return
    token = _BUILD.set(_BuildClock())
    try:
        yield
    finally:
        _BUILD.reset(token)


def build_budget(rows: int):
    """``(seconds, why)``: THE BUILD BUDGET of a ``rows``-row function, raised to KTIME_STAGE_BUDGET_S
    when that is set and larger."""
    secs = max(BUILD_BUDGET_BASE_S, BUILD_BUDGET_PER_ROW_S * (rows or 0))
    knob = _stage_knob()
    if knob is not None and knob[0] > secs:
        return knob[0], f"KTIME_STAGE_BUDGET_S={knob[1]}"
    return secs, (f"max({BUILD_BUDGET_BASE_S:g} s, {BUILD_BUDGET_PER_ROW_S:g} s per row) for a "
                  f"{rows or 0}-row function; KTIME_STAGE_BUDGET_S raises it")


class BuildBudgetSpent(budget_clock.ToolTimeout):
    """THE BUILD BUDGET ran out. A tool timeout, so the build memo keeps nothing and the serve names the
    phase. A repair or degrade round it stops says the first build's refusal with this stop in its words
    (builder._repair_stopped, _with_rebuild_error); THE LATE WAIT's rebuild says the stop, quoting the first
    refusal (``after``); anywhere else the stop is said as itself."""

    @classmethod
    def after(cls, spent: "BuildBudgetSpent", first: KtimeError) -> "BuildBudgetSpent":
        """``spent`` in a rebuild that ``first`` (a scheduler's refusal) started: its words quote the
        refusal's first sentence, and it carries the refusal's detail and step result."""
        said = str(first).split(". ")[0][:300]
        stop = cls(f"{spent}. It was building again because the scheduler of record refused the build "
                   f"with THE LATE WAIT on: {said}")
        stop.detail = dict(first.detail, first_refusal_code=first.code)
        if hasattr(first, "step_result"):
            stop.step_result = first.step_result
        return stop


class _BatchWatch:
    """The poll a running batch asks every 50 ms (budget_clock.run, the resident pool): the caller's
    cancel, and every BUILD_HEARTBEAT_S a progress line naming the step the batch says it is in
    (``progress_path``, which kerneltools' batch writes as it starts each step) and how long it has
    run, with what the build has used of ``budget`` (THE BUILD BUDGET's ``(seconds, why)``, or None)."""

    def __init__(self, cancel, progress_path: str, budget):
        self.cancel, self.path, self.budget = cancel, progress_path, budget
        self.beat = time.monotonic() + BUILD_HEARTBEAT_S

    def step(self) -> str:
        """The batch's step in words with its seconds so far (since the batch wrote the file), or
        "the batch's start"."""
        try:
            with open(self.path) as handle:
                what = handle.read().strip()
            began = os.stat(self.path).st_mtime
        except OSError:
            what = ""
        if not what:
            return "the batch's start"
        gloss = _STEP_WORDS.get(what.rsplit(" ", 1)[-1])
        return f"{what}{f' ({gloss})' if gloss else ''}, {max(0.0, time.time() - began):.0f} s in"

    def __call__(self) -> bool:
        now = time.monotonic()
        if now >= self.beat:
            self.beat = now + BUILD_HEARTBEAT_S
            words = self.step()
            if self.budget is not None:
                words += (f"; the build has used {_BUILD.get().spent():.0f} s of its "
                          f"{self.budget[0]:g} s budget")
            stages.progress_update(words)
        return bool(self.cancel is not None and self.cancel())

    def spent(self) -> BuildBudgetSpent:
        return _stopped(self.step(), self.budget)


def _stopped(where: str, budget) -> BuildBudgetSpent:
    secs, why = budget
    return BuildBudgetSpent(
        f"ktime stopped its build after {_BUILD.get().spent():.0f} s, at {where}: THE BUILD BUDGET is "
        f"{secs:g} s ({why}). Nothing ran on a GPU. A lighter capture builds faster: quick, fewer points, "
        f"or capture_mode \"lifetime\"")


def check_build_budget() -> None:
    """Inside a build's clock, refuse to start another build attempt once THE BUILD BUDGET is spent, so a
    retry (repair, force, THE LATE WAIT off, a degrade round, the dual copy's fallback) stops before it
    plans rather than at its first batch."""
    left = _build_left(0)
    if left is not None and left[1] <= 0:
        raise _stopped("the start of a rebuild, before its planning", left[0])


def _build_left(rows: int):
    """``((seconds, why), seconds left)`` of the build budget, or None outside a build's clock. The
    budget is the one of the most rows any batch of this build has named."""
    clock = _BUILD.get()
    if clock is None:
        return None
    clock.rows = max(clock.rows, int(rows or 0))
    budget = build_budget(clock.rows)
    return budget, budget[0] - clock.spent()


class ShardBuildCancelled(RuntimeError):
    """A sibling shard refused, so this build stopped; no refusal of its own."""


@stages.span("workflow_batch")
def workflow_batch(steps, root: str, plan_path: str, timeout: Optional[float] = None,
              rows: int = 0, shards: int = 1, cancel=None,
              meter: Optional[dict] = None) -> List[str]:
    """Run kernelbox workflow steps in one process; -> each step's stdout.

    ``sass_workflow batch`` dispatches each step exactly as the CLI does; only the per-process
    costs (schema, assembler server, scheduler engine, dump replay) are shared. ``meter`` gets
    ``peak``: the batch's measured process-tree peak in bytes, or None. Inside a build's clock
    (``build_clock``) the batch also ends when THE BUILD BUDGET does, and its progress line names
    the step it is in every BUILD_HEARTBEAT_S."""
    if timeout is None:
        timeout, why = _stage_budget(rows, shards)
    else:
        why = f"{timeout:g}s, set by the caller"
    # kerneltools' batch takes only an absolute path for it; the batch runs in ``root``, this in its own cwd
    progress = os.path.abspath(plan_path) + ".step"
    with contextlib.suppress(OSError):
        os.unlink(progress)                 # an earlier batch's step is not this one's
    left = _build_left(rows)
    watch = _BatchWatch(cancel, progress, left[0] if left else None)
    by_budget = left is not None and left[1] <= timeout
    if by_budget:
        if left[1] <= 0:
            raise watch.spent()
        timeout = left[1]
    try:
        return _run_batch(steps, root, plan_path, progress, timeout, why, watch, meter)
    except budget_clock.BudgetExpired:
        raise
    except budget_clock.ToolTimeout as exc:
        if by_budget:
            raise watch.spent() from exc
        raise


def _run_batch(steps, root: str, plan_path: str, progress: str, timeout: float, why: str, cancel,
               meter: Optional[dict]) -> List[str]:
    plan = {"format": "kbox-sass-workflow-batch-v1", "progress": progress,
            "steps": [{"what": what, "args": list(args)} for what, args in steps]}
    # whether its steps may fork (fair forks), for the batch process too, which reads only the plan
    from rsi_core import speculate, serve_mode
    plan.update(speculate.carrier())
    local = serve_mode.local_memo_owner()
    if local is not None:
        plan["local_memo"] = {"directory": local[0], "max_bytes": local[1]}
    with open(plan_path, "w") as handle:
        json.dump(plan, handle, indent=1)
    # A resident worker answers None on any doubt before the plan is sent; after that a
    # failure is never repeated in a process, since the plan's side effects may exist.
    if cancel is not None and cancel():
        raise ShardBuildCancelled(plan_path)
    began = time.monotonic()
    report = _resident_batch(plan, root, timeout, why, cancel)
    if report is not None:
        stages.note(resident_batches=1)
        rc, run_out, run_err = int(report.get("returncode") or 0), "", ""
    else:
        stages.note(process_batches=1)
        # the batch's budget, less what the resident pool spent before it declined
        timeout -= time.monotonic() - began
        if timeout <= 0:
            raise budget_clock.ToolTimeout(f"ktime tool exceeded its stage budget ({why}) while a "
                                           f"resident worker declined the batch")
        report_path = plan_path + ".report.json"
        # A failing step exits non-zero; read the report first so the refusal names it. -P keeps
        # the build's directory, which an op can write, off the batch's sys.path.
        try:
            proc = budget_clock.run([sys.executable, "-P", "-m", "kerneltools.sass_workflow",
                                     "batch", plan_path, "--report", report_path], cwd=root,
                                    capture_output=True, text=True, timeout=timeout, cancel=cancel)
        except budget_clock.BudgetExpired:
            raise
        except (budget_clock.ToolTimeout, subprocess.TimeoutExpired) as exc:
            raise budget_clock.ToolTimeout(f"ktime tool exceeded its {timeout:g}s stage budget "
                                           f"({why}) (kernelbox batch process)") from exc
        if cancel is not None and cancel():
            raise ShardBuildCancelled(plan_path)    # its group was killed
        rc, run_out = proc.returncode, proc.stdout or ""
        run_err = _without_operator_lines(proc.stderr or "")
        try:
            with open(report_path) as handle:
                report = json.load(handle)
        except (OSError, ValueError) as exc:
            if rc < 0:
                raise _killed(rc, cancel, plan_path) from exc
            from ..refusal_text import tool_failure
            raise budget_clock.transient(KtimeError(
                "ktime_sched_verify", tool_failure(f"kernelbox batch (no report: {exc}; exit {rc})",
                                                  run_out, run_err)))
    if meter is not None:
        meter["peak"] = report.get("peak_tree_rss_bytes")
    out: List[str] = []
    for result in report.get("steps", []):
        code = result.get("returncode")
        if code:
            # A step's own exit code is its refusal, kept with its detail for D7's degrade even
            # when a signal then ended the batch; the memo keeps nothing from a killed batch.
            own = isinstance(code, int) and code > 0
            signalled = code if isinstance(code, int) and code < 0 else rc
            if not own and signalled < 0:
                raise _killed(signalled, cancel, plan_path)
            err = KtimeError("ktime_sched_verify", *_step_refusal(result))
            err.step_result = result
            if rc < 0:
                budget_clock.transient(err)
            raise err
        out.append(result.get("stdout") or "")
    if rc < 0:
        raise _killed(rc, cancel, plan_path)
    if len(out) != len(steps) or rc:
        from ..refusal_text import tool_failure
        raise budget_clock.transient(KtimeError(
            "ktime_sched_verify", tool_failure(f"kernelbox batch ran {len(out)} of {len(steps)} "
                                               f"step(s) and exited {rc}; it", run_out, run_err)))
    return out


def _killed(rc: int, cancel=None, plan_path: str = ""):
    """A batch or step that a signal ended (exit ``rc`` < 0): the caller's cancel when it asked for
    one, else the box's failure, never a verdict on the kernel, and what it printed last says
    nothing about why it ended."""
    if cancel is not None and cancel():
        return ShardBuildCancelled(plan_path)    # its group was killed
    return budget_clock.ToolFailure(
        f"the kernelbox batch was killed by signal {-rc} (exit {rc}), most often at the job's memory "
        "cap, so it says nothing about the kernel. Build again with more memory, or with fewer "
        "shards at once (max_shards, quick).")


def _step_refusal(result: dict):
    """``(message, detail)`` of a failed batch step, with what the pristine waiver did
    (``waiver_state``: armed by the step's args, its first kept pair's verdict)."""
    from ..refusal_text import refusal_workspace, step_refusal, waiver_state, workspace_rows
    fact = result.get("sched_refusal")
    fact = fact if isinstance(fact, dict) else None
    stderr = result.get("stderr") or ""
    path = refusal_workspace(stderr, fact)
    rows = workspace_rows(path) if path else None
    message, detail = step_refusal(str(result.get("what")), result.get("stdout") or "", stderr,
                                   fact, rows, waiver=waiver_state(result.get("args"), fact),
                                   landings=result.get("landings_refusal") or ())
    declined = force_declined(result.get("stdout") or "")
    if declined:
        detail["force_declined"] = declined     # only a forced build's apply-project prints it
    return message, detail


def _resident_batch(plan: dict, root: str, timeout: float, why: str = "", cancel=None):
    """The batch report from a resident kernelbox worker, or None."""
    try:
        from kerneltools import workflow_pool
    except ImportError:
        return None
    # A scheduler-dependent batch cannot use a worker without its bundle. Use the
    # existing process fallback before paying for the resident pool's identity scan.
    if any("--sched-mode" in (step.get("args") or ()) for step in plan.get("steps", ())):
        from kerneltools.sassedit import sched_unavailable_reason
        if sched_unavailable_reason(deep=False) is not None:
            return None
    try:
        report = workflow_pool.run_batch(plan, root=root, timeout=budget_clock.left(timeout),
                                         **({"cancel": cancel} if cancel is not None else {}))
        budget_clock.left()  # a late success is still late
        return report
    except getattr(workflow_pool, "WorkerCancelled", ()) as exc:
        raise ShardBuildCancelled(str(exc)) from exc
    except workflow_pool.WorkerTimeout as exc:
        budget_clock.left()  # the total budget names itself first
        raise budget_clock.ToolTimeout(f"ktime tool exceeded its {timeout:g}s stage "
                                       f"budget{' (' + why + ')' if why else ''} (resident "
                                       f"kernelbox worker)") from exc
    except workflow_pool.WorkerError as exc:
        # The worker took the plan, so its dump/apply may exist: never repeat it in a process. A
        # scheduler's refusal comes back inside a report, so a worker that sent none (most often
        # one killed at its memory cap) failed itself and says nothing about the kernel.
        raise budget_clock.ToolFailure(
            f"the kernelbox batch on a resident worker failed: {exc}. That says nothing about the "
            f"kernel; run the build again (KBOX_WORKFLOW_POOL=0 builds in processes)") from exc


def _cpu_count() -> int:
    """CPUs under the container's quota and affinity, not the host's ``os.cpu_count()``."""
    from rsi_core import proc as _rproc
    return _rproc.effective_cpu_count()


def _explicit_jobs(raw: Optional[str]) -> int:
    """An explicit job count from an environment value, or 0; never capped by memory. Callers
    read the variable by its literal name: the env registry scan sees only literal reads."""
    try:
        return int(raw or 0)
    except ValueError:
        return 0


def _default_build_jobs(cpu: int) -> int:
    # A shard tree costs ~7 GiB on a megakernel and one core; a build is ~3-6 s of CPU, so
    # wall time is the number of rounds. The floor of 4 never outnumbers the CPUs of a smaller
    # quota, where more builds than CPUs buy no speed and multiply memory.
    return min(max(4, min(8, cpu // 3)), max(1, cpu))


def _default_plan_jobs(cpu: int) -> int:
    return min(max(2, min(8, cpu // 3)), max(1, cpu))


def build_jobs(shards: int, rows: int = 0) -> int:
    """Maximum simultaneous builds, including duration. An explicit ``KTIME_BUILD_JOBS`` is
    not capped; the default is capped by memory for a ``rows``-row function (membound.py)."""
    want = _explicit_jobs(os.environ.get("KTIME_BUILD_JOBS"))
    if want > 0:
        return min(want, max(1, shards))
    jobs = max(1, min(shards, _default_build_jobs(_cpu_count())))
    cap = membound_mod.jobs_cap(rows) if rows else None
    return jobs if cap is None else max(1, min(jobs, cap))


def cpu_demand(*, check: bool = False) -> int:
    """The most processes one ktime op keeps busy at once, whatever its kernel: its parallel planning
    trials (``forks._plan_jobs``) and, unless it is a check, which builds nothing, its shard builds
    (``build_jobs``), with an explicit ``KTIME_PLAN_JOBS`` or ``KTIME_BUILD_JOBS`` as set. A shared
    serve counts it at its fork gate (serve/fair_forks.py), so it is the most either can be, never a
    guess at fewer."""
    cpu = _cpu_count()
    plan = _explicit_jobs(os.environ.get("KTIME_PLAN_JOBS"))
    plan = plan if plan > 0 else _default_plan_jobs(cpu)
    if check:
        return max(1, plan)
    build = _explicit_jobs(os.environ.get("KTIME_BUILD_JOBS"))
    return max(1, plan, build if build > 0 else _default_build_jobs(cpu))


# A plan has about one measured shard per this many rows at most (a shard holds ~20 points; on
# sm_120a tma_ring's 504 rows plan 8 shards, softmax's 235 rows 3, transpose's 56 rows 1).
ROWS_PER_SHARD = 64


def prewarm_workers(arch: str, root: str, shards: int, rows: int = 0, *, detached=False) -> None:
    """Start the resident workers a build of at most ``shards`` shard batches of a ``rows``-row
    function can run on, while the planner runs: a cold worker loads for seconds before its first
    batch, and planning takes seconds too. The plan is not made yet, so the rows size it: one
    measured shard per ``ROWS_PER_SHARD`` rows and the duration shard (``shards`` only caps it),
    under ``build_jobs`` (its memory bound too); a batch beyond them waits for a busy live worker
    (kerneltools.workflow_pool.run_batch). The pool starts missing workers in detached processes.
    A UI hint can also detach the pool lookup to keep it off the page request.
    ``KSCOPE_POOL_PREWARM=0`` or ``KERNELSCOPE_NO_PREWARM=1`` skips it."""
    from rsi_core import serve_mode
    if serve_mode.local_memo_owner() is not None:
        return  # the owning lane supplies resident workers; a detached helper cannot own them
    if (os.environ.get("KERNELSCOPE_NO_PREWARM") or os.environ.get(
            "KSCOPE_POOL_PREWARM", "1").strip().lower() in ("0", "off", "no", "false")):
        return
    if rows:
        shards = min(shards, -(-rows // ROWS_PER_SHARD) + 1)
    try:
        count = build_jobs(shards, rows)
        if not detached:
            # Reuse the build process's warm toolchain lookup. No helper thread may
            # hold a lock when planning forks.
            from kerneltools import workflow_pool
            workflow_pool.prewarm(root=root, arch=arch, count=count)
            return
        subprocess.Popen([sys.executable, "-m", "kerneltools.workflow_pool", "prewarm",
                          "--root", root, "--arch", arch, "--count", str(count)],
                         cwd=root, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                         stderr=subprocess.DEVNULL, start_new_session=True, close_fds=True)
    except (ImportError, OSError):
        pass  # the build spawns its own


@stages.span("shard_build")
def build_pending(pending: List[dict], root: str, rows: int = 0) -> Optional[str]:
    """Build all variants under one process cap, isolating duration failures.

    Under an attempt scope (memo.py) each shard builds alone and is kept the moment it ends,
    so a deadline after shard 1 of 2 keeps shard 1. When the row model holds builds back to
    more than one round, the first round runs at the model's count, metered, and its largest
    peak sizes the rest (never below the model); -> that sizing's warning ("" when every build
    fits), or None when the model sized them."""
    from .. import memo as memo_mod
    todo = [job for job in pending if not memo_mod.reuse_shard(job)]
    kept = len(pending) - len(todo)
    measured = [job for job in todo if not job["duration"]]
    jobs, want = build_jobs(len(todo), rows), build_jobs(len(todo))
    # The model's estimate is far above a big function's measured tree (33 GiB at 62k rows
    # against 2-4 GiB): when it leaves builds for a later round, the first round (at its own
    # count) measures them; a peak that raises nothing costs the rest one batch start at the
    # round boundary (an explicit KTIME_BUILD_JOBS is never capped).
    first = measured[:jobs] if jobs < want and len(measured) > jobs else []
    measured = measured[len(first):]
    per_shard = memo_mod.attempt_active()
    built = [kept]
    # A measured shard's refusal stops every sibling (the Llama duration shard once built on
    # for ~28 min after shard 0 refused).
    import threading
    stop = threading.Event()

    def _shard_words(group: List[dict]) -> str:
        names = ", ".join("the duration shard" if j["duration"]
                          else f"shard {j.get('shard')}" for j in group)
        return (f"building {names}; {built[0]} of {len(pending)} shard cubin(s) done"
                + (f" ({kept} from an earlier attempt)" if kept else ""))

    def _batch(group: List[dict], meter: Optional[dict] = None) -> List[str]:
        steps = [step for job in group for step in job["steps"]]
        plan_path = os.path.join(group[0]["sdir"], "batch.json")
        stages.progress_update(_shard_words(group))
        out = workflow_batch(steps, root, plan_path, rows=rows, shards=len(group), cancel=stop.is_set,
                        **({"meter": meter} if meter is not None else {}))
        built[0] += len(group)
        if per_shard:
            group[0]["apply_out"] = out[-1] if out else ""
            memo_mod.keep_shard(group[0])
        return out

    def _run(group: List[dict], meter: Optional[dict] = None) -> List[str]:
        if not per_shard:
            return _batch(group, meter)
        outs: List[str] = []
        for job in group:
            budget_clock.left()
            outs += _batch([job], meter)
        return outs

    def _build_group(group: List[dict], meter: Optional[dict] = None) -> List[str]:
        budget_clock.left()
        if group[0]["duration"]:
            try:
                return _run(group)
            except budget_clock.BudgetExpired:
                raise
            except Exception as exc:  # noqa: BLE001 - reported (THE BUILD BUDGET's stop too: the measured
                # shards stand and the overhead is modelled; a batch that starts after it stops at once)
                budget_clock.transient_if_box(exc)  # the control is modelled instead
                group[0]["failed"] = str(exc)[:300]
                return []
        try:
            return _run(group, meter)
        except ShardBuildCancelled:
            raise
        except KtimeError as exc:
            stop.set()
            what = (getattr(exc, "step_result", None) or {}).get("what")
            exc.ktime_job = next((j for j in group if any(
                w == what for w, _a in j["steps"])), None)
            raise
        except BaseException:
            stop.set()
            raise

    def _run_groups(groups: List[List[dict]], size: int, meters=None):
        if len(groups) <= 1:
            return [_build_group(g, *(meters or [])) for g in groups]
        pool = concurrent.futures.ThreadPoolExecutor(size)
        try:
            from ...items import heads
            futures = [pool.submit(heads.carried(contextvars.copy_context().run), _build_group, g,
                                   *([meters[i]] if meters else []))
                       for i, g in enumerate(groups)]
            # Every admitted group finishes before the first refusal (in group order) propagates.
            outs, first_error = [], None
            for future in futures:
                try:
                    outs.append(future.result())
                except BaseException as exc:  # noqa: BLE001 - re-raised
                    # A sibling's cancel is no refusal: the one that stopped it is the answer.
                    if first_error is None or isinstance(first_error, ShardBuildCancelled):
                        first_error = exc
            if first_error is not None:
                first_error.group_errors = [f.exception() for f in futures if f.done()
                                            and not f.cancelled() and f.exception() is not None
                                            and f.exception() is not first_error
                                            and not isinstance(f.exception(), ShardBuildCancelled)]
                raise first_error
            return outs
        finally:
            pool.shutdown(wait=False)

    sized = None
    first_groups = [[job] for job in first]
    meters: List[dict] = [{} for _ in first_groups]
    first_outs = _run_groups(first_groups, jobs, meters) if first else []
    peaks = [m.get("peak") for m in meters]
    if first and all(peaks):
        got = membound_mod.jobs_for_peak(max(peaks), want)
        if got is not None and got > jobs:
            jobs = got
            stages.note(build_sizing=f"first round peak {max(peaks) >> 20} MiB: {jobs} jobs")
            sized = membound_mod.measured_note(max(peaks), want, jobs, rows) or ""
    groups: List[List[dict]] = [[] for _ in range(min(jobs, len(measured)))]
    for index, job in enumerate(measured):
        groups[index % len(groups)].append(job)
    # Duration gets its own group: its refusal costs only the overhead number (D7).
    groups += [[job] for job in todo if job["duration"]]
    outs = _run_groups(groups, jobs)
    for group, group_out in zip(first_groups + groups, first_outs + outs):
        if not group_out:
            continue  # the duration variant refused
        cursor = 0
        for job in group:
            cursor += len(job["steps"])
            job["apply_out"] = group_out[cursor - 1]  # apply-project is last
    return sized


@stages.span("readback")
def read_back_pending(pending: List[dict], function: str, arch: str) -> None:
    """Disassemble every built shard in parallel; ``job["facts"]`` holds the facts or the
    exception, which the identity loop raises in shard order."""
    jobs = [job for job in pending if not job.get("failed")]

    def _one(job):
        try:
            with open(job["out_path"], "rb") as fh:
                blob = fh.read()
            # The shard's own syscall list and jump tables: the identity gate checks both
            # against the base (D13).
            try:
                return plan_mod.function_facts(
                    plan_mod.function_rows(job["out_path"], function), arch=arch,
                    syscall_offsets=syscall_offsets(blob, function),
                    branch_targets=plan_mod.cubin_indirect_targets(blob, function))
            except KtimeError as e:
                if e.code != "ktime_cfg_unresolved" or \
                        "term_indirect" not in ((e.detail or {}).get("stats") or {}):
                    raise
                raise KtimeError("ktime_identity_gate",
                                 f"the shard's jump tables do not survive the edit: {e}",
                                 dict(e.detail or {})) from e
        except BaseException as exc:  # noqa: BLE001 - re-raised in order
            return exc

    if len(jobs) <= 1:
        for job in jobs:
            job["facts"] = _one(job)
        return
    with concurrent.futures.ThreadPoolExecutor(build_jobs(len(jobs))) as pool:
        from ...items import heads
        futures = [pool.submit(heads.carried(contextvars.copy_context().run), _one, job) for job in jobs]
        for job, future in zip(jobs, futures):
            job["facts"] = future.result()


BASELINE_TAG = "sched-baseline@1"
# The scheduling mode of ktime's shard builds and of the scheduler baseline (baseline_gain). SASS
# Trace's gate compares that baseline with its own builds, which name "exact" themselves
# (sasstrace/driver.py), so this must stay equal to that. Exact, not nvidia_mimicry: ktime pins its
# probe rows, and nvidia_mimicry's floor walk refuses those windows (rmsnorm_v1 on sm_103a),
# failing every shard build.
PROBE_SCHED_MODE = "exact"

_STALE_LINE = re.compile(r"stale-pruned=(\d+)")


def sched_apply_args(waive_pristine: bool = False, stores_private: Optional[bool] = None) -> list:
    """apply-project's scheduling flags for a probe build.

    ``waive_pristine``: the caller vouches the cubin is unedited compiler output (D7 pristine
    pairs). ``stores_private`` (None reads pristine.STORES_PRIVATE): every inserted store
    writes ktime's own memory, so the guard rule ignores stamps only those stores read.
    Under ``schedule: "reschedule"`` the scheduler's whole ladder runs, and the first tier
    it proves wins; every other value keeps minimal-pin. In force's second build
    (``schedule.forcing_now``), a fill whose every blocker is a pair of the compiler's own rows, or
    one compiler row of a form sassedit's sched_waiver names, ships unproven
    (``forced_pairs`` reads them back). A build that frees kernel rows (repair's rounds,
    reschedule) keeps each freed row's stall as the floor the scheduler may raise but never lower
    (``--sched-freed-stall-floor``): exact mode checks no latency floor, and the D17 gap check judges
    every kernel row from the compiler's stall."""
    from .. import schedule as schedule_mod
    mode = schedule_mod.current()
    top = "full-refill" if mode == schedule_mod.RESCHEDULE else "minimal-pin"
    args = ["--sched-min-tier", "minimal-pin", "--sched-max-tier", top, "--sched-mode",
            PROBE_SCHED_MODE, "--oracle-gate",
            # D7 THE STALE WAITS: drop an inserted row's wait bit whose events every path
            # already retired, so it never drains a newer store.
            "--sched-prune-stale",
            # D5 THE SHARED INDEX: the 'merge' optimizer picks index-pressure victims so one
            # bank's wait never drains another bank's newer store (the default's lowest-index
            # choice made permute's first gather wait on all three quads).
            "--sched-merge-opt",
            # D7: a probe build runs today's record with its waiver notes and refusals, never the kept-words
            # record a person's SASS edit gets (the maintainer 2026-12-09)
            "--no-sched-kept-words"]
    # ktime owns control-flow identity, so the scheduler may vouch for ptxas's own S4 windows
    # that only our clock rows lengthen.
    args.append("--sched-vouch-inserted-windows")
    if waive_pristine:
        args.append("--sched-waive-pristine")
        if (pristine_mod.STORES_PRIVATE if stores_private is None else stores_private):
            args.append("--sched-inserted-stores-private")
    if schedule_mod.forcing_now():
        args.append("--sched-force-unproven")
    if schedule_mod.freed_pcs():
        args.append("--sched-freed-stall-floor")
    return args


_FORCED_LINE = re.compile(r"^sched-forced: (\{.*\})\s*$", re.M)


def forced_pairs(apply_out: str) -> List[dict]:
    """The pairs, and the single rows (both pcs the row's), one apply-project shipped
    unproven under ``--sched-force-unproven``, from its
    ``sched-forced:`` lines: ``{"producer_pc", "consumer_pc", "rule", "reg", "note"}`` by the
    kernel's own pcs. A scoreboard record names (consumer, producer), a floor record (producer,
    consumer), as ``refusal_text.records_from_fact`` reads them."""
    out = []
    for m in _FORCED_LINE.finditer(apply_out or ""):
        for p in json.loads(m.group(1)).get("pairs") or ():
            producer, consumer = dependency_rows(p.get("rule"), int(p["origin_i"], 16), int(p["origin_j"], 16),
                                                 p.get("walk_rule"), p.get("note"))
            out.append({"producer_pc": hex(producer), "consumer_pc": hex(consumer), "rule": p.get("rule"),
                        "reg": p.get("reg"), "note": p.get("note") or ""})
    return out


# any body, so that a withdrawal that does not read withdraws
_FORCED_OR_DROPPED = re.compile(r"^sched-forced(-dropped)?:(.*)$", re.M)


def forced_records(apply_out: str, kernel) -> List[dict]:
    """The records, whole as sassedit printed them, that one apply-project shipped unproven for
    the kernel its lines call ``kernel`` (gates._line_name): those of the last ``sched-forced:``
    line for the kernel, since a fill prints at most one and only the last fill ships. A line for
    another kernel, one naming none or one that does not read gives nothing, and so does a
    ``kernel`` of None. A ``sched-forced-dropped:`` line says a fill that a later NOP-pad round
    replaced did not ship (sassedit's plan.py), so it withdraws the kernel's records before it; one
    that does not read, or names no kernel, withdraws every record before it. ktime's restore lets
    through again exactly these (waits.forced_keys)."""
    if kernel is None:
        return []
    out = []
    for m in _FORCED_OR_DROPPED.finditer(apply_out or ""):
        try:
            line = json.loads(m.group(2))
        except ValueError:
            line = None
        named = line.get("kernel") if isinstance(line, dict) else None
        if m.group(1):
            if named is None or named == kernel:
                out = []
        elif named == kernel:
            pairs = line.get("pairs")
            out = [p for p in pairs if isinstance(p, dict)] if isinstance(pairs, list) else []
    return out


_DECLINED_LINE = re.compile(r"^sched-force-declined: (\{.*\})\s*$", re.M)


def force_declined(apply_out: str) -> Optional[str]:
    """Why one apply-project under ``--sched-force-unproven`` shipped nothing, in plain words, from
    its last ``sched-force-declined:`` line (sassedit's ``sched_waiver.force_scan``), or None. A
    ``sched-forced:`` line after it says a later fill of the same step shipped (plan.py's NOP-pad
    rounds), so that decline is not why the step failed, unless a
    ``sched-forced-dropped:`` line after that withdraws it."""
    text = apply_out or ""
    last = None
    for last in _DECLINED_LINE.finditer(text):
        pass
    if last is None:
        return None
    later = [m.group(1) for m in _FORCED_OR_DROPPED.finditer(text, last.end())]
    if later and later[-1] is None:     # the last of them is a sched-forced: line
        return None
    return str(json.loads(last.group(1)).get("why") or "") or None


_SHIPPED_TIER = re.compile(r"scheduled \d+ pending row\(s\) via sass_sched \(([^)\s]+)\)")


def shipped_tier(apply_out: str) -> Optional[str]:
    """The scheduler tier(s) one apply-project shipped, from plan.py's ``scheduled N pending row(s)
    via sass_sched (tier)`` lines, joined in order; None when no line says."""
    tiers = list(dict.fromkeys(_SHIPPED_TIER.findall(apply_out or "")))
    return ", ".join(tiers) or None


def stale_pruned_count(apply_out: str) -> Optional[int]:
    """Wait bits the stale prune dropped, or None when it did not run."""
    found = _STALE_LINE.findall(apply_out or "")
    return sum(int(x) for x in found) if found else None


def baseline_gain(facts, arch: str, root: str, warnings: List[str],
                  workdir: str) -> Dict[int, int]:
    """Wait bits the scheduler of record adds to the uninstrumented function with every row
    pinned: its own drift from ptxas, which SASS Trace's identity gate lets a user row gain
    (ktime's gate passes no baseline, so a gain there refuses).

    Runs through ``workflow_batch`` like the shard builds: ~0.3 s on a resident worker against
    ~1.5 s in a fresh process for a 2,500-row kernel."""
    payload_path = os.path.join(workdir, "baseline.json")
    from kerneltools.sassedit import name_hidden_pairs
    # sm_80/86/87/89: the scheduler sees a hidden descriptor read only where the text names it
    payload = {"arch": arch, "texts": name_hidden_pairs(facts.texts, getattr(facts, "ics", None), arch),
               "his": [int(h) for h in facts.his],
               "addrs": [int(a) for a in facts.addrs]}
    # The jump tables' proven landings; without them every BRX stays unresolved.
    brx = getattr(facts, "brx_targets", None) or {}
    if brx:
        payload["landings"] = {str(int(facts.addrs[b])): [int(facts.addrs[t]) for t in ts]
                               for b, ts in sorted(brx.items())}
    with open(payload_path, "w") as handle:
        json.dump(payload, handle)
    outs = workflow_batch([("scheduler baseline",
                       ["sched-baseline", payload_path, "--sched-mode", PROBE_SCHED_MODE])], root,
                     os.path.join(workdir, "baseline.batch.json"), rows=len(facts.texts))
    lines = [line for line in outs[0].splitlines() if line.startswith(BASELINE_TAG + " ")]
    if not lines:
        raise KtimeError("ktime_sched_verify",
                         f"scheduler baseline wrote no {BASELINE_TAG} line:\n{outs[0][-1500:]}")
    out = json.loads(lines[-1][len(BASELINE_TAG) + 1:])
    if not out.get("ok"):
        why = [str(w) for w in out.get("why") or ()]
        first = (f": {why[0].splitlines()[0]}"
                 + (f" (and {len(why) - 1} more)" if len(why) > 1 else "") if why else "")
        raise KtimeError("ktime_sched_verify",
                         f"the scheduler-of-record refuses the UNINSTRUMENTED function with every "
                         f"row pinned; nothing built on it can pass{first}",
                         detail={"stderr": "\n".join(why), "baseline": True})
    if out.get("other"):
        warnings.append(f"scheduler baseline changed non-wait fields on rows "
                        f"{rows_list(out['other'][:8])}; those rows stay strictly gated")
    gain = {int(k): int(v) for k, v in out["gain"].items()}
    if gain:
        warnings.append(f"the scheduler-of-record adds wait bits ptxas omitted on {len(gain)} "
                        f"user row(s) of the uninstrumented kernel too (rows "
                        f"{rows_list(sorted(gain)[:8])}); the instrumented cubins carry the same "
                        f"bits (baseline drift, recorded per shard). These waits may move latency "
                        f"relative to the original kernel; baseline acceptance does not prove "
                        f"they are no-ops")
    return gain
