"""``ServerState``: everything a running server keeps, built once by
``app.create_app`` and shared by every request. Also the code-version stamp
server_status reports, and the logging set-up."""
import functools
import json
import logging
import math
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

from kernelbox.mcp import cpu_pool
from kernelbox.mcp import limits
from kernelbox.mcp import persist
from kernelbox.mcp import gpu_queue
from kernelbox.mcp import slot
from kernelbox.mcp import settings as _settings

log = logging.getLogger("kbox.mcp")


class _NotKbox(logging.Filter):
    """A "kbox" record already printed through the "kbox" logger's own handler."""

    def filter(self, record):
        return not (record.name == "kbox" or record.name.startswith("kbox."))


class _WithheldForKeepNothing(logging.Filter):
    """A record that code outside kbox logs while nothing may be kept (a person-tier guest's
    request, or any time in an ephemeral process) keeps only its logger and level, whatever the
    level: the MCP SDK logs a request that fails validation with its arguments, and logs each
    Python warning a request raised at INFO, and kbox.log outlives the request. kbox's own lines
    word themselves for such a request."""

    def filter(self, record):
        from rsi_core import serve_mode
        if serve_mode.keep_nothing():
            record.msg, record.args = "(a message withheld: the request keeps nothing)", None
            record.exc_info = record.exc_text = record.stack_info = None
        return True


def _setup_logging(level="INFO", json_format=False):
    """Print each record once, to stderr. "kbox" records still propagate (for
    caplog) but the root handler skips them; a root handler of ours makes
    FastMCP's basicConfig a no-op, and its rich one, if first, is removed."""
    formatter = _log_formatter(json_format)
    lvl = getattr(logging, level.upper(), logging.INFO)
    logger = logging.getLogger("kbox")
    logger.setLevel(lvl)
    root = logging.getLogger()
    # A DEBUG root would print every httpcore/asyncio step.
    root.setLevel(max(lvl, logging.INFO))
    for old in [h for h in root.handlers
                if type(h).__module__.startswith("rich.")]:
        root.removeHandler(old)     # FastMCP's basicConfig, set up first
    for target, filt in ((logger, None), (root, _NotKbox())):
        for old in [h for h in target.handlers if getattr(h, "_kbox_log", False)]:
            target.removeHandler(old)
        handler = logging.StreamHandler(sys.stderr)
        handler._kbox_log = True
        handler.setFormatter(formatter)
        if filt is not None:
            handler.addFilter(filt)
            handler.addFilter(_WithheldForKeepNothing())
        target.addHandler(handler)


def _log_formatter(json_format):
    if json_format:
        class _JsonFmt(logging.Formatter):
            def format(self, record):
                d = {
                    "ts": self.formatTime(record),
                    "level": record.levelname,
                    "msg": record.getMessage(),
                    "logger": record.name,
                }
                for attr in ("agent_id", "request_id", "submission_id"):
                    val = getattr(record, attr, None)
                    if val:
                        d[attr] = val
                if record.exc_info:
                    d["exc"] = self.formatException(record.exc_info)
                return json.dumps(d)
        return _JsonFmt()
    return logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")


# A stdio server keeps running the code it started with, so a landed fix never
# reaches it (an agent lost hours to that): server_status reports the start
# commit and whether an imported file changed since. Every part fails open.

#: studio/kernelbox, the parent of tools/.
_SOURCE_TREE: str = str(Path(__file__).resolve().parents[3])


def _git_code_version(root: str) -> dict:
    """{commit, dirty}, None when git cannot answer; only tracked changes are dirty."""
    blank = {"commit": None, "dirty": None}

    def _git(*args):
        # Bounded: a wedged git must not hold up the server (~20 ms normally).
        return subprocess.run(("git", "-C", root) + args,
                              capture_output=True, text=True, timeout=5)

    try:
        head = _git("rev-parse", "HEAD")
        if head.returncode != 0:
            return blank
        commit = head.stdout.strip() or None
        dirty = _git("status", "--porcelain", "--untracked-files=no")
        return {"commit": commit,
                "dirty": (bool(dirty.stdout.strip())
                          if dirty.returncode == 0 else None)}
    except (OSError, subprocess.SubprocessError, ValueError):
        return blank


#: The packages whose loaded files the scan watches. The SASS editor, the workflow and the pool
#: move to kerneltools, which lives outside studio/kernelbox, so its own directory is a root too.
_WATCHED_PACKAGES = ("kernelbox", "kerneltools")


def _source_roots() -> tuple:
    # An editable install can place a package elsewhere. Only packages that are already loaded
    # count, because a status query must never start an import, and a package that was never
    # imported has no code in this process that could be stale.
    roots = [_SOURCE_TREE]
    for name in _WATCHED_PACKAGES:
        path = getattr(sys.modules.get(name), "__file__", None)
        if path:
            root = str(Path(path).resolve().parent)
            if root not in roots:
                roots.append(root)
    return tuple(roots)


@functools.cache
def _code_version_at_start() -> dict:
    """The image's baked commit first (a Modal image has no .git, and is baked only from a
    tree with no tracked change), then the first root git answers for: an installed CLI's
    libexec copy is no checkout, while the kernelbox package it imports is one."""
    baked = _settings.code_commit()
    if baked:
        return {"commit": baked, "dirty": False}
    for root in _source_roots():
        version = _git_code_version(root)
        if version["commit"]:
            return version
    return {"commit": None, "dirty": None}


def _stale_code(st) -> bool:
    """Whether an imported source file changed since start: one stat per module."""
    try:
        roots = tuple(root + os.sep for root in _source_roots())
        for module in list(sys.modules.values()):
            path = getattr(module, "__file__", None)
            if not path or not path.endswith(".py"):
                continue
            if not path.startswith(roots):
                continue
            try:
                if os.stat(path).st_mtime > st.start_time:
                    return True
            except OSError:
                continue
    except Exception:      # noqa: BLE001 — advisory layer
        return False
    return False


#: The SASS reads (tools/sass.py: sass_analyze, sass_reschedule) that may run at once on one
#: server; one more waits in line for a place (slot.Places), where a caller past half of them
#: yields the next free one to another caller who waits. They run on the event loop's worker
#: threads, which every GPU call shares, and the default pool has at least five.
SASS_READS_AT_ONCE = 4


class ServerState:
    """Everything the running server holds; every tool receives it as ``st``.
    Built once per process, not in the ASGI lifespan (which stateless_http
    runs per request). Until ``open()`` there is no limiter, queue or tracker,
    so a tool skips them, as a unit test wants."""

    def __init__(self, settings: "_settings.Settings | None" = None):
        s = self.settings = (_settings.Settings.from_env() if settings is None
                             else settings)
        self.start_time: float = time.time()
        self.started_at: str = time.strftime("%Y-%m-%dT%H:%M:%SZ",
                                             time.gmtime(self.start_time))
        self.code_version: dict = _code_version_at_start()
        #: the Modal entry point's start stamps; empty elsewhere
        self.boot: dict = {}
        self.rate_limiter: limits._RateLimiter | None = None
        self.storage_rate_limiter: limits._RateLimiter | None = None
        # The SASS tools' bucket (limits._check_sass_rate_limit): the GPU bucket's rate and burst,
        # a bucket of its own, in memory only.
        self.sass_rate_limiter: limits._RateLimiter | None = None
        self.gpu_queue: gpu_queue.GPUQueue | gpu_queue._PriorityGPUQueue | None = None
        self.tracker: limits._SubmissionTracker | None = None
        # A person-tier token's calls, counted apart and in memory only (limits.record_call).
        self.person_tracker: limits._SubmissionTracker | None = None
        self.server_config: dict = {}
        self.persister = persist._Persister(s.persist_threads, s.persist_pending_max)
        self.cpu_pool = cpu_pool.CpuPool()
        # Every request body's bytes while its request runs, all requests together: app.py's
        # _BodyLimitMiddleware and the page link hold them, and refuse busy past the budget.
        self.body_bytes = limits.BodyBytes(limits.BODIES_AT_ONCE * s.max_request_body_bytes)
        self.gpu_lease = gpu_queue.co_tenant_lease(s)
        self.gpu_jobs = gpu_queue._GpuJobs(person_cap=s.person_gpu_cap)
        # Each agent's recent GPU run calls (time, items), for the batching
        # advice in tools/run.py; one deque per token's agent id.
        self.recent_run_calls: dict = {}
        self.recent_run_calls_lock = threading.Lock()
        # GPU type -> monotonic time its host last refused ncu's clock lock (tools/profile.py
        # _learn_clock_refusals): memory only, never stored, so a restart forgets it
        self.clock_lock_refused: dict[str, float] = {}
        self.bg_batch_yields = gpu_queue._new_bg_yields()
        # None = unrestricted (local dev); [] = every path refused (Modal)
        self.allowed_paths: list[Path] | None = (
            None if s.allowed_paths is None
            else [Path(p).expanduser().resolve() for p in s.allowed_paths])
        self.artifact_dir: Path | None = None
        self.artifact_post_write_hook = None
        # the cost log (mcp/usage_log.py): a Modal router's only; None elsewhere
        self.usage_log = None
        self.artifact_raw_cache: dict[str, tuple[float, bytes]] = {}
        # id -> (mtime_ns, size, ino, metadata), revalidated by a stat on every hit
        self.artifact_meta_cache: dict[str, tuple[int, int, int, dict]] = {}
        self.artifact_cache_lock = threading.Lock()
        self.staging_dir: Path | None = None
        self.ext_cache_store = None              # harness_ext_cache.ExtCacheStore, or off
        self.staging_partial_dir: Path | None = None
        self.staging_partial_private = False    # the default per-user dir (rsi_core.private_tmp)
        self.staging_post_write_hook = None
        self.staging_store_key: str | None = None   # names the store when the path is a mount
        self.staging_share_secret: str | None = None  # keys share_blob's names (blobs.init_staging_store)
        self.staging_shares_committed: set[str] = set()  # shared copies this process committed (blobs._share)
        self.staging_reload_hook = None          # Modal: volume.reload
        self.staging_lock = threading.Lock()
        # what each queued or running job names in the staging store, which no eviction takes
        # (tools/blobs.py:hold)
        self.staging_holds: set = set()
        self.staging_holds_lock = threading.Lock()
        self.gc_last: float = 0.0
        self.ncu_report_dir: str = s.ncu_report_dir
        self.calllog_dir: str | None = None      # serve's call log (rsi_core.calllog), if any
        self.status_work = None     # meta.StatusWork: server_status's slow work, in flight or last
        self.status_good = None     # meta.StatusWork: its last good run, which a status answers from
        self.sass_import = None     # the SASS tools' import, in flight or last (sass._sass_tools_imported)
        self.ncu_report_reload_hook = None       # Modal: volume.reload
        from kernelbox.mcp.batch_jobs import BatchJobStore
        self.batch_jobs = BatchJobStore(per_agent_cap=s.batch_per_agent_cap,
                                        ttl_s=s.batch_result_ttl_s,
                                        max_jobs=s.batch_max_jobs,
                                        max_result_bytes=s.batch_result_max_bytes)
        self.batch_driver_tasks: set = set()
        from kernelbox.mcp.compileiq import Jobs, ServerApi
        self.compileiq_jobs = Jobs(ServerApi(self))
        self.sass_resize_lock = threading.Lock()
        # One SASS edit at a time (tools/sass.py), waited for on the event loop (slot.Slot).
        self.sass_edit_slot = slot.Slot(self.sass_resize_lock, "the one SASS edit slot")
        # The places for SASS reads that run at once, waited for on the event loop
        # (tools/sass.py:_one_read_of_several).
        self.sass_reads = slot.Places(SASS_READS_AT_ONCE, "a place for a SASS read")
        # Local disassemble_kernel: one NVRTC + nvdisasm run at a time, which the calls that wait
        # for it wait for on the event loop (slot.Slot).
        self.local_compile_lock = threading.Lock()
        self.local_compile_slot = slot.Slot(self.local_compile_lock, "the one compile slot")
        # The daily GPU spend cap (spend.Spend), built on first use when KBOX_GPU_USD_PER_DAY is set.
        self.spend = None
        # Per-instance stop-warm rate limit and background fire-and-forget tasks.
        self._stop_limit = None
        self._bg_tasks: set = set()

    def open(self, *, tracker_persistence=None, rate_limiter_persistence=None,
             storage_rate_limiter_persistence=None, tracker_pool=None) -> "ServerState":
        """Build the limiters, GPU queue and tracker, all or nothing. The
        persistence handles (modal.Dict, or SQLite ones) keep history and
        buckets across a restart. A tracker_pool must have a free worker
        for the independent history store until this call returns."""
        s = self.settings
        rpm, burst = s.rpm, s.burst
        storage_rpm, storage_burst = s.storage_rpm, s.storage_burst
        gpu_concurrency, max_queue = s.effective_gpu_concurrency, s.max_queue
        gpu_per_agent_cap = s.gpu_per_agent_cap
        timeout = s.timeout
        gpu_task_timeout, gpu_eval_timeout = s.gpu_task_timeout, s.gpu_eval_timeout
        _invalid = []
        if not isinstance(rpm, (int, float)) or rpm < 1:
            _invalid.append(f"rpm={rpm!r} (must be >= 1)")
        if not isinstance(burst, (int, float)) or burst < 1:
            _invalid.append(f"burst={burst!r} (must be >= 1)")
        if not isinstance(storage_rpm, (int, float)) or storage_rpm < 1:
            _invalid.append(f"storage_rpm={storage_rpm!r} (must be >= 1)")
        if not isinstance(storage_burst, (int, float)) or storage_burst < 1:
            _invalid.append(f"storage_burst={storage_burst!r} (must be >= 1)")
        if not isinstance(gpu_concurrency, int) or gpu_concurrency < 1:
            _invalid.append(
                f"gpu_concurrency={gpu_concurrency!r} (must be int >= 1)")
        elif gpu_concurrency > gpu_queue._MAX_GPU_CONCURRENCY:
            log.warning("gpu_concurrency=%d exceeds Modal GPU account cap %d; "
                        "auto-capping", gpu_concurrency, gpu_queue._MAX_GPU_CONCURRENCY)
            gpu_concurrency = gpu_queue._MAX_GPU_CONCURRENCY
        if not isinstance(max_queue, int) or max_queue < 1:
            _invalid.append(f"max_queue={max_queue!r} (must be int >= 1)")
        if (gpu_per_agent_cap is not None and
                (not isinstance(gpu_per_agent_cap, int) or gpu_per_agent_cap < 1)):
            _invalid.append(
                f"gpu_per_agent_cap={gpu_per_agent_cap!r} (must be int >= 1)")
        # No clamp to the Modal account's cap here, as gpu_concurrency has: this cap counts
        # requests running or waiting, and only gpu_concurrency bounds the GPUs they hold.
        if not isinstance(timeout, (int, float)) or timeout <= 0:
            _invalid.append(f"timeout={timeout!r} (must be > 0)")
        if (not isinstance(gpu_task_timeout, (int, float))
                or gpu_task_timeout <= 0):
            _invalid.append(
                f"gpu_task_timeout={gpu_task_timeout!r} (must be > 0)")
        if (not isinstance(gpu_eval_timeout, (int, float))
                or gpu_eval_timeout <= 0):
            _invalid.append(
                f"gpu_eval_timeout={gpu_eval_timeout!r} (must be > 0)")
        if _invalid:
            raise ValueError(
                "ServerState.open: invalid settings: "
                + "; ".join(_invalid)
                + ". Check env vars (KBOX_MCP_RPM, KBOX_MCP_BURST, "
                  "KBOX_MCP_STORAGE_RPM, KBOX_MCP_STORAGE_BURST, "
                  "KBOX_MCP_GPU_CONCURRENCY, KBOX_MCP_MAX_QUEUE, "
                  "KBOX_MCP_GPU_PER_AGENT_CAP, KBOX_MCP_TIMEOUT, "
                  "KBOX_MCP_GPU_TASK_TIMEOUT_S, KBOX_MCP_GPU_EVAL_TIMEOUT_S) "
                  "for typos or out-of-range values.")

        def restore_tracker():
            return limits._SubmissionTracker(persistence=tracker_persistence, persister=self.persister)

        try:
            # A cold Modal router has a spare worker and independent Dicts for
            # history and buckets. Local stores keep their original thread.
            tracker = tracker_pool.submit(restore_tracker) if tracker_pool is not None else None
            self.rate_limiter = limits._RateLimiter(
                rpm=rpm, burst=burst, persistence=rate_limiter_persistence,
                persister=self.persister)
            self.storage_rate_limiter = limits._RateLimiter(
                rpm=storage_rpm, burst=storage_burst,
                persistence=storage_rate_limiter_persistence,
                label="_RateLimiter[storage]", persister=self.persister)
            # Kept apart from the GPU bucket, as the storage bucket is, so SASS work never spends a
            # caller's runs. A restart hands every caller a fresh burst of it, which costs only CPU.
            self.sass_rate_limiter = limits._RateLimiter(
                rpm=rpm, burst=burst, label="_RateLimiter[sass]", persister=self.persister)
            # On Modal, at most KBOX_MODAL_GPU_MAX_CONTAINERS calls of one GPU type at once
            per_type = gpu_queue.modal_gpus_per_type() if s.gpu_backend == "modal" else None
            prio = gpu_queue._priority_sched_config(s, gpu_concurrency=gpu_concurrency)
            if prio is not None:
                queue = gpu_queue._PriorityGPUQueue(
                    max_depth=max_queue, per_agent_cap=gpu_per_agent_cap,
                    bg_yields=self.bg_batch_yields, pool_size=gpu_concurrency,
                    per_type=per_type, **prio)
                eff = queue._sched.cfg
                log.info(
                    "GPU queue: PRIORITY scheduler ENABLED (slots=%d "
                    "llm_floor_share=%.2f llm_floor_slots=%d human_headroom=%d "
                    "reserve_idle=%s short_items=%d short_starve_s=%.1f)",
                    eff.total_slots, eff.min_llm_share, eff.min_llm_slots,
                    eff.human_headroom, eff.reserve_headroom_idle,
                    queue._short_items, eff.short_starve_s)
            else:
                queue = gpu_queue.GPUQueue(concurrency=gpu_concurrency, max_depth=max_queue,
                                  per_agent_cap=gpu_per_agent_cap, per_type=per_type)
                # One server was installed without it, and a person waited behind agent jobs until
                # someone measured why, so a plain queue says so where its operator looks. A local
                # server with every GPU hidden (local.py --cpu) queues no GPU job.
                if s.gpu_backend != "local" or os.environ.get("CUDA_VISIBLE_DEVICES") != "":
                    log.warning(
                        "GPU queue: plain FIFO (KBOX_MCP_PRIORITY_SCHED is off), so a person's run "
                        "waits behind every queued agent job; a GPU shared by people and agents sets "
                        "KBOX_MCP_PRIORITY_SCHED=1")
            if per_type is not None:
                log.info("GPU queue: at most %d Modal GPU(s) of one type at once "
                         "(KBOX_MODAL_GPU_MAX_CONTAINERS)", per_type)
            self.gpu_queue = queue
            # one line orders a person's place in the GPU line for all people and in the job table, so a call
            # that one of them refuses keeps its place in the other (review round 6)
            queue._people_line = self.batch_jobs._line
            self.tracker = tracker.result() if tracker is not None else restore_tracker()
            self.person_tracker = limits._SubmissionTracker(
                max_agents=limits.PERSON_TRACKER_KEYS)
            self.server_config = {
                "rate_limit_rpm": rpm,
                "rate_limit_burst": burst,
                "storage_rate_limit_rpm": storage_rpm,
                "storage_rate_limit_burst": storage_burst,
                "gpu_concurrency": gpu_concurrency,
                "max_queue_depth": max_queue,
                "gpu_per_agent_cap": queue._per_agent_cap,
                "submission_timeout_s": timeout,
                "gpu_task_timeout_s": float(gpu_task_timeout),
                "placement_s": float(s.placement_s) if s.gpu_backend == "modal" else 0.0,
                "async_placement_s": float(s.async_placement_s) if s.gpu_backend == "modal" else 0.0,
                "gpu_eval_timeout_s": float(gpu_eval_timeout),
            }
            # A client's own cap must exceed this, or it gives up just as the worded timeout is due.
            # dispatch_deadline_s is a blocking call's; a submit_cubin_batch job's is the async one.
            for key, placement in (("dispatch_deadline_s", "placement_s"),
                                   ("async_dispatch_deadline_s", "async_placement_s")):
                self.server_config[key] = math.ceil(
                    max(float(timeout), float(gpu_task_timeout)) + self.server_config[placement])
        except BaseException:
            self.rate_limiter = self.storage_rate_limiter = self.sass_rate_limiter = None
            self.gpu_queue = self.tracker = self.person_tracker = None
            self.server_config = {}
            raise
        return self

    def close(self) -> None:
        try:
            try:
                if self.usage_log is not None:
                    self.usage_log.close()
            finally:
                self.persister.close()
        finally:
            self.cpu_pool.close()
