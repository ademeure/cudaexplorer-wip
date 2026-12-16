"""KernelBox's GPU classes deploy as their own Modal app, off an install's critical path.

``kernelbox`` holds the MCP router, CPU NVRTC compilers and cache sweep (images import in 10-20 s);
``kernelbox-gpu`` (:data:`GPU_APP_NAME`) holds the GPU classes (the full gpu image imports in
81-123 s cold). A Modal deploy publishes only once every image is in, so one app made the router,
and the install's tokens, wait for the GPU image. ``python -m kernelbox.deploy deploy`` deploys
both side by side and prints :data:`ROUTER_READY`, :data:`GPU_READY` or :data:`GPU_FAILED` as each
lands.

Handshake: before deploying, a record ``{"build": B, "state": "importing", "started_at": t}``
goes into the Dict :data:`STATE_DICT` under ``build:B`` and :data:`STATE_KEY` (latest), B also
reaching the router as ``KBOX_GPU_APP_BUILD``; the GPU deploy then writes ``ready`` or
``failed``. Before a dispatch a router reads its own build's record (:func:`check`): ready goes,
importing waits up to :data:`WAIT_ENV` from ``started_at``, failed refuses. So a router never
spawns the previous deploy's GPU app while its own imports, and an old draining router still
reads its own ready. With no record (Modal drops idle entries after days) it goes when the GPU
app is deployed. A caller without a build (a local client) reads the latest record. A router's
ready is cached for the process."""
from __future__ import annotations

import os
import secrets
import threading
import time

# ``modal_shared.APP_NAME`` is the router's.
GPU_APP_NAME = "kernelbox-gpu"
# HarnessGpuEvaluator: the full package only.
GPU_CLASSES = ("OneOffGpuEvaluator", "TrustedGpu", "HarnessGpuEvaluator")
# The latest deploy's record under STATE_KEY, each deploy's under build_key(build), the latest one
# that went ready also under READY_KEY (a pool window set before it was reset by it).
STATE_DICT = "kbox-gpu-app"
STATE_KEY = "deploy"
READY_KEY = "ready"
BUILD_KEY_PREFIX = "build:"
# The router's env var naming the deploy it came from.
BUILD_ENV = "KBOX_GPU_APP_BUILD"
# How long a dispatch waits from ``started_at`` (a cold full import is 81-123 s, an image built at
# deploy time many minutes) before refusing an unfinished deploy.
WAIT_ENV = "KBOX_GPU_APP_WAIT_S"
DEFAULT_WAIT_S = 1800.0
# Seconds between record reads while waiting.
POLL_S = 2.0
# Consecutive failed reads that refuse: a broken Dict is not a wait.
READ_FAILURES = 3
# How long a build-less caller's go is kept; a router's own is kept for the process.
SOFT_TTL_S = 30.0

# What ``kernelbox.deploy`` prints at line start when each app is up.
ROUTER_READY = "[deploy] KBOX_ROUTER_READY"
GPU_READY = "[deploy] KBOX_GPU_READY"
GPU_FAILED = "[deploy] KBOX_GPU_FAILED"

STATES = ("importing", "ready", "failed")


class GpuAppNotReady(RuntimeError):
    """A GPU dispatch refused: the GPU app failed, never finished, or its
    state cannot be read. The message says what to do."""


_BUILD: "str | None" = None
_BUILD_LOCK = threading.Lock()


def deploy_build(environ=None) -> str:
    """This deploy's build id: ``KBOX_GPU_APP_BUILD`` when set (the GPU child inherits it),
    else one random id per process."""
    global _BUILD
    env = os.environ if environ is None else environ
    given = (env.get(BUILD_ENV) or "").strip()
    if given:
        return given
    with _BUILD_LOCK:
        if _BUILD is None:
            _BUILD = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + "-" + secrets.token_hex(4)
        return _BUILD


def router_build(environ=None) -> "str | None":
    env = os.environ if environ is None else environ
    return (env.get(BUILD_ENV) or "").strip() or None


def router_secrets() -> list:
    """Always exactly one ``Secret.from_dict`` holding the router's build: in a container's
    re-import only the count matters, as Modal hydrates dependencies by position."""
    import modal
    value = deploy_build() if modal.is_local() else (router_build() or "container")
    return [modal.Secret.from_dict({BUILD_ENV: value})]


def wait_limit_s(environ=None) -> float:
    env = os.environ if environ is None else environ
    try:
        v = float(env.get(WAIT_ENV, DEFAULT_WAIT_S))
    except (TypeError, ValueError):
        return DEFAULT_WAIT_S
    return v if v > 0 else DEFAULT_WAIT_S


def _dict():
    import modal
    return modal.Dict.from_name(STATE_DICT, create_if_missing=True)


def make_record(state: str, build: str, **extra) -> dict:
    if state not in STATES:
        raise ValueError(f"state {state!r} is not one of {STATES}")
    return {"build": build, "state": state, "app": GPU_APP_NAME, "at": time.time(), **extra}


def build_key(build: str) -> str:
    return BUILD_KEY_PREFIX + build


def write(state: str, build: str, **extra) -> dict:
    """Write the record under the build's key, then the latest key; raises on a Modal error.
    Nothing is pruned: records are small and Modal drops idle ones."""
    rec = make_record(state, build, **extra)
    d = _dict()
    d.put(build_key(build), rec)
    d.put(STATE_KEY, rec)
    if state == "ready":
        d.put(READY_KEY, rec)
    return rec


def read(build: "str | None" = None) -> "dict | None":
    """The record of ``build`` (None: the latest), or None; raises on a Modal error."""
    return _dict().get(build_key(build) if build else STATE_KEY)


def last_ready() -> "dict | None":
    """The record of the latest deploy that went ready (before READY_KEY: the latest, when it is
    ready), or None; raises on a Modal error."""
    d = _dict()
    for key in (READY_KEY, STATE_KEY):
        rec = d.get(key)
        if isinstance(rec, dict) and rec.get("state") == "ready":
            return rec
    return None


def importing_words(seconds: float) -> str:
    return f"GPU image still importing ({max(0.0, seconds):.0f} s)"


def decide(rec, mine: "str | None", now: float, limit_s: float) -> tuple:
    """Pure: ``(verdict, info)`` for one record, verdict go, wait, refuse or lookup (a router
    without a record); ``info`` holds ``state``, ``message`` and ``importing_s``."""
    if rec is None:
        if mine:
            # A router's record precedes its deploy, so a missing one was dropped: whether the
            # GPU app is deployed decides.
            return "lookup", {"state": "unrecorded", "message": (
                f"no record of this router's deploy {mine} (Modal Dict {STATE_DICT!r}): the GPU "
                "app's deployment decides")}
        return "go", {"state": "none", "message": "no GPU app deploy record (a deploy from "
                                                  "before the split): the lookup decides"}
    if not isinstance(rec, dict) or rec.get("state") not in STATES:
        return "refuse", {"state": "unknown", "message": (
            f"KernelBox's GPU app record is unreadable ({str(rec)[:120]!r}): deploy KernelBox again")}
    build, state = rec.get("build"), rec["state"]
    if mine and build != mine:
        return "refuse", {"state": "unknown", "message": (
            f"the GPU app record read for this router's deploy {mine} is deploy {build}'s: "
            "deploy KernelBox again")}
    if state == "ready":
        return "go", {"state": "ready", "message": "GPU app ready"}
    if state == "failed":
        return "refuse", {"state": "failed", "message": (
            f"KernelBox's GPU app failed to deploy ({str(rec.get('error') or 'no reason given')[:400]}): "
            "rerun uv run deploy.py with the same environment and options. See docs/modal.md.")}
    try:
        started = float(rec.get("started_at") or rec.get("at"))
    except (TypeError, ValueError):
        started = now
    age = now - started
    if age > limit_s:
        return "refuse", {"state": "stuck", "importing_s": round(age, 1), "message": (
            f"KernelBox's GPU app has been importing for {age:.0f} s (the limit is "
            f"{limit_s:.0f} s, {WAIT_ENV}): its deploy did not finish; deploy KernelBox again")}
    return "wait", {"state": "importing", "importing_s": round(age, 1),
                    "message": importing_words(age)}


_CACHE: dict = {}        # mine (or "") -> (info, expires_at monotonic; None = for good)
_CACHE_LOCK = threading.Lock()


def _cached(mine):
    with _CACHE_LOCK:
        ent = _CACHE.get(mine or "")
        if ent is None:
            return None
        info, exp = ent
        if exp is not None and time.monotonic() >= exp:
            del _CACHE[mine or ""]
            return None
        return info


def clear() -> None:
    """Forget every cached answer (tests)."""
    with _CACHE_LOCK:
        _CACHE.clear()
    with _STATUS_LOCK:
        _STATUS.update(last=None, thread=None, gen=_STATUS["gen"] + 1)


def ready_cached(mine=None) -> bool:
    """True when a go is cached for ``mine``: the dispatch fast path."""
    return _cached(router_build() if mine is None else mine) is not None


def own_build_ready() -> bool:
    """True when this router has a build and a cached go from that build's own ready record: the
    GPU app is then of this router's deploy, so it takes this deploy's call arguments."""
    mine = router_build()
    info = _cached(mine) if mine else None
    return info is not None and info.get("state") == "ready"


def deployed() -> bool:
    """Is the GPU app deployed here? A class lookup, no container. False on
    not-found; other errors raise."""
    import modal
    try:
        modal.Cls.from_name(GPU_APP_NAME, "OneOffGpuEvaluator").hydrate()
    except modal.exception.NotFoundError:
        return False
    return True


def check(mine=None, *, read_fn=None, now=None, limit_s=None, deployed_fn=None) -> tuple:
    """One :func:`decide` from one read, cached when it goes. A router without a record goes
    when the app is deployed. Modal errors raise."""
    mine = router_build() if mine is None else (mine or None)
    hit = _cached(mine)
    if hit is not None:
        return "go", hit
    rec = (read_fn or read)(mine)
    verdict, info = decide(rec, mine, time.time() if now is None else now,
                           wait_limit_s() if limit_s is None else limit_s)
    if verdict == "lookup":
        if (deployed_fn or deployed)():
            verdict, info = "go", dict(info, message="no record of this router's deploy, and "
                                                     "the GPU app is deployed")
        else:
            verdict, info = "refuse", dict(info, message=(
                f"KernelBox's GPU app {GPU_APP_NAME} is not deployed (and no record of this "
                f"router's deploy {mine}): rerun uv run deploy.py with the same environment and options. See docs/modal.md."))
    if verdict == "go":
        with _CACHE_LOCK:      # a router's own ready is for good; a build-less go, for a while
            _CACHE[mine or ""] = (info, None if mine else time.monotonic() + SOFT_TTL_S)
    return verdict, info


def _log(context, msg):
    import sys
    print(f"[gpu_app] {context + ': ' if context else ''}{msg}", file=sys.stderr, flush=True)


class _ReadyWait:
    def __init__(self, context, note):
        self.context, self.note = context, note
        self.started, self.last_log = time.monotonic(), -1e9

    def observe(self, verdict, info):
        if verdict == "go":
            if time.monotonic() - self.started > 0.5:
                _log(self.context, f"GPU app ready after {time.monotonic() - self.started:.1f} s of waiting")
            return True
        if verdict == "refuse":
            raise GpuAppNotReady(info["message"])
        info = dict(info, waited_s=round(time.monotonic() - self.started, 1))
        if self.note is not None:
            try:
                self.note(**info)
            except Exception:  # a watcher never breaks the wait
                pass
        if time.monotonic() - self.last_log >= 10.0:
            self.last_log = time.monotonic()
            _log(self.context, f"{info['message']}; waited {info['waited_s']:.0f} s")
        return False


def wait_ready(*, context: str = "", mine=None, note=None, check_cancel=None,
               read_fn=None, sleep=time.sleep, poll_s: float = POLL_S) -> dict:
    """Block until the GPU app is ready (:func:`check`), calling ``note(**info)`` at each wait
    step and ``check_cancel()`` between reads. Raises :class:`GpuAppNotReady` on refusal."""
    fails, waiting = 0, _ReadyWait(context, note)
    while True:
        if check_cancel is not None:
            check_cancel()
        try:
            verdict, info = check(mine, read_fn=read_fn)
            fails = 0
        except GpuAppNotReady:
            raise
        except Exception as exc:                    # noqa: BLE001 - a read error: retried, bounded
            fails += 1
            if fails >= READ_FAILURES:
                raise GpuAppNotReady(
                    f"cannot read KernelBox's GPU app state (Modal Dict {STATE_DICT!r}, "
                    f"{fails} tries): {type(exc).__name__}: {exc}") from exc
            sleep(poll_s)
            continue
        if waiting.observe(verdict, info):
            return info
        sleep(poll_s)


async def check_async(mine=None, *, read_fn=None, poll_s: float = POLL_S) -> tuple:
    """:func:`check` for the event loop: the read in a thread, failed reads retried
    ``READ_FAILURES`` times, then refused."""
    import asyncio
    fails = 0
    while True:
        try:
            return await asyncio.to_thread(check, mine, read_fn=read_fn)
        except Exception as exc:                    # noqa: BLE001 - a read error: retried, bounded
            fails += 1
            if fails >= READ_FAILURES:
                raise GpuAppNotReady(
                    f"cannot read KernelBox's GPU app state (Modal Dict {STATE_DICT!r}, "
                    f"{fails} tries): {type(exc).__name__}: {exc}") from exc
            await asyncio.sleep(poll_s)


async def wait_ready_async(*, context: str = "", mine=None, note=None, read_fn=None,
                           poll_s: float = POLL_S) -> dict:
    """:func:`wait_ready` for the event loop: reads in a thread, sleeps on the loop."""
    import asyncio
    if ready_cached(mine):
        return _cached(router_build() if mine is None else mine)
    waiting = _ReadyWait(context, note)
    while True:
        verdict, info = await check_async(mine, read_fn=read_fn, poll_s=poll_s)
        if waiting.observe(verdict, info):
            return info
        await asyncio.sleep(poll_s)


_STATUS_LOCK = threading.Lock()
# last: (monotonic, verdict, info) or (t, None, err); gen is bumped by clear(), so a read begun
# before it never lands after.
_STATUS: dict = {"thread": None, "last": None, "gen": 0}


def _status_read(mine, gen) -> None:
    try:
        verdict, info = check(mine)
        res = (time.monotonic(), verdict, info)
    except Exception as exc:                        # noqa: BLE001 - reported, never raised
        res = (time.monotonic(), None, f"{type(exc).__name__}: {exc}")
    with _STATUS_LOCK:
        if _STATUS["gen"] == gen:
            _STATUS["last"] = res
            _STATUS["thread"] = None


# The golden driver raises it so a loaded box never answers "checking".
STATUS_WAIT_S = 0.25


def status(timeout_s: "float | None" = None) -> dict:
    """The GPU app's state for server_status, never raising and never calling Modal on the event
    loop: a cached go answers at once; else one background read (never two) is awaited up to
    ``timeout_s``, then the last earlier read (``as_of_s``) or ``state: "checking"``."""
    out = {"app": GPU_APP_NAME}
    mine = router_build()
    hit = _cached(mine)
    if hit is not None:
        return dict(out, **{k: v for k, v in hit.items() if k != "verdict"})
    t_call = time.monotonic()
    with _STATUS_LOCK:
        th = _STATUS["thread"]
        last = _STATUS["last"]
        fresh = last is not None and t_call - last[0] < POLL_S
        if th is None and not fresh:
            th = threading.Thread(target=_status_read, args=(mine, _STATUS["gen"]), daemon=True,
                                  name="gpu-app-status")
            _STATUS["thread"] = th
            th.start()
    if th is not None:
        th.join(STATUS_WAIT_S if timeout_s is None else timeout_s)
        with _STATUS_LOCK:
            last = _STATUS["last"]
    if last is None:
        return dict(out, state="checking", message=(
            f"reading the GPU app state (Modal Dict {STATE_DICT!r}); ask again in a moment"))
    at, verdict, info = last
    # A read this call waited for is current; an earlier one gives its age.
    age = None if at >= t_call else round(time.monotonic() - at, 1)
    stamp = {} if age is None else {"as_of_s": age}
    if verdict is None:
        return dict(out, state="unknown", **stamp,
                    message=f"cannot read the GPU app state: {info}")
    info = dict(info)
    if age and info.get("state") == "importing" and "importing_s" in info:
        info["importing_s"] = round(info["importing_s"] + age, 1)
        info["message"] = importing_words(info["importing_s"])
    return dict(out, verdict=verdict, **stamp, **info)
