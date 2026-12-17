"""Start the capture's GPU container while ktime plans and builds (docs/KTIME_PLAN.md D12 cost).

A Modal GPU type with no container up makes a dispatch wait for a free GPU and a boot: 4.8-5.4 s
for an RTX PRO 6000, H100 or B200 Modal had free (10-14 07:33-07:47), 192 s for an RTX PRO 6000
it had none of (no container granted for 191.6 s; 212-430 s at 06:10-06:33). The capture asked
only after its build, so it waited build + that. :func:`start` asks the boundary to boot one now
(``gpu_warm`` action ``boot``: one empty input to the capture's trusted pool, outside the GPU
queue), so the wait runs beside the build and the capture waits max(boot, build). While the pool
still has a container up (or the boot still waits for a GPU), another boot renews its idle window
(5 s by default; 0.4 of the window the pool reports, ``KEEP_S``..``KEEP_MAX_S``), so the container
is up when the shards are ready; a pool that let it go (keep_warm_s 0, as B200's on 10-14, is
Modal's 2 s floor) gets no renewal, which would only boot another. :func:`release` (the capture
dispatches) and :func:`finish` (it ended) stop it. Only for a Modal boundary that offers the
action (capability ``gpu_warm_boot``), in the trusted posture, for a named GPU type;
``KTIME_GPU_PREBOOT=0`` turns it off. Every failure is silent: it only saves time. The SASS trace
and the value trace boot the same way while they build (``serve/sasstrace_ops.py``, ``mcp_trace.py``).
A Run's build boots through :func:`begin`, which hands the boot to its caller instead of keeping it
in this context, because the Run that stops it may dispatch from another thread or another worker
process (``serve/run_preboot.py``, off by default). It reads only the cached capabilities, so a cold probe
never holds up the build that boots, and its thread runs in a copy of the starting op's context, so
every boot and renewal is admitted and sent as the op's own calls are (_Boot). Each of its sends also
needs a form an operation starting then could send in, as far as this process has heard, and goes only
while the boot is not stopped, within its hold and its pool's idle window, and while no Run it was
booted for has dispatched, checked before the request starts (_Boot._call_for_run). It sends each request
once, never marks the boundary down when one fails, and gives it up at the earlier of the hold and the
window, connect and initialize included. ktime's and the traces' boots run as they always did: none of
this applies to them."""
from __future__ import annotations

import contextvars
import functools
import os
import threading
import time
from typing import Callable, Optional
from rsi_core import mcp as _mcp

PREBOOT_ENV = "KTIME_GPU_PREBOOT"              # read by its literal name below (the env registry)
# The first renewal comes after KEEP_S, inside the trusted pool's 5 s default window; then every
# 0.4 of the window the pool reports, at most KEEP_MAX_S; none at FLOOR_S. At most HOLD_S of them a
# capture (a build that long pays one more boot, not minutes of an idle GPU).
KEEP_S = 2.0
KEEP_MAX_S = 15.0
FLOOR_S = 2
HOLD_S = 300.0
# Under the client's 20 s down-memo threshold: a slow boot call never marks the boundary down.
CALL_TIMEOUT_S = 15.0

_CURRENT: "contextvars.ContextVar[Optional[_Boot]]" = contextvars.ContextVar(
    "ktime_gpu_preboot", default=None)


def disabled() -> bool:
    """``KTIME_GPU_PREBOOT=0`` (or off, no, false)."""
    return os.environ.get("KTIME_GPU_PREBOOT", "1").strip().lower() in ("0", "off", "no", "false")


def _applies(gpu_type: Optional[str], cached_only: bool = False) -> bool:
    """``cached_only``: read the capabilities this process already holds and never probe, so a
    caller whose build waits on this answer never waits for a cold probe (a Run's build)."""
    if disabled():
        return False
    from .. import kbox_client
    from .boundary import Where
    if not gpu_type or _mcp.offline_reason() is not None or not Where.current().is_modal:
        return False
    caps = kbox_client._caps_peek() if cached_only else kbox_client.capabilities()
    if not caps.get("gpu_warm_boot"):
        return False
    # the warm lane only: an untrusted run gets a single-use container
    asked = _mcp.posture()
    lane = ((kbox_client.cached_probe() or {}).get("server_status") or {}).get("your_posture") or {}
    if asked == "untrusted" or lane.get("trusted_allowed") is False:
        return False
    return asked == "trusted" or lane.get("default") == "trusted"


def _new_boot(gpu_type: Optional[str], hold_s: float, for_run: bool = False,
              stop_when: Optional[Callable[[], bool]] = None, pinned: Optional[str] = None) -> "Optional[_Boot]":
    """A boot of ``gpu_type``'s pool, not started yet, or None when that does not apply here. ``for_run``: a
    Run's boot (:func:`begin`), which reads only cached capabilities and runs in its starter's context.
    ``pinned``: the boundary it goes to, by name, which its caller read (None: :func:`pinned_boundary` now)."""
    try:
        if not _applies(gpu_type, cached_only=for_run):
            return None
        return _Boot(gpu_type, pinned_boundary() if pinned is None else pinned, hold_s=hold_s, for_run=for_run,
                     stop_when=stop_when)
    except Exception:                                # noqa: BLE001 - only an optimization
        return None


def pinned_boundary() -> str:
    """The boundary a boot started here now goes to, by name: the thread's or the process's selection, else
    the single-boundary path (rsi_core.mcp.UNNAMED). A boot's thread pins it (_Boot ``pinned``)."""
    return _mcp.selected_boundary() or _mcp.UNNAMED


def start(gpu_type: Optional[str]) -> bool:
    """Ask for the capture's GPU in the background; False when that does not apply here."""
    boot = _new_boot(gpu_type, HOLD_S)
    if boot is None:
        return False
    try:
        finish()
        _CURRENT.set(boot)
        boot.thread.start()
        return True
    except Exception:                                # noqa: BLE001 - only an optimization
        return False


def begin(gpu_type: Optional[str], hold_s: float = HOLD_S,
          stop_when: Optional[Callable[[], bool]] = None, pinned: Optional[str] = None) -> "Optional[_Boot]":
    """Ask for ``gpu_type``'s GPU in the background, as :func:`start` does, renewing it for at most
    ``hold_s`` -> the boot, which its caller stops (``stop()``) when its run ends, or None when that does
    not apply here, which includes capabilities this process has not cached. ``stop_when()``, read last
    before each send, says whether the boot is over, such as when its Run has dispatched, in whatever
    process it ran: the boot then stops. It must never raise. ``pinned``: the boundary the boot goes to, by
    name, for a caller whose ``stop_when`` names the boundary it read itself (None: the one
    :func:`pinned_boundary` reads now)."""
    boot = _new_boot(gpu_type, hold_s, for_run=True, stop_when=stop_when, pinned=pinned)
    if boot is None:
        return None
    try:
        boot.thread.start()
        return boot
    except Exception:                                # noqa: BLE001 - only an optimization
        return None


def release() -> None:
    """The capture dispatches now: its own batch keeps the container from here."""
    boot = _CURRENT.get()
    if boot is not None:
        boot.stop()


def finish() -> None:
    """The capture ended: no more boots."""
    release()
    _CURRENT.set(None)


class _Boot:
    def __init__(self, gpu_type: str, pinned: str, hold_s: float = HOLD_S, for_run: bool = False,
                 stop_when: Optional[Callable[[], bool]] = None):
        self.gpu_type, self.pinned = gpu_type, pinned
        self.done = threading.Event()
        self.until = time.monotonic() + hold_s
        self.boots = 0
        # ``for_run``: a Run's boot (:func:`begin`). Everything such a boot does beyond ktime's own is behind
        # this flag (its thread here, :meth:`_call_for_run` and the for_run lines in :meth:`_run`), so
        # ktime's and the traces' boots run exactly as they did before Run boots existed.
        self.for_run = for_run
        # a Run's boot only: whether it is over, read last before each send (_may_send), such as when a Run it was
        # booted for has dispatched since it began (serve/run_preboot.py stamps that, in whatever worker the Run
        # runs)
        self._stop_when = stop_when
        # a Run's boot only: when a renewal would land after the pool lets the container go (_may_send); None:
        # no limit known
        self._leaves_at: Optional[float] = None
        # A Run's boot's thread runs in a copy of the starting op's context, so each boot and renewal goes as
        # the op's own calls do: its user (rsi_core.mcp.user_client), a private operation's call guard and form
        # (mcp.observing_calls, kbox_client.private_mode_scope) and its deadline where it has one
        # (operation_budget; no build op sets one today), all context variables. The boundary is a
        # thread-local, so it is pinned by name (``pinned``). ktime's own boot keeps a plain thread.
        run = functools.partial(contextvars.copy_context().run, self._run) if for_run else self._run
        self.thread = threading.Thread(target=run, name="ktime-gpu-preboot", daemon=True)

    def stop(self) -> None:
        self.done.set()

    def _call(self, action: str) -> Optional[dict]:
        """``gpu_warm`` ``action`` -> its reply; a Run's boot answers None when it may not send it now."""
        args = {"action": action, "gpu_type": self.gpu_type}
        with _mcp.using(self.pinned):
            if self.for_run:
                return self._call_for_run(action, args)
            if _mcp.posture():
                args["posture"] = _mcp.posture()
            # a connection of its own: never queued behind or ahead of the capture's calls
            return _mcp.call("gpu_warm", args, timeout_s=CALL_TIMEOUT_S, keep_open=False)

    def _call_for_run(self, action: str, args: dict) -> Optional[dict]:
        """A Run's boot's send, under its pinned boundary -> the reply, or None when it may not go now."""
        from .. import kbox_client
        # A Run's boot can outlive its private operation (serve/run_preboot.answered), so it sends only while an
        # operation starting now could send GPU work, as far as the process has heard; it never asks the
        # KernelBox. Any wait comes first, and every condition to
        # send is checked last, before the request starts.
        if kbox_client.private_send_stopped():
            return None
        # the posture is the pinned boundary's (rsi_core.mcp.posture), so it holds here as well
        if _mcp.posture():
            args["posture"] = _mcp.posture()
        if not self._may_send(action):
            return None
        # A connection of its own, and one attempt: a resend after a failure would go 1.5 s or 3 s later
        # without the checks above, past a stop, the hold or the pool's window, so a
        # failed attempt is a failed boot. Its failure never marks the boundary down, which would refuse the Run
        # it boots for unsent for 30 s. And the attempt ends at the earlier of the
        # hold and, for a renewal, the pool's window (_send_by): that deadline bounds the connect, the TLS
        # handshake and the MCP initialize as well as the tools/call (rsi_core.mcp.call_async), so nothing is
        # sent past it but a tools/call already written.
        return _mcp.call("gpu_warm", args, timeout_s=CALL_TIMEOUT_S, keep_open=False,
                         deadline=self._send_by(action), resend=False, mark_down=False)

    def _send_by(self, action: str) -> float:
        """When (time.monotonic) a Run's boot's send must be over: the hold, and for a renewal the moment the
        pool lets the container go, when the last status read said (``_leaves_at``)."""
        if action == "boot" and self._leaves_at is not None:
            return min(self.until, self._leaves_at)
        return self.until

    def _may_send(self, action: str) -> bool:
        """A Run's boot's last check before a send: not stopped, inside the hold, for a renewal early enough to
        land before the pool lets the container go (``_leaves_at``, from the last status read), since a boot
        later than that bills a container after its Run or starts a second one, and its caller does not say it
        is over (``stop_when``), as it does once a Run it was booted for has dispatched since it began. Such a
        Run stops the boot: its own batch keeps the container from here, and a renewal beside it would only
        wait for a second one. A stop that comes while ``stop_when`` reads is caught too: whether the boot is
        stopped is the very last check."""
        now = time.monotonic()
        if self.done.is_set() or now >= self.until or \
                (action == "boot" and self._leaves_at is not None and now >= self._leaves_at):
            return False
        if self._stop_when is not None and self._stop_when():
            self.done.set()
            return False
        return not self.done.is_set()

    def _run(self) -> None:
        keep = KEEP_S
        try:
            while not self.done.is_set():          # released before a boot left: none goes
                t0 = time.monotonic()
                rep = self._call("boot")
                if rep is None:
                    return
                booted = time.monotonic()
                self.boots += 1
                if not rep.get("supported") or rep.get("posture_downgraded"):
                    return
                if self.done.wait(keep) or time.monotonic() >= self.until:
                    return
                st = self._call("status")
                if st is None or self.done.is_set() or not (st.get("warm") or st.get("backlog")):
                    return                         # released meanwhile, or the pool let it go
                if self.for_run and time.monotonic() >= self.until:
                    return                         # the hold ran out during the status read
                w = st.get("window_s")
                if self.for_run:
                    self._leaves_at = None                 # until this read names a window
                if isinstance(w, (int, float)) and not isinstance(w, bool):
                    # a renewal now (its call as slow as the last) would land after the container
                    # left: the floor, or slow reads
                    if w <= FLOOR_S or (st.get("warm") and not st.get("backlog") and
                                        time.monotonic() - booted + (booted - t0) >= w):
                        return
                    if self.for_run and st.get("warm") and not st.get("backlog"):
                        # a Run's boot checks the same bound again right before its renewal goes (_may_send)
                        self._leaves_at = booted + (w - (booted - t0))
                    keep = max(KEEP_S, min(KEEP_MAX_S, 0.4 * w))
        except Exception:                            # noqa: BLE001 - only an optimization
            return
        finally:
            self.done.set()                          # a later start() of its GPU type boots anew
