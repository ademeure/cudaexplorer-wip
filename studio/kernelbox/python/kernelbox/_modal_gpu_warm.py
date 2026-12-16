"""Keep-warm pool management, boot coordination, and idle-stop wiring for modal_sandbox."""
from __future__ import annotations

import importlib
import sys
import threading

from kerneltools.gpu_arch import modal_gpu_request as _modal_gpu_request

from .gpu_app_state import GPU_APP_NAME


def _ms():
    """The facade, kernelbox.modal_sandbox, imported here if no one has yet: a class that a container unpickles
    by value imports only the modules its methods name, which need not include the facade."""
    return sys.modules.get("kernelbox.modal_sandbox") or importlib.import_module("kernelbox.modal_sandbox")


_UNSUPPORTED_SET_RESET_WHY = (
    "untrusted posture runs on single-use containers; a keep-warm window has no effect there"
)
_SINGLE_USE_STOP = (
    "untrusted posture runs on single-use containers, each of which ends after its "
    "one input and reads no stop time, so there is no warm pool to stop"
)


def _warm_dict():
    ms = _ms()
    return ms.modal.Dict.from_name(ms.GPU_WARM_STATE_DICT, create_if_missing=True)


def _unsupported_posture(out: dict, why: str, **extra) -> dict:
    return {**out, **extra, "ok": True, "supported": False, "why": why}


def gpu_warm_window(keep_warm_s) -> int:
    """The window a keep_warm_s applies: itself, or Modal's 2 s floor under it. Raises
    KeepWarmOutOfRange for anything keep_warm_s_ok refuses."""
    ms = _ms()
    if not ms.keep_warm_s_ok(keep_warm_s):
        raise ms.KeepWarmOutOfRange(keep_warm_s)
    return max(ms.GPU_WARM_OFF_WINDOW_S, keep_warm_s)


def _gpu_warm_pool(posture: str, gpu_type: str | None):
    """-> (class name, method, a zero-argument maker of the pool's instance, GPU type, posture)."""
    ms = _ms()
    # A bare class is a different autoscaler pool: always bind the GPU.
    gpu_type = gpu_type or ms.DEFAULT_GPU
    class_name, method = ms.POSTURE_POOL.get(posture, ms.POSTURE_POOL["untrusted"])
    cls = ms.modal.Cls.from_name(GPU_APP_NAME, class_name).with_options(
        gpu=_modal_gpu_request(gpu_type))
    return class_name, method, cls, gpu_type, posture


def _gpu_pool_label(gpu_type: str | None) -> str:
    """A pool's GPU as Modal tells pools apart (parse_gpu_config): the type in upper case, and a
    count only past 1. So "rtx-pro-6000" (an admin may pass it as typed) and "RTX-PRO-6000" name
    one pool and one gpu_warm record, and a TrustedGpu container, which sees only Modal's form,
    finds it. "H100" is the strict "H100!" Modal is asked for (gpu_arch.modal_gpu_request)."""
    ms = _ms()
    name, sep, count = _modal_gpu_request(str(gpu_type or ms.DEFAULT_GPU).strip()).partition(":")
    name = name.upper()
    if not sep:
        return name
    try:
        n = int(count)
    except ValueError:
        return f"{name}:{count}"
    return name if n == 1 else f"{name}:{n}"


def _gpu_warm_key(class_name: str, gpu_type: str | None) -> str:
    return f"{class_name}:{_gpu_pool_label(gpu_type)}"


def _gpu_stop_key(class_name: str, gpu_type: str | None) -> str:
    """Where a pool's stop time lives in GPU_WARM_STATE_DICT: beside its window record, under a
    key of its own, so a set or reset never erases it."""
    return "stop:" + _gpu_warm_key(class_name, gpu_type)


def gpu_warm_set(*, posture: str, gpu_type: str | None, keep_warm_s) -> dict:
    """Apply a keep-warm window to ``posture``'s pool; ``supported: False`` for single-use pools."""
    ms = _ms()
    class_name, _method, cls, gpu_type, posture = _gpu_warm_pool(posture, gpu_type)
    window = gpu_warm_window(keep_warm_s)
    # keep_warm_s is the value asked for, and applied_window_s (window_s, for older readers) the
    # one Modal holds: 2 s for 0 or 1.
    out = {"posture": posture, "pool": class_name, "gpu_type": gpu_type,
           "keep_warm_s": keep_warm_s, "window_s": window, "applied_window_s": window}
    if posture not in ms._WARM_POSTURES:
        return _unsupported_posture(out, _UNSUPPORTED_SET_RESET_WHY)
    from . import gpu_app_state
    gpu_app_state.wait_ready(context="gpu_warm set")
    held = _held_window(cls().update_autoscaler(scaledown_window=window))
    rec = dict(out, applied_at=ms.time.time())
    try:
        _warm_dict()[_gpu_warm_key(class_name, gpu_type)] = rec
    except Exception as exc:  # the window is applied
        out["state_error"] = f"{type(exc).__name__}: {exc}"
    out.update({"ok": True, "supported": True, "applied_at": rec["applied_at"],
                "modal_window_s": held})
    return out


def gpu_warm_reset(*, posture: str, gpu_type: str | None) -> dict:
    """Put ``posture``'s pool back on the deploy's own window (KBOX_TRUSTED_GPU_IDLE_S) and drop its
    last-apply record, as a redeploy does: 0 is off (2 s), which a capture's renewals miss.
    ``supported: False`` for single-use pools."""
    ms = _ms()
    class_name, _method, cls, gpu_type, posture = _gpu_warm_pool(posture, gpu_type)
    default = ms.TRUSTED_GPU_SCALEDOWN
    out = {"posture": posture, "pool": class_name, "gpu_type": gpu_type, "keep_warm_s": None,
           "window_s": default, "applied_window_s": default, "window_source": "deploy default",
           "default_window_s": default}
    if posture not in ms._WARM_POSTURES:
        out.pop("default_window_s")
        return _unsupported_posture(
            out, _UNSUPPORTED_SET_RESET_WHY,
            window_s=ms.GPU_WARM_OFF_WINDOW_S,
            applied_window_s=ms.GPU_WARM_OFF_WINDOW_S)
    from . import gpu_app_state
    gpu_app_state.wait_ready(context="gpu_warm reset")
    held = _held_window(cls().update_autoscaler(scaledown_window=default))
    try:
        _warm_dict().pop(_gpu_warm_key(class_name, gpu_type), None)
    except Exception as exc:  # the window is applied; status reads the old record until a deploy
        out["state_error"] = f"{type(exc).__name__}: {exc}"
    out.update({"ok": True, "supported": True, "modal_window_s": held})
    return out


def gpu_warm_stop(*, posture: str, gpu_type: str | None, stop_at: "float | None" = None,
                  only_if_idle: bool = False) -> dict:
    """Stop ``posture``'s warm pool now (gpu_warm stop, mcp/pool_stop.py): write the pool's stop
    time, ``stop_at`` (the router's epoch, by default now), under its own key beside the window
    record. Each container of the pool reads it within about 2 s and ends itself at once unless it
    took work sent after it, and an input sent before it is refused by whichever container takes
    it (kernelbox._gpu_idle_stop, kernelbox._gpu_cancel). The window and the spend cap's records do
    not change. -> the pool's stats from just before (``was``: runners, running_inputs, backlog),
    ``stop_at`` and ``undated_boots`` (below). With ``only_if_idle``, a pool whose stats show an
    input running or waiting gets nothing written, and ``stop_at`` is None. Only TrustedGpu reads
    the stop time, so single-use pools answer ``supported: False``; and a call sent to a GPU app of
    an older deploy carries no send time, so no stop refuses it.

    The pool's own warm-up is nobody's work: the empty inputs gpu_warm boot sent from this process
    with a send time that Modal still holds (``_waiting_boots``) are not counted as waiting, and
    every stop takes them back, whichever caller's Start or capture sent them. Modal may still
    boot a container for one, which ends at once only when the boot was clearly sent before the
    stop (``_gpu_cancel.sent_before_stop``, by SKEW_MARGIN_S); else it refuses the boot by its
    mark but idles out its window (kernelbox._gpu_idle_stop). A warm container that took such a
    boot already judges its own hard stop by the boot's send time in the same way: a stop written
    within SKEW_MARGIN_S of the boot reads to it as work sent after the stop, and it stays up for
    its window. So a stop sent within SKEW_MARGIN_S of any boot this process sent with a send time,
    taken or not, first waits, at most SKEW_MARGIN_S, until that boot is clearly older, and only
    then reads the stats and writes the stop time, the moment it does: it is a stop pressed that
    much later, and every other caller keeps the whole margin for its clock. Boots sent from
    ``stop_at`` on (a Start pressed after the stop) are not its to take back, so it never refuses
    a call sent after ``stop_at``. The stop time is written first and the boots are taken back
    after it (``_gpu_cancel.cancel``: marked, then cancelled), so a stop whose write fails has
    taken nothing back. A later Start does not count a boot the stop time refuses, which Modal may
    hold for minutes, as a boot in flight (``_send_boot``).

    A boot with no send time, sent while ``gpu_app_state.own_build_ready`` was False (a GPU app of
    an older deploy, a router with no build, or one whose build record Modal dropped), is not the
    pool's own: the container that takes it reads neither its mark nor the stop time and stays up
    for its window. So it counts as an input waiting, which refuses a stop without force, and a
    stop that is written cancels it, as it cancels every call, but cannot refuse it.
    ``undated_boots`` counts the ones this process held, which a container may have taken or may
    still take. Each is polled once after the cancels (``_take_back``), so one a container took is
    not counted again by a later stop, while one whose poll failed or did not answer in time is
    kept and counted again. ``own_boots`` says how many boots counted as the pool's own.

    After its wait, a stop holds its reply at most STOP_RPC_S for Modal, besides the write: the
    stats read, the polls of the boots it may take back and the take-back share that time. A
    stats read that fails or does not answer in time refuses a stop ``only_if_idle``, which then
    raises with nothing written (pool_stop answers stop_failed), and is said in ``stats_error``
    otherwise. A boot whose poll does not answer in time is kept but not counted, as one whose
    poll failed: a plain stop then counts its input as someone's, and the stop time refuses it.
    A take-back still running at the deadline goes on in its own thread. The write is not bounded,
    since whether it was written decides the reply."""
    ms = _ms()
    class_name, method, cls, gpu_type, posture = _gpu_warm_pool(posture, gpu_type)
    out = {"posture": posture, "pool": class_name, "gpu_type": gpu_type}
    if posture not in ms._WARM_POSTURES:
        return _unsupported_posture(out, _SINGLE_USE_STOP)
    stop_at = ms.time.time() if stop_at is None else float(stop_at)
    # Only boots registered before the stats read may explain its backlog: one whose spawn
    # returns later may be newer than someone else's input that the read counted.
    key = _gpu_warm_key(class_name, gpu_type)
    with ms._BOOT_LOCK:
        held = list(ms._BOOTS.get(key, ()))
    sent = [b for b in held if b[1] is not None and b[1] < stop_at - ms._BOOT_STOP_PAST_S]
    undated = [b for b in held if b[1] is None]
    # Every boot sent within the margin is waited for, one a warm container took already included
    # (docstring), so the wait needs no poll.
    newest = max((b[1] for b in sent), default=None)
    if newest is not None:
        stop_at = max(stop_at, newest + ms._gpu_cancel.SKEW_MARGIN_S + ms._BOOT_STOP_PAST_S)
        ms._sleep(max(0.0, stop_at - ms.time.time()))
    deadline = ms.time.monotonic() + ms.STOP_RPC_S
    st, why = ms._gpu_cancel._bounded(lambda: getattr(cls(), method).get_current_stats(),
                                      ms.STOP_RPC_S, "stats", object())
    if why is None:
        was = {"runners": st.num_total_runners, "running_inputs": st.num_running_inputs,
               "backlog": st.backlog}
    elif only_if_idle:              # a stop that must not touch a busy pool cannot tell
        raise RuntimeError(f"the pool's stats read failed ({why})")
    else:
        was = {"runners": None, "running_inputs": None, "backlog": None}
        out["stats_error"] = why
    # polled after the stats, so a boot a container took meanwhile counts as someone's input
    # waiting, which refuses the stop, rather than the other way round
    own = _waiting_boots(key, sent, deadline)
    out["own_boots"] = len(own)
    if only_if_idle and (was["running_inputs"] or (was["backlog"] or 0) > len(own)):
        return dict(out, ok=True, supported=True, stop_at=None, was=was)
    _warm_dict()[_gpu_stop_key(class_name, gpu_type)] = stop_at
    # Neither a cancel nor a poll that stalls holds the reply past the deadline:
    # the take-back goes on in its thread.
    take_back = threading.Thread(target=_take_back, args=(key, own, undated), daemon=True,
                                 name="gpu-warm-take-back")
    try:
        take_back.start()
    except RuntimeError:            # no thread to run it on, nor then any for its RPCs
        _take_back(key, own, undated)
    else:
        take_back.join(max(0.0, deadline - ms.time.monotonic()))
    return dict(out, ok=True, supported=True, stop_at=stop_at, was=was,
                undated_boots=len(undated))


def _take_back(key: str, own: list, undated: list) -> None:
    """A written stop's take-back of the boots this process held for pool ``key``
    (gpu_warm_stop): each of the pool's own (``own``) and each with no send time (``undated``) is
    marked and cancelled (``_gpu_cancel.cancel``, each RPC within its CANCEL_WAIT_S), and only then
    is each with no send time polled, all within CANCEL_WAIT_S, so a poll that stalls holds no
    cancel. The poll forgets the ones a container took; one whose poll
    did not answer in time is kept, and a later stop counts it again."""
    ms = _ms()
    for call, _ in own + undated:
        ms._gpu_cancel.cancel(call, single_use=False)
    if undated:
        _waiting_boots(key, undated, ms.time.monotonic() + ms._gpu_cancel.CANCEL_WAIT_S)


def _read_recent_stop(out: dict, class_name: str, gpu_type: str | None) -> None:
    """Add ``stop_at`` to a status reply when the pool was stopped in the last STOP_SHOWN_S."""
    ms = _ms()
    try:
        stop_at = _warm_dict().get(_gpu_stop_key(class_name, gpu_type))
    except Exception:  # noqa: BLE001 - the stats and the window still answer
        return
    if isinstance(stop_at, (int, float)) and not isinstance(stop_at, bool) \
            and 0 <= ms.time.time() - stop_at < ms.STOP_SHOWN_S:
        out["stop_at"] = stop_at


def _held_window(settings) -> int | None:
    """The scaledown window Modal holds for a pool, from ``update_autoscaler``'s answer (the
    pool's settings after the call, a FunctionAutoscalerSettings), or None when it names none."""
    w = getattr(settings, "scaledown_window", None)
    return w if isinstance(w, int) and not isinstance(w, bool) else None


def gpu_warm_boot(*, posture: str, gpu_type: str | None) -> dict:
    """Start a container of ``posture``'s pool now for a run about to come (a ktime capture still
    building its shards), outside the GPU queue: one empty input, which a container that is up takes
    at once (renewing its idle window) and a pool with none boots one for. Nothing is spawned while
    an input already waits there (a boot in flight) or within BOOT_SPACING_S of the pool's last boot.
    A boot this process sent that the pool's stop time refuses (sent clearly before it) is no boot
    in flight: Modal may hold it for minutes, and the container that takes it refuses it
    and ends at once, so it warms nothing (``_refused_boots``). That holds only while this process
    still holds the boot and its read of the stop time and its poll of the boot succeed, so after a
    router restart or a scale to zero, for a boot another process sent, or when the read or a poll
    fails, such a boot still counts as in flight. A reply with ``spawned: False`` says why in
    ``held_by``, in this order: "recent_boot" (a boot of the pool went out within BOOT_SPACING_S,
    or after this Start read the pool's stats, or was still going out when it read them),
    "input_waiting" (an input that no stop refuses waits there, a live boot or someone's run, even
    when every boot a failed check could not judge is taken for a refused one) or "check_failed"
    (the stop time's read or a boot's poll failed, and the inputs waiting may all be refused
    boots, which then count as in flight). Single-use pools: ``supported: False``."""
    ms = _ms()
    class_name, method, cls, gpu_type, posture = _gpu_warm_pool(posture, gpu_type)
    out = {"posture": posture, "pool": class_name, "gpu_type": gpu_type}
    if posture not in ms._WARM_POSTURES:
        return _unsupported_posture(
            out, "untrusted posture runs on single-use containers: a container "
                 "booted ahead would serve nothing else")
    return _send_boot(out, cls, method, class_name, gpu_type)


def _send_boot(out: dict, cls, method: str, class_name: str, gpu_type: str | None) -> dict:
    """``gpu_warm_boot``'s calls to Modal: the pool's stats, then its empty input if one may go."""
    ms = _ms()
    from . import gpu_app_state
    verdict, app_info = gpu_app_state.check()
    if verdict != "go":
        return dict(out, ok=True, supported=True, booting=False,
                    gpu_app=dict(app_info, app=gpu_app_state.GPU_APP_NAME))
    fn = getattr(cls(), method)
    key = _gpu_warm_key(class_name, gpu_type)
    # The boots registered before the stats read, and when: one of them that still waits at a poll
    # after the read was in the backlog the read counted, but a boot claimed after this moment, or
    # claimed before it and still being sent (_SPAWNING), may not have been, so either holds this
    # Start back as a recent boot (below).
    with ms._BOOT_LOCK:
        dated = [b for b in ms._BOOTS.get(key, ()) if b[1] is not None]
        read_at = ms.time.monotonic()
        spawning = key in ms._SPAWNING
    st = fn.get_current_stats()
    refused, unknown = (_refused_boots(class_name, gpu_type, dated) if st.backlog and dated
                        else (0, 0))
    with ms._BOOT_LOCK:
        # The decision is taken here, after the stop time's read and the polls, which may be slow.
        # A boot of the pool claimed since read_at, however long ago, or claimed before it and
        # still being sent then, counts as recent, since the stats read may not have counted it
        #. So of two Starts of this
        # process, one spawns beside the other's boot only when that boot was registered before
        # its snapshot, and so sent before its stats read, which counts it while Modal holds it.
        # A boot another process sent is not seen here. The prune below keeps the record of a
        # boot claimed since read_at.
        now = ms.time.monotonic()
        if len(ms._BOOT_LAST) > ms._BOOT_LAST_MAX:
            for old in [k for k, t in ms._BOOT_LAST.items()
                        if now - t >= ms.BOOT_SPACING_S and t < read_at]:
                del ms._BOOT_LAST[old]
            # with them the boots of keys no longer spaced, also of a spawn that returned after
            # its key went, so neither grows past the keys in use
            for old in [k for k in ms._BOOTS if k not in ms._BOOT_LAST]:
                del ms._BOOTS[old]
        last = ms._BOOT_LAST.get(key, -ms.BOOT_SPACING_S)
        recent = now - last < ms.BOOT_SPACING_S or last >= read_at or spawning
        spawned = st.backlog <= refused and not recent
        if spawned:
            # marked with the claim, under one lock, so no Start's snapshot falls between them
            ms._BOOT_LAST[key] = now
            ms._SPAWNING.add(key)
    if spawned:
        # Everything between the claim and the spawn's return is in this try, so whatever raises
        # there, a BaseException before the spawn too, takes the mark and the claim back: a mark
        # left behind held every later Start of the pool back as recent_boot until a restart
        #.
        try:
            # A boot says when it was sent, as a run does, so a container that takes it after a
            # stop of the pool refuses it (_gpu_cancel.refusal); only a GPU app of this router's
            # own deploy takes the argument.
            sent = {"spawned_at": ms.time.time()} if gpu_app_state.own_build_ready() else {}
            call = fn.spawn([], **sent)
        except BaseException:
            with ms._BOOT_LOCK:                   # no boot went out: the next one may
                ms._SPAWNING.discard(key)
                if ms._BOOT_LAST.get(key) == now:
                    ms._BOOT_LAST[key] = last
            raise
        with ms._BOOT_LOCK:
            ms._SPAWNING.discard(key)
            sent_here = ms._BOOTS.setdefault(key, [])
            sent_here.append((call, sent.get("spawned_at")))
            del sent_here[:-ms._BOOTS_PER_POOL]
        if not st.num_total_runners:   # a warm pool takes it at once: nothing to expire
            expiry = threading.Timer(ms.BOOT_EXPIRY_S, _boot_expire, (call,))
            expiry.daemon = True
            expiry.start()
    reply = dict(out, ok=True, supported=True, booting=True, spawned=spawned,
                 runners=st.num_total_runners, backlog=st.backlog)
    if not spawned:
        # a cause that holds whatever the failed checks would have found comes before them
        #
        reply["held_by"] = ("recent_boot" if recent
                            else "input_waiting" if st.backlog > refused + unknown
                            else "check_failed")
    return reply


def _waiting_boots(key: str, boots: list, deadline: float) -> list:
    """Of ``boots``, (FunctionCall, spawned_at) pairs this process sent to pool ``key``, oldest
    first, the ones Modal still holds for a container. Each is polled once (``_boot_waits``), in a
    thread of ``_gpu_cancel._bounded``, newest first, and all the polls end by ``deadline`` (a
    time.monotonic time). One that was taken is forgotten, and one whose poll fails, has not
    answered by the deadline or is not sent for want of time, or that ended otherwise, is kept but
    not counted, so a backlog it might explain still keeps a plain stop off the pool, and a Start
    from sending another boot (``_send_boot``).

    Newest first, because the newest is the one a caller usually asks about (the boot of the
    Start just before a stop, or the one a stop just took back), while the oldest are mostly
    capture renewals that warm containers took long ago, which no poll has seen since a Start
    with nothing waiting polls none. Polled oldest first, a full list (_BOOTS_PER_POOL) used up
    the time before the newest, so a plain stop right after a Start was refused for the Start's
    own boot, and a Start after a take-back said check_failed. A budget
    that runs out leaves the oldest unpolled, kept for a later poll."""
    ms = _ms()
    waiting, taken = [], []
    for boot in reversed(boots):
        left = deadline - ms.time.monotonic()
        if left <= 0:
            break                           # the rest, the oldest, are kept, not counted
        waits, why = ms._gpu_cancel._bounded(lambda call=boot[0]: _boot_waits(call), left, "poll",
                                             id(boot[0]))
        if why is not None:
            continue                        # no answer in time: kept, not counted
        if waits:
            waiting.append(boot)
        elif waits is not None:
            taken.append(boot)
    with ms._BOOT_LOCK:
        left = [b for b in ms._BOOTS.get(key, ()) if b not in taken]
        if left:
            ms._BOOTS[key] = left
        else:
            ms._BOOTS.pop(key, None)
    return waiting


def _refused_boots(class_name: str, gpu_type: str | None, boots: list) -> "tuple[int, int]":
    """How many of ``boots`` (this process's to that pool, each with a send time) Modal still holds
    that the pool's stop time refuses, read as a container reads it: one Dict read, then one poll
    per such boot. The container that takes one refuses it and ends at once
    (``_gpu_cancel.sent_before_stop``, kernelbox._gpu_idle_stop), so it warms nothing. -> (that
    many, how many of ``boots`` it could not judge: all of them when the read failed, else the
    refused ones whose poll failed). The read is bounded as a container's own read of the stop time
    is (``_gpu_cancel._bounded``, in a thread of the stop-time reads' cap), and the read and the
    polls together end within MARK_WAIT_S, so neither a hung Dict nor a hung poll holds the
    Start's thread or its spend reservation longer than that. The pool's stats read before them
    (``_send_boot``) has no bound of its own. A read that fails or does not answer in time counts
    none, and a boot whose poll fails or does not answer in time is not counted
    (``_waiting_boots``), so the backlog still keeps a Start from sending another boot."""
    ms = _ms()
    deadline = ms.time.monotonic() + ms._gpu_cancel.MARK_WAIT_S
    stop_key = _gpu_stop_key(class_name, gpu_type)
    # a key of its own, so one Start never waits on another one's read
    stop_at, why = ms._gpu_cancel._bounded(
        lambda: _warm_dict().get(stop_key),
        ms._gpu_cancel.MARK_WAIT_S, "stop_read", object())
    if why is not None:
        print(f"[gpu_warm] the pool's stop time read failed ({why}), so a boot it may refuse "
              "counts as in flight", file=sys.stderr, flush=True)
        return 0, len(boots)
    refused = [b for b in boots if ms._gpu_cancel.sent_before_stop(b[1], stop_at)]
    if not refused:
        return 0, 0
    key = _gpu_warm_key(class_name, gpu_type)
    waiting = _waiting_boots(key, refused, deadline)
    with ms._BOOT_LOCK:
        kept = ms._BOOTS.get(key, ())
        unknown = sum(b in kept and b not in waiting for b in refused)  # neither waiting nor taken
    return len(waiting), unknown


def _boot_waits(call) -> "bool | None":
    """Whether a boot is still in Modal's queue, by one poll (FunctionCall.get with timeout 0, one
    RPC): True while it has no output, False once it answered or its output expired, None when
    the poll fails or the call ended otherwise. Only the builtin TimeoutError that Modal 1.5's
    poll itself raises means no output yet (modal._functions._Invocation.poll_function); Modal
    turns an RPC's own timeout into its ConnectionError. modal.exception.TimeoutError is not the
    builtin and is no such sign: FunctionTimeoutError, a call that ran out of time, is one."""
    ms = _ms()
    try:
        call.get(timeout=0)
    except ms.modal.exception.OutputExpiredError:
        return False
    except TimeoutError as exc:
        return True if _raised_by_the_poll(exc) else None
    except Exception as exc:  # noqa: BLE001 - not known to wait, so not the pool's own
        print(f"[gpu_warm] a boot's poll failed ({type(exc).__name__}: {str(exc)[:200]}), so "
              "a stop counts it as someone's input", file=sys.stderr, flush=True)
        return None
    return False


def _raised_by_the_poll(exc: BaseException) -> bool:
    """Whether a builtin TimeoutError is Modal's poll saying "no output yet" (raised in its
    poll_function) rather than the boot's own failure, which Modal re-raises from its output as
    it was raised remotely. Should a later Modal rename the function, no boot counts as waiting,
    which keeps plain stops off the pool, and the test that pins the installed Modal fails."""
    tb = exc.__traceback__
    while tb is not None and tb.tb_next is not None:
        tb = tb.tb_next
    return tb is not None and tb.tb_frame.f_code.co_name == "poll_function"


def _boot_expire(call) -> None:
    """Cancel a boot's empty input: a no-op once a container took it. A boot that carries its
    spawned_at reads its cancel mark when a container takes it late, so it is marked first, as a
    run's cancel is (_gpu_cancel.cancel, which never raises)."""
    _ms()._gpu_cancel.cancel(call, single_use=False)


def trusted_idle(gpu_type: str | None) -> int:
    """How many containers of that TrustedGpu pool are up with no input running now (control-plane
    stats, which wake nothing). The spend cap charges a longer window once for each, because a
    running one's dispatch pays it when it ends (mcp/spend.py)."""
    _class_name, method, cls, _gpu_type, _posture = _gpu_warm_pool("trusted", gpu_type)
    st = getattr(cls(), method).get_current_stats()
    return max(0, st.num_total_runners - st.num_running_inputs)


def gpu_warm_status(*, posture: str, gpu_type: str | None) -> dict:
    """Whether a container of that pool is alive (control-plane stats, nothing woken) and the last
    applied window."""
    ms = _ms()
    class_name, method, cls, gpu_type, posture = _gpu_warm_pool(posture, gpu_type)
    out = {"posture": posture, "pool": class_name,
           "gpu_type": gpu_type,
           "supported": posture in ms._WARM_POSTURES}
    from . import gpu_app_state
    verdict, app_info = gpu_app_state.check()
    if verdict != "go":
        out.update({"ok": True, "warm": False, "runners": 0, "running_inputs": 0,
                    "backlog": 0, "gpu_app": dict(app_info, app=gpu_app_state.GPU_APP_NAME)})
        return out
    st = getattr(cls(), method).get_current_stats()
    out.update({"warm": st.num_total_runners > 0,
                "runners": st.num_total_runners,
                "running_inputs": st.num_running_inputs,
                "backlog": st.backlog})
    default_s = ms.TRUSTED_GPU_SCALEDOWN if posture == "trusted" else 2
    try:
        out.update(ms._gpu_warm_in_force(class_name, gpu_type, default_s))
    except Exception as exc:
        out["state_error"] = f"{type(exc).__name__}: {exc}"
        out.update(_gpu_warm_deploy_default(default_s))
    # the window in force, under the name a set reply gives it (window_s stays for older readers)
    out["applied_window_s"] = out.get("window_s")
    if posture in ms._WARM_POSTURES:
        # the deploy's own window, which a client's "default" choice means even while another
        # window is in force (KernelScope labels its default with it)
        out["default_window_s"] = default_s
        _read_held_window(out, cls)
        _read_recent_stop(out, class_name, gpu_type)
    out["ok"] = True
    return out


def _read_held_window(out: dict, cls) -> None:
    """Add the window Modal really holds for the pool to a status reply, beside ``window_s``,
    the last apply (or the deploy default) that a container's own idle stop uses. An
    ``update_autoscaler`` that sets nothing changes nothing and answers the pool's settings, so a
    window that a deploy, another client or a lost record changed reads as it is."""
    ms = _ms()
    got: dict = {}

    def read() -> None:
        try:
            got["held"] = _held_window(cls().update_autoscaler())
        except Exception as exc:  # noqa: BLE001 - the stats and the record still answer
            got["error"] = f"{type(exc).__name__}: {exc}"

    reader = threading.Thread(target=read, name="gpu-warm-window-read", daemon=True)
    reader.start()
    reader.join(ms.HELD_WINDOW_READ_S)
    if reader.is_alive() or "error" in got:
        out["modal_window_error"] = got.get(
            "error", f"Modal did not say the pool's window within {ms.HELD_WINDOW_READ_S:g} s")
        return
    held = got.get("held")
    out["modal_window_s"] = held
    w = out.get("window_s")
    # After a failed record read window_s is the deploy default, but a container's idle stop keeps
    # the last window it read, so a difference says nothing then.
    if held is not None and isinstance(w, (int, float)) and not isinstance(w, bool) \
            and held != w and "state_error" not in out:
        out["window_mismatch"] = (
            f"Modal holds a {held} s window for this pool, but window_s, which a container's "
            f"own idle stop uses, is {w:g} s: a deploy, another client or a lost record changed "
            f"one of them. A container asks to stop once idle for window_s, and Modal's own "
            f"window can end it too.")


def _gpu_warm_deploy_default(default_s) -> dict:
    return {"keep_warm_s": None, "window_s": default_s, "applied_at": None,
            "window_source": "deploy default"}


def _gpu_warm_in_force(class_name: str, gpu_type: str | None, default_s) -> dict:
    """The window in force for one pool, the one rule gpu_warm status and a TrustedGpu
    container's idle stop both read: the last gpu_warm set unless the GPU app was deployed since,
    else ``default_s``. Raises when the record cannot be read."""
    ms = _ms()
    rec = _warm_dict().get(_gpu_warm_key(class_name, gpu_type))
    if isinstance(rec, dict) and not _reset_by_deploy(rec):
        # The last apply, not a live read: a redeploy resets the autoscaler.
        return {"keep_warm_s": rec.get("keep_warm_s"), "window_s": rec.get("window_s"),
                "applied_at": rec.get("applied_at"), "window_source": ms._LAST_APPLY}
    return _gpu_warm_deploy_default(default_s)


def _reset_by_deploy(rec: dict) -> bool:
    """A window applied before the GPU app's last deploy: that deploy put the pool back on the
    deploy default, whatever the record says. Unknown (no deploy record, a failed read): no."""
    at = rec.get("applied_at")
    if not isinstance(at, (int, float)):
        return False
    ready = _ms().gpu_app_ready_at()
    return ready is not None and at < ready


def gpu_app_ready_at() -> "float | None":
    """When the GPU app's last deploy went ready (wall time), which put every pool back on the
    deploy's window; None when that cannot be told (no deploy record, a failed read). The spend
    cap's windows follow the same rule (mcp/spend.py)."""
    from . import gpu_app_state
    try:
        dep = gpu_app_state.last_ready()
    except Exception:  # noqa: BLE001 - cannot tell: the record stands
        return None
    ready = (dep.get("ready_at") or dep.get("at")) if dep else None
    return ready if isinstance(ready, (int, float)) and not isinstance(ready, bool) else None


def _container_gpu_type() -> tuple:
    """This container's pool GPU, as the router's ``with_options(gpu=...)`` bound it, in
    _gpu_pool_label's form, and where that came from. Modal hands the container the bound
    definition: on kg-runspeed4 an RTX-PRO-6000 container read RTX-PRO-6000 there under a
    B200 decorator default, and found the 2 s window gpu_warm set had stored for it. An SDK without
    these names falls back to DEFAULT_GPU, the decorator's own."""
    ms = _ms()
    try:
        from modal._runtime.container_io_manager import _ContainerIOManager
        io = _ContainerIOManager._singleton
        cfg = io.function_def.resources.gpu_config if io is not None else None
        gpu = str(cfg.gpu_type) if cfg is not None and cfg.gpu_type else ""
        count = int(cfg.count or 1) if gpu else 1
    except Exception:  # noqa: BLE001 - an SDK without these names
        gpu, count = "", 1
    if gpu:
        return (_gpu_pool_label(gpu if count == 1 else f"{gpu}:{count}"),
                "GPU type from the function definition")
    return (_gpu_pool_label(ms.DEFAULT_GPU),
            "GPU type DEFAULT_GPU, as the function definition names none")


def _trusted_idle_window(gpu_type: str) -> tuple:
    """(window_s, source) in force for this TrustedGpu pool, as gpu_warm status reads it."""
    ms = _ms()
    w = ms._gpu_warm_in_force("TrustedGpu", gpu_type, ms.TRUSTED_GPU_SCALEDOWN)
    return w["window_s"], ("gpu_warm set" if w["window_source"] == ms._LAST_APPLY
                           else ms._IDLE_DEFAULT_SOURCE)


def _stop_this_container() -> None:
    # Graceful (modal 1.5.5: ContainerStop with graceful=True): an input Modal hands over after it
    # still runs, and the container exits, running _exit, when its wait for the next input ends.
    from modal.experimental import stop_fetching_inputs
    stop_fetching_inputs()


def _hard_stop_this_container() -> bool:
    """End this container at once after a stop of its pool (gpu_warm stop), where a graceful stop
    takes about 13 s. A hard stop may not run _exit, so IdleStop first gives the commits a call left
    behind the same bounded drain _exit gives them (its ``drain``). -> True when Modal took it, or
    False when Modal refused it and the graceful stop was asked instead, which lets running inputs
    finish; raises only when both fail."""
    try:
        # modal 1.5.5 has no public call for this: stop_fetching_inputs sends the same request
        # with graceful=True (modal/_runtime/container_io_manager.py)
        from modal._runtime.container_io_manager import _ContainerIOManager
        from modal._utils.async_utils import synchronizer
        from modal_proto import api_pb2

        @synchronizer.create_blocking
        async def stop_now():
            io = _ContainerIOManager._singleton
            if io is None:
                raise RuntimeError("not inside a Modal container")
            await io._client.stub.ContainerStop(
                api_pb2.ContainerStopRequest(task_id=io.task_id, graceful=False))
        stop_now()
        return True
    except Exception as exc:  # noqa: BLE001 - a graceful stop still ends it, about 13 s later
        print(f"[trusted_gpu] the hard stop failed ({type(exc).__name__}: {str(exc)[:200]}); "
              "asking for a graceful one", file=sys.stderr, flush=True)
    _ms()._stop_this_container()
    return False


def _trusted_pool_stop_at(gpu_type: str):
    """When this TrustedGpu pool was last stopped (gpu_warm_stop), or None. Raises when the record
    cannot be read."""
    return _warm_dict().get(_gpu_stop_key("TrustedGpu", gpu_type))


def _trusted_idle_stop():
    """A TrustedGpu container's IdleStop, its threads started only inside a Modal container."""
    ms = _ms()
    from ._gpu_idle_stop import IdleStop
    gpu_type, where = _container_gpu_type()
    idle = IdleStop(default_s=ms.TRUSTED_GPU_SCALEDOWN, default_source=ms._IDLE_DEFAULT_SOURCE,
                    read_window=lambda: _trusted_idle_window(gpu_type),
                    stop=ms._stop_this_container,
                    read_stop_at=lambda: _trusted_pool_stop_at(gpu_type),
                    hard_stop=ms._hard_stop_this_container, drain=ms._drain_commits_at_exit,
                    pool=f"TrustedGpu:{gpu_type} ({where})")
    if not ms.modal.is_local():
        idle.start()
    return idle
