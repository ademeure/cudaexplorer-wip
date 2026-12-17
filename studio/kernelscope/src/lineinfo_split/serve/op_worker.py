"""The lane's op worker process: one warm, killable subprocess that runs ops one at a time,
so heavy module state (the scheduler-of-record load, the torch import) is paid once."""
from __future__ import annotations

import atexit
import contextlib
import faulthandler
import json
import os
import resource                    # imported before _reaped needs it: os.wait4 builds its reply with it
import signal
import sys
import threading
from rsi_core import forksafe
import time
from multiprocessing.reduction import ForkingPickler as _ForkingPickler
from typing import Any, Optional, Tuple

from rsi_core import serve_mode

from .. import abi as _abi
from .. import box_level
from .. import items as _items
from .. import product_cache, stages
from . import artifact_parse as _artifact_parse
from . import background_work
from .op_kernels import kernels_of as _kernels_of
from . import fastload_status as _fastload_status
from . import op_stop, phased
from .lanes import (GUEST_LANES, GUEST_SLOTS, UPGRADE_OPS, _LANE_MISC, _LANE_SASSDUMP, _PAGE_LANE_SUFFIX,
                    _SIDE_LANE_SUFFIXES)
from .stage_ledger import _SKIP_OPS as _NO_LEDGER_OPS
from .validate import (_OpConfig, _exc_payload, _sanitize_name, compile_only_words, ktime_check_asked,
                       plan_only_flag, refuse)
from rsi_core import mcp as _mcp


def workers_sandboxed() -> bool:
    """Whether this serve's op workers, and the warm parent they fork from, install the tool sandbox:
    the serve's own rule (startup.tool_sandbox_choice) on the KSCOPE_TOOL_SANDBOX it wrote, where a
    public serve told "off" (refused at start) counts as on."""
    from .server import public_switch
    from .startup import tool_sandbox_choice
    on, _ = tool_sandbox_choice("127.0.0.1", public_switch(), os.environ.get("KSCOPE_TOOL_SANDBOX"))
    return on is not False


def _enable_tool_sandbox(*, force=False) -> None:
    """In a normal serve's op worker, install the tool sandbox (toolbox.py) when the serve turned it
    on, so every compiler and tool the worker starts reads only the toolkit, the system compiler dirs,
    the probe headers and (per op) the one kernel it is about. The serve decides once at start and
    writes ``KSCOPE_TOOL_SANDBOX`` as 1 or 0 (startup.py:serve), and the worker inherits that one
    value. A worker whose serve wrote nothing (one made by make_server directly) sandboxes when the serve
    is public, so that path fails closed too. ``force`` sandboxes whatever the serve chose: a person's warm
    parent and a guest build's worker, which compiles a stranger's source on every serve. A host that cannot
    sandbox fails closed: the worker exits rather than run tools unconfined."""
    if not force and not workers_sandboxed():
        return
    from .. import toolbox
    from .tool_roots import tool_read_roots
    try:
        toolbox.enable_local(tool_read_roots())
    except toolbox.ToolboxUnavailable as e:
        sys.stderr.write(f"op-worker: refusing to start without the tool sandbox: {e}\n")
        sys.stderr.flush()
        os._exit(2)


def _op_tool_scope(cfg, body, op_label=None):
    """Narrow the tool sandbox to this op's one kernel (toolbox.op_scope): read and write only
    ``<workdir>/<name>`` and the kernel's own temp dir, which is the tools' TMPDIR. A project op about
    one target (``op_label``: project_build, its upgrade, project_run, project_trace) names a project
    and a target instead of a kernel, and gets that target's artifact folder: without it nvcc could
    write no output there. A no-op when the sandbox is off or the op is about no kernel."""
    from .. import toolbox
    kdir = _op_kernel_dir(cfg, body)
    if kdir is None and toolbox.sandboxed():
        from .project2 import one_target_artifact
        kdir = _op_kernel_dir(cfg, {"name": one_target_artifact(cfg, op_label, body)})
    if kdir is None:
        return contextlib.nullcontext()
    # The roots are set as path strings now, but the launcher applies the Landlock rule when a tool is
    # actually spawned, by which time a build op has created <workdir>/<name>; so we do NOT create the
    # dir here (that would leave a stray directory for an op refused before it builds, e.g. a bad
    # arch). A build's tools write their temp in a dir of the kernel's own outside its dir
    # (toolbox._op_tmp), because the split-first freshness record (recompile_phased), buildmemo's include
    # guards and entries' parse memo list the kernel dir, and nvcc's passing tmpxft files there lost a
    # build's proof upgrade.
    return toolbox.op_scope(read_dirs=[kdir], write_dirs=[kdir], own_tmp=kdir)


def _starting_tool_scope(cfg):
    """The tool sandbox of a starting-kernels install (``tutorial_offer {starting: true}``, tutorial_ops.py), the
    owner's (a new person's serve imports the front's bake instead, starting_bake.py): its one child builds the
    release's own sources into this store, the set's kernels and their twins, so it and the tools it starts read
    and write this store's work and data dirs, with their temp dir in the work dir. The op names no kernel, and
    the base sandbox, which can write nothing, refused every build there. A no-op when the sandbox is off."""
    from .. import toolbox
    work, data = os.path.realpath(cfg.workdir), os.path.realpath(cfg.data_dir)
    tmp = os.path.join(work, ".starting-tmp")
    os.makedirs(tmp, exist_ok=True)
    return toolbox.op_scope(read_dirs=[work, data], write_dirs=[work, data], tmpdir=tmp)


def _twin_tool_scope(cfg, name: str, twin: str):
    """The tool sandbox for building ``name``'s reference twin ``twin`` (inline_sass_ref): its tools write
    only ``<workdir>/<twin>`` and its temp dir, and read the kernel's own dir too, whose include dirs a
    tree's twin compiles with. An op is scoped to the kernel it names, which grants nothing of its twin's,
    so without this the twin's compiler could not read its own source. A no-op when the sandbox is
    off."""
    from .. import toolbox
    kdir, tdir = _op_kernel_dir(cfg, {"name": name}), _op_kernel_dir(cfg, {"name": twin})
    if tdir is None:
        return contextlib.nullcontext()
    return toolbox.op_scope(read_dirs=[d for d in (kdir, tdir) if d], write_dirs=[tdir], own_tmp=tdir)


def _op_kernel_dir(cfg, body):
    """The one kernel directory an op may read and write when the tool sandbox is on: ``<workdir>/<name>``
    for the op's own kernel, or None when the op names none (it then compiles nothing). The name is
    validated the way every op validates it, and the real path must be strictly BELOW the work dir, so
    a crafted name, a symlink that points at the work dir itself, or one that escapes it cannot widen
    the sandbox to another kernel or to the whole work dir."""
    if not isinstance(body, dict):
        return None
    name = body.get("name")
    workdir = getattr(cfg, "workdir", None)
    if not name or not workdir:
        return None
    try:
        name = _sanitize_name(name)
    except Exception:
        return None
    root = os.path.realpath(workdir)
    d = os.path.join(root, name)
    real = os.path.realpath(d)
    # strictly below root: equality (a symlink <workdir>/alias -> <workdir>) would grant the whole
    # work dir, and a real path outside root is an escape
    if real == root or not (real + os.sep).startswith(root + os.sep):
        return None
    return real


def _launches_nothing(op_name: str, body: dict) -> bool:
    """Is this request a preview, by the rule its own handler applies?  sassrun reads
    ``dry_run``; ktime and sass_trace read ``plan_only`` (``dry_run`` its alias) and refuse
    a disagreement, which launches nothing either; a ktime check never launches."""
    if op_name == "sassrun":
        return body.get("dry_run") is True
    if op_name == "ktime" and ktime_check_asked(body):
        return True
    if op_name in ("ktime", "sass_trace"):
        value, refusal = plan_only_flag(body)
        return refusal is not None or value is True
    return False


def _prefetches_gpu_lease(op_name: str, body: Any) -> bool:
    """Ask for the cooperative GPU lease up front, except for a preview or the collect of
    an early run's filed result: draining the co-tenant for those buys nothing."""
    from .. import kbox_client as _kc
    if op_name not in _kc.GPU_LEASE_PREFETCH_OPS:
        return False
    return not (isinstance(body, dict)
                and (_launches_nothing(op_name, body)
                     or body.get("early_run_token") is not None))


def _op_sleep(cfg: _OpConfig, body: dict) -> Tuple[int, dict]:
    """Test-only stub op: sleep `seconds`, then succeed."""
    time.sleep(float(body.get("seconds", 30.0)))
    return 200, {"ok": True, "stage": "done", "slept": True,
                 "name": _sanitize_name(body.get("name", ""))}


def _op_progress_probe(cfg: _OpConfig, body: dict) -> Tuple[int, dict]:
    """Test-only stub op: report ``body["phases"]`` (``[[stage, sub, seconds], ...]``)
    through stages.progress; with ``die`` the worker exits hard inside the last one."""
    phases = body.get("phases") or [["working", None, 0.05]]
    for i, (stage, sub, secs) in enumerate(phases):
        stages.progress(stage, sub)
        time.sleep(float(secs))
        if body.get("die") and i == len(phases) - 1:
            os._exit(3)
    stages.phase_end()
    return 200, {"ok": True, "stage": "done", "name": _sanitize_name(body.get("name", ""))}


def _op_worker_probe(cfg: _OpConfig, body: dict) -> Tuple[int, dict]:
    """Test-only stub op: which process ran it, the phase-A builds it holds, the KernelBox
    boundary it would dispatch to, and the client id and weight its calls would carry."""
    from rsi_core import speculate
    ok, why = _mcp.configured()
    sent = _mcp.auth_headers("probe")
    return 200, {"ok": True, "stage": "done", "pid": os.getpid(),
                 # whether a speculation could fork here now (and why not), and what a batch it sends
                 # would carry
                 "may_fork": speculate.allowed(), "fork_refusal": speculate.refusal(),
                 "fork_words": speculate.carrier(),
                 "actor": cfg.actor, "live_builds": phased.live_count(),
                 # what its KernelBox calls would say about who sends them
                 "kbox_client": sent.get(_mcp.CLIENT_HEADER),
                 "kbox_weight": sent.get(_mcp.CLIENT_WEIGHT_HEADER),
                 "boundary": getattr(cfg, "boundary", None), "gpu_type": cfg.gpu_type,
                 "selected_boundary": _mcp.selected_boundary(),
                 "endpoint": _mcp.endpoint_url(), "configured": ok, "configured_why": why}


def _op_boom(cfg: _OpConfig, body: dict) -> Tuple[int, dict]:
    """Test-only stub op: raise an unexpected exception."""
    raise RuntimeError("boom (test stub)")


_dump_armed = False
_dumping = False
# the fd of the stack dumps and of a fatal error's dump: a copy of fd 2 made when they are armed. A
# fill's window (kerneltools sassedit/fd_window.py) swaps only fds 1 and 2, so it never holds them.
_dump_fd = 2


def _arm_stack_dump(who: str) -> None:
    """SIGUSR1 dumps every thread's stack to stderr, and the process lives on.  py-spy needs
    ptrace, which yama ptrace_scope=1 refuses for a non-descendant; a signal needs neither.

    SIGUSR1's dump runs in Python, under the GIL, because faulthandler's walks the thread list
    from the C handler without it and crashed busy workers with SIGSEGV when a thread exited
    mid-walk (the serve starts a thread per request, a worker several per build). So it
    runs when the main thread next runs Python: a main thread blocked in a native call that does
    not return on a signal, or a thread that holds the GIL, delays it. For that wedge SIGUSR2 keeps
    faulthandler's native dump, which can crash a process whose threads come and go, so it is only
    for one already stuck.

    Nothing the dump raises reaches the code it interrupted, and a SIGUSR1 that lands mid-dump is
    dropped, since Python would run the handler inside itself and a fast sampler would starve the
    main thread. At exit SIGUSR1 is ignored, because Python's late finalization would otherwise put
    back its default action, which ends the process. As with every Python handler SA_RESTART is
    off, which lets a dump reach a main thread blocked in a pipe or socket read; Linux hands a
    process-directed signal to the main thread, so another thread's native read rarely sees EINTR.
    Arming twice changes nothing. A Python handler installed before SIGUSR1's runs after the dump;
    the default one does not, because it ends the process."""
    global _dump_armed, _dump_fd
    if _dump_armed:
        return
    try:
        import fcntl
        if _dump_fd == 2:                               # made once, though an arm that fails is tried again
            with contextlib.suppress(OSError):
                _dump_fd = fcntl.fcntl(2, fcntl.F_DUPFD_CLOEXEC, 3)
        prev = signal.getsignal(signal.SIGUSR1)

        def dump(signum, frame):
            global _dumping
            # only C calls until the limit is lifted, so a main thread a few frames short of its
            # recursion limit still gets a dump instead of a RecursionError in the middle of its op
            limit = sys.getrecursionlimit()
            try:
                sys.setrecursionlimit(limit + 250)
                # The check and the claim have no call or loop between them, and Python runs a
                # handler only at those, so a signal that lands at _dump_stacks' entry, before its
                # own claim, finds the flag set. Claimed inside _dump_stacks alone, that entry let
                # one dump in 859 run inside another under a 1 ms storm.
                if not _dumping:
                    _dumping = True
                    try:
                        _dump_stacks()
                    finally:
                        _dumping = False
            except Exception:
                pass
            finally:
                try:
                    sys.setrecursionlimit(limit)
                except Exception:
                    pass
            if callable(prev):
                prev(signum, frame)

        signal.signal(signal.SIGUSR1, dump)
        faulthandler.register(signal.SIGUSR2, file=_dump_fd, all_threads=True,
                              chain=signal.getsignal(signal.SIGUSR2)
                              not in (signal.SIG_DFL, signal.SIG_IGN))
        # a fatal error's dump (SIGSEGV, SIGABRT and the like) goes to the same copy of fd 2
        faulthandler.enable(file=_dump_fd, all_threads=True)
        atexit.register(_ignore_sigusr1)
        _dump_armed = True
    except (AttributeError, ValueError, OSError):
        pass


def _ignore_sigusr1() -> None:
    # Python's finalization restores the default action of a signal with a Python handler, but
    # leaves an ignored one ignored
    try:
        signal.signal(signal.SIGUSR1, signal.SIG_IGN)
    except (ValueError, OSError):
        pass


def _write_fd2(data: bytes) -> None:
    while data:
        data = data[os.write(_dump_fd, data):]


def _dump_stacks() -> None:
    """Every thread's stack to fd 2 (its copy, _dump_fd), as faulthandler spells it (file, line,
    function; no source), so the dump reads no file and calls no module loader, whose locks the
    interrupted code may hold. No threading lock is taken either, and nothing goes through
    sys.stderr's buffer, which may be mid-write. A dump that fails says so rather than print
    nothing."""
    global _dumping
    _dumping = True
    try:
        me = threading.get_ident()
        parts = [f"[stack dump] pid {os.getpid()}, most recent call last\n"]
        for ident, frame in sys._current_frames().items():
            parts.append(f"{'Current thread' if ident == me else 'Thread'} {ident:#018x}:\n")
            rows = []
            while frame is not None:
                code = frame.f_code
                rows.append(f'  File "{code.co_filename}", line {frame.f_lineno}, '
                            f"in {code.co_name}\n")
                frame = frame.f_back
            parts.extend(reversed(rows))
        _write_fd2("".join(parts).encode("utf-8", "replace"))
    except Exception as e:
        try:
            _write_fd2(f"[stack dump] pid {os.getpid()} failed: {type(e).__name__}: {e}; SIGUSR2 "
                       f"gives faulthandler's native dump\n".encode("utf-8", "replace"))
        except Exception:
            pass
    finally:
        _dumping = False


# the time a worker gives its batch_cancel calls, inside the serve's wait for the answer
# (cancel._BATCH_CANCEL_S plus the channel's 2 s)
_BATCH_CANCEL_S = 3.0


def _control_loop(ctl):
    """The worker's control channel, responsive while the op channel is mid-op.

    ``{"cancel_name": nm, "grace": s, "token": t?}`` stops that name's background phase-B
    builds (with ``token``, only the one parked under it, or the one its collect runs now, whose
    phase B may have ended: phased.jobs_of) and answers ``{"jobs", "stopped",
    "finished", "running"}``: ``stopped`` only when every build found ended by this stop,
    ``finished`` counts those that ended on their own, ``running`` those still going after
    ``grace``.  ``{"stop_op": nonce, "grace": s}`` asks the op this worker runs under that nonce
    to stop and answers the same shape (op_stop.ask); it never touches a phase-B build.
    ``{"cancel_batches": "early:<name>"}`` aborts that artifact's early runs and sends
    batch_cancel for the KernelBox batches they have in flight, read from this worker's in-flight
    journal (rsi_core.mcp), and answers ``{"cancelled_batches": [ids], "freed_batches": [ids]}``,
    the second list naming those whose GPU work KernelBox said had stopped. ``{"line_stop": nonce, "seq": n}``
    stops that op's wait for a place in the GPU line for all people if it is the wait after the op's refusal n, it
    pauses between sends, and none of the op's GPU calls got past the line, and answers ``{"line_stopped": bool,
    "reached": count}`` (kbox_client.stop_line_wait). ``cancel_batches`` is the one cancel of
    a worker that lives on: a worker that is retired or killed has its whole journal cancelled by
    the serve once it is dead (worker_pool._retire_worker), so a message with no early-run label
    cancels nothing. ``{"cold_start": seq}`` answers this worker's sass_fastload. ``{"peak_rss": True,
    "asked": t}`` answers its peak RSS, its helpers' and its warm-up notes, and, with ``t`` echoed, the
    background work it still runs (background_work.status) and the warm-ups it runs (background_work.WARMING)."""
    while True:
        try:
            msg = ctl.recv()
        except (EOFError, OSError):
            return
        if not isinstance(msg, dict):
            continue
        if "peak_rss" in msg:
            from .zygote import peak_rss_bytes
            from kerneltools.workflow_pool import fd_worker_peak_rss
            try:
                warm = sys.modules.get(__package__ + ".inline_sass_warm")
                held, held_s = background_work.status()
                ctl.send({"peak_rss_bytes": peak_rss_bytes(),
                          "helper_peak_rss_bytes": fd_worker_peak_rss(),
                          # the restart warm-up's outcome in this worker (inline_sass_warm.note)
                          "inline_warm": warm.recent()[-4:] if warm is not None else [],
                          # true at or after the moment the serve asked, which "asked" names
                          # (worker_pool._owes_background_work)
                          "asked": msg.get("asked"), "background_work": held,
                          "background_held_s": held_s,
                          # what the zygote's quiet start waits out (worker_pool._quiet_for_zygote)
                          "warming": background_work.WARMING.status()[0]})
            except (OSError, ValueError):
                return
            continue
        if "cold_start" in msg:
            try:
                reply = _fastload_status.answer(msg)
            except Exception as e:                 # never kill the channel
                reply = {"cold_start": msg.get("cold_start"), "pid": os.getpid(),
                         "snap": {"engines": {}, "error": f"{type(e).__name__}: {e}"}}
            try:
                ctl.send(reply)
            except (OSError, ValueError):
                return
            continue
        nonce = msg.get("stop_op")
        if isinstance(nonce, str) and nonce:
            try:
                grace = float(msg.get("grace", 4.0))
            except (TypeError, ValueError):
                grace = 4.0
            try:
                out = op_stop.ask(nonce, grace)
            except Exception:                  # never kill the channel; no op found means a kill
                out = {"stopped": False, "jobs": 0, "finished": 0, "running": 0}
            try:
                ctl.send(out)
            except (OSError, ValueError):
                return
            continue
        if "line_stop" in msg:
            # a drain or a cancel: the op's wait for a place stops only between sends, only the wait the serve
            # named, and only while none of the op's calls got past the line (kbox_client.stop_line_wait)
            try:
                from .. import kbox_client
                said = kbox_client.stop_line_wait(msg["line_stop"], msg.get("seq"))
            except Exception:                  # noqa: BLE001 - never kill the channel; no stop means no 503
                said = {"stopped": False, "reached": None}
            try:
                ctl.send({"line_stopped": said["stopped"], "reached": said["reached"]})
            except (OSError, ValueError):
                return
            continue
        if "cancel_batches" in msg:
            label = msg.get("cancel_batches")
            sent: list = []
            freed: list = []
            try:
                if isinstance(label, str) and label.startswith("early:") and len(label) > 6:
                    # aborted first, so none submits a batch after the cancel looked
                    from . import early_run
                    labels = early_run.abort_named(label.split(":", 1)[1], msg.get("before"),
                                                   msg.get("actor"))
                    for one in labels:
                        sent += _mcp.cancel_unfinished(one, timeout_s=_BATCH_CANCEL_S, freed=freed)
            except Exception:                  # never kill the channel
                pass
            try:
                ctl.send({"cancelled_batches": sent, "freed_batches": freed})
            except (OSError, ValueError):
                return
            continue
        nm = msg.get("cancel_name")
        tok = msg.get("token")
        out = {"stopped": False, "jobs": 0, "finished": 0, "running": 0}
        if isinstance(nm, str) and nm:
            try:
                grace = float(msg.get("grace", 4.0))
            except (TypeError, ValueError):
                grace = 4.0
            # A collect whose phase B has ended answers as a build past its commit point (finished),
            # so the canceller waits for its save rather than kill the worker in the middle of it
            jobs = phased.jobs_of(tok) if isinstance(tok, str) and tok else phased.running_jobs(nm)
            out["jobs"] = len(jobs)
            ended = [job.cancel_and_join(grace) for job in jobs]
            by_stop = [e and getattr(job, "stopped_by_cancel", True) for e, job in zip(ended, jobs)]
            out["stopped"] = bool(jobs) and all(by_stop)
            out["finished"] = sum(1 for e, b in zip(ended, by_stop) if e and not b)
            out["running"] = sum(1 for e in ended if not e)
        try:
            ctl.send(out)
        except (OSError, ValueError):
            return


# What a worker warms before its first op.  The scheduler half is ~15 s of GIL-holding
# load that only editing ops need; warming it on a #run or @misc lane convoyed the next op.
# The boundary half is network-bound and every lane can dispatch.  The shared dump lane
# warms the dump path only (serve/textedit.py "opening the editor").
_PREWARM_FULL = ("boundary", "scheduler")
_PREWARM_LIGHT = ("boundary",)
_PREWARM_DUMP = ("sassdump",)
# a guest build's worker forks from the warm parent, which holds what a plain build needs (serve/guest_build.py), and
# never reaches KernelBox; @guest1 and the arch lanes, which take the inline-SASS builds, start the engine of their
# arch, which the fork dropped or never held
_PREWARM_GUEST = ()
_PREWARM_GUEST_INLINE = ("guest_inline",)


def _prewarm_profile(lane_key: Optional[str]) -> Tuple[str, ...]:
    if not isinstance(lane_key, str) or not lane_key:
        return _PREWARM_FULL               # unknown lane: warm as before
    if lane_key == _LANE_SASSDUMP:
        return _PREWARM_DUMP
    if lane_key in GUEST_LANES:
        return _PREWARM_GUEST if lane_key == GUEST_SLOTS[0] else _PREWARM_GUEST_INLINE
    if lane_key.endswith(_PAGE_LANE_SUFFIX):
        return _PREWARM_FULL               # it runs the kernel's own lane's ops, on the page's GPU
    if lane_key == _LANE_MISC or lane_key.endswith(_SIDE_LANE_SUFFIXES):
        return _PREWARM_LIGHT
    return _PREWARM_FULL


def _worker_main(conn, arch=None, ctl=None, boundary=None, prewarm=None, data_dir=None,
                 open_cfg=None, open_name=None, journal=None, memo_root=None, personal_reads=None,
                 lane_products=None, relay=None, build_memos=False, guest=False):
    """Op worker entry point.  It starts a new session, so an op timeout kills the whole
    process group and a hung nvcc or nvdisasm child dies with it.  ``boundary`` is selected
    first, so the prewarm probes the server the ops will use, and ``data_dir`` (the serve's)
    names the scheduling preset it warms.  ``open_cfg`` and ``open_name`` name the lane's
    artifact, whose first inline-SASS patch the prewarm readies.  ``journal`` is the file this
    worker, and every process it starts, records its KernelBox GPU runs in (rsi_core.mcp's
    in-flight journal), which the serve reads once the worker is dead.  ``lane_products`` is the
    derivative directory of the one kernel the worker's lane is about, which that kernel's delete
    retires the worker for (worker_pool.py's spawn), or None for a lane that serves several. A
    None job or EOF ends it. ``memo_root``, ``personal_reads`` and ``relay`` confine a person's or a
    page's worker (personal_backend.py:confine_worker). ``build_memos``, set for a full worker the serve
    spawned cold, has it build the template's memos for its own arch at the end of its prewarm
    (zygote.warm_worker_memos); a forked worker inherits them instead. ``guest`` marks a guest build's worker
    (lanes.GUEST_LANES), which sandboxes its tools on every serve, since it compiles a stranger's source, and
    serves visitors' builds for up to an hour (serve/guest_build.py)."""
    serve_mode.reside(lane_products)
    if guest:
        # before any thread: the guest worker's priority, mark, limits, alarm and layer (guest_build.start_worker)
        from .guest_build import start_worker
        start_worker(arch)
        # a guest build's worker answers its serve in JSON, never a pickle (serve/guests.py WorkerEnd)
        from .guests import WorkerEnd
        conn, ctl = WorkerEnd(conn), WorkerEnd(ctl) if ctl is not None else None
    if journal:
        # first, before any thread of this process can send a run
        os.environ[_mcp.JOURNAL_ENV] = journal
    # A person's worker takes the descriptors its serve hands it on a thread that keeps the serve's
    # own Landlock layers: the layer confine_worker adds below may not take from the serve. A guest
    # build's worker takes none, so it starts no thread before its own layer.
    from rsi_core import fdpull
    if not guest:
        fdpull.keep_taker()
    # Private workers inherit their backend's confinement from its pre-thread fork server.
    if not memo_root:
        _enable_tool_sandbox(force=guest)
    else:
        # a person's worker's memo root is its serve's work dir, where the serve writes the level the front told it
        global _LEVEL_DIR
        _LEVEL_DIR = memo_root
    from .personal_backend import confine_worker
    confine_worker(data_dir, memo_root=memo_root, reads=personal_reads,
                   dump=prewarm == _PREWARM_DUMP, relay=relay)
    # A spawned worker imported only this module, and its first op must not pay for the rest.
    from . import load_server
    from .startup import _log_sched_to_stderr, tune_gc
    load_server()
    tune_gc()
    _log_sched_to_stderr()
    try:
        os.setsid()
    except (OSError, AttributeError):          # already a leader / not POSIX
        pass
    _arm_stack_dump("op-worker")
    _mcp.set_default_boundary(boundary)
    if ctl is not None:
        threading.Thread(target=_control_loop, args=(ctl,), daemon=True,
                         name="op-worker-control").start()
    phases = tuple(prewarm) if prewarm is not None else _PREWARM_FULL
    from rsi_core import serve_mode as _serve_mode
    if _serve_mode.cpu_only() or relay is not None:
        # no boundary to warm; a page worker's is the person's page, reached only during their op
        phases = tuple(p for p in phases if p != "boundary")
    if "sassdump" in phases:
        # said before any op runs, so its dumps never kick a scheduler load
        try:
            from .textedit import mark_shared_dump_worker
            mark_shared_dump_worker()
        except Exception:
            pass
    if data_dir:
        # the first look, before the prewarm fills anything, so the first op keeps what it warms
        with contextlib.suppress(Exception):        # that op looks again and refuses by name
            _items.forget_retirements(data_dir)
    _WORKER["born"] = time.monotonic()
    if not os.environ.get("KERNELSCOPE_NO_PREWARM"):
        # counted before the worker reads its first op, so every status answer asked for after that op counts it
        #; the serve takes an earlier one, which the control thread may give, as unsure (_unsure)
        background_work.start_warm_up("op-worker-prewarm", _worker_prewarm, arch, phases, data_dir,
                                      open_cfg=open_cfg, open_name=open_name, build_memos=build_memos)
    try:
        _worker_loop(conn)
    finally:
        # Parked phase-A builds hold open disassembly-memo scopes.  Their pending markers
        # stay on disk: nothing was verified, so those names stay fail-closed.
        phased.close_all()
        _flush_items_at_exit(data_dir)


def _flush_items_at_exit(data_dir: Optional[str]) -> None:
    """Certify the item store as this worker exits. Another process's open reader (store_busy) only
    delays the checkpoint, which the serve's maintenance tick and its next start retry, so the
    exit logs it (items.database.try_flush) rather than raise over the worker's own shutdown."""
    if data_dir and os.path.isdir(data_dir):
        _items.database.try_flush(data_dir)


def _worker_prewarm(arch, phases: Tuple[str, ...], data_dir: Optional[str] = None, *,
                    open_cfg=None, open_name: Optional[str] = None, build_memos=False) -> bool:
    """The warm-up thread.  Best effort: every failure surfaces on the real op instead.  The
    scheduler phases warm the preset the serve's setting in ``data_dir`` names, and then, for a
    lane whose artifact holds __sass__ blocks (``open_name``), what its first patch reads, and
    last, in a worker spawned cold, the template's memos for ``arch`` (``build_memos``, _worker_main).
    -> whether the inline-SASS engine for ``arch`` loaded."""
    from rsi_core import nvdisasm
    # Nobody waits on a warm-up, so it never takes the nvdisasm slot kept for a person, even once
    # this worker's first op has left NVDISASM_PRIORITY=interactive in its environment.
    with nvdisasm.interactive(False):
        return _prewarm_phases(arch, phases, data_dir, open_cfg=open_cfg, open_name=open_name,
                               build_memos=build_memos)


def _prewarm_phases(arch, phases, data_dir, *, open_cfg, open_name, build_memos=False) -> bool:
    if "guest_inline" in phases:
        from .inline_sass_warm import start_assembler
        with contextlib.suppress(Exception):
            start_assembler(arch)
        return False
    if "sassdump" in phases:
        try:
            from .textedit import prewarm_dump_worker
            prewarm_dump_worker(arch, quiet_gate=_wait_for_quiet)
            print(f"[worker] shared SASS dump lane warm ({arch})", file=sys.stderr, flush=True)
        except Exception:
            pass
        return False
    if open_name:
        # A kernel with __sass__ blocks: its first patch needs the assembler server, which a fork does
        # not inherit, so it starts now, beside the first op rather than inside it. Only a fork whose
        # engine is resident starts it (inline_sass_warm.start_assembler), and a busy box starts no work
        # ahead of need. A failure here (a thread a person's pids limit refuses) only skips this step.
        try:
            if not _box_busy():
                from .inline_sass_warm import start_assembler
                background_work.start_warm_up("op-worker-assembler", start_assembler, arch)
        except Exception:
            pass
    # The boundary first: it holds no GIL, and it was ~850 ms of the first op's MCP round
    # trips (session, capabilities, tool list).
    if "boundary" in phases:
        try:
            from ..kbox_client import prewarm_boundary
            print(f"[worker] boundary prewarm: {prewarm_boundary()}", file=sys.stderr, flush=True)
        except Exception:
            pass
    if "scheduler" not in phases:
        return False
    try:
        from .textedit import prewarm_worker
        prewarm_worker(arch, _FIRST_OP_DONE, quiet_gate=_wait_for_quiet, data_dir=data_dir)
    except Exception:
        pass
    # The inline-SASS engine's bundle load holds the GIL for seconds, so only a quiet
    # worker runs it.
    engine = False
    try:
        from .inline_sass_warm import prewarm_engine
        engine = prewarm_engine(arch, quiet_gate=_wait_for_quiet, data_dir=data_dir) is True
    except Exception:
        pass
    if open_cfg is not None and open_name:
        # the dump and match of the artifact's current build, before its first patch asks
        try:
            from .inline_sass_warm import warm_open
            from .. import items
            _wait_for_quiet()
            with items.family.hold(open_cfg.data_dir, [open_name], what="the source prewarm", blocking=False):
                with product_cache.scope(open_cfg.data_dir, open_cfg.workdir, open_name):
                    warm_open(open_cfg, open_name, quiet_gate=_still_quiet)
        except Exception:
            pass
    # ktime's planning tables: ~0.5 s the first ktime would otherwise pay mid-op.
    try:
        _wait_for_quiet()
        from ..ktime import driver as _ktime_driver
        done = _ktime_driver.prewarm(arch)
        print(f"[worker] ktime prewarm: {done}", file=sys.stderr, flush=True)
    except Exception:
        pass
    if build_memos:
        # spawned cold, as while the template warms: the memos a forked worker would inherit, for this worker's
        # own arch only, each step once no op of this worker runs
        try:
            from .zygote import warm_worker_memos
            warm_worker_memos(arch, data_dir, quiet=_wait_for_quiet)
        except (Exception, SystemExit):
            pass
    return engine


_FIRST_OP_DONE = forksafe.fresh(threading.Event())
# When this process started as a lane worker (_worker_main) and how many ops it has run since, for each op's
# timings (_note_worker); "born" stays None in a process that is no lane worker.
_WORKER = {"born": None, "ops": 0}
# An op's setup shorter than this is left out of its timings, so an op that names no stage of its own still
# carries no timings block (stages.collect gives none for an op with no span).
_SETUP_SPAN_MIN_S = 0.02


def _note_worker() -> None:
    """Put this worker's age, the ops it ran before this one and its warm-ups still running in the op's timings
    counters, so a profile can tell a new worker's first ops, whose warm-up shares the GIL with them, from a warm
    worker's. Advisory, never fatal."""
    born = _WORKER["born"]
    if born is None:
        return
    try:
        warming, _oldest = background_work.WARMING.status()
        stages.note(worker_age_ms=int((time.monotonic() - born) * 1000), worker_ops_before=_WORKER["ops"],
                    worker_warm_ups=warming)
    except Exception:
        pass
    _WORKER["ops"] += 1


def _span_setup(t0: float) -> None:
    """Record the op's setup, from ``t0`` until now, as the span "op_setup" when it took _SETUP_SPAN_MIN_S or
    more: a new worker's first op can wait there on imports or on its warm-up's hold of the GIL, which its
    timings would otherwise count only in other_ms. Nothing in the setup records a span of its own, so this
    depth-0 span tiles with the op's others (stages.span_since)."""
    if time.monotonic() - t0 >= _SETUP_SPAN_MIN_S:
        stages.span_since("op_setup", t0)
# A person's worker's serve's work dir, where the serve writes the busy level (box_level.write_level); None in a
# worker that is no person's, which no front tells a level.
_LEVEL_DIR: Optional[str] = None
# The prewarm's quiet gate: the scheduler load run beside an op convoys that op's libclang
# and compile spans by 5-8 s, so the heavy phases wait for a worker with no op in flight.
_OPS_IN_FLIGHT = [0]
_LAST_OP_END = [0.0]
_OPS_LOCK = forksafe.fresh(threading.Lock())


def _wait_for_quiet(min_quiet_s: float = 5.0, poll_s: float = 0.5) -> None:
    """Block until no op is in flight and none has finished for ``min_quiet_s``, and while the box is busy
    (_box_busy). Under constant traffic this never releases: prewarm is best effort, a convoyed op a defect."""
    while not quiet_for(min_quiet_s) or _box_busy():
        time.sleep(poll_s)


def _still_quiet() -> None:
    """The source prewarm's gate between its steps: it stops where it is once an op of this worker starts or one
    ended in the last 5 s, or once the box is busy (_box_busy)."""
    with _OPS_LOCK:
        if _OPS_IN_FLIGHT[0] or time.monotonic() - _LAST_OP_END[0] < 5.0:
            raise RuntimeError("a foreground operation superseded the source prewarm")
    if _box_busy():
        raise RuntimeError("the machine became busy during the source prewarm")


def _box_busy() -> bool:
    """Whether the box is busy as this worker last heard, from its serve's level file when it has one (so a worker
    learns of a change before and between its ops) and else from its newest op: a busy box starts no work ahead of
    need (box_level.holds_optional)."""
    return box_level.holds_optional(box_level.told(_LEVEL_DIR))


def quiet_for(min_quiet_s: float) -> bool:
    """Whether no op of this worker is in flight, its setup included, and none has finished for
    ``min_quiet_s``: _wait_for_quiet's test, without the wait."""
    with _OPS_LOCK:
        return _OPS_IN_FLIGHT[0] == 0 and time.monotonic() - _LAST_OP_END[0] >= min_quiet_s


# A worker that assembled keeps its own `sass serve` engine for each schema (0.5-2 GB each), so a
# serve with several warm workers held one copy of the same engine per worker. An idle worker gives
# its engines back once neither an op of its own nor any request on the engine has run for
# _ENGINE_IDLE_S. Five minutes keeps the engine through a person's edit loop, where one apply
# follows another within a minute or two, and still frees it ten minutes before the worker itself
# is reaped (worker_pool's KSCOPE_WORKER_IDLE_REAP_S, 15 min). The next assemble respawns it with
# its sticky sessions (sass_client.park_idle), which took 1.0-1.6 s against 7-17 ms warm for the
# sm_120a assembler's 675 MiB engine on the host. The worker looks every
# _ENGINE_PARK_CHECK_S while it waits for a job, so an engine goes within that much of its idle time.
_ENGINE_IDLE_S = 300.0
_ENGINE_PARK_CHECK_S = 30.0


def park_idle_engines(now: Optional[float] = None, idle_s: float = _ENGINE_IDLE_S) -> int:
    """Stop this worker's idle `sass serve` engines and return how many stopped: none while an op
    of this worker runs or within ``idle_s`` of its last op's end, and of the rest only those no
    request has used for ``idle_s`` (a background build's too). ``now`` is time.monotonic() unless
    a test's clock says otherwise. sass_client.park_idle leaves an engine mid-request alone and keeps
    the sticky sessions its live clients set, so a parked engine comes back as it was. A worker that
    never loaded sass_client has no engine, and nothing is imported for it."""
    park = getattr(sys.modules.get("sass_client"), "park_idle", None)
    if park is None:
        return 0
    now = time.monotonic() if now is None else now
    with _OPS_LOCK:
        if _OPS_IN_FLIGHT[0] or now - _LAST_OP_END[0] < idle_s:
            return 0
    return park(0, idle_s=idle_s, now=now)


# glibc keeps most of the heap an op freed: after a CuTe 79a build a worker held 425 MiB it no longer used, and
# malloc_trim(0) gave 364 MiB of it back to the kernel (217 MiB after a starting install; the host).
# That memory counts against the person's cap and the people's shared one for as long as the worker lives, so a
# worker trims once after an op that ran _TRIM_AFTER_OP_S or longer, and only once it has then waited _TRIM_IDLE_S
# for a job with none in flight and no background build of that op still running (_builds_in_background), whose
# heap is freed only when it ends: never on a request's path. The trim alone took 61 ms to give back 400 MiB of
# a 900 MiB heap, and 0.3 ms with nothing to give (the host, same day); a gc.collect() pass gave nothing back in
# either measurement, so none runs here. The next op faults back in what it reuses of the returned pages, so
# the idle time is longer than the gap between two applies of an edit loop, which then never pays that.
_TRIM_AFTER_OP_S = 1.0
_TRIM_IDLE_S = 15.0
_TRIM_OWED = [False]


def _note_op_took(seconds: float) -> None:
    """Record that an op of this worker ended after ``seconds``: a long one leaves a trim owed."""
    if seconds >= _TRIM_AFTER_OP_S:
        _TRIM_OWED[0] = True


def _malloc_trim():
    """glibc's malloc_trim, or None where the C library has none (musl, macOS)."""
    import ctypes
    return getattr(ctypes.CDLL(None), "malloc_trim", None)


def _builds_in_background() -> bool:
    """Whether a phase B or a split refine that an earlier op started still runs in this worker."""
    return any(not job.finished.is_set() for job in phased.running_jobs()) or bool(phased.refining_jobs())


def trim_freed_memory(now: Optional[float] = None) -> bool:
    """Give the heap this worker's last long op freed back to the kernel, and say whether it trimmed: only when
    a trim is owed (_note_op_took), no op is in flight, the last one ended _TRIM_IDLE_S ago and no background
    build still runs (the trim stays owed until it has ended). ``now`` is time.monotonic() unless a test's clock
    says otherwise."""
    if not _TRIM_OWED[0] or _builds_in_background():
        return False
    now = time.monotonic() if now is None else now
    with _OPS_LOCK:
        if _OPS_IN_FLIGHT[0] or now - _LAST_OP_END[0] < _TRIM_IDLE_S:
            return False
        _TRIM_OWED[0] = False
    trim = _malloc_trim()
    if trim is not None:
        trim(0)
    return True


def _next_job(conn):
    """The next job off ``conn``, giving the worker's freed heap and its idle engines back while it waits. A guest
    build's worker also drops, at each turn of the wait (30 s at most), what its tables have not used for
    serve_mode.LAST_USE_S, and answers None, which ends it, for a job it is too old to start
    (guest_build.past_last_build)."""
    guest = serve_mode.guest_worker()
    while not conn.poll(_TRIM_IDLE_S if _TRIM_OWED[0] else _ENGINE_PARK_CHECK_S):
        try:
            trim_freed_memory()
            park_idle_engines()
            if guest:
                serve_mode.sweep()
        except Exception:                      # memory only: the wait goes on
            pass
    job = conn.recv()
    if guest:
        from .guest_build import past_last_build
        if past_last_build():
            return None
    return job


def _inline_sass_idle_gate():
    """Bracket every op with the inline-SASS background-tail gate (a tail beside the next
    bind convoys both: 7 ms idle against ~850 ms).  Read from ``sys.modules``, never
    imported: a worker that never loaded the engine has no tail.  Advisory both ways."""
    mod = sys.modules.get(__package__.rpartition(".")[0] + ".inline_sass_bg")
    bracket = getattr(mod, "op_bracket", None) if mod is not None else None
    if bracket is None:
        return contextlib.nullcontext()
    try:
        return bracket()
    except Exception:
        return contextlib.nullcontext()


def _op_label(fn) -> str:
    """The op table's name for a handler: ``op_sassrun`` and ``_op_ktime`` label sassrun and ktime."""
    label = getattr(fn, "__name__", "op")
    for prefix in ("_op_", "op_"):
        if label.startswith(prefix):
            return label[len(prefix):]
    return label


def _partial_timings_path(workdir: str, fn, pid: int, *, op_label=None) -> str:
    """Per worker pid, because two lanes can run the same op at once."""
    label = _op_label(fn) if op_label is None else op_label
    return os.path.join(workdir, ".stages", f"{label}.{pid}.partial.json")


def _take_partial_timings(path: str) -> Optional[dict]:
    """Read and remove a killed op's partial stage breakdown, or None."""
    try:
        with open(path, encoding="utf-8") as f:
            t = json.load(f)
    except (OSError, ValueError):
        t = None
    with contextlib.suppress(OSError):
        os.unlink(path)
    return t if isinstance(t, dict) else None


def op_nvdisasm_priority(cfg) -> str:
    """A person's op (interactive GPU line) decodes on the interactive nvdisasm slots."""
    return ("interactive" if getattr(cfg, "gpu_priority", None) is None else "background")


# Each user's KernelBox calls go as a sub-client of their own under the serve's token
# (principal.kbox_client_id), so each has their own rate bucket and turn. That happens only when the
# serve's own calls go as the token itself: KSCOPE_KBOX_TOKEN_NAME names it, and the self-host supervisor sets
# KBOX_MCP_CLIENT_ID to the same name. The token reaches every one of its sub-clients' jobs, so the
# serve's GPU queue status, CompileIQ's in-serve calls and any thread outside an op still reach each
# user's runs. Each user keeps a cached KernelBox session per lane in each worker, so past
# _MAX_USER_CLIENTS users a worker sends the rest as the serve.
_MAX_USER_CLIENTS = 16
_USER_CLIENTS: set = set()
_USER_CLIENTS_LOCK = forksafe.fresh(threading.Lock())


def per_person_ids() -> bool:
    """Whether this serve sends each person as a sub-client of its own token: KSCOPE_KBOX_TOKEN_NAME
    names that token, and the serve's own calls go as it."""
    name = os.environ.get("KSCOPE_KBOX_TOKEN_NAME", "").strip()
    return bool(name) and _mcp.client_id() == name


def person_client_id(actor) -> Optional[str]:
    """The KernelBox client id this person's calls go as where ``per_person_ids``, else None, where
    every call goes as the serve."""
    from .principal import kbox_client_id
    return kbox_client_id(actor) if per_person_ids() else None


def _op_client(cfg) -> "tuple[str, Optional[int]]":
    """(KernelBox client id, weight) this op's calls go as, or ("", None) for the serve's own. The
    weight is the person's in fair turns (principal.fair_key_of), which a token marked fair weighs
    their turn by. An unknown caller gets the serve's own."""
    from .principal import fair_key_of, kbox_client_id
    actor = getattr(cfg, "actor", None)
    if getattr(cfg, "private_workspace", False):
        if kbox_client_id(actor) is None:
            raise _items.ItemError("private_identity_missing", "the private operation has no person identity")
        from . import private_remote
        return private_remote.client_id(cfg.workdir), fair_key_of(actor)[1]
    cid = person_client_id(actor)
    if cid is None:
        return "", None
    with _USER_CLIENTS_LOCK:
        if cid not in _USER_CLIENTS:
            if len(_USER_CLIENTS) >= _MAX_USER_CLIENTS:
                return "", None
            _USER_CLIENTS.add(cid)
    return cid, fair_key_of(actor)[1]


def run_op_here(fn, cfg, body):
    """Run one op in this process as a lane worker does -> its ``(code, reply)``: the op's stage
    ledger and tag, its KernelBox boundary, offline mode and priority, the power ledger, the
    nvdisasm priority, the lease prefetch, the inline-SASS idle gate, and no
    artifact parse kept after it. An exception is a 500 with the internal stage. The lane worker's
    loop calls it, and so may any other pool of workers, so an op runs one way wherever it runs.

    One op at a time per process: it sets process-wide state (the KernelBox defaults, the
    nvdisasm priority, the one stage collector) and clears the shared artifact parse after each op.
    A caller does what _worker_main does first (load_server, its own session so a timeout's kill
    takes the op's compilers, a stage sink if progress events matter, since without one they are
    dropped) and forks only with no thread holding a lock (serve/zygote.py joins them). A killed
    op's partial timings are at _partial_timings_path(cfg.workdir, fn, <its pid>).

    The op's cooperative stop is registered under its nonce before anything of it runs, and ended
    once it has returned (serve/op_stop.py), so the control channel can ask it to stop."""
    with _items.database.operation():       # the op's item reads share one connection
        return _run_op_scoped(fn, cfg, body)


def _run_op_scoped(fn, cfg, body):
    label = _op_label(fn)
    box_level.begin_op(getattr(cfg, "box_level", None))        # this op's compiles take their limits from it
    stop = op_stop.begin(getattr(cfg, "op_nonce", None), getattr(cfg, "op_stops", False))
    try:
        clock = _items.op_clock(time.time_ns())
        # A stamped op's calls go to the person's own KernelBox through the page (serve/own_gpu.py),
        # never to the people's KernelBox, so private_remote's form does not apply to it.
        private = (bool(getattr(cfg, "private_workspace", False))
                   and not getattr(cfg, "page_gpu", False))
        # one read of the KernelBox's return cap for the op, so its cut and its dispatch agree
        with clock, serve_mode.batch_memo(), _abi.one_cap_per_op():
            held_names = getattr(cfg, "op_held_kernels", None)
            if held_names is not None:
                # The worker adopted this request's existing OS leases. Resolve once in
                # the dispatcher, while retaining those same leases for carried phase B.
                admission = contextlib.nullcontext(held_names)
            else:
                admission = _op_families(fn, cfg, body, label=label)
            entered = False
            try:
                if getattr(cfg, "data_dir", None) and not serve_mode.guest_worker():
                    # another process's removals ran their forget hooks there, not here; a guest worker reads no
                    # store, which in the guest serve its layer keeps it from (guests.confine_build)
                    _items.forget_retirements(cfg.data_dir)
                with admission as held_names:
                    entered = True
                    kernel = held_names[0] if held_names and len(held_names) == 1 else None
                    # a worker writes in its own process, so it marks what the op writes there,
                    # under the op's family hold, by the request's transport (kernel_marks.py)
                    from . import kernel_marks
                    marks = kernel_marks.watching(cfg, getattr(cfg, "mark_as", None), label,
                                                  getattr(cfg, "actor", None))
                    with marks, product_cache.scope(cfg.data_dir, cfg.workdir, kernel):
                        from . import private_remote
                        if private:
                            _op_boundary(cfg)
                        remote = (private_remote.track_calls(cfg.workdir)
                                  if private else contextlib.nullcontext())
                        with remote:
                            return _run_op_here(fn, cfg, body, op_label=label)
            except _items.ItemError as exc:
                if entered:
                    raise
                return _op_refusal(exc)
    finally:
        op_stop.end(stop)


def op_kernels(fn, cfg, body, *, op_label=None) -> list:
    """The kernels an op names (serve/op_kernels.py:kernels_of: every request key its schema
    classifies as naming a kernel, and the lane resolver's subjects). A body that names none gives
    none."""
    return _kernels_of(_op_label(fn) if op_label is None else op_label, body, data_dir=getattr(cfg, "data_dir", None),
                      workdir=getattr(cfg, "workdir", None), actor=getattr(cfg, "actor", None))


#: the ops that take their families exclusively themselves (serve/kernel_delete.py:family_locked)
EXCLUSIVE_HOLDERS = frozenset({"kernel_delete", "artifact_delete"})


#: how many times an op takes its holds again when what it names moved while it took them
_NAMES_TRIES = 3


def _creating(label, cfg, body, names):
    """The names this op holds exclusively: only what it may take back (catalog_ops._undo_create).
    That is kernel_new's kernel, and the copy that checkout_ops.removes names for a checkout, a
    reset or a checkout_repair. A first build never deletes its claim, so it and every read share
    the family like any other request."""
    if label == 'kernel_new':
        # kernel_new may retry an empty claim, but never writes its copy source.
        return {body.get('name')} & set(names)
    from .checkout_ops import removes
    return removes(cfg, label, body) & set(names)


@contextlib.contextmanager
def _op_families(fn, cfg, body, *, initial_names=None, label=None, wait_s=None):
    """Hold all resolved families continuously while this operation runs. A request that holds a
    name exclusively waits at most EXCLUSIVE_WAIT_S for its families, and any other request waits
    up to ``wait_s`` (its own queue budget; None waits as long as the holder runs)."""
    data_dir = getattr(cfg, 'data_dir', None)
    if not data_dir:
        yield []
        return
    label = _op_label(fn) if label is None else label
    if label in EXCLUSIVE_HOLDERS or label == 'store_import':
        yield []
        return
    previously_alive = set()
    started = time.monotonic()

    def left(budget):            # one deadline across every try, never a fresh budget per try
        return None if budget is None else max(0.0, started + budget - time.monotonic())
    for attempt in range(_NAMES_TRIES):
        names = list(initial_names) if attempt == 0 and initial_names is not None else op_kernels(fn,cfg,body)
        alive = _items.live_kernels(data_dir, names)
        previously_alive.update(alive)
        # Finish acknowledged old retirements before the long parent/worker leases.
        # This path never creates a claim and never scans live publication payloads.
        if names:
            import json
            with _items.reading(data_dir) as db:
                pending = [row[0] for row in db.execute("SELECT DISTINCT kernel FROM erase_queue "
                    "WHERE kernel IN (SELECT value FROM json_each(?)) AND kernel NOT IN (SELECT kernel FROM kernels)",
                    (json.dumps(names),))]
            if pending:
                try:
                    _items.drain_erasure(data_dir,kernels=pending)
                except OSError as exc:
                    raise _items.ItemError('erase_io', f'Previous kernel erasure must finish before this request: {exc}') from exc
        creating = _creating(label, cfg, body, names)
        with _items.family.hold(data_dir, names, what=label, exclusive=creating,
                                wait_s=left(_items.family.EXCLUSIVE_WAIT_S if creating else wait_s)):
            gone = previously_alive - _items.live_kernels(data_dir, previously_alive)
            if gone:
                raise _items.ItemError('kernel_gone', 'A kernel was deleted while this request waited to start.')
            if set(op_kernels(fn,cfg,body)) <= set(names):
                yield names
                return
    raise _items.ItemError('kernel_busy', f'the kernels this {label} names kept moving; nothing ran')


def enter_op(stack: contextlib.ExitStack, fn, cfg, body, *, initial_names=None, wait_s=None, sent=False):
    """Enter the op's holds (:func:`_op_families`) on ``stack`` -> None, or the op's refusal: 409
    when a kernel it names was deleted (or deleted and made again) while it waited to
    start, or what it names kept moving, and 429 when the item store stayed busy. Nothing of the op
    ran, so "try again" is safe. Not for ``sent``, a request that collects a run already sent to a
    GPU: there a busy store raises, and the caller answers it as an op that had started (:func:`failed`)."""
    try:
        names = stack.enter_context(_op_families(fn, cfg, body, initial_names=initial_names,
                                                 wait_s=wait_s))
        cfg.op_held_kernels = tuple(names or ())
    except _items.ItemError as exc:
        if not _store_was_busy(exc):
            return _op_refusal(exc)
        if sent:
            raise
        from ..items import views
        return refuse(429, "busy", exc.code, STORE_BUSY, hint="send the original call again after retry_after_s",
                      retry=True, retry_after_s=views.RETRY_AFTER_S)
    return None


#: What a person reads when the item store stayed busy for a block's whole wait: of an op that never
#: started, and of one that had, which may have saved, deleted or billed something before the store refused
STORE_BUSY = "The studio is busy. Try again."
STORE_BUSY_STARTED = "Studio busy. Check before trying again."


def _store_was_busy(e) -> bool:
    return isinstance(e, _items.ItemError) and e.code in ("store_busy", "head_busy")


def failed(e) -> Tuple[int, dict]:
    """The 500 of an op that raised ``e`` after it started: a busy item store's by name, else ``internal``. It asks
    for no repeat of any op, because a delete may have committed, or a GPU run been billed, before the store
    refused. The store's own words go to the op log alone, under ``_trace``, because one kind of them names a
    folder of the serve's (a LayoutError's). Call it while the exception is being handled."""
    if not _store_was_busy(e):
        return 500, _exc_payload("internal", e)
    return 500, _exc_payload("persist", e, code=e.code, error=STORE_BUSY_STARTED,
                             hint="part of this call may have been done; read the kernel's state and its runs "
                                  "before sending it again")


def _op_refusal(e):
    """The common refusal for dispatch and an in-process operation's family hold."""
    if e.code in ("family_lock_unavailable", "kernel_lock_unavailable", "erase_io", "erase_identity"):
        return 503, {"ok": False, "stage": "request", "code": e.code, "error": str(e),
                     "hint": "try again once the workspace can be locked"}
    if e.code == "store_gone":
        return 409, {"ok": False, "stage": "request", "code": e.code, "error": str(e),
                     "hint": "the workspace expired; open a new session"}
    if e.code == "kernel_busy":
        return 409, {"ok": False, "stage": "request", "code": e.code, "error": str(e),
                     "retry": True,
                     "hint": "another request is making, deleting or checking out this kernel; "
                             "ask again when it ends"}
    if e.code != "kernel_gone":
        raise
    return 409, {"ok": False, "stage": "request", "code": e.code, "error": str(e),
                 "hint": "list_kernels shows the kernels here; ask again for the one that is "
                         "there now"}


def _op_boundary(cfg) -> None:
    """Select this op's KernelBox boundary and offline words for the whole process: compile only's
    words, else a GPU-off personal fork's (zygote.person_kernelbox). A private op takes them before
    its remote form is chosen (private_remote.track_calls), so that choice never sees the previous
    op's state."""
    from .zygote import person_gpu_off_words
    _mcp.set_default_boundary(getattr(cfg, "boundary", None))
    off = compile_only_words(getattr(cfg, "compile_only", None))
    _mcp.set_offline(*(off if off[0] else person_gpu_off_words()))


def _collect_named(op_label: str, body):
    """A collect (lanes.UPGRADE_OPS) names its build to a cancel until the parent has taken its reply: the
    worker loop holds this around the op and the write, so it names the build while it waits for the
    build lock, while it saves, through its tails (a project target's stamp included), and after its
    handler returned, while the worker annotates its reply, attaches its stages, pickles and writes it.
    Then it leaves an answered mark, which the loop clears when the parent sends the next job
    (phased.forget_answered): the parent sends one only after it took the reply (op_runner's
    _decide("result")), so the mark covers the parent's receipt too. A cancel by its token then finds
    the build past its commit point once its phase B has ended, and waits for the op's own answer
    rather than kill the worker (phased.jobs_of, the control loop's cancel_name), which would answer
    a saved version as cancelled."""
    tok = body.get("upgrade_token") if op_label in UPGRADE_OPS and isinstance(body, dict) else None
    return phased.collecting(tok, phased.parked(tok))


def _run_op_here(fn, cfg, body, *, op_label=None):
    op_label = _op_label(fn) if op_label is None else op_label
    try:
        # Reset per op, or a warm worker's op inherits the previous op's spans.  An op
        # the ledger skips writes no partial file: it fires constantly.
        stages.reset(op_label,
                     None if op_label in _NO_LEDGER_OPS else
                     _partial_timings_path(cfg.workdir, fn, os.getpid(), op_label=op_label))
    except Exception:                          # advisory, never fatal
        pass
    stages.set_tag(getattr(cfg, "op_nonce", None))
    _note_worker()
    t_setup = time.monotonic()
    try:
        # counted from before its setup (the lease prefetch may ask the boundary, and the
        # prewarm's quiet gate must not open then) and uncounted however the setup or the op ends
        with _OPS_LOCK:
            _OPS_IN_FLIGHT[0] += 1
        as_user = as_forks = None
        try:
            # Process-wide, not thread-local: helper threads this op starts must see the
            # same choices.
            from .. import kbox_client as _kc
            _op_boundary(cfg)
            # a source under this work dir compiles with its kernel's compiler choice
            from .. import nvrtc_path
            nvrtc_path.serve_root(getattr(cfg, "workdir", None))
            # and its compiles outside a build (the CUDA trace, a ktime probe) use its kernel's release
            nvrtc_path.op_kernel(_op_kernel_dir(cfg, body))
            _kc.set_default_priority(getattr(cfg, "gpu_priority", None), decided=True)
            _kc.set_default_placement_wait(getattr(cfg, "placement_wait_s", None),
                                           source=getattr(cfg, "placement_wait_from", None),
                                           keyed=bool(getattr(cfg, "placement_wait_key", False)))
            # the press's kind, which sets how long its GPU calls may hold a public serve's GPU
            from .. import public_gpu
            public_gpu.set_kind(public_gpu.kind_of_op(op_label, body))
            # this op's thread only, so concurrent ops and the threads outside it keep their own
            if not getattr(cfg, "page_gpu", False):     # the page's KernelBox serves only its person
                user_cm = _mcp.user_client(*_op_client(cfg))
                user_cm.__enter__()
                as_user = user_cm
            try:
                # each dispatch's KernelBox artifacts go in this data dir's ledger at once
                from . import power_store
                power_store.install(cfg)
            except Exception:                      # advisory, never fatal
                pass
            os.environ["NVDISASM_PRIORITY"] = op_nvdisasm_priority(cfg)
            # its speculative forks wait for spare cores (fair_forks.py), cleared when it ends
            from . import fair_forks as _fair_forks
            forks_cm = _fair_forks.applied(cfg)
            forks_cm.__enter__()
            as_forks = forks_cm
            # A human's GPU-bound op asks for its lease while the compile still runs.
            if _prefetches_gpu_lease(op_label, body):
                _kc.gpu_lease_prefetch_behind()
            # what a memo hit holds to is checked once per op, not once per hit (request_memo)
            from .. import request_memo
            scope = (_starting_tool_scope(cfg) if op_label == "tutorial_offer" and isinstance(body, dict)
                     and body.get("starting") is True else _op_tool_scope(cfg, body, op_label))
            _span_setup(t_setup)
            with _inline_sass_idle_gate(), scope, request_memo.scope(), \
                    _kc.resuming(getattr(cfg, "resume", None)):
                result = fn(cfg, body)
        finally:
            if as_forks is not None:
                as_forks.__exit__(None, None, None)
            if as_user is not None:
                as_user.__exit__(None, None, None)
            with _OPS_LOCK:
                _OPS_IN_FLIGHT[0] -= 1
                _LAST_OP_END[0] = time.monotonic()
            _FIRST_OP_DONE.set()
            # an op shares one parse of an artifact; the worker keeps none past it (a megakernel's is
            # 290 MB, which the pool's byte budget would count against this warm worker)
            _artifact_parse.clear()
    except Exception as e:
        result = (_op_refusal(e) if isinstance(e, _items.ItemError) and
                  e.code in ("family_lock_unavailable", "kernel_lock_unavailable") else failed(e))
    if isinstance(result, tuple) and len(result) == 2:
        # a refused plan-fill digest names its fill and salt (docs/LAUNCH_PLAN.md);
        # advisory
        try:
            from .plan_wire import annotate_fill_mismatch
            annotate_fill_mismatch(cfg, body, result[1])
        except Exception:
            pass
        # a lesson's shipped plan under an edited source says so (tutorial_bundle.plan_note);
        # advisory
        try:
            from .plan_wire import annotate_plan_note
            annotate_plan_note(cfg, op_label, body, result[1])
        except Exception:
            pass
        stages.attach(result[1])
        _retire_if_hung(result[1])
    return result


#: the reply key that asks the serve to replace this worker once it has the reply (op_runner)
RETIRE_WORKER = "_retire_worker"
#: the reply key that tells the serve a worker's private memory, which a worker no other process may read says itself
#: (serve/guest_build.py note_memory), for the pool's budget (worker_pool._worker_rss_bytes)
WORKER_PRIVATE = "_worker_private_bytes"
#: the key op_runner puts on the answer of a guest build whose worker died in it: whether that worker had served an
#: earlier build, which dispatch reads to run the build once more (serve/guest_build.py retry_after_death)
WORKER_SERVED = "_worker_served"
#: the reply key that carries the op's CPU seconds and peak memory to the serve, which pops it into
#: the op's record (op_runner._run_op, dispatch.py's op log)
OP_USAGE = "_op_usage"
#: the reply key by which a job whose body names an ``upgrade_token`` tells the serve whether this worker still
#: holds the build parked under that token once the job has ended (_note_holds_build), which the serve's record of
#: parked builds follows for a collect (op_runner._run_op, worker_pool.note_phase_b) and then pops
HOLDS_BUILD = "_holds_build"


#: the peaks, in bytes, of the children this worker reaped since the op began (_reaped). A list that
#: each wait appends to, because list.append is atomic: an op's threads may wait for their compilers
#: at once, and a lock would be inherited held by a fork made meanwhile
_CHILD_PEAKS: list = []


def _reaped(pid, options):
    """os.waitpid in a lane worker, through wait4, so each reaped child's peak counts for the op:
    subprocess.run and Popen.wait reap this way (Popen.poll keeps its own waitpid and is not seen)."""
    got, status, ru = os.wait4(pid, options)
    if got:
        _CHILD_PEAKS.append(ru.ru_maxrss * 1024)
    return got, status


def _cpu_s() -> float:
    """CPU seconds of this worker, every thread, and of its children that ended."""
    s, c = resource.getrusage(resource.RUSAGE_SELF), resource.getrusage(resource.RUSAGE_CHILDREN)
    return s.ru_utime + s.ru_stime + c.ru_utime + c.ru_stime


def _usage_begin() -> tuple:
    """What _note_usage measures the op from: a new high-water mark for this worker and no child
    peak yet, then the CPU seconds so far."""
    from .zygote import reset_peak_rss
    from .. import kbox_client
    _CHILD_PEAKS.clear()
    kbox_client.gpu_tally_begin()
    return reset_peak_rss(), _cpu_s()


def _note_usage(result, begin: tuple) -> None:
    """Put the op's usage on its reply: its CPU seconds, and its peak resident MiB, the larger of
    the worker's own high-water mark since the op began (VmHWM) and the peak of the largest child
    it reaped meanwhile. Without a new mark (clear_refs refused) the worker's would be its whole
    life's, so the peak is left out. Its KernelBox calls' time on the GPU slot rides with them
    (kbox_client.tally_gpu: gpu_s, gpu_t0, gpu_t1), for the owner's activity log."""
    from .. import kbox_client
    gpu = kbox_client.gpu_tally_take()
    if not (isinstance(result, tuple) and len(result) >= 2 and isinstance(result[1], dict)):
        return
    from .zygote import hwm_bytes
    reset, cpu0 = begin
    usage = {"cpu_s": round(max(0.0, _cpu_s() - cpu0), 3), **gpu}
    own = hwm_bytes() if reset else None
    if own is not None:
        usage["peak_mb"] = max(own, max(_CHILD_PEAKS, default=0)) >> 20
    result[1][OP_USAGE] = usage


def _note_holds_build(result, body) -> None:
    """Put on the reply of a job whose body names an ``upgrade_token`` whether this worker still holds the build
    parked under it, now that the job has ended (HOLDS_BUILD). A collect that took the build answers False whatever
    else it answers, a cancelled collect's ``upgrade_pending`` included, and one refused before its take, or that put
    the build back for a retry, answers True. Only the worker that parked a build can say so, as the build lives in
    it."""
    token = body.get("upgrade_token") if isinstance(body, dict) else None
    if isinstance(token, str) and token and isinstance(result, tuple) and len(result) >= 2 \
            and isinstance(result[1], dict):
        result[1][HOLDS_BUILD] = phased.parked(token) is not None


def _retire_if_hung(payload) -> None:
    """Ask for a fresh worker when a phase B that a stop answered without has not ended within the
    cancel wait (phased.stopped_overdue): it holds its working tree and the PCH lock until the
    process ends, so every later build of its kernel here would be refused."""
    if not isinstance(payload, dict) or not phased.stopped_overdue():
        return
    payload[RETIRE_WORKER] = True
    if payload.get("stage") == "build_busy" and isinstance(payload.get("error"), str):
        payload["error"] += "; the worker that holds it is replaced now, so a retry runs on a fresh one"


def _worker_loop(conn):
    # Progress events go up the result pipe as ("progress", event), one writer at a time.
    send_lock = threading.Lock()

    def _sink(ev):
        try:
            if isinstance(ev, dict) and "signal" in ev:
                # a side signal's send time, on the clock every process shares, because the serve
                # may read it later (op_runner's GPU wait)
                ev.setdefault("sent_at", time.monotonic())
            with send_lock:
                conn.send(("progress", ev))
        except (OSError, ValueError):
            pass
    try:
        stages.set_sink(_sink)
    except Exception:                          # advisory, never fatal
        pass
    os.waitpid = _reaped                       # each reaped child's peak counts for its op
    from . import run_h5                       # each op's .h5 prune waits for its reply
    while True:
        try:
            job = _next_job(conn)
        except (EOFError, OSError):
            return
        if job is None:
            return
        fn, cfg, body, *inventory = job
        phased.forget_answered()             # the parent took the last reply: _collect_named
        incoming = (_items.family.receive(conn, inventory[0]) if inventory and inventory[0] is not None
                    else None)
        # A parked build past its lifetime closes here, before the op can name or take it, and after the
        # family hand-over, whose sender waits for this worker's answer. A kernel's worker seldom parks a
        # second build, whose park would otherwise close it (phased.reap_expired). A close that raises has
        # already taken the build off the parked list, and its marker still gates the kernel, so it must
        # not end this loop and the worker with it.
        with contextlib.suppress(Exception):
            phased.reap_expired()
        outgoing = None
        prunes, prune_hold = [], None
        try:
            # pickled first, then written under the progress sink's lock: a thread the op left
            # running (a phase B) may send its news now, and a large result goes out in several
            # writes another send could split
            scope = incoming.adopted() if incoming is not None else contextlib.nullcontext()
            from . import workflow_workers
            channels = inventory[1] if len(inventory) > 1 else None
            with scope, workflow_workers.receive(conn, channels), _collect_named(_op_label(fn), body):
                try:
                    begin, began_at = _usage_begin(), time.monotonic()
                    # only a run this thread writes during the op leaves its prune for after the
                    # reply; another thread's write prunes inside the call (run_h5.prunes_after_reply)
                    with run_h5.prunes_after_reply():
                        result = run_op_here(fn,cfg,body)
                    _note_op_took(time.monotonic() - began_at)
                    _note_usage(result, begin)
                    _note_holds_build(result, body)
                    if incoming is not None:
                        outgoing = _items.family.lend()
                        result = (*result, outgoing.inventory())
                    data = getattr(conn, "dumps", _ForkingPickler.dumps)(result)   # JSON for a guest's (WorkerEnd)
                    # The op's .h5 prunes run once its reply has gone (below). Their hold is taken
                    # before the reply, because the idle reap asks only after the op has ended, so it
                    # never finds this worker idle while they run (serve/background_work.py).
                    prunes = run_h5.take_prunes()
                    prune_hold = background_work.Hold() if prunes else None
                    with send_lock:
                        conn.send_bytes(data)
                        if outgoing is not None:
                            outgoing.send(conn, cfg.op_parent_pid)
                finally:
                    # The shared dump lane survives kernel deletion. Drop every
                    # request/reply body before its native family admission ends.
                    result = data = job = body = cfg = fn = inventory = channels = None
        except (OSError, ValueError):          # parent gone mid-op
            if prune_hold is not None:
                prune_hold.give_back()         # its prunes end with the worker, as a crash's would
            return
        finally:
            if outgoing is not None:
                outgoing.close()
        if prune_hold is not None:
            # after the reply and the family lease have gone, and before the next job, which waits
            # in the pipe meanwhile; a failure is said on stderr and never reaches a reply
            try:
                run_h5.run_prunes(prunes)
            finally:
                prune_hold.give_back()
        if _mcp.relay_broken():
            return                             # a page worker whose relay broke: the next op gets a fresh one
        if serve_mode.guest_worker():
            from .guest_build import note_memory
            if note_memory():
                return                         # past its budget after this reply: it ends, and its lane forks anew
