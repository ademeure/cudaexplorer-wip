"""The end of a lane worker's life outside the serve's lanes: killing its process session and the PTX
compiles it left (:func:`_kill_process_tree`, :func:`_sweep_ptx_groups`), the scratch it held open, and
the KernelBox in-flight journals a retire and the shutdown cancel or hand over. serve/worker_pool.py
re-exports every name here.

Tests patch some of these names on serve/worker_pool.py, so the code here reads each name a test patches
(``_freeze_group``, ``_kill_pinned``, ``_kill_session``, ``_pin_session``, ``_remove_scratch``,
``_sweep_ptx_groups`` and the ``time`` module) through :func:`_wp` when it runs.
"""
from __future__ import annotations

import contextlib
import os
import signal
import threading
from typing import List, Optional, Tuple

from rsi_core import forksafe
from rsi_core import pidfd as _pidfd, pidreclaim


def _wp():
    """serve/worker_pool.py, looked up when called, so that a test's patch of a name there reaches the code here."""
    from . import worker_pool
    return worker_pool


def _sweep_ptx_groups(workdir: Optional[str], owner_pid: Optional[int] = None, *, failed_only=False,
                      capped=False) -> Tuple[list, list]:
    """Kill the nvcc ``-ptx`` process groups the worker ``owner_pid`` left behind ->
    ``(killed_pgids, problems)``.

    pipeline._PtxJob starts its compiler in its own session, which a killpg of the worker
    never reaches.  Only jobdirs stamped with ``owner_pid`` are touched, so one server's
    timeout never kills another's compile in a shared workdir, and a pgid (a recycled
    integer) is signalled only while something alive still names the job's private
    directory.  Fail closed: an unfinished sweep is reported in ``problems``, never counted
    as killed. ``capped``: the people front's sweep of a person's folder (ptxjob.PTX_SWEEP_MAX_ENTRIES)."""
    if not workdir:
        return [], []
    killed, problems = [], []
    try:
        from .. import pipeline
        records, problems = pipeline.ptx_orphan_records(workdir, owner_pid=owner_pid, capped=capped)
    except Exception as exc:            # importing the pipeline can fail
        return [], ["could not sweep for orphaned PTX compiles (%r)" % (exc,)]
    for rec in records:
        pgid, jobdir = rec.pgid, rec.jobdir
        from ..ptxjob import PTX_GUARD_FILE
        if os.path.isfile(os.path.join(jobdir, PTX_GUARD_FILE)):
            try:
                # The legacy external scan has proved the private job's argv and
                # session. A live guard retains its own native completion proof.
                guard = _pidfd.pin_member(pgid, pgid)
                if guard is not None:
                    with guard:
                        if failed_only:
                            continue  # Starting another front cannot cancel a live compiler.
                        guard.send_signal(signal.SIGTERM)
                        guard.poll_exit(1.0)
                else:
                    # A killed guard lost its proof. The unconfined supervisor's
                    # existing process-table proof can retire the owned survivors.
                    pins = [(pid, pfd.detach()) for pid in rec.session
                            if (pfd := _pidfd.pin_member(pid, pgid)) is not None]
                    _wp()._kill_pinned(pins, pgid, "failed native compiler guard")
                left = pipeline.ptx_group_scan(pgid, jobdir, deadline_s=pipeline.PTX_ORPHAN_CONFIRM_S).alive
                if left:
                    problems.append("native compiler cleanup remains pending; its source tree was kept")
                else:
                    killed.append(pgid)
            except (OSError, RuntimeError) as exc:
                problems.append("could not prove native compiler cleanup: %s" % exc)
            continue
        if failed_only:
            continue  # Only dead native guards have a recoverable lost lifetime proof.
        try:
            pidreclaim.signal_group(pgid, signal.SIGTERM)
        except pidreclaim.SignalRefused as exc:
            problems.append("could not signal orphaned PTX group %d (%r)" % (pgid, exc))
            continue
        except ProcessLookupError:
            pass                        # the group went first: still confirm
        except OSError as exc:
            problems.append("could not signal orphaned PTX group %d (%r)" % (pgid, exc))
            continue
        else:
            _wp().time.sleep(0.05)
        # Prove ownership again before the second signal: in those 50 ms the group can end
        # and its pgid go to a stranger.
        try:
            again = pipeline.ptx_group_scan(pgid, jobdir, deadline_s=0.0)
        except Exception as exc:
            problems.append(
                "could not re-confirm orphaned PTX group %d before the second "
                "signal (%r) — not signalling again, so it may still be running" % (pgid, exc))
            continue
        if again.owned:
            try:
                pidreclaim.signal_group(pgid, signal.SIGKILL)
            except pidreclaim.SignalRefused as exc:
                problems.append("could not signal orphaned PTX group %d (%r)" % (pgid, exc))
                continue
            except ProcessLookupError:
                pass
            except OSError as exc:
                problems.append("could not signal orphaned PTX group %d (%r)" % (pgid, exc))
                continue
        elif again.alive:
            problems.append(
                "orphaned PTX group %d of %s is still alive but no longer "
                "PROVES it is ours (%s) — not signalling it again, because a "
                "pgid this build no longer owns may belong to anything"
                % (pgid, jobdir, ", ".join(str(p) for p in again.alive[:4])))
        # `killed` means nothing of the compile is left, not that it was signalled: a
        # descendant that left the session survives a killpg.
        try:
            left = pipeline.ptx_group_scan(
                pgid, jobdir, deadline_s=pipeline.PTX_ORPHAN_CONFIRM_S).alive
        except Exception as exc:
            problems.append("could not confirm orphaned PTX group %d is gone (%r)" % (pgid, exc))
            continue
        if left:
            problems.append(
                "signalled orphaned PTX group %d but %d process(es) of %s are still alive (%s)"
                % (pgid, len(left), jobdir,
                   ", ".join(str(p) for p in left[:4])))
        else:
            killed.append(pgid)
    return killed, problems


def _log(line: str) -> None:
    """Print a line to the serve's log, best effort: a serve whose stdout reader is gone still
    finishes the kill or retire it was in (a BrokenPipeError there left the worker alive)."""
    try:
        print(line, flush=True)
    except (OSError, ValueError):
        pass


# Each worker records the GPU runs KernelBox holds for it in a file of its own (rsi_core.mcp's
# in-flight journal), in one directory per serve process, reclaimed once that process is gone.
_JOURNAL_PURPOSE = "kscope-kbox-journal"
_journal_dir_lock = forksafe.fresh(threading.Lock())
# how long a retire waits for a killed worker to be reaped before it reads its journal
_JOURNAL_REAP_S = 5.0
# how long a retire's batch_cancels may take, its own worker's and every one an earlier retire left
_JOURNAL_CANCEL_S = 5.0
# A supervisor's stop budget (the hosted studio gives 10 s): the shutdown's one pass of
# batch_cancels ends this long after the shutdown began, or after one second if it is later.
_SHUTDOWN_CANCEL_BY_S = 8.5
# the journals whose runs are not all cancelled yet: srv._kbox_journals_left, path -> entry
_journals_left_lock = forksafe.fresh(threading.Lock())


def _new_journal_path(srv) -> str:
    """A fresh in-flight journal path for a worker about to start; raises when there is no
    directory to hold it, because a worker whose runs cannot be recorded could orphan them."""
    import uuid
    from rsi_core import pidreclaim
    with _journal_dir_lock:
        d = getattr(srv, "_kbox_journal_dir", None)
        if d is None or not os.path.isdir(d):
            try:
                d = pidreclaim.make(_JOURNAL_PURPOSE, flat_prefix="kscope_kbox_journal_")
            except OSError as e:
                raise RuntimeError(f"no directory for a new worker's in-flight journal: {e}; a "
                                   "worker whose KernelBox runs cannot be recorded is not started")
            srv._kbox_journal_dir = d
    return os.path.join(d, f"w-{uuid.uuid4().hex}.jsonl")


def _journals_left(srv) -> dict:
    """``path -> {"proc", "runs", "problems"}``; caller holds _journals_left_lock."""
    left = getattr(srv, "_kbox_journals_left", None)
    if left is None:
        left = srv._kbox_journals_left = {}
    return left


def journals_left_status(srv) -> list:
    """One row per dead worker whose GPU runs the serve could not cancel yet, for the status."""
    with _journals_left_lock:
        rows = list(_journals_left(srv).values())
    return [{"worker_pid": getattr(e["proc"], "pid", None), "runs": list(e["runs"]),
             "problems": list(e["problems"])} for e in rows if e["runs"] or e["problems"]]


def _cancel_journals(srv, fresh: list, timeout_s: float,
                     freed: Optional[list] = None, handed=frozenset()) -> Tuple[list, list]:
    """Send batch_cancel for the runs in each ``(path, proc)`` of ``fresh`` (dead workers'
    journals) and, again, for every journal an earlier pass left, all side by side within about
    ``timeout_s`` -> ``(ids KernelBox answered, problems)`` for the fresh journals, and the ids
    of those whose GPU work KernelBox said had stopped go on ``freed``; a retried
    journal's outcome goes to the log and the status. A journal with a run left (its cancel failed,
    or it was not read in time) is kept for the next pass, which the next retire and the shutdown
    make; a journal with none left is deleted. The runs ``handed`` names were handed over
    (_hand_over): they are left running."""
    from rsi_core import mcp as _mcp
    with _journals_left_lock:
        todo = {path: e["proc"] for path, e in _journals_left(srv).items()}
    todo.update(dict(fresh))
    got: dict = {}

    def one(path):
        try:
            got[path] = _mcp.cancel_journal(path, timeout_s=timeout_s, keep=handed)
        except Exception as e:                  # never fail the retire on the cancel
            got[path] = {"cancelled": [], "left": [], "problems": [
                f"the in-flight journal {path} could not be read or cancelled: "
                f"{type(e).__name__}: {e}"]}
    threads = [threading.Thread(target=one, args=(path,), name="kbox-journal-cancel",
                                daemon=True) for path, proc in todo.items()
               if not proc.is_alive()]
    for t in threads:
        t.start()
    end = _wp().time.monotonic() + timeout_s + 0.75      # cancel_journal's own slack, and a little
    for t in threads:
        t.join(max(0.0, end - _wp().time.monotonic()))
    cancelled, problems = [], []
    for path, proc in todo.items():
        pid = getattr(proc, "pid", None)
        if proc.is_alive():
            out = {"cancelled": [], "left": [], "problems": [
                f"worker pid={pid} was still alive, so the KernelBox runs its in-flight journal "
                f"{path} names were not cancelled yet; the server reads it once it is gone"]}
        else:
            out = got.get(path) or {"cancelled": [], "left": [], "problems": [
                f"the batch_cancels for the in-flight journal {path} of worker pid={pid} did not "
                f"finish within {timeout_s:g} s, so its runs may still be at KernelBox"]}
        private = os.path.basename(os.path.dirname(path)) == ".control-journals"
        for why in out["problems"]:
            _log(f"[serve] worker pid={pid}: private run cleanup needs retry" if private
                 else f"[serve] worker pid={pid}: {why}")
        if out["cancelled"]:
            _log(f"[serve] worker pid={pid}: cancelled {len(out['cancelled'])} private runs" if private
                 else f"[serve] worker pid={pid}: cancelled its KernelBox runs "
                      f"{', '.join(out['cancelled'])}")
        keep = bool(out["left"]) or proc.is_alive() or path not in got
        with _journals_left_lock:
            if keep:
                _journals_left(srv)[path] = {"proc": proc, "runs": list(out["left"]),
                                             "problems": list(out["problems"])}
            else:
                _journals_left(srv).pop(path, None)
        if not keep:
            for gone in (path, path + _mcp.HANDOVER_SUFFIX):
                with contextlib.suppress(OSError):
                    os.unlink(gone)
        if path in dict(fresh):
            cancelled += out["cancelled"]
            if freed is not None:
                freed += out.get("freed") or []
            problems += [why + ("; the server tries again at the next retire and when it stops"
                                if keep else "") for why in out["problems"]]
    return cancelled, problems


def _cancel_worker_journal(srv, w: dict, defer: bool = False) -> Tuple[list, list]:
    """Once worker ``w`` is dead: send batch_cancel for every KernelBox run its journal names and
    never saw end, over the serve's own connection, and again for every run an earlier retire could
    not cancel -> ``(ids KernelBox answered, problems)`` for this worker. A worker still alive
    could record a run after the read, so its journal is kept unread for a later pass. ``defer``
    (the shutdown) only keeps the journal for the shutdown's one pass. The ids whose GPU work
    KernelBox said had stopped go on ``w["batches_freed"]``."""
    w["batches_freed"] = []
    path = w.get("journal")
    if not path:
        return [], []
    proc = w["proc"]
    proc.join(_JOURNAL_REAP_S)
    if defer and not proc.is_alive():
        with _journals_left_lock:
            _journals_left(srv)[path] = {"proc": proc, "runs": [], "problems": []}
        return [], []
    return _cancel_journals(srv, [(path, proc)], _JOURNAL_CANCEL_S, freed=w["batches_freed"])


def _begin_hand_over(srv) -> None:
    """Before a release's restart stops the workers (the drain file stands): tell each, through a
    file beside its journal, that the serve hands its KernelBox runs over, so a worker that
    unwinds when it is stopped cancels none (rsi_core.mcp.handing_over). No file, no hand-over: a
    stop for any other reason cancels every run, as before, and so does a person's serve whose front drains
    (drain.front_note), because the front's restart ends the KernelBox it runs on."""
    from . import drain
    from rsi_core import mcp as _mcp
    srv._handing_over = drain.file_stands(srv.workdir)
    if not srv._handing_over:
        return
    for w in list(srv._worker_registry().values()):
        if w.get("journal"):
            with contextlib.suppress(OSError):
                open(w["journal"] + _mcp.HANDOVER_SUFFIX, "w").close()


def _hand_over(srv, follows: list = ()) -> set:
    """At a release's restart, with every worker dead: the ids of the KernelBox runs their journals
    name, and of the batches the follow jobs hold (``follows``, run_follow.live_records), that a
    pending run's record took (run_pending.hand_over). The next serve acts on them from those
    records; this one leaves them running."""
    from rsi_core import mcp as _mcp
    from . import run_pending
    with _journals_left_lock:
        paths = [path for path, e in _journals_left(srv).items() if not e["proc"].is_alive()]
    try:
        recs = [rec for path in paths for rec in _mcp.read_journal(path)[0]] + list(follows)
        handed = run_pending.hand_over(recs)
    except Exception as e:                      # nothing handed over: every run is cancelled
        _log(f"[serve] shutdown: the hand-over failed ({type(e).__name__}: {e}); its runs are cancelled")
        return set()
    if handed:
        _log(f"[serve] shutdown: handed over the KernelBox runs {', '.join(sorted(handed))} "
             "to the next serve")
    return handed


def _cancel_left_at_shutdown(srv, started: float) -> list:
    """The shutdown's one pass over every journal kept, side by side, within what the stop budget
    leaves (:data:`_SHUTDOWN_CANCEL_BY_S`) -> problems naming each run still left after it. At a
    release's restart the runs of pending runs are handed over first, and not cancelled."""
    from . import run_follow
    follows = run_follow.live_records(srv)
    with _journals_left_lock:
        if not _journals_left(srv) and not follows:
            return []
    handed = _hand_over(srv, follows) if getattr(srv, "_handing_over", False) else frozenset()
    budget = max(1.0, min(_JOURNAL_CANCEL_S, started + _SHUTDOWN_CANCEL_BY_S - _wp().time.monotonic()))
    left = [rec for rec in follows if rec.get("sid") not in handed]
    out = []
    if left:
        # a follow job leaves its batch to this pass when the shutdown stops it (run_follow.follow)
        from rsi_core import mcp as _mcp
        for sid, got in _mcp.cancel_handed(left, timeout_s=budget).items():
            if got not in ("freed", "cancelled"):
                out.append(f"shutdown: the batch_cancel of {sid}, which a pending run's follow job held, was not "
                           f"answered ({got}), so it may still run at KernelBox until its own timeout")
    run_follow.forget(srv, follows)
    _cancel_journals(srv, [], budget, handed=handed)
    for row in journals_left_status(srv):
        runs = ", ".join(row["runs"]) or "the runs"
        out.append(f"shutdown: the batch_cancel of {runs} from worker pid={row['worker_pid']} "
                   f"was not answered within the {budget:.1f} s the stop budget left, so it may "
                   "still run at KernelBox until its own timeout")
    for why in out:
        _log("[serve] shutdown: run cleanup needs retry" if getattr(srv, "personal_client", lambda: False)()
             else f"[serve] {why}")
    return out


def _session_members(sid: int) -> List[int]:
    """The live processes of session ``sid`` other than its leader, read from /proc ([] where
    there is none)."""
    return _pidfd.session_members(sid)


def _pin_session(proc) -> List[Tuple[int, int]]:
    """``[(pid, pidfd)]`` of every other live member of a worker's session, read while the worker
    is provably alive, or [] when that cannot be shown.

    A worker makes its own session (op_worker._worker_main), so its tools are in it, and while the
    worker runs, its pid is its session's id and no other session's. A worker seen alive before
    and after the read held that pid throughout, so every process read then with that session id
    is the worker's. Each pidfd is taken before its process's session is read, so a pid recycled
    in between is never pinned. A worker already dead proves nothing: its number may name a new
    session by now, so its leftovers are not swept (each nvdisasm carries its own bounds). The
    read itself is rsi_core.pidfd.pin_session."""
    return [(pid, pfd.detach()) for pid, pfd in _pidfd.pin_session(proc)]


def _unpin(pins: List[Tuple[int, int]]) -> None:
    _pidfd.unpin(pins)


def _kill_pinned(pins: List[Tuple[int, int]], owner_pid, why: str) -> List[int]:
    """SIGKILL each pinned process still alive, close every pidfd -> the pids signalled."""
    return _pidfd.kill_pinned(
        pins,
        on_killed=lambda killed: _log(
            f"[serve] {why}: killed {len(killed)} process(es) the worker pid={owner_pid} "
            f"left in its session: {killed[:8]}"),
    )


def _stop_session(proc, pins: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
    """SIGSTOP every pinned process, then pin and stop the members that appeared meanwhile, until a read
    finds none new -> all the pins. A tool in its own process group (operation_budget.run,
    nvtools._run_group_cancellable) is not stopped with the worker's group, so nvcc could start cicc or
    ptxas after the first read; a stopped process starts nothing. Only while the worker is provably
    alive, as _pin_session reads it. When the read raises, the members pinned so far are in ``pins``
    (as rsi_core.pidfd handles, which _unpin and _kill_pinned take as they take a descriptor)."""
    out = _pidfd.stop_session(proc, pins)
    for i, (pid, handle) in enumerate(out):
        if isinstance(handle, _pidfd.PidFd):
            out[i] = (pid, handle.detach())
    return out


def _held_by_scratch_dir(pid: int, n: str) -> bool:
    """Whether the worker's descriptor ``n`` is an O_PATH one, as nvtools.scratch_dir holds its
    directory (/proc's fdinfo): a scandir, walk or copy holds what it reads O_RDONLY."""
    o_path = getattr(os, "O_PATH", 0)
    try:
        with open(f"/proc/{pid}/fdinfo/{n}") as f:
            for line in f:
                if line.startswith("flags:"):
                    return bool(o_path and int(line.split()[1], 8) & o_path)
    except (OSError, ValueError, IndexError):
        pass
    return False


def _held_scratch(proc) -> list:
    """The scratch directories (nvtools.scratch_dir) the frozen worker holds, each opened again by
    its name and kept as ``(parent fd, directory fd, name)`` only when that name is the very
    directory the worker holds (same device and inode): a killed worker never reaches the exit that
    removes them. The worker's own O_PATH descriptor is the claim, so a directory it does not hold
    that way (one another process made, named or marked, one a walk of the worker has open, a
    symlink, a stranger's directory moved into the name) is never touched. The name and the hold are
    read before anything stats the target. Read while the worker is provably alive, as _pin_session
    reads its session."""
    import stat
    from .. import nvtools
    pid = getattr(proc, "pid", None)
    if not isinstance(pid, int) or pid <= 1:
        return []
    found: dict = {}
    try:
        if not proc.is_alive() or os.getsid(pid) != pid:
            return []
        fds = os.listdir(f"/proc/{pid}/fd")
    except (OSError, AttributeError):
        return []
    for n in fds:
        link = f"/proc/{pid}/fd/{n}"
        try:
            path = os.readlink(link)
            if not os.path.isabs(path) or \
                    not os.path.basename(path).startswith(nvtools.SCRATCH_PREFIXES) or \
                    not _held_by_scratch_dir(pid, n):
                continue
            held = os.stat(link)
        except OSError:
            continue
        key = (held.st_dev, held.st_ino)
        if key in found or not stat.S_ISDIR(held.st_mode):
            continue
        parent, name = os.path.split(path)
        try:
            pfd = os.open(parent, os.O_RDONLY | os.O_DIRECTORY)
        except OSError as e:
            _scratch_left(name, pid, "could not open its parent (%s)" % e)
            continue
        try:
            dfd = os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=pfd)
        except OSError as e:
            os.close(pfd)
            _scratch_left(name, pid, "could not open it again by its name (%s)" % e)
            continue
        if os.path.samestat(os.fstat(dfd), held):
            found[key] = (pfd, dfd, name)
        else:
            os.close(dfd)
            os.close(pfd)
            _scratch_left(name, pid, "its name no longer holds the worker's directory")
    if not proc.is_alive():
        _close_scratch(found.values())   # its number may name another process by now
        return []
    return list(found.values())


def _scratch_left(name: str, owner_pid, why: str) -> str:
    """Log a scratch directory a kill leaves -> the line. Not one of the kill's problems: those say
    a compiler may still run (lanes._note_sweep's kill_incomplete), and a leftover directory is not that."""
    line = "the scratch directory %s of worker pid=%s was left: %s" % (name, owner_pid, why)
    _log("[serve] " + line)
    return line


def _close_scratch(handles) -> None:
    for pfd, dfd, _name in handles:
        os.close(dfd)
        os.close(pfd)


def _remove_scratch(handles: list, owner_pid) -> List[str]:
    """Remove each directory _held_scratch opened through the descriptors that pinned it: its
    contents through its own (nvtools.empty_dir), then its name, only while that name is still the same
    directory -> what it left, each logged (_scratch_left). The name's check and its removal are two
    calls, so an empty directory moved into the name between them would go; nothing with contents
    can."""
    from .. import nvtools
    left: List[str] = []
    for pfd, dfd, name in handles:
        try:
            if nvtools.empty_dir(dfd) and os.path.samestat(os.fstat(dfd), os.lstat(name, dir_fd=pfd)):
                os.rmdir(name, dir_fd=pfd)
            else:
                raise OSError("not empty, or no longer at its name")
        except FileNotFoundError:
            pass    # an outer held directory's removal took it already (sp- holds pp-)
        except OSError as e:
            left.append(_scratch_left(name, owner_pid, str(e)))
        finally:
            os.close(dfd)
            os.close(pfd)
    return left


def _kill_session(proc, pins: List[Tuple[int, int]], owner_pid) -> bool:
    """SIGKILL every pin, then read the worker's session again and kill whatever appeared, until a read
    finds no one new -> whether it got there. A process with a SIGKILL pending forks no more, and one
    forked just before its parent's kill is read in the next round. Only while the worker is provably
    alive, as _pin_session reads it. Each batch dies through _kill_pinned, which logs it."""
    return _pidfd.kill_session(proc, pins, kill=lambda batch: _wp()._kill_pinned(batch, owner_pid, "hard kill"))


def _freeze_group(proc) -> bool:
    """SIGSTOP a live worker's process group when the worker leads it -> whether it was sent.
    A stopped worker starts nothing more, so the session _pin_session reads is all of it."""
    pid = getattr(proc, "pid", None)
    if not isinstance(pid, int) or pid <= 1 or not hasattr(os, "killpg"):
        return False
    try:
        if not proc.is_alive() or os.getpgid(pid) != pid:
            return False
        pidreclaim.signal_group(pid, signal.SIGSTOP)
        return True
    except (OSError, AttributeError):
        return False


def finish_personal_session():
    """A terminating personal fork keeps its leader alive until its tools end.

    Target unwinding has stopped the op and its parked builds before this runs.
    The current live leader and native pidfds prove every session member; no
    numeric session is trusted after its leader exits.
    """
    from types import SimpleNamespace
    from rsi_core import nvdisasm
    process = SimpleNamespace(pid=os.getpid(), is_alive=lambda: True)
    if os.getsid(0) != process.pid:
        raise RuntimeError('personal_session_not_owned')
    # its own idle warm nvdisasm daemons, stopped and reaped here, are no leftover for the hard kill
    nvdisasm.pipe_stop_other_arches(())
    while True:
        try:
            pins = _wp()._pin_session(process)
            if not pins:
                return
            try:
                _stop_session(process, pins)
            except OSError:
                _unpin(pins)
                raise
            _wp()._kill_session(process, pins, process.pid)
        except OSError:
            _wp().time.sleep(1.0)
            continue
        # SIGKILL may be pending on an I/O wait. Keep ownership and retry;
        # an external retire sees this process alive and cannot certify exit.
        _wp().time.sleep(0.02)


def _wait_stopped(pid, bound_s: float = 0.5) -> None:
    """Until every thread of ``pid`` has stopped, or it is gone, at most ``bound_s``: a thread
    inside a system call when the SIGSTOP came finishes that call first. A process that may not
    read another's /proc files (a person's backend) cannot see it, and does not wait."""
    if not isinstance(pid, int) or pid <= 1:
        return
    task, end = f"/proc/{pid}/task", _wp().time.monotonic() + bound_s
    while True:
        try:
            threads = os.listdir(task)
        except OSError:
            return                                  # gone, or not ours to read
        running = False
        for tid in threads:
            try:
                with open(f"{task}/{tid}/stat") as f:
                    running |= f.read().rsplit(")", 1)[1].split()[0] not in ("t", "T", "Z", "X")
            except FileNotFoundError:
                continue                            # that thread ended
            except OSError:
                return
        if not running or _wp().time.monotonic() >= end:
            return
        _wp().time.sleep(0.002)


def _kill_process_tree(proc, workdir: Optional[str] = None, *, term: bool = True, claim_scratch: bool = True
                       ) -> Tuple[list, list]:
    """Kill everything in the op process's session, then the op process, then sweep its PTX compiles
    -> the sweep's result, plus a problem when the session would not come to rest. ``term=False``
    skips the SIGTERM, for a worker that must run none of its own code again (a stopped one,
    WorkerPoolMixin.stop_lane_worker): a personal worker unwinds on SIGTERM, which runs its exit
    hooks.

    The worker's group is stopped and every other member of its session is pinned and stopped too
    (_stop_session), so nothing starts a process the pins never saw. Those members are killed first,
    to quiescence (_kill_session), while the worker still leads the session: a stopped group the
    worker's death orphans is resumed by the kernel (SIGHUP, then SIGCONT), and a tool that ignores
    SIGHUP would start children unseen. Then SIGTERM and SIGKILL go to the worker, and to its group
    only when it is a confirmed leader (pgid == pid); the group is resumed once the SIGTERM is queued,
    so the queued signal acts first. Last, the scratch directories the frozen worker held open
    (_held_scratch) are removed, unless ``claim_scratch`` is False: a person's serve
    (people_backends._stop_backend) holds folders of its own, which may lie anywhere its jail reaches."""
    owner_pid = getattr(proc, "pid", None)
    frozen = _wp()._freeze_group(proc)
    pins: List[Tuple[int, int]] = []
    scratch: list = []
    problems: List[str] = []
    try:
        pins = _wp()._pin_session(proc)
        _stop_session(proc, pins)
        scratch = _held_scratch(proc) if claim_scratch else []
        killed_pins, pins = pins, []
        if not _wp()._kill_session(proc, killed_pins, owner_pid):
            problems.append("the session of worker pid=%s still had new processes after 64 rounds "
                            "of kills; some may still be running" % owner_pid)
        if getattr(proc, 'personal', False):
            # A private leader is the cleanup identity for its remaining tools.
            # Do not SIGKILL it while a signalled tool still holds live resources.
            pending = _wp()._pin_session(proc)
            if pending:
                try:
                    for _pid, fd in pending:
                        _pidfd.PidFd.from_fd(fd, own=False).send_signal(signal.SIGKILL)
                    until = _wp().time.monotonic() + 1.0
                    if any(not _pidfd.PidFd.from_fd(fd, own=False).poll_exit(
                            max(0.0, until - _wp().time.monotonic()))
                           for _pid, fd in pending):
                        problems.append('the personal worker is still confirming tool exit')
                        if term:
                            proc.terminate()
                            return [], problems
                        # a stopped one never runs again, so nothing waits for it to clean up
                finally:
                    _unpin(pending)
        for sig in (signal.SIGTERM, signal.SIGKILL) if term else (signal.SIGKILL,):
            if proc.pid is None or not proc.is_alive():
                break
            signalled_group = False
            try:
                if hasattr(os, "killpg") and os.getpgid(proc.pid) == proc.pid:
                    pidreclaim.signal_group(proc.pid, sig)
                    signalled_group = True
                    if frozen:
                        pidreclaim.signal_group(proc.pid, signal.SIGCONT)   # the queued signal acts first
                        frozen = False
            except (OSError, AttributeError):
                pass
            if not signalled_group:
                try:
                    (proc.terminate if sig == signal.SIGTERM else proc.kill)()
                except (OSError, AttributeError, ValueError):
                    pass
            proc.join(3)
    finally:
        if frozen and term:        # a stopped worker the SIGKILL never reached stays stopped
            with contextlib.suppress(OSError, TypeError):
                pidreclaim.signal_group(owner_pid, signal.SIGCONT)
        if pins:
            _wp()._kill_pinned(pins, owner_pid, "hard kill")   # an exception before _kill_session ran
        # after its compilers are down: nothing writes there any more
        _wp()._remove_scratch(scratch, owner_pid)
    # after the worker is down: a live worker can still start a compile
    killed, swept = _wp()._sweep_ptx_groups(workdir, owner_pid=owner_pid)
    return killed, problems + list(swept)
