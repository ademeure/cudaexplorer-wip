"""One owned concurrent PTX compile and the external process-table proof for orphan cleanup."""
from __future__ import annotations

import concurrent.futures as _cf
import contextlib
import errno
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import uuid
from typing import List, NamedTuple, Optional, Tuple

from rsi_core import darwin_proc as _darwin_proc
from rsi_core import io as _rio

from . import nvtools
from .nofollow import read_regular
from .shadow_reader import ShadowReaderError

PTX_KILL_CONFIRM_S = float(os.environ.get("KSCOPE_PTX_KILL_CONFIRM_S", "60"))
PTX_SWEEP_S = float(os.environ.get("KSCOPE_PTX_SWEEP_S", "5"))
PTX_SWEEP_PASS_S = float(os.environ.get("KSCOPE_PTX_SWEEP_PASS_S", "10"))
PTX_ORPHAN_CONFIRM_S = float(os.environ.get("KSCOPE_PTX_ORPHAN_CONFIRM_S", "1.0"))


def _cancellable_platform(platform: Optional[str] = None, name: Optional[str] = None) -> bool:
    platform = sys.platform if platform is None else platform
    name = os.name if name is None else name
    return ((platform.startswith("linux") or platform == "darwin") and name == "posix"
            and hasattr(os, "killpg") and hasattr(os, "getsid"))


CANCELLABLE_PLATFORM = _cancellable_platform()

_PROCFS_STATUS: Optional[str] = None


def _probe_procfs() -> str:
    me = os.getpid()
    if sys.platform == "darwin":
        try:
            pids = _list_pids()
        except OSError as exc:
            return "listing the process table raised %r" % (exc,)
        if me not in pids:
            return "the process table does not list this process"
    else:
        try:
            entries = os.listdir("/proc")
        except OSError as exc:
            return "listing /proc raised %r" % (exc,)
        if not any(e.isdigit() for e in entries):
            return "/proc lists no process entries"
    try:
        if _proc_session_id(me) is None:
            return "/proc/%d/stat does not describe this live process" % me
        if _proc_cmdline_args(me) is None:
            return "/proc/%d/cmdline does not describe this live process" % me
    except OSError as exc:
        return "reading /proc/%d raised %r" % (me, exc)
    return ""


def _procfs_problem() -> str:
    global _PROCFS_STATUS
    if _PROCFS_STATUS is None:
        _PROCFS_STATUS = _probe_procfs()
    return _PROCFS_STATUS


def _require_cancellable_platform() -> None:
    if not CANCELLABLE_PLATFORM:
        raise RuntimeError("the concurrent PTX compile needs Linux or macOS: it puts the compiler in its own "
                           "session and proves the whole process tree is gone by reading the process table "
                           "(session ids and argv), which sys.platform=%r / os.name=%r does not provide.  "
                           "Without that the build cannot promise a compile has stopped before rewriting the "
                           "tree it was reading.  There is no serial fallback: build on Linux or "
                           "macOS." % (sys.platform, os.name))
    if sys.platform.startswith("linux"):
        from . import toolbox
        toolbox.build(guard_only=True)  # The native guard refuses if this host cannot build its ownership proof.
        return
    if bad := _procfs_problem():
        raise RuntimeError("the concurrent PTX compile needs a readable /proc to prove a compile has "
                           "stopped, and this one does not answer for a process that certainly exists: %s.  "
                           "Refusing the concurrent reader — there is no serial fallback: fix /proc." % bad)


def _list_pids() -> List[int]:
    if sys.platform == "darwin":
        return _darwin_proc.list_pids()
    return [int(e) for e in os.listdir("/proc") if e.isdigit()]


def _proc_gone(exc: OSError) -> bool:
    return (isinstance(exc, (FileNotFoundError, ProcessLookupError))
            or exc.errno in (errno.ENOENT, errno.ESRCH))


def _proc_session_id(pid: int) -> Optional[int]:
    if sys.platform == "darwin":
        return _darwin_proc.session_id(pid)
    try:
        with open("/proc/%d/stat" % pid, "rb") as fh:
            data = fh.read()
    except OSError as exc:
        if _proc_gone(exc):
            return None
        raise
    if not data:
        if not os.path.exists("/proc/%d" % pid):
            return None
        raise OSError("/proc/%d/stat read back empty for a process that is still listed" % pid)
    close = data.rfind(b")")
    fields = data[close + 1:].split() if close >= 0 else []
    try:
        state, sid = fields[0], int(fields[3])
    except (IndexError, ValueError):
        raise OSError("/proc/%d/stat did not parse: %r" % (pid, data[:120]))
    return None if state == b"Z" else sid


def _proc_cmdline_args(pid: int, errors: str = "surrogateescape") -> Optional[List[str]]:
    if sys.platform == "darwin":
        return _darwin_proc.cmdline_args(pid, errors=errors)
    try:
        with open("/proc/%d/cmdline" % pid, "rb") as fh:
            raw = fh.read()
    except OSError as exc:
        if _proc_gone(exc):
            return None
        raise
    return [a.decode("utf-8", errors) for a in raw.split(b"\0") if a]


def _proc_cmdline(pid: int) -> str:
    try:
        args = _proc_cmdline_args(pid, errors="replace")
    except OSError:
        return ""
    return " ".join(args or ())


# Characters that can end a path inside one argument: a whitelist, since a filename may hold almost
# any byte (/tmp/job+other is not /tmp/job).
_ARG_TERMINATORS = " \t\n\r\"'`,;:=|&<>()[]{}!?*$\\"

_FLAG_PREFIX = re.compile(r"^-{1,2}[A-Za-z0-9_-]*$")


def _arg_names_path(arg: str, token: str) -> bool:
    idx = arg.find(token)
    while idx >= 0:
        before = arg[idx - 1] if idx else ""
        after = arg[idx + len(token):idx + len(token) + 1]
        if (before == "" or before in _ARG_TERMINATORS or _FLAG_PREFIX.match(arg[:idx])) and (
                after in ("", "/") or after in _ARG_TERMINATORS):
            return True
        idx = arg.find(token, idx + 1)
    return False


def _argv_names_path(args: List[str], tokens: List[str]) -> bool:
    return any(_arg_names_path(a, t) for a in args for t in tokens)


# The compile runs in its own session, so this marker is the only record of its group that a kill
# from the serve (outside the worker's process group) can find.
PTX_PGID_FILE = "pgid"
PTX_GUARD_FILE = "native-guard"
PTX_JOBDIR_PREFIX = "kscope-ptx-"

PTX_JOBDIR_MAX_DEPTH = 3

# A capped sweep (the people front's, of a person's work folder) reads at most this many folder entries and
# takes at most this many job folders. A person's posted files may sit in folders named like job folders, so
# without these bounds every stop and start of their serve would grow with what they posted. Past either bound
# the sweep reports a problem, and the front decides by its lifetime check, as it does for an unreadable marker.
# A serve's sweep of its own work folder after it killed a worker is not capped: it must reach that worker's
# compile however much the folder holds.
PTX_SWEEP_MAX_ENTRIES = 20_000
PTX_SWEEP_MAX_JOBDIRS = 64

# Matched in full: a directory named kscope-ptx-999-project taken for a jobdir would hide real ones.
_PTX_JOBDIR_RE = re.compile(r"^%s(\d+)-([0-9a-f]{32})$" % re.escape(PTX_JOBDIR_PREFIX))


def ptx_jobdir_owner(name: str) -> Optional[int]:
    """The pid stamped into a jobdir name, or None when it is not one."""
    m = _PTX_JOBDIR_RE.match(name)
    return int(m.group(1)) if m else None


def _ptx_jobdirs(root: str, owner_pid: Optional[int] = None, max_depth: int = PTX_JOBDIR_MAX_DEPTH,
                 capped: bool = False) -> Tuple[List[str], List[str]]:
    found, problems, stack, read = [], [], [(root, 0)], 0
    while stack:
        path, depth = stack.pop()
        try:
            with os.scandir(path) as it:
                for ent in it:
                    read += 1
                    if capped and read > PTX_SWEEP_MAX_ENTRIES:
                        problems.append("stopped looking for orphaned PTX compiles under %r after %d folder "
                                        "entries" % (root, PTX_SWEEP_MAX_ENTRIES))
                        return sorted(found), problems
                    try:
                        if not ent.is_dir(follow_symlinks=False):
                            continue
                    except OSError as exc:
                        if _proc_gone(exc):
                            continue
                        problems.append("could not stat %r while looking for orphaned "
                                        "PTX compiles (%r)" % (ent.path, exc))
                        continue
                    if (owner := ptx_jobdir_owner(ent.name)) is not None:
                        if owner_pid is None or owner == owner_pid:
                            if capped and len(found) == PTX_SWEEP_MAX_JOBDIRS:
                                problems.append("stopped looking for orphaned PTX compiles under %r after %d job "
                                                "folders" % (root, PTX_SWEEP_MAX_JOBDIRS))
                                return sorted(found), problems
                            found.append(os.path.realpath(ent.path))
                        continue
                    if depth + 1 < max_depth:
                        stack.append((ent.path, depth + 1))
        except FileNotFoundError:
            continue
        except OSError as exc:
            problems.append("could not list %r for orphaned PTX compiles (%r)" % (path, exc))
            continue
    return sorted(found), problems


def ptx_orphan_groups(root: str, owner_pid: Optional[int] = None) -> Tuple[List[int], List[str]]:
    """The pgids of ptx_orphan_records, for a caller that only signals."""
    records, problems = ptx_orphan_records(root, owner_pid=owner_pid)
    return [r.pgid for r in records], problems


def ptx_orphan_records(root: str, owner_pid: Optional[int] = None,
                       capped: bool = False) -> Tuple[List[PtxGroupScan], List[str]]:
    """Live PTX compiles under root, proven ours by their jobdir, and what could not be proven. ``capped``: the
    people front's sweep of a person's folder, which reads a bounded number of entries (PTX_SWEEP_MAX_ENTRIES)."""
    records: List[PtxGroupScan] = []
    if not CANCELLABLE_PLATFORM:
        return records, ["cannot sweep for orphaned PTX compiles: the proof reads the process table (Linux "
                         "/proc, macOS libproc) and sys.platform is %r" % (sys.platform,)]
    jobdirs, problems = _ptx_jobdirs(root, owner_pid=owner_pid, capped=capped)
    groups = []
    for jobdir in jobdirs:
        marker = os.path.join(jobdir, PTX_PGID_FILE)
        try:
            # The unconfined personal front sweeps a person's work dir, where a FIFO would hang this open.
            pgid = int(read_regular(marker, max_bytes=64).strip())
        except FileNotFoundError:
            problems.append("%s has no readable %s marker, so an nvcc process group of this build cannot be "
                            "named" % (jobdir, PTX_PGID_FILE))
            continue
        except (OSError, ValueError) as exc:
            problems.append("could not read %s (%r)" % (marker, exc))
            continue
        groups.append((pgid, jobdir))
    try:
        scans = ptx_group_scans(groups)
    except ShadowReaderError as exc:
        problems.append("could not prove whether the PTX compiles in %s have stopped (%s)"
                        % (", ".join(jobdir for _, jobdir in groups[:4]), exc))
        return records, problems
    for scan in scans:
        jobdir = scan.jobdir
        # ours by name but outside the session: no killpg reaches them, so never a clean "killed"
        if scan.escapees:
            problems.append("%d process(es) of %s left its session (%s) — ours by name but outside the "
                            "process group, so a killpg cannot reach "
                            "them" % (len(scan.escapees), jobdir,
                                      ", ".join(str(p) for p in scan.escapees[:4])))
        if scan.owned:
            records.append(scan)
        # alive in the recorded session but naming nothing: ours or a recycled number, unprovable either way
        elif scan.session:
            problems.append("%d process(es) are still in the session recorded for %s (%s) but none of them "
                            "names it, so this group can be neither proven ours nor proven gone — not "
                            "signalling" % (len(scan.session), jobdir,
                                            ", ".join(str(p) for p in scan.session[:4])))
    return records, problems


class PtxGroupScan(NamedTuple):
    pgid: Optional[int]
    jobdir: str
    session: List[int]
    named: List[int]

    @property
    def alive(self) -> List[int]:
        return sorted(set(self.session) | set(self.named))

    @property
    def owned(self) -> bool:
        return bool(set(self.named) & set(self.session))

    @property
    def escapees(self) -> List[int]:
        return sorted(set(self.named) - set(self.session))


def _ptx_sweep_pass(sid_match: Optional[int], tokens: List[str], me: int, my_sid: Optional[int],
                    deadline: float) -> Tuple[List[int], List[int]]:
    return _ptx_sweep_pass_many([(sid_match, tokens)], me, my_sid, deadline)[0]


def _ptx_sweep_pass_many(targets: List[Tuple[Optional[int], List[str]]], me: int, my_sid: Optional[int],
                         deadline: float) -> List[Tuple[List[int], List[int]]]:
    """One pass over the process table for several compiles at once: for each (session id, path tokens)
    target, the processes in that session and the processes whose arguments name one of its tokens."""
    hits = [([], []) for _ in targets]
    sids = {sid for sid, _tokens in targets if sid is not None}
    read, total = 0, 0

    def _tick(stage: str) -> None:
        if time.monotonic() >= deadline:
            raise ShadowReaderError("the survivor sweep for the PTX compile ran out of time at %s (%d of %d "
                                    "/proc entries read, budget %.1fs) — an INCOMPLETE sweep cannot report "
                                    "that nothing is left, so the build stops "
                                    "here" % (stage, read, total, PTX_SWEEP_PASS_S))
    _tick("the /proc listing")
    try:
        pids = _list_pids()
    except OSError as exc:
        raise ShadowReaderError("could not list /proc to prove the PTX compile is gone (%r) — an unreadable "
                                "process table is not evidence of an empty one, so the build stops rather "
                                "than rewrite the shadow tree on an unchecked assumption" % (exc,)) from exc
    total = len(pids)
    for pid in pids:
        if pid == me:
            continue
        try:
            _tick("/proc/%d/stat" % pid)
            sid = _proc_session_id(pid)
            read += 1
            if sid is None:
                continue
            in_session = sid in sids
            if in_session:
                for (want, _tokens), (session_hits, _named) in zip(targets, hits):
                    if sid == want:
                        session_hits.append(pid)
            # the session's leader is the likeliest to name the jobdir, so members are read too
            if in_session or sid != my_sid:
                _tick("/proc/%d/cmdline" % pid)
                if args := _proc_cmdline_args(pid):
                    for (_want, tokens), (_session, named_hits) in zip(targets, hits):
                        if _argv_names_path(args, tokens):
                            named_hits.append(pid)
        except OSError as exc:
            if _proc_gone(exc):
                continue
            raise ShadowReaderError("could not read /proc/%d while proving the PTX compile is gone (%r) — a "
                                    "process the sweep cannot inspect may be exactly the one still reading "
                                    "the shadow tree, so the build stops rather than call the sweep "
                                    "clean" % (pid, exc)) from exc
    if not all(session_hits or named_hits for session_hits, named_hits in hits):
        _tick("the end of the pass")        # a target with no hits is called clean only by a finished pass
    return hits


def _sweep_identity() -> Tuple[int, Optional[int]]:
    """This process's pid and session id, which a sweep skips and reads past, after refusing a platform
    whose process table it cannot read."""
    if not CANCELLABLE_PLATFORM:
        raise ShadowReaderError("cannot sweep for survivors of the PTX compile: the proof reads the process "
                                "table (Linux /proc, macOS libproc) and sys.platform is %r — with no way to "
                                "look, the build must not claim there is nothing there" % (sys.platform,))
    try:
        return os.getpid(), os.getsid(0)
    except OSError:
        return os.getpid(), None


def ptx_group_scans(groups: List[Tuple[Optional[int], str]]) -> List[PtxGroupScan]:
    """ptx_group_scan for several (pgid, jobdir) compiles in one pass over the process table, so that a sweep
    of a work folder reads the table once however many job folders it holds."""
    if not groups:
        return []
    me, my_sid = _sweep_identity()
    hits = _ptx_sweep_pass_many([(pgid, [jobdir]) for pgid, jobdir in groups], me, my_sid,
                                time.monotonic() + PTX_SWEEP_PASS_S)
    return [PtxGroupScan(pgid, jobdir, sess, named) for (pgid, jobdir), (sess, named) in zip(groups, hits)]


def ptx_group_scan(pgid: Optional[int], jobdir: str, deadline_s: float = 0.0) -> PtxGroupScan:
    """Every process of one PTX compile: in its session, or naming its jobdir."""
    me, my_sid = _sweep_identity()
    tokens, retry_until = [jobdir], time.monotonic() + max(0.0, deadline_s)
    while True:
        sess, named = _ptx_sweep_pass(pgid, tokens, me, my_sid, time.monotonic() + PTX_SWEEP_PASS_S)
        if (not sess and not named) or time.monotonic() >= retry_until:
            return PtxGroupScan(pgid, jobdir, sess, named)
        time.sleep(0.05)


class _PtxJob:
    def __init__(self, pool, out_ptx: str, arch: str, extra: List[str]):
        self._pool = pool
        parent = os.path.dirname(os.path.abspath(out_ptx)) or os.getcwd()
        self._jobdir = os.path.join(os.path.realpath(parent),
                                    "kscope-ptx-%d-%s" % (os.getpid(), uuid.uuid4().hex))
        self._out = os.path.join(self._jobdir, os.path.basename(out_ptx))
        self._arch, self._extra = arch, list(extra)
        self._source = self.fut = self._proc = None
        # recorded at spawn, never re-derived: getpgid of a reaped pid can signal whatever recycled it
        self._pgid, self._cancelled, self._lock = None, False, threading.Lock()
        self._guard = sys.platform.startswith("linux")
        self._guard_proc = None
        from .items import family
        self._holds = family.lend("concurrent PTX compiler") if self._guard else None

    def start(self, shadow_main: str) -> "_PtxJob":
        self.fut = self._pool.submit(self.run_inline, shadow_main)
        return self

    def join(self, timeout: Optional[float] = None) -> bool:
        if self.fut is None:
            return True
        try:
            self.fut.result(timeout=timeout)
        except _cf.TimeoutError:
            return False
        except BaseException:
            pass
        return True

    def cancel(self) -> bool:
        with self._lock:
            self._cancelled = True
            proc, pgid = self._proc, self._pgid
        if self.fut is not None:
            self.fut.cancel()
        if self._guard and self._guard_proc is not None and self._guard_proc.poll() is not None:
            self._survivors(deadline_s=0)  # A killed guard cannot certify its live descendants.
        if proc is not None and proc.poll() is None:
            try:
                if self._guard:
                    proc.terminate()  # The guard reaps all descendants before acknowledging exit.
                elif pgid is not None:
                    os.killpg(pgid, signal.SIGKILL)
                else:
                    proc.kill()
            except OSError:
                if not self._guard:
                    with contextlib.suppress(OSError):
                        proc.kill()
            try:
                proc.wait(timeout=PTX_KILL_CONFIRM_S)
            except Exception:
                return False
            with self._lock:
                self._proc = None
        stuck = False
        if self.fut is not None:
            try:
                self.fut.result(timeout=PTX_KILL_CONFIRM_S)
            except _cf.TimeoutError:
                stuck = True
            except BaseException:
                pass
        # sweep even when the worker is stuck: a survivor holding its pipes is the usual reason
        if left := self._survivors(deadline_s=PTX_SWEEP_S):
            raise self._survivor_error(left, killed=True)
        return not stuck

    def confirm_no_survivors(self) -> None:
        with self._lock:
            pgid, started = self._pgid, self._source is not None
        if pgid is None and not started:
            return
        if left := self._survivors(deadline_s=PTX_SWEEP_S):
            raise self._survivor_error(left, killed=False)

    def _survivor_error(self, left: List[int], killed: bool):
        return ShadowReaderError("%s but %d process(es) from it are still alive (%s: %s) — they may still be "
                                 "reading the shadow tree, so the build stops here rather than rewriting it "
                                 "underneath "
                                 "them" % ("killed the PTX compile's process group" if killed
                                           else "the PTX compile reported it had finished", len(left),
                                           ", ".join(str(x) for x in left[:4]), _proc_cmdline(left[0])[:200]))

    def _survivors(self, deadline_s: float) -> List[int]:
        if self._guard:
            proc = self._guard_proc
            if proc is None:
                return []
            try:
                proc.wait(timeout=max(0, deadline_s))
            except subprocess.TimeoutExpired:
                return [proc.pid]
            # The guard handles SIGTERM from its first instructions on, so a death by SIGTERM came before it had
            # started anything, and a cancel may send exactly that to a guard still starting up.
            if proc.returncode < 0 and proc.returncode != -signal.SIGTERM:
                raise ShadowReaderError(
                    "compiler_guard_lost: the native PTX ownership guard ended by signal "
                    f"{-proc.returncode}; descendant exit is unproven. The shadow tree and "
                    "inherited lifetime leases remain pending cleanup.")
            return []
        return ptx_group_scan(self._pgid, self._jobdir, deadline_s=deadline_s).alive

    def _write_pgid_marker(self, pgid: int) -> None:
        try:
            # whole, so the sweep never reads half a number; per compile, so unflushed
            _rio.atomic_write_text(os.path.join(self._jobdir, PTX_PGID_FILE), "%d\n" % pgid,
                                   fsync=False)
            if self._guard:
                with open(os.path.join(self._jobdir, PTX_GUARD_FILE), "w") as fh:
                    fh.write("compiler-group@1\n")
        except OSError:
            pass

    def discard_workdir(self) -> None:
        if self._holds is not None:
            self._holds.close()
        shutil.rmtree(self._jobdir, ignore_errors=True)

    def run_inline(self, shadow_main: str):
        _require_cancellable_platform()
        # absolute, so the argv the sweep reads from /proc says what its tokens say
        shadow_main = os.path.abspath(shadow_main)
        self._source = shadow_main
        argv = nvtools.ptx_argv(shadow_main, self._out, arch=self._arch, extra=self._extra)
        if nvtools.nvcc_argv_refusal(argv) is not None:
            if self._holds is not None:
                self._holds.close()
            return None, []             # nvcc's own shell would read an argument, so no nvcc starts
        os.makedirs(os.path.dirname(self._jobdir), exist_ok=True)
        os.mkdir(self._jobdir)           # exclusive: the directory is this job's identity to the sweep
        with self._lock:
            if self._cancelled:
                if self._holds is not None:
                    self._holds.close()
                return None, []
            descriptors = ()
            if self._guard:
                from . import toolbox
                descriptors = (*self._holds.descriptors(), *toolbox.lifetime_descriptors())
                argv = [os.path.join(toolbox.build(guard_only=True), "toolbox"), "--guard", str(os.getpid()),
                        ",".join(map(str, descriptors)) or "-", "--", *argv]
            try:
                proc = subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                        start_new_session=True, env=nvtools._tool_env(),
                                        pass_fds=descriptors)
            finally:
                if self._holds is not None:
                    self._holds.close()
            self._proc, self._pgid = proc, proc.pid
            if self._guard:
                self._guard_proc = proc
        self._write_pgid_marker(proc.pid)
        try:
            while True:
                try:
                    _output, errors = proc.communicate(timeout=.25 if self._guard else None)
                    break
                except subprocess.TimeoutExpired:
                    if self._guard and proc.poll() is not None and proc.returncode < 0:
                        proc.stdout.close()
                        proc.stderr.close()
                        self._survivors(deadline_s=0)  # A lost guard must not wait for descendant pipe EOF.
        finally:
            with self._lock:
                if self._proc is proc:
                    self._proc = None
        if self._guard and proc.returncode < 0:
            # a killed guard certifies nothing, though its anchor has now ended the compile with it (toolbox.c)
            self._survivors(deadline_s=0)
        if proc.returncode != 0 or not os.path.exists(self._out):
            return None, []
        nvtools.line_ptx_file(self._out, shadow_main, self._extra, arch=self._arch)
        with open(self._out) as fh:
            text = fh.read()
        return text, nvtools.parse_ptx(text, include_labels=True)


class _PtxReader:
    def __init__(self, out_ptx: str, arch: str, extra: List[str]):
        self._out, self._arch, self._extra = out_ptx, arch, list(extra)
        _require_cancellable_platform()
        self._pool = _cf.ThreadPoolExecutor(max_workers=1)
        self._jobs, self._concurrent, self._lock, self.fut = [], None, threading.Lock(), None

    def set_extra(self, extra: List[str]) -> None:
        self._extra = list(extra)

    def _new(self) -> _PtxJob:
        job = _PtxJob(self._pool, self._out, self._arch, self._extra)
        with self._lock:
            self._jobs.append(job)
        return job

    def start(self, shadow_main: str) -> _PtxJob:
        job = self._new().start(shadow_main)
        self._concurrent = job
        self.fut = job.fut
        return job

    def discard_concurrent(self) -> None:
        from .shadow_reader import prove_reader_terminated
        job, self._concurrent, self.fut = self._concurrent, None, None
        if job is not None:
            prove_reader_terminated(job)

    def submit(self, shadow_main: str):
        return self._new().start(shadow_main).fut

    def __enter__(self) -> "_PtxReader":
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        from .shadow_reader import prove_reader_terminated
        with self._lock:
            jobs = list(self._jobs)
        errors = []
        for job in jobs:
            try:
                prove_reader_terminated(job)
            except BaseException as err:
                errors.append(err)
            else:
                job.discard_workdir()    # only once proven stopped: until then the directory is evidence
        if errors:
            self._pool.shutdown(wait=False, cancel_futures=True)   # never wait on an unstoppable task
            if exc is not None:
                raise errors[0] from exc
            raise errors[0]
        self._pool.shutdown(wait=True)
        return False
