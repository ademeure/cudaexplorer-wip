"""Systemd unit, log rotation, serve drain, start/stop/status, preview-build, and fastload-bake for the cudaexplorer command (kernelgod.py)."""
from __future__ import annotations

import argparse
import calendar
import contextlib
import json
import os
import re
import shlex
import shutil
import signal
import stat
import subprocess
import sys
import time
from pathlib import Path


import hotupdate
import installer
from _kg_common import (
    _kg, UNIT, SEEDED, SEED_FAILED, DRAIN_HELD_ENV, PREVIEW_DIR, PREVIEW_BUILD_MEMORY, FASTLOAD_BAKE_SCRIPT,
    FASTLOAD_BAKE_MEMORY, FASTLOAD_BAKE_LOG, BAKE_KILL_S, BACKUP_RE, NOT_FOR_BUILDER, INVITE_BASE_FILE,
)


def systemd_user() -> bool:
    """A systemd user manager runs and reads its units from our HOME (installer.systemd_user, which the
    installer's check of what person isolation needs reads too)."""
    return installer.systemd_user()


def sd_quote(s: str, exec_line: bool = False) -> str:
    """One systemd unit word, double-quoted: backslashes and quotes escaped, % doubled (a
    specifier), and $ doubled in an Exec line (a variable)."""
    s = s.replace("\\", "\\\\").replace('"', '\\"').replace("%", "%%")
    return '"' + (s.replace("$", "$$") if exec_line else s) + '"'


def rotate_logs(logs: Path, now: float, call_logs=()) -> None:
    """Once a UTC day, each ``*.log`` in ``logs`` is copied to ``<name>.<YYYYMMDD>`` (mode 600) and emptied in place,
    because its writers hold it open in append mode and so write on at its new start (a line written between the
    copy and the emptying is lost), and each copy older than LOG_KEEP_DAYS days goes; each of ``call_logs``, a
    serve's call log directory, ages out the same way (rsi_core.calllog.prune). Cheap to call often: a log
    whose copy of today exists is left alone; the supervisor calls it at its start and when the UTC day turns."""
    day = _kg().time.strftime("%Y%m%d", _kg().time.gmtime(now))
    from rsi_core import calllog
    for d in call_logs:
        try:
            calllog.prune(str(d), now)
        except OSError as exc:
            print(f"cudaexplorer: the call log in {d} was not pruned ({exc})", file=sys.stderr, flush=True)
    try:
        names = os.listdir(logs)
    except OSError:
        return
    for name in names:
        path = logs / name
        copied = re.fullmatch(r"(.+\.log)\.(\d{8})", name)
        try:
            if copied and calendar.timegm(time.strptime(copied[2], "%Y%m%d")) < now - _kg().LOG_KEEP_DAYS * 86400:
                path.unlink()
            elif name.endswith(".log") and not (logs / f"{name}.{day}").exists():
                # one descriptor, checked, copied and emptied: never a link, a FIFO or a file linked elsewhere
                fd = os.open(path, os.O_RDWR | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC)
                with open(fd, "rb", closefd=True) as src:
                    st = os.fstat(src.fileno())
                    if not stat.S_ISREG(st.st_mode) or st.st_nlink != 1:
                        raise ValueError("not a regular file of its own")
                    if not st.st_size:
                        continue
                    out_fd = os.open(logs / f"{name}.{day}", os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
                    with os.fdopen(out_fd, "wb") as out:
                        shutil.copyfileobj(src, out)
                    if os.fstat(src.fileno()).st_nlink != 1:     # linked elsewhere during the copy
                        raise ValueError("linked elsewhere during its copy, so it was copied but not emptied")
                    os.ftruncate(src.fileno(), 0)
        except (OSError, ValueError) as exc:
            print(f"cudaexplorer: {name} was not rotated ({exc})", file=sys.stderr, flush=True)


def prune_backups(home_dir: Path, now: float) -> None:
    """Remove each release backup in ``home_dir`` that would be LOG_KEEP_DAYS days old before the next daily call, so
    none lives longer than that while the studio runs (studio/cloud/docs/PERSON_DATA.md)."""
    try:
        names = os.listdir(home_dir)
    except OSError:
        return
    for name in names:
        m = BACKUP_RE.fullmatch(name)
        path = home_dir / name
        try:
            if m and calendar.timegm(time.strptime(m[1], "%Y%m%dT%H%M%SZ")) <= now - (_kg().LOG_KEEP_DAYS - 1) * 86400 \
                    and path.is_dir() and not path.is_symlink():
                shutil.rmtree(path)
        except (OSError, ValueError) as exc:
            print(f"cudaexplorer: the old backup {name} was not removed ({exc})", file=sys.stderr, flush=True)


def unit_text() -> str:
    launcher = installer.launcher_path()
    return ("[Unit]\nDescription=CUDA Explorer studio (KernelScope, the SASS ISA Viewer and KernelBox)\n\n"
            "[Service]\n"
            f"Environment={_kg().sd_quote(f'KG_HOME={_kg().home()}')}\n"
            f"ExecStart={_kg().sd_quote(str(launcher), exec_line=True)} run\n"
            "Restart=on-failure\nRestartSec=5\n"
            f"RestartPreventExitStatus={_kg().EX_CONFIG}\nLimitCORE=0\nKillMode=mixed\n"
            f"TimeoutStopSec={_kg().SUPERVISOR_STOP_S}\n"
            # Every file the studio makes is its account's alone, whatever the mode of the folders it lands in.
            "UMask=0077\n"
            # The unit's cgroup is the serve's to divide: its processes start in the supervisor leaf, and a
            # personal serve gives each person's serve a cgroup of its own beside it (person_cgroups.py).
            "Delegate=yes\nDelegateSubgroup=supervisor\n"
            # A person's serve that reaches its own memory cap is killed inside its own cgroup, inside this unit's.
            # Under OOMPolicy=stop that one kill would stop the whole unit (the door, the front, every person's
            # serve, KernelBox and, by BindsTo, the viewer) and Restart=on-failure would bring it back cold 5 s
            # later. systemd 253 and later already default a delegated unit to continue, and the per-person
            # cgroups need DelegateSubgroup (254), so this line pins that default rather than changes it.
            "OOMPolicy=continue\n\n"
            "[Install]\nWantedBy=default.target\n")


def pidfile() -> Path:
    return _kg().home() / "run/kernelgod.pid"


def proc_start(pid: int) -> "str | None":
    """The kernel's start time of ``pid`` (/proc/<pid>/stat field 22): with the pid it names one
    process for good, so a pid reused by another program never passes for ours."""
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
        return stat.rsplit(")", 1)[1].split()[19]
    except (OSError, IndexError):
        return None


def is_our_supervisor(pid: int, start: "str | None") -> bool:
    """``pid`` is still the supervisor that was recorded: the same start time, and a
    ``kernelgod.py run`` from this install's own releases."""
    if not start or _kg().proc_start(pid) != start:
        return False
    try:
        cmd = [x.decode() for x in Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0") if x]
    except OSError:
        return False
    return (len(cmd) >= 3 and cmd[-1] == "run" and cmd[-2].endswith("/kernelgod.py")
            and Path(cmd[-2]).resolve().is_relative_to((_kg().home() / "releases").resolve()))


def running_pid() -> "int | None":
    """The background supervisor from the pid file ("<pid> <start time>"), if it still runs. A
    pid file from an earlier release names only the pid; its process start time is then taken
    as recorded, and the command line still has to be this install's supervisor."""
    try:
        pid, start = (_kg().pidfile().read_text().split() + [""])[:2]
        return int(pid) if _kg().is_our_supervisor(int(pid), start or _kg().proc_start(int(pid))) else None
    except (OSError, ValueError):
        return None


def supervisor_record() -> "dict | None":
    """run/supervisor.json, when its supervisor still runs."""
    try:
        rec = json.loads(_kg().run_record().read_text())
        return rec if _kg().is_our_supervisor(int(rec["pid"]), rec.get("start")) else None
    except (OSError, ValueError, KeyError, TypeError):
        return None


def supervisor_releases() -> "tuple | None":
    """The releases the running supervisor uses, which no prune of old releases removes (installer.releases_kept):
    the one it started from, and the ones its children run ("serving"), which each reload moves to what `current`
    names then, and to which a child restarted after a switch adds the new release (Supervisor.start_child). ()
    when no supervisor runs, and None when its record names no "serving", as a supervisor from before that field
    does, so the prune waits for it to restart."""
    rec = _kg().supervisor_record()
    if rec is None:
        return ()
    if not isinstance(rec.get("serving"), list):
        return None
    return tuple(r for r in (rec.get("release"), *rec["serving"]) if isinstance(r, str) and r)


def supervisor_switching(rec: dict, release: "str | None") -> bool:
    """Whether the running supervisor whose record is ``rec`` serves another release than ``release``, the one `current`
    names: a switch whose serve has not restarted yet. Its children's releases tell ("serving"), which each start and
    reload set to what `current` names then (Supervisor._configure). Its own "release" is the one its code started from,
    which a reload leaves as it was, so after a hot update that only reloaded it, that names the release before, and
    status once named such a supervisor switching after nearly every hot update. The list only grows between reloads, so one that names any other release too is a switch whose other
    children still run the release before: only the list that is ``release``
    alone is no switch. A record without "serving", from an older supervisor, is read by its own release alone, as
    before, which errs to waiting."""
    serving = rec.get("serving")
    if isinstance(serving, list):
        return serving != [release]
    return bool(rec.get("release")) and rec.get("release") != release


def wait_ready(limit_s: float, gone=None, progress: bool = True) -> "str | None":
    """None once every check passes (this supervisor's door, then KernelScope, the viewer and
    KernelBox through it), else why not: the service exited or the time limit. ``gone`` says
    how the service that was started exited, or None while it runs."""
    cfg, sec = _kg().settings(), _kg().read_secrets()
    ports = _kg().ports_for(cfg)
    t0 = last = _kg().time.monotonic()
    while True:
        # an exit first: a replacement that answers never hides that the start it waits on exited
        why = gone() if gone is not None else None
        if why:
            return why
        rec = _kg().supervisor_record()
        missing = _kg().not_ready(ports, cfg, sec, rec["door_id"]) if rec else ["the supervisor"]
        if not missing:
            return None
        waited = _kg().time.monotonic() - t0
        if waited >= limit_s:
            return f"after {waited:.0f} s, these do not answer: {', '.join(missing)}"
        if progress and _kg().time.monotonic() - last >= 15:
            _kg().say(f"waiting for {', '.join(missing)} ({waited:.0f} s so far)")
            last = _kg().time.monotonic()
        _kg().time.sleep(0.5)


def unit_active() -> bool:
    r = subprocess.run(["systemctl", "--user", "is-active", UNIT], capture_output=True, text=True)
    return r.stdout.strip() in ("active", "activating", "reloading")


def unit_state(unit: str) -> dict:
    """``unit``'s ActiveState, SubState and NRestarts as `systemctl --user show` gives them, with
    ``at``, the time it was read ({} when systemctl says nothing)."""
    at = _kg().time.time()
    r = subprocess.run(["systemctl", "--user", "show", unit, "--property=ActiveState",
                        "--property=SubState", "--property=NRestarts"], capture_output=True, text=True)
    st = dict(line.split("=", 1) for line in r.stdout.splitlines() if "=" in line)
    return dict(st, at=at) if r.returncode == 0 and st.get("ActiveState") else {}


def unit_exited(unit: str, since: dict) -> "str | None":
    """How ``unit``'s main process, which ``since`` (its unit_state just after a start) saw, has
    exited, else None while it runs or when systemctl cannot say. A start that exits before it
    ever answered is a crash even when systemd starts it again (Restart=), so its waiter gives up
    at once: waiting longer only waits out a crash loop, while a slow start still runs."""
    now = _kg().unit_state(unit)
    if not now:
        return None
    if not since:                   # the read after the start failed: count from the first that works
        since.update(now)
    again = int(now.get("NRestarts") or 0) - int(since.get("NRestarts") or 0)
    if (now["ActiveState"] in ("active", "activating", "reloading") and again <= 0
            and not now.get("SubState", "").startswith("auto-restart")):
        return None
    try:
        r = subprocess.run(["journalctl", "--user", "-u", unit, "--since", f"@{int(since['at']) - 1}",
                            "-n", "8", "-o", "cat", "--no-pager"], capture_output=True, text=True, timeout=20)
        tail = [line[:300] for line in r.stdout.splitlines() if line.strip() and not line.startswith("-- ")]
    except (OSError, subprocess.TimeoutExpired):
        tail = []
    return (f"{unit} exited before it answered"
            + (f", and systemd has started it again {again} time(s) since" if again > 0 else "")
            + f" (it is {now['ActiveState']}, {now.get('SubState') or '?'}); "
            + (f"its last lines (journalctl --user -u {unit}):\n    " + "\n    ".join(tail) if tail
               else f"see journalctl --user -u {unit}"))


# --- a release's drain of the serve (KernelScope's serve/drain.py) ---------------------

@contextlib.contextmanager
def drain_serve():
    """The running serve drained for the restart inside the ``with``:
    the serve's drain file is written, so it starts no new op and hands over its pending runs (run_pending.py),
    and the status is read until nothing a restart would cut runs, for DRAIN_MAX_S at most. A drain that runs
    out of time still lets the restart go ahead, as a restart that waited longer would keep refusing people's
    work; a press it cuts says killed_by_restart and can be run again. The file stands through the restart, so
    nothing new starts only to be cut, and it is removed when the ``with`` ends (a restarted serve has removed
    it already). Nothing happens when no supervisor runs.

    One drain at a time: the drain holds an flock on ``<drain file>.lock`` from before it writes the file until
    after the file is removed, and only the holder writes or removes the file, so a drain that ends never takes
    away another's, and the holder may replace any file it finds (a dead holder's). The kernel releases the lock
    when its holder dies. Another drain waits up to DRAIN_LOCK_WAIT_S for it and then drains afresh. A
    `cudaexplorer start` that the holder runs itself (start_env) does neither: the drain it needs stands already."""
    # Literal name so rsi_core.env tracks KG_DRAIN_HELD without cross-module constant resolution.
    if os.environ.get("KG_DRAIN_HELD") == str(os.getppid()):
        _kg().say("the update that runs this start holds the serve's drain")
        yield
        return
    # the serve's --workdir (Supervisor._configure); child_env drops every KSCOPE_ name, KSCOPE_DRAIN_FILE too,
    # so the serve reads the file there whatever this process's environment says
    work = _kg().home() / "data/kscope/work"
    if _kg().supervisor_record() is None or not work.is_dir():
        yield
        return
    from lineinfo_split.serve import drain      # the release venv's .pth puts KernelScope's sources on the path
    p = str(work / drain.NAME)
    lock = _kg()._drain_lock(p + ".lock")
    st = None
    try:
        if lock is not None:
            try:
                st = drain.begin(p)
            except OSError as e:
                _kg().say(f"the serve is restarted without a drain: {p} could not be written ({e})")
        if st is not None:
            _kg().say(_kg()._wait_drained(drain, p))
            _kg()._drain_held = True
        yield
    finally:
        _kg()._drain_held = False
        if st is not None:
            drain.unlink_if_same(p, st)
        if lock is not None:
            os.close(lock)                        # and with it the flock


def _drain_lock(path: str) -> "int | None":
    """An open descriptor holding the flock on ``path``, waited for up to DRAIN_LOCK_WAIT_S, else None (said)."""
    import fcntl
    try:
        fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
    except OSError as e:
        _kg().say(f"the serve is restarted without a drain: {path} could not be opened ({e})")
        return None
    end = _kg().time.monotonic() + _kg().DRAIN_LOCK_WAIT_S
    told = False
    while True:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return fd
        except BlockingIOError:
            pass
        if _kg().time.monotonic() >= end:
            os.close(fd)
            _kg().say(f"another drain of the serve held {path} for {_kg().DRAIN_LOCK_WAIT_S} s, so this restart has no drain of "
                "its own")
            return None
        if not told:
            _kg().say("another drain of the serve is running: this one waits for it to end")
            told = True
        _kg().time.sleep(0.2)


def start_env() -> dict:
    """The environment of a `cudaexplorer start` this process runs: KG_HOME, and DRAIN_HELD_ENV while this process
    holds the serve's drain, so that start neither waits for the drain's lock nor drains again."""
    return dict(os.environ, KG_HOME=str(_kg().home()), **({DRAIN_HELD_ENV: str(os.getpid())} if _kg()._drain_held else {}))


def _wait_drained(drain, p: str) -> str:
    """Reads the draining serve's status until it holds nothing a restart would cut, twice DRAIN_CONFIRM_S
    apart (a request admitted just before the file was written may not be counted yet), or until DRAIN_MAX_S
    has passed. Returns the line that says how it went."""
    from http.client import HTTPException      # `http` is this file's own request function
    url = f"http://127.0.0.1:{_kg().ports_for(_kg().settings())['serve']}/api/status"
    key = _kg().read_secrets()["actor_key"]
    t0 = _kg().time.monotonic()
    empties = downs = 0
    while True:
        try:
            # signed afresh each time, as the serve takes a signature for 300 s only
            code, body = _kg().http(url, _kg().signed_owner(key), timeout=_kg().DRAIN_READ_S)
            status = json.loads(body) if code == 200 else None
            refused = False
        except OSError as e:
            # urllib wraps a refused connection as URLError(reason=ConnectionRefusedError)
            status, refused = None, isinstance(getattr(e, "reason", e), ConnectionRefusedError)
        except (ValueError, HTTPException):
            status, refused = None, False
        word, proofs = drain.release_reading(status)
        took = _kg().time.monotonic() - t0
        if word in ("old", "unseen"):
            why = "predates the drain" if word == "old" else f"does not see the drain file {p}"
            return f"no drain: the serve {why}, so the restart cuts what runs"
        # nothing listening twice in a row: no serve, so nothing to finish (it crashed, or is starting). A serve
        # that answers late or badly may still hold work, so it is waited on within the bound.
        downs = downs + 1 if refused else 0
        if downs >= 2:
            return f"no drain: nothing listens on the serve's port, so it has nothing to finish ({took:.0f} s)"
        empties = empties + 1 if word == "empty" else 0
        if empties >= 2:
            return (f"drained the serve in {took:.0f} s" + (
                f"; the restart ends {proofs} phased build proof(s), which the serve does not resume"
                if proofs else ""))
        if took >= _kg().DRAIN_MAX_S:
            return (f"gave up draining the serve after {took:.0f} s (its status: {word}), so the restart cuts what "
                    "still runs, which says killed_by_restart and can be run again")
        _kg().time.sleep(_kg().DRAIN_CONFIRM_S if word == "empty" else _kg().DRAIN_POLL_S)


def cmd_start(a) -> int:
    why = _kg().interrupted_rollback()
    if why:
        _kg().say(why)
        return 1
    cfg = _kg().settings()
    _kg().prepare_home()
    rel = (_kg().home() / "current").resolve()          # the release this start runs
    use_systemd = _kg().systemd_user() and not (getattr(a, "no_systemd", False)
                                          or os.environ.get("KG_NO_SYSTEMD") == "1")
    if _kg().running_pid() or (use_systemd and _kg().unit_active()):
        # either kind: the ports must be free again. A restart (an update's, or a start over a running
        # studio) lets people's work finish first.
        with _kg().drain_serve():
            _kg().cmd_stop(a)
    try:
        _kg().check_ports(_kg().ports_for(cfg), cfg)
    except SystemExit:
        return _kg().EX_CONFIG
    if use_systemd:
        unit = installer.unit_file()
        unit.parent.mkdir(parents=True, exist_ok=True)
        unit.write_text(_kg().unit_text())
        subprocess.run(["systemctl", "--user", "daemon-reload"], check=True)
        subprocess.run(["systemctl", "--user", "enable", UNIT], check=True, capture_output=True)
        subprocess.run(["systemctl", "--user", "start", UNIT], check=True)
        started = _kg().unit_state(UNIT)
        linger = subprocess.run(["loginctl", "enable-linger"], capture_output=True).returncode == 0
        how = "a systemd user service" + ("" if linger else " (it stops when you log out: "
                                          "`loginctl enable-linger` was refused)")

        def gone():
            return _kg().unit_exited(UNIT, started)
    else:
        log = _kg().home() / "logs/cudaexplorer.log"
        fd = os.open(log, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
        with os.fdopen(fd, "ab") as out:
            p = subprocess.Popen([sys.executable, str(_kg().HERE / "kernelgod.py"), "run"],
                                 stdout=out, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                 start_new_session=True, env=dict(os.environ, KG_HOME=str(_kg().home())))
        start = None
        for _ in range(50):                          # /proc/<pid>/stat appears with the process
            start = _kg().proc_start(p.pid)
            if start:
                break
            _kg().time.sleep(0.02)
        _kg().pidfile().write_text(f"{p.pid} {start or ''}\n")
        how = f"a background process (pid {p.pid}; no systemd user session here)"

        def gone():
            return None if p.poll() is None else f"the supervisor exited ({p.returncode}); see {log}"
    _kg().say(f"started as {how}; waiting until it answers (up to {_kg().START_WAIT_S // 60} minutes, "
        "longer on a first start, which adds the tutorials)")
    why = _kg().wait_ready(_kg().START_WAIT_S, gone)
    if why:
        _kg().say(f"started as {how}, but it is not ready: {why}")
        return 1
    if not ((rel / ".smoked").is_file() or (rel / ".served").is_file()):
        # a hot release that an update switched to while the studio was stopped: this start is the
        # first time it served, so a rollback from a later update may come back to it
        installer.mark_served(rel)
    print(f"running as {how}")
    return 0


def cmd_stop(a) -> int:
    # --drain is the bundle installer's, whose restart lets people's work finish first; a stop typed by hand
    # stops at once
    if getattr(a, "drain", False):
        with _kg().drain_serve():
            return _kg().stop_supervisor()
    return _kg().stop_supervisor()


def stop_supervisor() -> int:
    if installer.unit_file().is_file() and _kg().systemd_user():
        r = subprocess.run(["systemctl", "--user", "stop", UNIT], check=False)
        if r.returncode and _kg().unit_active():
            # a caller that goes on as if it stopped (an update's snapshot copy) would read a store it still writes
            _kg().say(f"`systemctl --user stop {UNIT}` exited {r.returncode} and the unit is still active")
            return 1
    pid = _kg().running_pid()
    if pid:
        _kg()._kill(pid, signal.SIGTERM)
        end = _kg().time.monotonic() + _kg().SUPERVISOR_STOP_S
        while _kg().running_pid() == pid and _kg().time.monotonic() < end:
            _kg().time.sleep(0.1)
        if _kg().running_pid() == pid:
            _kg().say(f"the supervisor (pid {pid}) did not stop within {_kg().SUPERVISOR_STOP_S} s, so it "
                "and the processes under it are killed")
            # read at kill time, never earlier: a pid that exited since may belong to someone
            # else now. The ones under it go first, while it still holds them as their subreaper.
            for p in _kg().descendants(pid) + [pid]:
                _kg()._kill(p, signal.SIGKILL)
            end = _kg().time.monotonic() + 10
            while _kg().running_pid() == pid and _kg().time.monotonic() < end:
                _kg().time.sleep(0.1)
        if _kg().running_pid() == pid:
            _kg().say(f"the supervisor (pid {pid}) is still running; its pid file stays")
            return 1
        _kg().pidfile().unlink(missing_ok=True)
    _kg().say("stopped")
    return 0


def seed_state(data: Path) -> str:
    if (data / SEEDED).is_file():
        return "done"
    try:
        rec = json.loads((data / SEED_FAILED).read_text())
        return (f"failed: {rec.get('step')} exited {rec.get('code')} at {rec.get('at')}; the next "
                f"start tries again (see {_kg().home() / 'logs/seed.log'})")
    except (OSError, ValueError):
        return "not yet (the first start adds the examples, the tutorials and the lessons)"


def memory_cap(limit: str) -> "list[str]":
    """The command prefix that runs a job in a scope of its own with MemoryMax ``limit`` and no swap, so a job that
    runs out of memory dies alone, or [] where `systemd-run --user` cannot make one (tried once with `true`)."""
    run = shutil.which("systemd-run")
    argv = [run, "--user", "--scope", "--quiet", "--collect", f"--property=MemoryMax={limit}",
            "--property=MemorySwapMax=0", "--"] if run else []
    try:
        ok = bool(argv) and subprocess.run(argv + ["true"], capture_output=True, timeout=30).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        ok = False
    return argv if ok else []


#: what cmd_preview_build leaves out of child_env for the builder. Its throwaway serve gets none of them
#: (preview_build.py PASS_ENV), so the builder's scan refuses any value of theirs that a reply holds, and replies hold
#: them, page files included:
#: - the serve's build stamps (release_stamps): KSCOPE_DEPLOY_HOST's value is a word in a comment of the page's own
#:   boundary.js, and KSCOPE_BUILT_AT's date and hour (its part before the first colon) begin every time the serve
#:   writes within that hour of the build;
#: - KBOX_MCP_URL, set on an install that is not CPU-only: the scan splits values at colons, and its piece
#:   "//127.0.0.1" is in the page's own isa_links.js. The builder runs KernelBox offline, so it needs no URL, and the

def end_build(proc: subprocess.Popen, unit: "str | None") -> None:
    """Leave nothing of a build run in a session of its own, a preview's or a release's fast-load bake: a builder
    still running gets SIGTERM, so its own cleanup can stop what it started (preview_build.py bounded stops its serve
    and browser), and PREVIEW_STOP_S to finish it; then whatever is left in its process group and in its scope
    ``unit`` (None when it has none) is killed, which is a no-op after a build that ended cleanly."""
    if proc.poll() is None:
        proc.terminate()
        with contextlib.suppress(subprocess.TimeoutExpired):
            proc.wait(_kg().PREVIEW_STOP_S)
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(proc.pid, signal.SIGKILL)
    if unit:
        with contextlib.suppress(OSError, subprocess.TimeoutExpired):
            subprocess.run(["systemctl", "--user", "kill", "--signal=SIGKILL", f"{unit}.scope"], capture_output=True,
                           timeout=30)
    with contextlib.suppress(subprocess.TimeoutExpired):
        proc.wait(5)


def cmd_preview_build(a) -> int:
    """KG_HOME/preview for the current release: studio/cloud/preview_build.py's build, run from the release's own
    tree with its toolchain (child_env), under a memory cap and within --timeout seconds. Safe while the studio runs:
    the builder starts a serve of its own on a free loopback port over a scratch folder beside KG_HOME/preview, and
    gives it no store, no people and no token. The running door shows the new snapshot from its next start."""
    cur = _kg().home() / "current"
    if not cur.is_symlink():
        _kg().say("no release is installed here, so there is nothing to build a preview for")
        return _kg().EX_CONFIG
    rel, cfg = cur.resolve(), _kg().settings()
    py = a.python or str(rel / "venv/bin/python")
    try:
        probe = subprocess.run([py, "-c", "import playwright.sync_api"], capture_output=True, timeout=60)
        found = probe.returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        found = False
    if not found:
        _kg().say(f"{py} cannot import Playwright, which the preview's builder drives Chromium with, and a release's own "
            "Python leaves it out: pass --python with one that has it, such as a checkout's studio/.venv/bin/python")
        return _kg().EX_CONFIG
    cap = _kg().memory_cap(PREVIEW_BUILD_MEMORY)
    if not cap:
        _kg().say(f"the build runs without a memory cap, because `systemd-run --user` cannot make a scope here; it "
            f"needs about {PREVIEW_BUILD_MEMORY}B")
    # a scope named here, so that whatever of the build is left at the end can be stopped by that name
    unit = f"kernelgod-preview-build-{os.getpid()}-{time.time_ns()}"
    argv = [*cap[:-1], f"--unit={unit}", "--"] if cap else []
    argv += [py, str(rel / "repo/studio/cloud/preview_build.py"), "build", "--out", str(_kg().home() / PREVIEW_DIR),
             "--repo", str(rel / "repo"), "--arch", _kg().preview_arch(cfg), "--timeout", str(a.timeout)]
    env = {k: v for k, v in _kg().child_env(cur, cfg, ports=_kg().ports_for(cfg)).items() if k not in NOT_FOR_BUILDER}
    # a session of its own, so the builder's process group is the build's alone
    proc = subprocess.Popen(argv, env=env, stdin=subprocess.DEVNULL, start_new_session=True)
    try:
        # the builder stops itself at --timeout and cleans up; this bound is only for a builder that hangs past it
        proc.wait(a.timeout + _kg().PREVIEW_OVERRUN_S)
    except subprocess.TimeoutExpired:
        _kg().say(f"the preview's build did not stop within {a.timeout + _kg().PREVIEW_OVERRUN_S:.0f} s, so it was stopped")
        return 1
    finally:
        _kg().end_build(proc, unit if cap else None)
    if proc.returncode == 0:
        _kg().say("the door shows this snapshot from its next start (`cudaexplorer stop`, then `cudaexplorer start`)"
            if (cfg.get("preview") or "off") != "off" else
            "the preview is off in install.json; rerun install.sh with --preview link or public to show it")
    return proc.returncode


def lowest_priority() -> "list[str]":
    """The command prefix that runs a job at the lowest CPU priority (nice 19) and in the idle IO class (ionice -c3),
    so it takes only what the serves leave of the box, without either program this box lacks."""
    nice, ionice = shutil.which("nice"), shutil.which("ionice")
    return ([nice, "-n", "19"] if nice else []) + ([ionice, "-c3"] if ionice else [])


def bake_fastload(root: Path, cfg: dict, guests: "bool | None" = None) -> bool:
    """The fast-load bake of the release at ``root`` before it serves: FASTLOAD_BAKE_SCRIPT, run with the release's
    own Python and child_env, builds in <root>/sched/_fastload what the serve's first schedules for serve_arch(cfg)
    would otherwise build, and reads, not builds again, what is there already with the same inputs and code, such
    as what an older release made and hotupdate.prepare linked into this one (the cache's keys name no release).
    It runs only in a scope of its own capped at FASTLOAD_BAKE_MEMORY without swap, at the lowest CPU and IO
    priority, for at most FASTLOAD_BAKE_S, with its lines in KG_HOME/logs/FASTLOAD_BAKE_LOG.

    It never raises: it says one line, how long it took or why it failed, and a failed bake leaves its work to the
    serve, which pays it at run time as it did before the bake. Where the preview's visitors build (``guests``, or
    previews_build(cfg) when it is None, since the installer's run has not written its install.json yet), the bake
    goes on to the guests' folder (bake_guest_sched), even when it failed, unless a signal or a refused serve mode
    stopped it (SystemExit), for what is left of FASTLOAD_BAKE_S. Then, unless a signal stopped it, the starting
    kernels' bake from the live front's record (bake_starting_ahead) gets what is left after both, so all together
    stay within the bound that every caller allows for the command, an older release's installer and an operator's
    update scripts included. Each says its own line. Returns whether the release's own bake finished, because the
    release serves people without the guests' folder or a starting bake made ahead."""
    started, arch = _kg().time.monotonic(), _kg().serve_arch(cfg)
    has_script = stopped = False
    try:
        has_script = bool(arch) and (root / FASTLOAD_BAKE_SCRIPT).is_file()
        if not arch:
            why = "install.json names no arch, so there is none to bake for"
        elif not has_script:
            why = f"the release has no {FASTLOAD_BAKE_SCRIPT}"
        else:
            why = _kg().run_fastload_bake(root, cfg, [arch])
    except SystemExit as e:  # a SIGTERM or SIGHUP (_exit_on_signal), or a serve mode child_env refuses: bake no more
        why, stopped = f"{type(e).__name__}: {e}", True
    except Exception as e:  # noqa: BLE001 - whatever stops the bake, the serve does its work later
        why = f"{type(e).__name__}: {e}"
    took = _kg().time.monotonic() - started
    if why:
        _kg().say(f"fast-load bake FAILED (paid at run time instead): {why}")
    else:
        _kg().say(f"fast-load bake: {took:.1f} s ({arch})")
    # the guests' folder bakes on its own, so a release bake that failed still leaves the guests theirs; a stopped
    # command starts no new bake
    if has_script and not stopped and (_kg().previews_build(cfg) if guests is None else guests):
        _kg().bake_guest_sched(root, cfg, arch, int(_kg().FASTLOAD_BAKE_S - took))
    # last, the starting kernels' bake from the live front's record, in what both bakes left of the bound, unless a
    # signal came in either (bake_guest_sched catches its own)
    if not stopped and not SIGNALLED:
        _kg().bake_starting_ahead(root, cfg, started + _kg().FASTLOAD_BAKE_S)
    return not why


def bake_guest_sched(root: Path, cfg: dict, arch: str, limit_s: int) -> bool:
    """The bake of the guests' folder, <root>/guest_sched (KernelScope's serve/guest_sched.py), after the release's own
    (bake_fastload): the same script in a scope with the same cap, for at most ``limit_s``, for every arch a guest may
    build inline SASS for and the box's own ``arch`` (guest_sched.bake_archs), with every entry going to the folder
    rather than to the bundle's _fastload. What is there already with the same inputs and code, such as what
    hotupdate.prepare linked from the older release, is read, not built again. Once the bake's check has found every
    entry, the folder's lock files are removed and the folder is made read-only, its files 0444 and itself 0555, which
    is what tells the guest serve that it is complete (guest_sched.folder). Until then it stays
    writable, and the guest serve reads the bundle's own _fastload, as it did before the folder existed, so a guest's
    inline SASS for another arch is refused at once.

    It never raises: it says one line, how long it took or why it failed. Returns whether the folder is complete."""
    started, archs = _kg().time.monotonic(), [arch]
    try:
        from lineinfo_split.serve import guest_sched    # the release venv's .pth puts KernelScope's sources on the path
        folder, archs = root / guest_sched.FOLDER, guest_sched.bake_archs(arch)
        folder.mkdir(exist_ok=True)
        folder.chmod(0o755)          # writable for the bake, and not complete until its check passes
        why = (f"the release's own bake left {max(limit_s, 0)} s of its {_kg().FASTLOAD_BAKE_S} s" if limit_s < 1
               else _kg().run_fastload_bake(root, cfg, archs, fastload_dir=folder, limit_s=limit_s))
        if not why:
            for p in folder.iterdir():
                if p.is_symlink() or not p.is_file():
                    continue
                if p.name.endswith(".lock"):
                    # a lock file, which a writer opens for writing: no guest may, and a later bake of this folder
                    # makes its own in the then writable folder, where a read-only one would stop it
                    p.unlink()
                else:
                    p.chmod(0o444)
            folder.chmod(0o555)
    except (Exception, SystemExit) as e:  # noqa: BLE001 - whatever stops it, guests are refused another arch at once
        why = f"{type(e).__name__}: {e}"
    if why:
        _kg().say(f"guests' scheduler bake FAILED (a guest's inline SASS for another arch is refused): {why}")
        return False
    _kg().say(f"guests' scheduler bake: {_kg().time.monotonic() - started:.1f} s ({', '.join(archs)})")
    return True


def run_fastload_bake(root: Path, cfg: dict, archs: list, fastload_dir: "Path | None" = None,
                      limit_s: "float | None" = None) -> "str | None":
    """A run of the bake for ``archs``, into ``fastload_dir`` when one is given and else into the bundle's
    _fastload, for at most ``limit_s`` (FASTLOAD_BAKE_S when None): None when it finished, else why it did not
    (run_in_bake_scope)."""
    def env() -> dict:
        out = _kg().child_env(root, cfg, ports=_kg().ports_for(cfg))
        if fastload_dir is not None:
            # sass-isa's switch that moves every fast-load entry to that folder (artifact_io.fastload_dir)
            out["SASS_SCHED_FASTLOAD_DIR"] = str(fastload_dir)
        return out
    why = run_in_bake_scope(
        "kernelgod-fastload-bake", [str(root / "venv/bin/python"), str(root / FASTLOAD_BAKE_SCRIPT), *archs], env,
        _kg().FASTLOAD_BAKE_S if limit_s is None else limit_s,
        f"the fast-load bake of {root} for {' '.join(archs)}" + (f" into {fastload_dir}" if fastload_dir is not None
                                                                 else ""))
    if why == NO_SCOPE:
        why += ("; the first schedules after a start build their tables as they run. Once a systemd user manager runs "
                "for you (a login session, or `sudo loginctl enable-linger <you>`), `cudaexplorer bake-fastload` "
                "runs it")
    return why


#: why run_in_bake_scope ran nothing on a box where no scope can be made
NO_SCOPE = "`systemd-run --user` cannot make a scope here, so the bake would have no memory cap and did not run"


def run_in_bake_scope(name: str, argv: list, env_of, limit: float, what: str,
                      deadline: "float | None" = None) -> "str | None":
    """A run of ``argv`` with the environment ``env_of()`` in a scope of its own named after ``name``, capped at
    FASTLOAD_BAKE_MEMORY without swap, at the lowest priority, for at most ``limit`` s, with its lines in
    KG_HOME/logs/FASTLOAD_BAKE_LOG under a header that says ``what``: None when it finished, else why it did not.
    With a ``deadline`` (a time.monotonic() value) it runs for no longer than what is left of it once the scope can be
    made, as making one may take seconds.
    `timeout` inside the scope ends it at that bound even when this process is killed first, and a SIGTERM or SIGHUP
    to this process stops the scope before this process ends."""
    cap = _kg().memory_cap(FASTLOAD_BAKE_MEMORY)
    if not cap:
        return NO_SCOPE
    if deadline is not None:
        limit = min(limit, int(deadline - _kg().time.monotonic()))
        if limit < 1:
            return "no time was left of its bound"
    env = env_of()
    # a scope named here, so that whatever of the bake is left at the end can be stopped by that name
    unit = f"{name}-{os.getpid()}-{time.time_ns()}"
    argv = [*cap[:-1], f"--unit={unit}", "--", "timeout", "-k", str(BAKE_KILL_S), str(limit),
            *_kg().lowest_priority(), *argv]
    log = installer.private_dir(_kg().home() / "logs") / FASTLOAD_BAKE_LOG
    with open(log, "a") as out:
        out.write(f"--- {what}, {_kg().time.strftime('%Y-%m-%dT%H:%M:%SZ', _kg().time.gmtime())}\n")
        out.flush()
        start = out.tell()
        began = _kg().time.monotonic()
        # a session of its own, so the bake's process group is the bake's alone
        proc = subprocess.Popen(argv, env=env, stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT,
                                start_new_session=True)
        held = {s: signal.signal(s, _exit_on_signal) for s in (signal.SIGTERM, signal.SIGHUP)}
        try:
            # `timeout` ends it first; this bound is only for a scope that outlives its own
            proc.wait(limit + BAKE_KILL_S + 20)
        except subprocess.TimeoutExpired:
            return f"it did not end within {limit} s, so it was stopped (its lines are in {log})"
        finally:
            _kg().end_build(proc, unit)
            for s, was in held.items():
                signal.signal(s, was)
    if proc.returncode == 0:
        return None
    if _kg().time.monotonic() - began >= limit:     # `timeout` ended it, with 124, or 137 after its SIGKILL
        return f"it did not finish within {limit} s, so it was stopped (its lines are in {log})"
    try:
        with open(log, "rb") as f:
            f.seek(start)
            said = f.read()[-4000:].decode(errors="replace").strip().splitlines()[-1:]
    except OSError:
        said = []
    said = said[0][:300] if said else "it said nothing"
    # a signal that ended `timeout`, or the bake under it (`timeout` then exits 128 and the signal)
    sig = -proc.returncode if proc.returncode < 0 else proc.returncode - 128 if proc.returncode > 128 else 0
    if sig:
        return (f"it was killed by signal {sig}"
                + (f", as its scope's MemoryMax={FASTLOAD_BAKE_MEMORY} kills" if sig == signal.SIGKILL else "")
                + f" (its lines are in {log}; the last: {said})")
    return f"{said} (exit {proc.returncode}; its lines are in {log})"


#: the people's folder of the starting kernels' bakes, and the record a front keeps in the folder of the bake it stands
#: on (KernelScope's serve/people.py STARTING_DIR and serve/starting_bake.py BAKE_INPUTS), which an update's bake before
#: its switch reads (bake_starting_ahead)
STARTING_DIR, BAKE_INPUTS = ".starting", "inputs.json"
#: the least of FASTLOAD_BAKE_S that must be left for that bake to run: the start kernel alone takes 20 to 50 s on a busy
#: box, and the whole set two to four minutes
STARTING_AHEAD_MIN_S = 60
#: an absolute path within an environment value, up to the next separator (starting_ahead_env)
_ABS_PATH = re.compile(r"/[^\s:;,=\"']*")
#: the most of a record that bake_starting_ahead reads
INPUTS_MAX_BYTES = 1 << 20


def live_inputs(arch: str) -> "Path | None":
    """The record of the bake the live front stands on for ``arch`` (BAKE_INPUTS), as far as files show it: the newest
    in a bake's folder under the people's STARTING_DIR that a front made, not a bake ahead, while the release that is
    current now served (its KSCOPE_RELEASE_SHA); else None."""
    starting = _kg().people_dir() / STARTING_DIR
    try:
        names = os.listdir(starting)
    except OSError:
        return None
    live = _kg().release_stamps(_kg().home() / "current").get("KSCOPE_RELEASE_SHA")
    found = []
    for name in names:
        path = starting / name / BAKE_INPUTS
        if not name.startswith(arch + "-") or path.is_symlink() or not path.is_file():
            continue
        try:
            st = path.stat()
            rec = json.loads(path.read_bytes()) if st.st_size <= INPUTS_MAX_BYTES else None
        except (OSError, ValueError):
            continue
        if isinstance(rec, dict) and rec.get("arch") == arch and rec.get("ahead") is not True \
                and isinstance(rec.get("env"), dict) and rec["env"].get("KSCOPE_RELEASE_SHA") == live:
            found.append((st.st_mtime_ns, path))
    return max(found)[1] if found else None


def starting_ahead_env(front_env: dict, root: Path) -> dict:
    """The environment the live front gave its bake (``front_env``, its record's), as that front's will be once the
    release at ``root`` is current, to run that bake in now. A path in the release's sources and scheduler data
    (KG_HOME/current/repo, /pylink and /sched: its code, the files the code reads, and the tables and fast-load cache
    the preceding bake warmed, never the live release's), however spelled, and each path named by the live
    release's real folder (its header precompile) move to ``root``, and its stamps, guests' folder and oracle pin are
    ``root``'s (child_env). The other KG_HOME/current paths stay as they are, as the new front's are spelled the same and
    the inline SASS verifier's identity holds most of its knobs by their literal value: until the switch they name the
    live release's toolkit and binaries, which are the new release's too, as bake_starting_ahead makes a bake ahead only
    for a release of the same bundle."""
    home = _kg().home()
    new = str(root.resolve())
    current, live = str(home / "current"), str((home / "current").resolve())
    moves = [(live, new)] + [(f"{current}/{part}", f"{new}/{part}") for part in ("repo", "pylink", "sched")]

    def plain(path: str) -> str:
        """An odd spelling of a moved path made plain and moved (current/./repo), else `path`."""
        spelled = os.path.normpath(path)
        for old, to in moves:
            if spelled == old or spelled.startswith(old + "/"):
                return to + spelled[len(old):]
        return path

    def moved(value: str) -> str:
        for old, to in moves:
            # `old` as written, as a whole path or a path's start, never the start of a longer folder's name
            value = re.sub(r"(?<![^\s:;,=\"'])" + re.escape(old) + r"(?=/|:|$)", lambda _m, to=to: to, value)
        # then each other absolute path in the value, as far as a separator, but no address's //host
        return _ABS_PATH.sub(lambda m: m.group(0) if m.group(0).startswith("//") else plain(m.group(0)), value)
    env = {k: moved(str(v)) for k, v in front_env.items() if k not in _kg().STAMP_KEYS}
    env.update(_kg().release_stamps(root))
    guests = root.resolve() / installer.GUEST_SCHED
    if guests.is_dir():
        env["KSCOPE_GUEST_SCHED"] = str(guests)
    else:
        env.pop("KSCOPE_GUEST_SCHED", None)
    if "KG_ORACLE_BUILD" in env:
        oracle = _kg().lock_pin(root, "nvidia-cuda-nvdisasm")
        if oracle:
            env["KG_ORACLE_BUILD"] = oracle
        else:
            env.pop("KG_ORACLE_BUILD")
    return env


def bake_starting_ahead(root: Path, cfg: dict, deadline: float) -> None:
    """The starting kernels' bake of the release at ``root`` before it serves (KernelScope's
    `python -m lineinfo_split.serve.starting_bake ahead`), so that the first new person after an update's
    switch waits for no bake: made from the record the live front keeps beside the bake it stands on (live_inputs),
    in the environment that front's will be (starting_ahead_env), into the people's STARTING_DIR, where the new front
    finds it ready, in a scope as the fast-load bake's (run_in_bake_scope) until ``deadline`` (a time.monotonic()
    value). Only a release of the live release's bundle gets one, as the bake reads the live release's toolkit and
    scheduler data until the switch. Where anything differs, the new front's key differs, and it bakes at its start as
    before and says which parts differed.

    It never raises. On a box with no such record (a new install, a front that never baked, a release from before the
    record) it does nothing and says nothing; else it says one line, how long it took or why it made no bake."""
    started, arch = _kg().time.monotonic(), _kg().serve_arch(cfg)
    try:
        record = live_inputs(arch) if arch else None
        if record is None:
            return
        home = _kg().home()
        live_bundle = hotupdate.identity((home / "current").resolve()).get("bundle_commit")
        new_bundle = hotupdate.identity(root.resolve()).get("bundle_commit")
        left = deadline - _kg().time.monotonic()
        if left < STARTING_AHEAD_MIN_S:
            why = f"only {max(int(left), 0)} s of the fast-load bake's bound was left"
        elif not live_bundle or live_bundle != new_bundle:
            why = (f"the release comes from bundle {str(new_bundle)[:10]} and the live one from {str(live_bundle)[:10]}, "
                   "so the toolkit and scheduler data the bake would read before the switch are not the release's own")
        else:
            rec = json.loads(record.read_bytes())
            env = starting_ahead_env(rec["env"], root)
            if "HOME" in os.environ and "HOME" not in env:    # never in the key; the locale is
                env["HOME"] = os.environ["HOME"]
            why = run_in_bake_scope(
                "kernelgod-starting-ahead",
                [str(root / "venv/bin/python"), "-m", "lineinfo_split.serve.starting_bake", "ahead",
                 "--root", str(record.parent.parent), "--inputs", str(record),
                 "--release-as", str(home / "current"), "--release-as", str((home / "current").resolve()),
                 "--release-as", str(root)],                # as root's interpreter names its site folders
                lambda: env, left, f"the starting kernels' bake of {root} for {arch} before its switch",
                deadline=deadline)
    except SystemExit as e:                         # a SIGTERM or SIGHUP (_exit_on_signal): bake no more
        why = f"{type(e).__name__}: {e}"
    except Exception as e:                          # noqa: BLE001 - the new front bakes at its start instead
        why = f"{type(e).__name__}: {e}"
    took = _kg().time.monotonic() - started
    if why:
        _kg().say(f"starting kernels' bake before the switch: none made (the new front bakes at its start instead): "
                  f"{why}")
    else:
        _kg().say(f"starting kernels' bake before the switch: {took:.1f} s ({arch})")


#: whether a SIGTERM or SIGHUP came (_exit_on_signal), which a step that catches its SystemExit itself may hide
#: (bake_guest_sched): no bake starts after one (bake_fastload)
SIGNALLED: list = []


def _exit_on_signal(signum, frame) -> None:
    """A SIGTERM or SIGHUP as SystemExit, so that the ``finally`` which stops a job's scope runs first."""
    SIGNALLED.append(signum)
    raise SystemExit(f"this process was stopped by {signal.Signals(signum).name}")


def cmd_bake_fastload(a) -> int:
    """The fast-load bake (bake_fastload) of the release at --root (default the current one) for --arch (default
    install.json's), which the installer runs after a new release's smoke and a hot update before its switch
    (installer.bake_fastload), and of the guests' folder with --guests, or with neither --guests nor --no-guests where
    install.json lets the preview's visitors build and the release is the current one. It says one line, how long the
    bake took or why it failed, and exits 0 when the release's own bake finished, else installer.BAKE_FAILED: the
    installer and an update go on either way, `update --bake-only` stops.

    Every caller that knows the guests' folder names --guests or --no-guests for a release it has not switched to yet
    (bake_release, installer.install). A caller that names neither is an update run by a release from before the
    folder. Its check of the release it kept (hotupdate.still_prepared, whose tree_stamp leaves
    out only sched/_fastload) would count the folder as a change after the countdown, build the release again, and
    fail to remove the read-only folder. So that release gets no folder: it serves without one, which refuses a
    guest's inline SASS for another arch at once (KernelScope's guest_build._unprepared), and the next update, which
    this release's own CLI runs, bakes the folder of the release it switches to."""
    cfg = dict(_kg().settings())
    if a.cpu_only is not None:
        cfg["cpu_only"] = a.cpu_only
    if a.arch:
        cfg["arch"] = a.arch
    root = Path(a.root) if a.root else _kg().home() / "current"
    older_update = (a.guests is None and _kg().previews_build(cfg)
                    and root.resolve() != (_kg().home() / "current").resolve())
    baked = _kg().bake_fastload(root, cfg, guests=False if older_update else a.guests)
    if older_update and baked:
        _kg().say(f"guests' scheduler bake: not run for {root.name[:12]}, which is not the current release, since "
            "neither --guests nor --no-guests was named, as an update run by an older release asks (one from before "
            "the guests' folder would count a folder as a change to the release); the release serves without one (a "
            "guest's inline SASS for another arch is refused), and the next update bakes the folder of the release it "
            "switches to")
    return 0 if baked else installer.BAKE_FAILED


def bake_takes_guests(rel: Path) -> bool:
    """Whether release ``rel``'s `cudaexplorer bake-fastload` takes --guests and --no-guests, asked of that release's
    own CLI (its --help), as an update script can ask a release's `update --help` for --bake-only. A release from
    before the guests' folder (a revert of it, say) refuses a flag it does not know, so bake_release names one only
    to a CLI that lists both. One that does not answer counts as taking neither, which bakes no folder."""
    try:
        r = installer.kernelgod(rel, "bake-fastload", "--help", env=dict(os.environ, KG_HOME=str(_kg().home())),
                                check=False, timeout=60)
    except (installer.Refused, OSError):
        return False
    return r.returncode == 0 and "--no-guests" in r.stdout


def bake_release(new: Path, bake_only: bool = False) -> bool:
    """A hot update's fast-load bake of its new release ``new``, by that release's own CLI (installer.bake_fastload)
    while the old release still serves; True when it finished, and BAKED_MARK in ``new`` then records it. A release
    an earlier `cudaexplorer update --bake-only` prepared and baked, which hotupdate.prepare kept after checking it, is
    not baked again while its cache holds what that bake left (hotupdate.cache_stamp), so the restart after
    a release window counts down follows at once. Where visitors build, only a run with ``bake_only``, which
    comes before any page counts down, bakes it again for a guests' folder that is not complete: after the countdown
    that bake (the release's own again, then the folder's) would hold the switch for up to FASTLOAD_BAKE_S. It tells
    a release whose command takes --guests and --no-guests (bake_takes_guests) whether to make the guests' folder,
    because that command makes one for a release that is not current only when told (cmd_bake_fastload)."""
    cfg = _kg().settings()
    arch, mark = _kg().serve_arch(cfg), new / hotupdate.BAKED_MARK
    if not (new / FASTLOAD_BAKE_SCRIPT).is_file():
        # a release from before the bake (a revert of it, say) has no `cudaexplorer bake-fastload` to run, and its
        # serves build what they need as they always did, so the update and the release window go on
        _kg().say(f"fast-load bake: {new.name[:12]} has no {FASTLOAD_BAKE_SCRIPT}, as it predates the bake, so it is not "
            "baked")
        return True
    if not arch:
        _kg().say("fast-load bake FAILED (paid at run time instead): install.json names no arch, so there is none to "
            "bake for")
        return False
    with contextlib.suppress(OSError, ValueError, AttributeError):
        # only a kept release has one: prepare builds every other one afresh
        was = json.loads(mark.read_text())
        why = "is for another arch or its cache changed since"
        if was.get("arch") == arch and was.get("cache") == hotupdate.cache_stamp(new):
            done = f"fast-load bake: done before the switch was due, by the run that prepared {new.name[:12]}"
            # where visitors build, the guests' folder too, which its bake leaves read-only only once it is complete:
            # a guests' bake that failed does not fail the release's, so the mark alone does not say it finished
            folder = new / installer.GUEST_SCHED
            if not _kg().previews_build(cfg) or (folder.is_dir() and not folder.stat().st_mode & 0o222):
                _kg().say(done)
                return True
            if not bake_only:
                _kg().say(f"{done}; its guests' folder is not complete, and baking it now would hold the switch, so "
                    "a guest's inline SASS for another arch is refused on this release")
                return True
            why = "left the guests' folder not complete"
        _kg().say(f"fast-load bake: the bake the run that prepared {new.name[:12]} made {why}, so it is baked again")
    guests = _kg().previews_build(cfg) if _kg().bake_takes_guests(new) else None
    if not installer.bake_fastload(new, dict(os.environ, KG_HOME=str(_kg().home())), bool(cfg.get("cpu_only")), arch,
                                   guests=guests):
        return False
    mark.write_text(json.dumps({"arch": arch, "at": _kg().time.time(), "cache": hotupdate.cache_stamp(new)}) + "\n")
    return True


# `cudaexplorer quiet` counts the GPU queue only from a read of it at most QUIET_FRESH_MS old. The serve refreshes its
# copy when something reads it (status.py gpu_queue_status), so a reader that comes once a minute first meets the

def quiet_counts(status: dict) -> dict:
    """What `cudaexplorer quiet` prints of the serve's status: whole numbers only, each None when the status lacks it
    or holds something else. ``in_flight`` is what a release's drain counts (requests, runs answered pending,
    phased builds' proofs; people's serves' own work only while a drain asks them), ``gpu_queue`` every row running
    or waiting at the serve's KernelBox, whoever sent it (its ``totals``, which no visibility setting trims), from a
    read at most QUIET_FRESH_MS old, and ``people_acted`` how many people made a request in the last
    ``people_acted_within_s`` seconds (a people front's own count)."""
    def count(v):
        return v if type(v) is int and v >= 0 else None

    def block(key):
        v = status.get(key)
        return v if isinstance(v, dict) else {}
    queue, people = block("gpu_queue"), block("people_acted")
    totals = queue.get("totals") if isinstance(queue.get("totals"), dict) else {}
    age = count(queue.get("age_ms"))
    fresh = age is not None and age <= _kg().QUIET_FRESH_MS and not queue.get("pending")
    return {"in_flight": count(status.get("in_flight")),
            "gpu_queue": count(totals.get("total")) if fresh else None,
            "people_acted": count(people.get("count")), "people_acted_within_s": count(people.get("within_s"))}


def cmd_quiet(a) -> int:
    """One JSON line of counts of what a restart of this studio would cut now (quiet_counts), from the serve's own
    status as its owner reads it, for a release loop's window (docs/self-hosting.md, "Update"). It prints
    counts and nothing else of the status: no person's label, id or data. A count it cannot read is null, which
    the loop reads as busy. Exits 1, saying why on stderr, when the status cannot be read."""
    from http.client import HTTPException      # `http` is this file's own request function
    url = f"http://127.0.0.1:{_kg().ports_for(_kg().settings())['serve']}/api/status"
    key = _kg().read_secrets()["actor_key"]
    for n in range(_kg().QUIET_READS):
        try:
            code, body = _kg().http(url, _kg().signed_owner(key), timeout=_kg().DRAIN_READ_S)
            status = json.loads(body) if code == 200 else None
        except (OSError, ValueError, HTTPException) as e:
            print(f"cudaexplorer: the serve's status could not be read: {type(e).__name__}: {str(e)[:200]}",
                  file=sys.stderr)
            return 1
        if not isinstance(status, dict):
            print(f"cudaexplorer: the serve's status answered HTTP {code}", file=sys.stderr)
            return 1
        counts = _kg().quiet_counts(status)
        if counts["gpu_queue"] is not None or n == _kg().QUIET_READS - 1:
            break
        _kg().time.sleep(_kg().QUIET_GAP_S)             # the read asked the serve to refresh its copy of the queue
    print(json.dumps(counts, sort_keys=True))
    return 0


def notice_seconds(text: str) -> int:
    """`cudaexplorer notice --in`'s value: a whole number of seconds from 1 to 3600."""
    if not (text.isascii() and text.isdigit() and 1 <= int(text) <= 3600):
        raise argparse.ArgumentTypeError(f"{text!r} is not a whole number of seconds from 1 to 3600")
    return int(text)


def cmd_notice(a) -> int:
    """A release's notice to every open page of this studio that it restarts in ``--in`` seconds, or with --clear its
    withdrawal (KernelScope's serve/release_notice.py). It writes a time in
    the serve's work directory, where only this box's owner can write, as the drain's file stands there; the serve
    passes it to each page's activity poll, and deletes it when it starts again. Exits 1 when there is no serve's
    work directory to write it in."""
    work = _kg().home() / "data/kscope/work"
    if not work.is_dir():
        _kg().say(f"no notice: {work} is not there, so no serve would read one")
        return 1
    from lineinfo_split.serve import release_notice     # the release venv's .pth puts KernelScope's sources on the path
    if a.clear:
        _kg().say("the release's notice is withdrawn" if release_notice.clear(str(work)) else "no notice stood")
        return 0
    at = _kg().time.time() + a.seconds
    release_notice.write(str(work), at)
    _kg().say(f"every open page counts down to a restart in {a.seconds} s, at {_kg().time.strftime('%H:%M:%S', _kg().time.gmtime(at))}Z")
    return 0


def cmd_status(a) -> int:
    cfg = _kg().settings()
    rec = _kg().supervisor_record()
    # whether the install's KernelBox answers the persons' token, asked once for not_ready and guests_gpu
    persons_up = None
    if rec and installer.shared_personal_kbox(cfg):
        persons_up = _kg().persons_kbox_up(_kg().ports_for(cfg)["kbox"])
    missing = (_kg().not_ready(_kg().ports_for(cfg), cfg, _kg().read_secrets(), rec["door_id"], persons_up) if rec
               else ["the supervisor"])
    cur = _kg().home() / "current"
    who = hotupdate.identity(cur.resolve()) if cur.is_symlink() else {}
    guests = installer.guests_gpu(cfg, persons_up)
    # the running people front's own status, asked once, for its namespace view and the release check below
    front = _kg().front_status(cfg, rec is not None)
    view = _kg().namespace_view(front)
    print(json.dumps({"running": not missing, "not_answering": missing, "port": cfg.get("port"),
                      "cpu_only": cfg.get("cpu_only"),
                      # an install that never chose runs the default, which a hot update may have
                      # just switched it to, so the owner reads that here
                      "retention": ("shared" if not _kg().runs_personal(cfg) else "personal"
                                    if installer.retention_chosen_by_owner(cfg) else "personal (default, never chosen)"),
                      # where a guest's GPU work goes, or the one sentence saying it cannot run
                      **({"guests_gpu": guests} if guests else {}),
                      "release": os.path.basename(os.readlink(cur)) if cur.is_symlink() else None,
                      # what the release's sources are: a bundle's, a hot update's (its code commit,
                      # on the bundle its natives and venv came from), or patched by hand (unknown)
                      "kind": who.get("kind"), "code_commit": who.get("code_commit"),
                      "bundle_commit": who.get("bundle_commit"),
                      **({k: who[k] for k in ("on_main", "hot_files", "updated_at") if k in who}),
                      **({"release_problems": who["problems"]} if who.get("problems") else {}),
                      # a switch not restarted yet, which every reader of this field waits for, so it is never empty
                      **({"supervisor_release": rec.get("release") or "unknown"}
                         if rec and supervisor_switching(rec, who.get("release")) else {}),
                      "seed": _kg().seed_state(_kg().home() / "data/kscope"),
                      # what the running door shows a visitor with no account, or why it shows nothing
                      **({"preview": rec["preview"]} if rec and rec.get("preview") else {}),
                      # whether the running studio starts a person's serve only with its own filesystem view and
                      # CPU share and memory cap, under a cap on all persons together ("required") or without them
                      # too ("off"), as its last start or reload decided from install.json and the environment
                      # (Supervisor._configure)
                      **({"person_isolation": rec["person_isolation"]}
                         if rec and rec.get("person_isolation") else {}),
                      # the WARNING that a KBOX_WORKER_CONFINE word was left out of the KernelBox of a studio whose
                      # people run kernels (_kg_common.worker_confine_setting)
                      **({"worker_confine": rec["worker_confine"]} if rec and rec.get("worker_confine") else {}),
                      # the line of the operator's KBOX_WORKER_PAGEABLE_ACCESS=allow, in effect or left out of a
                      # page-only studio (_kg_common.host_memory_setting)
                      **({"host_memory": rec["host_memory"]} if rec and rec.get("host_memory") else {}),
                      # whether each person's serve gets its own view of the filesystem: "on", or the running
                      # front's reason why not (KernelScope's person_view.probe); nothing while no front answers
                      **({"namespace_view": view} if view else {}),
                      # the kept data/work pairs and what each costs on disk; no prune removes an
                      # older one (<release>.before-<hex>), so the owner removes it with
                      # `cudaexplorer snapshots --remove NAME`
                      "snapshots": installer.kept_snapshots(_kg().home()),
                      # whether people's parses read the release's header precompile set, or each
                      # person's account builds its own PCHs again
                      **({"release_pch": _kg().release_pch_line(cfg, front)} if cur.is_symlink() else {}),
                      # the last nightly (or hand-run) read-back of the release against its bundle, with the paths
                      # of the files it found differing and repaired
                      **({"scrub": scrubbed} if (scrubbed := scrub_line()) else {})},
                     indent=1))
    return 0 if not missing else 3


def scrub_line() -> "dict | None":
    """scrub.status_line for this install, or None before the first scrub, or from a release without scrub.py."""
    try:
        import scrub
    except ImportError:
        return None
    return scrub.status_line(_kg().home())


def cmd_scrub(a) -> int:
    """`cudaexplorer scrub [--repair] [--json]`: the current release read back against its bundle (scrub.py). It is
    imported only when it runs, so an older release's hot-update applier, which carries this file but not scrub.py
    (hotupdate.APPLIER_FILES), still loads kernelgod.py."""
    import scrub
    if installer.read_marker(_kg().home()) is None:
        _kg().say(f"{_kg().home()} is not a CUDA Explorer install (it holds no {installer.MARKER}): nothing was scrubbed")
        return 4
    return scrub.run(_kg().home(), a.repair, a.json)


def cmd_release_sass_reference(a) -> int:
    """Run the builder in place so the installer's timeout covers the build itself."""
    root = Path(a.root).resolve()
    # The installer has not yet written this release's CPU/GPU choice to install.json.
    cfg = dict(_kg().settings(), cpu_only=root.name.endswith("-cpu"))
    env = _kg().child_env(root, cfg, ports=_kg().ports_for(cfg),
                          environ=installer.sass_reference_env(_kg().home()))
    py = str(root / "venv/bin/python")
    os.execve(py, [py, "-s", "-P", "-B", str(root / installer.INLINE_SASS / "reference_file.py")], env)
    return 1                                  # never reached


def release_pch_command(root: Path, cfg: dict, tail: list) -> "tuple[list, dict]":
    """The command and environment that run lineinfo_split/release_pch.py for the release at ``root``,
    with ``tail`` after the set's directory: the release's own python, in the environment its serve
    gets (child_env), because the set's keys name what that environment selects, so the build, the
    check and the serve's parses compute the same ones."""
    root = root.resolve()
    return ([str(root / "venv/bin/python"), "-s", "-P", "-B", "-m", "lineinfo_split.release_pch",
             str(root / "pch"), *tail], _kg().child_env(root, cfg, ports=_kg().ports_for(cfg)))


def cmd_release_pch(a) -> int:
    """Build the header precompile set of the release at ``a.root`` (lineinfo_split/release_pch.py) in
    the environment its serve gets: what installer.build_release_pch runs, for a new release and for a
    hot update's. It becomes that build, so a limit its caller sets ends the build itself."""
    argv, env = _kg().release_pch_command(Path(a.root), _kg().settings(), [x for arch in a.arch for x in ("--arch", arch)])
    os.execve(argv[0], argv, env)
    return 1                                  # never reached


def front_status(cfg: dict, running: bool) -> dict:
    """The running people front's own status, as the owner reads it (/api/status), or {} when no
    supervisor runs, the install keeps one shared workspace, or the front does not answer."""
    if not running or not _kg().runs_personal(cfg):
        return {}
    try:
        return _kg()._serve_status(f"http://127.0.0.1:{_kg().ports_for(cfg)['serve']}",
                                   _kg().signed_owner(_kg().read_secrets()["actor_key"]))
    except (OSError, ValueError, SystemExit):
        return {}


def namespace_view(st: dict) -> "str | None":
    """Whether a people front's status ``st`` (front_status) says each person's serve gets its own
    view of the filesystem: "on", the front's reason why not, or None when it says nothing."""
    workspace = st.get("workspace")
    nv = workspace.get("namespace_view") if isinstance(workspace, dict) else None
    if not isinstance(nv, dict):
        return None
    return "on" if nv.get("on") else str(nv.get("why") or "the front gives none")


def release_pch_line(cfg: dict, st: dict) -> str:
    """The release check's line on the current release's header precompile set (release_pch.py --check):
    for each arch the release serves, whether the set holds the entry a reader would use, asked of the
    release's own python in its serve's environment (release_pch_command), and whether people's serves
    read it, which they do only inside a view of their own; whether the box gives one is the running
    front's answer, in its status ``st`` (front_status, {} while none runs), which it probes at its start.
    It writes nothing and names no person. Its limit is 30 s, as a status command's: the check loads
    libclang and computes one key an arch.

    The check is of ``current``'s set. A running front whose build stamps are not ``current``'s
    (release_stamps) started from another release, after `update --no-restart` or between a switch
    and its restart, and its people read that release's set, or none: the line then says so, and that
    its answer holds for ``current`` once the front restarts."""
    cur = _kg().home() / "current"
    arches = hotupdate.record(cur.resolve()).get("arches") or []
    if not arches:
        return "release pch: the release names no arch"
    view, other = None, ""
    if not _kg().runs_personal(cfg):
        view = "this install runs one shared workspace, so no person's serve reads the set"
    elif st:
        view = _kg().namespace_view(st)
        build, stamps = st.get("build"), _kg().release_stamps(cur)
        if isinstance(build, dict) and (build.get("release"), build.get("commit"), build.get("built_at")) != (
                stamps.get("KSCOPE_RELEASE_NAME"), stamps.get("KSCOPE_RELEASE_SHA"), stamps.get("KSCOPE_BUILT_AT")):
            other = (f"release pch: the running front started from another release than current "
                     f"({build.get('release') or 'unnamed'}, commit {(build.get('commit') or 'unknown')[:12]}), "
                     "so until it restarts people's serves read that release's set, or none; "
                     "for current once it restarts: ")
    try:
        argv, env = _kg().release_pch_command(cur, cfg, [*(x for a in arches for x in ("--arch", a)), "--check",
                                                   *(["--view", view] if view else [])])
        said = subprocess.run(argv, capture_output=True, text=True, errors="replace", timeout=30, env=env)
        lines = said.stdout.strip().splitlines()
        line = lines[-1] if lines else f"release pch: the check said nothing ({said.stderr.strip()[-200:]})"
    except (Exception, SystemExit) as e:  # noqa: BLE001 - the status says so, and reports the rest
        line = f"release pch: the check did not run ({type(e).__name__})"
    return other + line.removeprefix("release pch: ") if other else line


def cmd_open(a) -> int:
    cfg = _kg().settings()
    port = cfg.get("port", installer.DEFAULT_PORT)
    owner = _kg().read_secrets()["owner"]
    req = {"ttl_s": a.ttl}
    if getattr(a, "label", None) is not None:
        req["label"] = a.label
    if getattr(a, "owner", False):
        req["owner"] = True
    try:
        status, body = _kg().owner_get(port, "/_kg/api/login-code", owner, json.dumps(req).encode())
    except OSError as exc:
        _kg().say_no_answer(port, exc)
        return 1
    res = _kg().reply_json(status, body)
    code = res.get("code")
    if status != 200 or not isinstance(code, str):
        print(f"cudaexplorer: the studio refused a sign-in code: {res.get('error') or f'HTTP {status}'}",
              file=sys.stderr)
        return 1
    person = res.get("person") if isinstance(res.get("person"), dict) else None
    if person and not a.code_only:
        print(f"cudaexplorer: for a new person {person.get('id')}"
              + (f" ({person.get('label')})" if person.get("label") else ""), file=sys.stderr)
    # the owner's link opens at the public address when `cudaexplorer invite --base` kept one, so the owner can open
    # it from their own machine and then set a username and a password there (/_kg/account)
    kept = _kg().config_dir() / INVITE_BASE_FILE
    base = (getattr(a, "base", None) or "").strip().rstrip("/")
    if base and not re.fullmatch(r"https?://[^\s#?]+", base):
        print("cudaexplorer: --base is the studio's address as a browser opens it, such as "
              "https://HOST/PREFIX/lineinfo", file=sys.stderr)
        return 1
    if not base:
        base = kept.read_text().strip() if getattr(a, "owner", False) and kept.is_file() else f"http://127.0.0.1:{port}"
    print(code if a.code_only else f"{base}/_kg/login#code={code}  (once, {a.ttl} s)")
    return 0

