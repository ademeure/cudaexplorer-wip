"""``lineinfo-split presets install``: install the course projects (the lessons and case studies)
into an existing store, through a stock offline serve over it, as the self-host seed and the hosted
studio's image bake do after the tutorials.

The serve binds 127.0.0.1 on a free port and runs offline (``KBOX_MCP_OFFLINE=1``, ``MODAL_SERVER_URL``
at a dead port, no boundary or token in its environment, ``--cpu-only``), so an install can never
dispatch GPU work. Its environment also drops every host-read root (an import inbox, import, H5 or
watch roots would pull host files into the store), the removed no-retention serve's settings, which a
serve refuses to start with, and every proxy, so its loopback requests stay on the box. It runs without the workflow pool, whose workers would outlive the serve,
and a stop ends the serve's whole process group.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import select
import signal
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional

from rsi_core import io as _rio

from . import tied_start

KSCOPE_ROOT = Path(__file__).resolve().parents[2]
SERVE_START_S = 180.0
STOP_TERM_WAIT_S = 30.0
INSTALL_TIMEOUT_S = 3600.0
# The environment an install's serve and installers never get: a boundary to dispatch to, a token to
# dispatch with, a mode that is not the stock serve's, or a knob a public serve refuses because it
# reads host files or writes a user's bytes (rsi_core.serve_mode.public_env_conflicts).
_DROP_ENV = ("KBOX_MCP_URL", "KBOX_MCP_BOUNDARY", "KBOX_MCP_TOKEN", "KERNELSCOPE_MCP_TOKEN",
             "MODAL_TOKEN_ID", "MODAL_TOKEN_SECRET", "KG_EPHEMERAL", "KG_RETENTION",
             "KSCOPE_IMPORT_INBOX", "KSCOPE_WATCH_ROOTS", "RSI_TOOL_ENV_PASS", "KBOX_SCHED_DEBUG",
             "KBOX_SCHED_CAPTURE", "KSCOPE_NVCC_FLAGS_POLICY", "KSCOPE_IMPORT_ROOTS", "KSCOPE_H5_ROOTS")
# Any other host-read root a later knob adds, by its spelling (KSCOPE_<X>_ROOTS, KSCOPE_<X>_INBOX).
_HOST_READ_SUFFIXES = ("_ROOTS", "_INBOX")
_PROXY_ENV = ("http_proxy", "https_proxy", "all_proxy", "ftp_proxy")
# The serve's workflow pool starts workers in sessions of their own, which outlive the serve's
# process group; an install runs without it, so stopping that group stops everything it started.
_SET_ENV = {"KBOX_MCP_OFFLINE": "1",
            "MODAL_SERVER_URL": "http://127.0.0.1:9",    # a router's own ModalGPU ignores the offline flag
            "KG_CPU_ONLY": "1", "KBOX_WORKFLOW_POOL": "0", "KSCOPE_POOL_PREWARM": "0",
            "NO_PROXY": "127.0.0.1,localhost", "no_proxy": "127.0.0.1,localhost"}
_SERVE_URL_RE = re.compile(r"^\[serve\] (http://127\.0\.0\.1:(\d+)/)")


class BakeError(Exception):
    pass


def offline_env(base: Optional[Dict[str, str]] = None) -> Dict[str, str]:
    """The install's environment: the caller's, with every GPU route, host-input knob and proxy
    removed. Raises :class:`BakeError` if a public serve would still refuse something in it."""
    from rsi_core import serve_mode
    env = dict(os.environ if base is None else base)
    for k in list(env):
        if (k in _DROP_ENV or k.lower() in _PROXY_ENV
                or (k.startswith("KSCOPE_") and k.endswith(_HOST_READ_SUFFIXES))):
            env.pop(k)
    env.update(_SET_ENV)
    left = serve_mode.public_env_conflicts(env)
    if left:
        raise BakeError("the install's environment still has a setting a public serve refuses: " + "; ".join(left))
    return env


@contextlib.contextmanager
def offline_serve(data_dir: str, workdir: str, arch: str, log_path: str,
                  on_up: Optional[Callable[[str, int], None]] = None):
    """A stock serve over ``data_dir``/``workdir`` on 127.0.0.1, offline and cpu-only, for as long
    as the block runs; yields its base URL. ``on_up(url, pid)`` is called once it answers."""
    # tied to this thread, so on Linux the kernel kills the serve when the install dies
    cmd = tied_start.argv(["-m", "lineinfo_split.cli", "serve", "--host", "127.0.0.1", "--port", "0",
                           "--data", data_dir, "--workdir", workdir, "--arch", arch, "--cpu-only"])
    logf = open(log_path, "ab")
    proc = subprocess.Popen(cmd, cwd=str(KSCOPE_ROOT), env=offline_env(), stdout=subprocess.PIPE,
                            stderr=logf, stdin=subprocess.DEVNULL, start_new_session=True)
    try:
        url = _wait_for_url(proc, logf)
        threading.Thread(target=_drain, args=(proc.stdout, logf), daemon=True).start()
        _wait_for_status(url, proc)
        if on_up is not None:
            on_up(url, proc.pid)
        yield url.rstrip("/")
    finally:
        _stop(proc)
        logf.close()


def _wait_for_url(proc, logf) -> str:
    deadline = time.monotonic() + SERVE_START_S
    buf = b""
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise BakeError(f"the install's serve exited ({proc.returncode}) before it listened; see its log")
        ready, _, _ = select.select([proc.stdout], [], [], 0.5)
        if not ready:
            continue
        chunk = os.read(proc.stdout.fileno(), 65536)
        if not chunk:
            continue
        logf.write(chunk)
        buf += chunk
        for line in buf.decode("utf-8", "replace").splitlines():
            m = _SERVE_URL_RE.match(line)
            if m:
                return m.group(1)
    raise BakeError(f"the install's serve did not listen within {SERVE_START_S:.0f} s")


def _drain(stream, logf) -> None:
    for chunk in iter(lambda: stream.read1(65536), b""):
        try:
            logf.write(chunk)
        except ValueError:                  # the log closed at the end of the install
            return


def _wait_for_status(url: str, proc) -> None:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))   # loopback, never a proxy
    deadline = time.monotonic() + SERVE_START_S
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise BakeError(f"the install's serve exited ({proc.returncode}) during startup; see its log")
        try:
            with opener.open(url + "api/status", timeout=10) as r:
                if r.status == 200:
                    return
        except OSError:
            pass
        time.sleep(0.5)
    raise BakeError(f"the install's serve did not answer /api/status within {SERVE_START_S:.0f} s")


def _stop(proc) -> None:
    """Stop the serve and everything it started: its own process group (start_new_session), TERM
    first and KILL after STOP_TERM_WAIT_S."""
    pgid = proc.pid
    if pgid <= 1 or pgid == os.getpgrp():
        raise BakeError(f"refusing to signal process group {pgid}")
    for sig, wait_s in ((signal.SIGTERM, STOP_TERM_WAIT_S), (signal.SIGKILL, 30)):
        try:
            os.killpg(pgid, sig)
        except ProcessLookupError:
            break
        try:
            proc.wait(timeout=wait_s)
            break
        except subprocess.TimeoutExpired:
            continue
    with contextlib.suppress(ProcessLookupError):
        os.killpg(pgid, signal.SIGKILL)       # a child the serve left behind


def _installers(url: str) -> List[tuple]:
    """``(part, installer argv)`` for each course project, against the serve at ``url``."""
    return [
        ("lessons", [sys.executable, "demos/lessons/install.py", "--base", url]),
        ("case_studies", [sys.executable, "demos/lessons/install.py", "--root", "demos/case_studies",
                          "--base", url]),
    ]


#: the parts a studio's seed adds after the tutorials: the two course projects
COURSE_PARTS = ("lessons", "case_studies")
#: each course part's project id (its lessons.json project.id): a store that holds it keeps it
_PART_PROJECT = {"lessons": ("demos/lessons", "lessons"), "case_studies": ("demos/case_studies", "case_studies")}


def install_into(data_dir: str, workdir: str, arch: str, parts: Iterable[str] = COURSE_PARTS,
                 log_path: Optional[str] = None, log: Callable[[str], None] = print) -> dict:
    """Install the course projects into an existing store, through a stock offline serve over it (no
    GPU, no network): what the hosted studio's image bake and the self-host seed add after the
    tutorials. ``<data>/course_installed.json`` marks a part "started" before its installer runs,
    "done" once it finished, and "failed" with the sha256 of the project document it left when it
    raised. A project the store holds is left as it is, so a person's edits stay, whoever installed
    it, unless this function left it half built: a part still "started" (the process died, and a
    self-host seed runs again before the studio serves), or "failed" with its document unchanged
    since (the studio starts after a failed seed, so a document saved since then is a person's).
    Those parts, and a part whose project is gone, are installed. ``{"installed": [...], "kept":
    [...], "s": {part: seconds}}``; a failed installer raises."""
    # the serve runs from the kernelscope directory, so a relative path would name another store
    data_dir, workdir = os.path.abspath(data_dir), os.path.abspath(workdir)
    from . import items
    items.ensure_work_layout(workdir)
    parts = list(parts)
    unknown = sorted(set(parts) - set(_PART_PROJECT))
    if unknown:
        raise BakeError(f"unknown part(s) {unknown}; install_into takes {sorted(_PART_PROJECT)}")
    rec = _course_record(data_dir)
    have = {p for p in parts if _keep_part(data_dir, rec.get(p, {}), _project_id(p))}
    todo = [p for p in parts if p not in have]
    out = {"installed": todo, "kept": sorted(have), "s": {}}
    if not todo:
        return out
    log_path = log_path or os.path.join(workdir, "course_install.log")
    with offline_serve(data_dir, workdir, arch, log_path) as url:
        for part, cmd in _installers(url):
            if part in todo:
                _mark_part(data_dir, rec, part, "started")
                ts = time.monotonic()
                try:
                    _install(cmd, log_path, part.replace("_", " "))
                except BaseException:
                    _mark_part(data_dir, rec, part, "failed",
                               doc_sha256=_project_sha(data_dir, _project_id(part)))
                    raise
                out["s"][part] = round(time.monotonic() - ts, 1)
                _mark_part(data_dir, rec, part, "done")
                log(f"[course install] {part.replace('_', ' ')} installed ({out['s'][part]} s)")
    return out


def _keep_part(data_dir: str, entry: dict, pid: str) -> bool:
    if not _has_project(data_dir, pid):
        return False
    state = entry.get("state")
    if state == "started":
        return False
    if state == "failed":
        return _project_sha(data_dir, pid) != entry.get("doc_sha256")
    return True


def _mark_part(data_dir: str, rec: dict, part: str, state: str, **extra) -> None:
    rec[part] = {"project": _project_id(part), "state": state,
                 "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **extra}
    _write_course_record(data_dir, rec)


def _project_sha(data_dir: str, pid: str) -> Optional[str]:
    try:
        with open(os.path.join(data_dir, "projects", f"{pid}.json"), "rb") as f:
            return hashlib.sha256(f.read()).hexdigest()
    except OSError:
        return None


COURSE_RECORD, COURSE_SCHEMA = "course_installed.json", "course-installed@1"


def _course_record(data_dir: str) -> dict:
    """{part: {project, state, at[, doc_sha256]}} of the parts this store's course installs touched,
    state "started", "failed" or "done" (a record written before states existed holds finished parts
    only, so a missing state reads as done); {} when there is none or it is unreadable or of another
    schema."""
    try:
        with open(os.path.join(data_dir, COURSE_RECORD), encoding="utf-8") as f:
            rec = json.load(f)
    except (OSError, ValueError):
        return {}
    parts = rec.get("parts") if isinstance(rec, dict) and rec.get("schema") == COURSE_SCHEMA else None
    return ({k: v for k, v in parts.items() if k in _PART_PROJECT and isinstance(v, dict)}
            if isinstance(parts, dict) else {})


def _write_course_record(data_dir: str, parts: dict) -> None:
    # the store's record of what an install put in it, written once per install: flushed whole
    _rio.atomic_write_json(os.path.join(data_dir, COURSE_RECORD),
                           {"schema": COURSE_SCHEMA, "parts": parts}, indent=1, sort_keys=True)  # sort-ok: a record of installed parts, never a schema


def _project_id(part: str) -> str:
    rel, fallback = _PART_PROJECT[part]
    try:
        with open(KSCOPE_ROOT / rel / "lessons.json", encoding="utf-8") as f:
            return json.load(f)["project"]["id"]
    except (OSError, ValueError, KeyError, TypeError):
        return fallback


def _has_project(data_dir: str, pid: str) -> bool:
    # where the serve keeps a project document (project_ops: <data>/projects/<id>.json)
    return os.path.isfile(os.path.join(data_dir, "projects", f"{pid}.json"))


def _install(cmd: List[str], log_path: str, what: str) -> None:
    with open(log_path, "ab") as logf:
        logf.write(f"\n== {what}: {' '.join(cmd)}\n".encode())
        logf.flush()
        try:
            rc = subprocess.run(cmd, cwd=str(KSCOPE_ROOT), env=offline_env(), stdout=logf,
                                stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                timeout=INSTALL_TIMEOUT_S).returncode
        except subprocess.TimeoutExpired:
            raise BakeError(f"installing the {what} took longer than {INSTALL_TIMEOUT_S:.0f} s")
    if rc != 0:
        raise BakeError(f"installing the {what} failed (exit {rc}); see {log_path}")
