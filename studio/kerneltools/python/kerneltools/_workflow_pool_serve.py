"""Resident worker server loops and CLI entrypoint extracted from workflow_pool."""
from __future__ import annotations

import argparse
import contextlib
import contextvars
import faulthandler
import os
import re
import resource
import signal
import socket
import sys
import threading
from pathlib import Path
from typing import Optional

from rsi_core import pidreclaim

from ._workflow_pool_scope import _wp


def _rss_mb() -> float:
    """Current RSS. Not ``ru_maxrss``: it survives fork and exec, so a worker spawned by a big
    client read over the cap and exited after every first plan."""
    try:
        with open("/proc/self/statm") as f:
            pages = int(f.read().split()[1])
        return pages * os.sysconf("SC_PAGE_SIZE") / float(1 << 20)
    except (OSError, ValueError, IndexError):
        pass
    if sys.platform == "darwin":
        # No /proc: libproc has the current RSS (ru_maxrss is the peak, in bytes on macOS).
        from rsi_core import darwin_proc
        rss = darwin_proc.rss_bytes(os.getpid())
        if rss is not None:
            return rss / float(1 << 20)
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / float(1 << 20)
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def _die_with_group(sock_path: Path) -> None:
    """The client went away mid-plan: end this worker AND its children."""
    with contextlib.suppress(Exception):        # a failed log never stops the kill
        print(f"[workflow_pool] worker {os.getpid()}: the client went away "
              "while a plan ran; ending the worker group", file=sys.stderr)
    with contextlib.suppress(OSError):
        sock_path.unlink()
    try:
        if os.getpgrp() == os.getpid():
            pidreclaim.signal_group(os.getpgrp(), signal.SIGKILL, own_ok=True)
    except OSError:
        pass
    os._exit(1)


def _peer_gone(conn: socket.socket) -> bool:
    """True once the client closed its end. The timeout is restored: the reply is sent blocking."""
    saved = conn.gettimeout()
    try:
        conn.settimeout(0.0)
        data = conn.recv(1, socket.MSG_PEEK)
        return data == b""
    except (BlockingIOError, socket.timeout):
        return False
    except OSError:
        return True
    finally:
        with contextlib.suppress(OSError):
            conn.settimeout(saved)


def _warm_up(warm_arch: str):
    """A worker's warm-up, in a context of its own: the Session a warm-up makes when the worker
    keeps nothing must not be the one every batch's copied context starts from. Then the
    servers the warm-up started for any other arch are stopped (_drop_other_arches)."""
    from .sassedit import sched as _sched
    try:
        return contextvars.copy_context().run(_sched.warm_up, warm_arch, sched_modes=_wp()._WARM_SCHED_MODES)
    finally:
        _drop_other_arches(warm_arch)


#: the assembler client's module, looked up in sys.modules rather than imported: sass-isa/tools'
#: sass_client.py, under the name the schema loader gives it
_SASS_CLIENT_MODULE = "sass_client"


def _drop_other_arches(warm_arch: str) -> None:
    """After a warm-up for ``warm_arch``, park this worker's ``sass serve`` engines and stop its idle
    nvdisasm daemons for every other fleet arch. A cold warm-up's provenance probe runs at the root
    schema (sm_103a), and its engine (725 MiB PSS) and daemon stayed for the worker's life beside the
    warm arch's though no batch at that arch used them (the build box). A batch at another arch
    starts its own again. The engines are parked (sass_client.park_other_arches), not dropped: a
    decoder client of a parked engine keeps its sticky modifier order, which the respawn replays,
    while a dropped one lost it and decoded under the default order after a respawn.
    Memory only: never raises."""
    try:
        from rsi_core.arches import canonical_arch
        keep = canonical_arch(warm_arch, alias=True) or warm_arch
    except Exception:                           # noqa: BLE001 - memory only
        return
    client = sys.modules.get(_SASS_CLIENT_MODULE)
    park = getattr(client, "park_other_arches", None)
    if park is not None:
        try:
            park({keep})
        except Exception:                       # noqa: BLE001 - memory only
            pass
    try:
        from rsi_core import nvdisasm
        nvdisasm.pipe_stop_other_arches((keep,))
    except Exception:                           # noqa: BLE001 - memory only
        pass


def _run_watched(conn: socket.socket, sock_path: Path, fn):
    """Run ``fn()`` on a thread while watching the client; a disconnect kills the worker group."""
    box: dict = {}

    def _work():
        try:
            box["result"] = fn()
        except BaseException as exc:            # noqa: BLE001 — reported
            box["error"] = exc

    t = threading.Thread(target=contextvars.copy_context().run, args=(_work,),
                         daemon=True)
    t.start()
    while t.is_alive():
        t.join(_wp()._PEER_POLL_S)
        if t.is_alive() and _wp()._peer_gone(conn):
            _die_with_group(sock_path)
    if "error" in box:
        raise box["error"]
    return box.get("result")


def _serve_one(conn: socket.socket, key: str, sock_path: Path, run) -> bool:
    """One request; return False when this worker must exit."""
    # Snapshot before hello: changes on either side of hello must be refused.
    before = _wp()._stat_key()
    now = _wp().identity_key()
    conn.settimeout(60.0)
    envelope = {"format": _wp().PROTOCOL, "kind": None, "key": key}
    _wp()._send_line(conn, {**envelope, "kind": "hello", "key": now,
                      "pid": os.getpid()})
    if now != key:
        return False
    req = _wp()._Lines(conn).line(_wp().time.monotonic() + 60.0)
    if not (req and req.get("format") == _wp().PROTOCOL
            and req.get("kind") == "batch" and req.get("key") == key
            and isinstance(req.get("plan"), dict)):
        return True
    leave = fatal = False
    try:
        cwd = req.get("cwd")
        if isinstance(cwd, str) and cwd:
            os.chdir(cwd)
        report = _wp()._run_watched(conn, sock_path, lambda: run(req["plan"]))
    except BaseException as exc:
        leave = fatal = not isinstance(exc, Exception)
        error = f"{type(exc).__name__}: {exc}"
        if leave:
            error += " (the worker leaves after it)"
        response = {**envelope, "kind": "error", "error": error}
    else:
        # A changed tool world cannot yield a report under the client's key.
        leave = ((before is None or _wp()._stat_key() != before)
                 and _wp().identity_key() != key)
        response = ({**envelope, "kind": "error", "error": "tools changed during the batch"}
                    if leave else {**envelope, "kind": "report", "report": report})
    try:
        conn.settimeout(60.0)
        _wp()._send_line(conn, response)
    except OSError:
        if not fatal:
            raise
    return not leave


def serve(sock_path: str, key: str, idle: float, max_requests: int,
          rss_mb: float, warm_arch: Optional[str] = None,
          pressure_grace: Optional[float] = None) -> int:
    """One resident worker. ``pressure_grace`` (None: container rules off) is how long it idles
    while free room is short; with it, a worker whose slot is past a lowered cap leaves too."""
    # A C crash writes the Python stacks to stderr, the slot log the client quotes.
    faulthandler.enable()
    m = re.fullmatch(r"w(\d+)\.sock", os.path.basename(sock_path))
    slot = int(m.group(1)) if m else None
    # The directory names the clients' cgroup; the worker must live there and leaves at the first
    # idle tick with no owner. One cgroup read serves both checks.
    cg = _wp()._own_cgroup()
    scoped = _wp()._SCOPED_DIR_RE.fullmatch(Path(sock_path).parent.name)
    if scoped and _wp()._scope_tag(cg) != scoped.group(1):
        print(f"[workflow_pool] spawned outside its clients' cgroup (this "
              f"process: {cg}); exiting", file=sys.stderr)
        return 3
    scope = _wp()._Scope.here(cg)
    print("[workflow_pool] scope: " + (
        f"leaves once nothing but pool processes is left in {scope.cg}"
        if scope else "no readable cgroup; the idle exit alone"), file=sys.stderr)
    from .sassedit import cli as w
    mine = _wp().identity_key()
    if mine != key:
        print(f"[workflow_pool] identity mismatch: spawned for {key[:16]}, "
              f"this process computes {str(mine)[:16]}; exiting", file=sys.stderr)
        return 3                                # not the spawner's world
    if warm_arch:
        # Warm up before the socket exists, so a client only meets a worker that paid its loads; a
        # failing step is reported and the batch that needs it gets its own refusal.
        t0 = _wp().time.monotonic()
        try:
            done = _warm_up(warm_arch)
        except Exception as exc:                # noqa: BLE001 — still serve
            print(f"[workflow_pool] warm-up for {warm_arch} failed: {exc}",
                  file=sys.stderr)
        else:
            print(f"[workflow_pool] warm for {warm_arch} in "
                  f"{_wp().time.monotonic() - t0:.2f}s: {done}", file=sys.stderr)
    path = Path(sock_path)
    with contextlib.suppress(OSError):
        path.unlink()
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        srv.bind(str(path))
        os.chmod(path, 0o600)
        srv.listen(1)
        srv.settimeout(min(idle, _wp()._IDLE_TICK_S))
        served = 0                              # batches taken
        idle_since = _wp().time.monotonic()
        pressed_since = None

        def run(plan):
            nonlocal served
            served += 1
            return w.run_batch_plan(plan)

        while True:
            try:
                conn, _addr = srv.accept()
            except socket.timeout:
                conn = None
            except OSError:
                break
            if conn is not None:
                taken = served
                go_on = True
                with conn:
                    try:
                        go_on = _serve_one(conn, key, path, run)
                    except OSError:
                        pass
                if not go_on or served >= max_requests or _rss_mb() > rss_mb:
                    break
                if served > taken:
                    # Only a batch is use, and its idle time counts from its end.
                    idle_since = _wp().time.monotonic()
                    pressed_since = None
                    continue
            # An idle tick, or a connection that ran no batch. Liveness probes take the hello and
            # leave (prewarm's, and _prune_stale_dirs', which any client's spawn runs over every
            # pool directory), so they neither restart the idle clock nor spend a request, and
            # probes closer together than a tick still meet these checks.
            now = _wp().time.monotonic()
            if now - idle_since >= idle:
                break                           # idle: hand the memory back
            why = scope.why_leave() if scope is not None else None
            if why:
                print(f"[workflow_pool] {why}; an idle worker leaves",
                      file=sys.stderr)
                break
            if pressure_grace is not None:
                if slot is not None and slot >= _wp()._total_slots():
                    print(f"[workflow_pool] slot {slot} is past the pool's "
                          "memory cap; an idle worker leaves", file=sys.stderr)
                    break
                if not _wp()._memory_pressed():
                    pressed_since = None
                else:
                    pressed_since = now if pressed_since is None else pressed_since
                    if now - pressed_since >= pressure_grace:
                        print("[workflow_pool] the cgroup's free room is short; "
                              "an idle worker leaves", file=sys.stderr)
                        break
            # A rebuilt tool or moved git ref changes the key: leave now. Asked every tick,
            # since the stat shadow does not cover git state.
            if _wp().identity_key() != key:
                print("[workflow_pool] tools changed while idle; exiting",
                      file=sys.stderr)
                break
    finally:
        srv.close()
        with contextlib.suppress(OSError):
            path.unlink()
    return 0


def _fd_batch(conn, req, envelope, before, idle, run_plan):
    """Execute one plan, serialize its result and release its private frame."""
    report = response = cwd = error = None
    try:
        try:
            cwd = req.get('cwd')
            if isinstance(cwd, str) and cwd:
                os.chdir(cwd)
            report = contextvars.copy_context().run(run_plan, req['plan'])
        except BaseException as exc:
            leave = not isinstance(exc, Exception)
            error = f'{type(exc).__name__}: {exc}'
            if leave:
                error += ' (the worker leaves after it)'
            response = {**envelope, 'kind': 'error', 'error': error, 'nonce': req['nonce']}
        else:
            leave = (before is None or _wp()._stat_key() != before) and _wp().identity_key() != envelope['key']
            response = ({**envelope, 'kind': 'error', 'error': 'tools changed during the batch',
                         'nonce': req['nonce']} if leave else
                        {**envelope, 'kind': 'report', 'report': report, 'nonce': req['nonce']})
        response.update(pid=os.getpid(), peak_rss_bytes=_wp()._peak_rss_bytes())
        _wp()._fd_send(conn, response, _wp().time.monotonic() + idle)
        return leave
    finally:
        req = report = response = cwd = error = None


def serve_fd(fd: int, key: str, idle: float, max_requests: int, rss_mb: float,
             warm_arch: Optional[str] = None, *, run_plan=None) -> int:
    """Answer batches on an inherited socket until EOF, idle, changed tools or a limit."""
    faulthandler.enable()
    from . import sass_workflow as w
    run_plan = w.run_batch_plan if run_plan is None else run_plan
    if _wp().identity_key() != key:
        print(f"[workflow_pool] identity mismatch: spawned for {key[:16]}; exiting", file=sys.stderr)
        return 3
    if warm_arch:
        t0 = _wp().time.monotonic()
        try:
            done = _warm_up(warm_arch)
        except Exception as exc:
            print(f"[workflow_pool] warm-up for {warm_arch} failed: {exc}", file=sys.stderr)
        else:
            print(f"[workflow_pool] warm for {warm_arch} in {_wp().time.monotonic() - t0:.2f}s: {done}",
                  file=sys.stderr)
    conn = socket.socket(fileno=fd)
    rd = _wp()._FdLines(conn)
    envelope = {"format": _wp().PROTOCOL, "kind": None, "key": key}
    served, nonce, before = 0, None, None
    req = None
    try:
        while True:
            req = rd.line(_wp().time.monotonic() + idle)
            if req is None:
                break
            if req.get('format') != _wp().PROTOCOL:
                req = None
                continue
            if req.get('kind') == 'open':
                nonce = req.get('nonce') if isinstance(req.get('nonce'), str) else None
                before, now = _wp()._stat_key(), _wp().identity_key()
                _wp()._fd_send(conn, {**envelope, 'kind': 'hello', 'key': now, 'pid': os.getpid(),
                                'peak_rss_bytes': _wp()._peak_rss_bytes(),
                                'nonce': nonce}, _wp().time.monotonic() + idle)
                req = None
                if now != key:
                    break
                continue
            if (req.get('kind') != 'batch' or nonce is None or req.get('nonce') != nonce
                    or req.get('key') != key or not isinstance(req.get('plan'), dict)):
                req = None
                continue
            nonce = None
            try:
                leave = _fd_batch(conn, req, envelope, before, idle, run_plan)
            finally:
                req = None
            served += 1
            if leave or served >= max_requests or _rss_mb() > rss_mb:
                break
    except (socket.timeout, OSError):
        pass
    finally:
        req = None
        rd.buf.clear()
        conn.close()
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog=_wp().WORKER_MODULE)
    sub = p.add_subparsers(dest="cmd", required=True)
    sp = sub.add_parser("serve", help="one resident batch worker (spawned by run_batch)")
    sp.add_argument("--socket", required=True)
    sp.add_argument("--key", required=True)
    sp.add_argument("--idle", type=float, default=300.0)
    sp.add_argument("--max-requests", type=int, default=200)
    sp.add_argument("--rss-mb", type=float, default=3000.0)
    sp.add_argument("--pressure-grace", type=float, default=None,
                    help="seconds an idle worker stays while the cgroup's free "
                         "room is short (default: the rule is off)")
    sp.add_argument("--warm-arch", default=None,
                    help="pay the first-request loads for this arch "
                         "(sm_103a) before binding the socket")
    sf = sub.add_parser("serve-fd", help="one resident batch worker on an inherited socket "
                                         "(spawned by spawn_fd_workers)")
    sf.add_argument("--fd", type=int, required=True)
    sf.add_argument("--key", required=True)
    sf.add_argument("--idle", type=float, default=3600.0)
    sf.add_argument("--max-requests", type=int, default=200)
    sf.add_argument("--rss-mb", type=float, default=3000.0)
    sf.add_argument("--warm-arch", default=None)
    pw = sub.add_parser("prewarm", help="spawn the missing warm-tier workers "
                                        "now (a serve calls this at startup)")
    pw.add_argument("--root", default=os.getcwd(),
                    help="the batches' working directory (default: cwd)")
    pw.add_argument("--arch", default=None, help="the arch to warm up for")
    pw.add_argument("--count", type=int, default=None,
                    help="how many warm slots (default KBOX_WORKFLOW_WARM_WORKERS)")
    a = p.parse_args(argv)
    if a.cmd == "prewarm":
        spawned = _wp().prewarm(root=a.root, arch=a.arch, count=a.count)
        print(f"[workflow_pool] prewarm: spawned {spawned or 'nothing'} "
              f"(warm tier {_wp()._warm_workers()} x {_wp()._warm_idle_s():.0f}s idle, "
              f"short tier {_wp()._workers_cap()} x {_wp()._idle_s():.0f}s idle)")
        return 0
    if a.cmd == "serve-fd":
        return _wp().serve_fd(a.fd, a.key, a.idle, a.max_requests, a.rss_mb, a.warm_arch)
    return _wp().serve(a.socket, a.key, a.idle, a.max_requests, a.rss_mb,
                 a.warm_arch, a.pressure_grace)

