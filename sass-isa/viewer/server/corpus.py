"""The corpus search index (tools/build_corpus_index.py; VIEWER plan P3): CorpusIndex reads kernel
metadata and SASS/PTX/line maps/source from a resident Rust helper or the v1 blobs; CorpusFederation
joins per-arch indexes into one id space and demotes and retries members whose helper dies; _SrcJoin
joins a kernel to its source twin. State lives on `app.corpus`; without an index, Search says so.

On a shared studio the idle sweep (memory.py:release_idle) stops the helpers of a member nobody has
used for `idle_release_s` (State.stop_idle), because their memory is their own and only stopping them
gives it back. That stop is no death: nothing is demoted and the next start is not rate-limited. The
next search starts them in the background and answers HELPER_STARTING at once (State.wake), and
every other read starts them and waits, within `packed_start_timeout` (_PackedSearch.request). Each
start makes room first for what they held (_PackedSearch._start_again) and serves its socket from a
new directory (_PackedChannel._live).
"""
from __future__ import annotations
import os as _w3f_os, sys as _w3f_sys  # noqa: E401  FACTORY F1/F2 mover: the modules below moved
_w3f_sys.path[:0] = [_w3f_os.path.normpath(_w3f_os.path.join(_w3f_os.path.dirname(_w3f_os.path.abspath(__file__)), "../../tools"))]

import atexit
import concurrent.futures
import contextlib
import functools
import json
import os
import queue
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time

from rsi_core.arches import DROPPED_ARCHS
from viewer.server import config as VC
from viewer.server import evidence as EV
from viewer.server import memory as MEM
from viewer.server.cache import LRU

HELPER_ERRORS = (KeyError, RuntimeError, ValueError, TimeoutError,
                 json.JSONDecodeError)

# What /api/search answers while a helper the idle sweep stopped starts again (State.wake). The
# page shows it as plain text and asks again on its own (app/results.js searchStartingRetryMs).
HELPER_STARTING = "The search index is starting; this takes a few seconds."


def _corpus_index_bin(app) -> str | None:
    """Resolve the optional v2 helper without building or mutating anything."""
    configured = app.cfg.corpus_index_bin
    if configured:
        return configured if os.access(configured, os.X_OK) else None
    candidates = [
        os.path.join(app.repo_dir, "native", "corpus_index", "target", profile, "corpus-index")
        for profile in ("release", "debug")
    ] + [shutil.which("corpus-index")]
    return next((p for p in candidates if p and os.access(p, os.X_OK)), None)


class _SocketChannel:
    """A connection to a resident helper, shaped like the Popen it replaces (no second index copy).
    A connection to a resident helper, shaped like the Popen it replaces (no second index copy)."""

    def __init__(self, path: str, timeout: float):
        self._sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            self._sock.settimeout(timeout)
            self._sock.connect(path)
            self._sock.settimeout(None)
            self.stdin = self._sock.makefile("w", encoding="utf-8", newline="\n")
            self.stdout = self._sock.makefile("r", encoding="utf-8", newline="\n")
        except Exception:
            self._sock.close()
            raise
        self._closed = False

    def poll(self):
        """None while the connection is usable — the Popen contract."""
        return 0 if self._closed else None

    def kill(self) -> None:
        self.close()

    def terminate(self) -> None:
        self.close()

    def wait(self, timeout: float | None = None) -> int:
        self.close()
        return 0

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for handle in (self.stdin, self.stdout):
            with contextlib.suppress(Exception):
                handle.close()
        with contextlib.suppress(Exception):
            self._sock.close()


_HELPER_SOCKET_PREFIX = "viewer-packed-"


def _sweep_stale_helper_sockets(app) -> int:
    """Remove socket dirs whose helper is gone -> how many."""
    removed = 0
    root = tempfile.gettempdir()
    try:
        names = [name for name in os.listdir(root)
                 if name.startswith(_HELPER_SOCKET_PREFIX)]
    except OSError:
        return 0
    for name in names:
        stale = os.path.join(root, name)
        path = os.path.join(stale, "helper.sock")
        if os.path.exists(path):
            probe = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            probe.settimeout(1.0)
            try:
                probe.connect(path)
                continue
            except OSError:
                pass
            finally:
                probe.close()
        else:
            # Socket directories younger than the start budget may still be binding.
            try:
                if time.time() - os.stat(stale).st_mtime < max(1.0, app.cfg.packed_start_timeout):
                    continue
            except OSError:
                continue
        shutil.rmtree(stale, ignore_errors=True)
        if not os.path.exists(stale):
            removed += 1
    return removed


def _new_socket_path(app) -> str:
    """A helper socket's path, in a new private directory (mkdtemp makes it mode 700), which the
    viewer's exit removes unless a close did (State.socket_dirs). A young directory with no socket
    yet is one _sweep_stale_helper_sockets leaves alone while its helper starts."""
    path = tempfile.mkdtemp(prefix=_HELPER_SOCKET_PREFIX)
    app.corpus.socket_dirs.add(path)
    return os.path.join(path, "helper.sock")


def _remove_socket_dir(app, socket_path: str) -> None:
    path = os.path.dirname(socket_path)
    shutil.rmtree(path, ignore_errors=True)
    app.corpus.socket_dirs.discard(path)


def _remove_socket_dirs(dirs: set) -> None:
    """At exit, the socket directories one viewer made and has not removed yet."""
    for path in list(dirs):
        shutil.rmtree(path, ignore_errors=True)


def _helper_serves_socket(app) -> bool:
    """Does the helper accept `serve --socket`? Probed once from its help text."""
    if not app.corpus.bin:
        return False
    try:
        help_text = subprocess.run(
            [app.corpus.bin, "serve", "--help"], capture_output=True,
            text=True, timeout=20).stdout or ""
    except (OSError, subprocess.SubprocessError):
        return False
    return "--socket" in help_text


class _PackedChannel:
    """One resident helper and its pipe lock; a dead helper respawns lazily, rate-limited, and must
    present the same manifest. One the idle sweep stopped (`stop`) starts again at once."""

    _RESTART_INTERVAL = 60.0

    def __init__(self, app, path: str, socket_path: str | None = None,
                 attach: bool = False):
        self.app = app
        self.path = path
        self._socket_path = socket_path
        self._attach = attach
        self._lock = threading.Lock()
        self._proc = None
        self._last_respawn = 0.0
        # Mark death only when the channel cannot produce a live helper.
        self.respawn_failed = False
        # Stopped on purpose by the idle sweep, which is no death, until the next start ends.
        self.stopped = False
        self.manifest = None
        self.aux_manifest = None
        self.aux_entries: set[tuple[str, int]] = set()
        self.ops: tuple[str, ...] = ()
        self._start()

    @staticmethod
    def _readline(proc, timeout: float) -> dict:
        import select
        ready, _, _ = select.select([proc.stdout], [], [], timeout)
        if not ready:
            raise TimeoutError("packed corpus reader timed out")
        line = proc.stdout.readline()
        if not line:
            raise RuntimeError("packed corpus reader exited")
        value = json.loads(line)
        if not isinstance(value, dict):
            raise ValueError("packed corpus reader returned non-object JSON")
        return value

    def _start(self) -> None:
        if not self.app.corpus.bin:
            raise FileNotFoundError("corpus-index helper not found")
        nice = self.app.cfg.packed_helper_nice
        if self._attach:
            proc = _SocketChannel(self._socket_path, max(1.0, self.app.cfg.packed_start_timeout))
        else:
            command = [self.app.corpus.bin, "serve", self.path]
            if self._socket_path:
                command += ["--socket", self._socket_path]
            proc = subprocess.Popen(
                command,
                stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL, text=True, bufsize=1,
                preexec_fn=(lambda: os.nice(nice)) if nice else None,
            )
        try:
            hello = self._readline(proc, max(1.0, self.app.cfg.packed_start_timeout))
            if not hello.get("ok") or not isinstance(hello.get("manifest"), dict):
                raise ValueError(hello.get("error", "invalid packed-index handshake"))
            aux = hello.get("aux_manifest")
            aux_entries: set[tuple[str, int]] = set()
            if aux is not None:
                if not isinstance(aux, dict) or not isinstance(aux.get("entries"), list):
                    raise ValueError("invalid packed-aux handshake")
                aux_entries = {
                    (entry["kind"], entry["shard"])
                    for entry in aux["entries"]
                    if isinstance(entry, dict)
                    and isinstance(entry.get("kind"), str)
                    and isinstance(entry.get("shard"), int)
                }
                if len(aux_entries) != len(aux["entries"]):
                    raise ValueError("invalid packed-aux entry metadata")
            if self.manifest is not None and (
                    hello["manifest"] != self.manifest
                    or aux != self.aux_manifest):
                raise ValueError("packed index changed on disk since verification")
            self.manifest = hello["manifest"]
            self.aux_manifest = aux
            self.aux_entries = aux_entries
            ops = hello.get("ops")
            ops = tuple(op for op in ops if isinstance(op, str)) \
                if isinstance(ops, list) else ("search", "kernel", "aux_slice",
                                               "aux_map")
            if not hello.get("kernel_meta"):
                ops = tuple(op for op in ops if op != "search_page")
            self.ops = ops
        except Exception:
            proc.kill()
            proc.wait()
            raise
        self._proc = proc

    @property
    def running(self) -> bool:
        proc = self._proc
        return proc is not None and proc.poll() is None

    def _live(self):
        """The live helper (call with self._lock held). One that died starts again at most once a
        _RESTART_INTERVAL, and a start that fails marks `respawn_failed`. One the idle sweep stopped
        starts again at once, since its stop was no death; a start of it that fails is a death like
        any other, and the next one waits out the interval."""
        proc = self._proc
        if proc is not None and proc.poll() is None:
            return proc
        self._proc = None
        now = time.time()
        if not self.stopped:
            if now - self._last_respawn < self._RESTART_INTERVAL:
                self.respawn_failed = True
                raise RuntimeError("packed corpus reader is not running")
            self._last_respawn = now
        try:
            if self.stopped and self._socket_path and not self._attach:
                # A new directory, never the old one: while the helper was stopped nobody answered
                # its socket, so another viewer's sweep may be removing that directory right now.
                self.remove_socket_dir()
                self._socket_path = _new_socket_path(self.app)
            self._start()
        except Exception:
            self._last_respawn = now
            self.respawn_failed = True
            raise
        finally:
            self.stopped = False
        self.respawn_failed = False
        return self._proc

    def start(self) -> None:
        """Start the helper now unless it runs, as a request would."""
        with self._lock:
            self._live()

    def remove_socket_dir(self) -> None:
        """Remove the directory of the socket this helper serves, if it serves one (at close, and
        before a start after an idle stop)."""
        if self._socket_path and not self._attach:
            _remove_socket_dir(self.app, self._socket_path)

    def stop(self) -> None:
        """Stop the helper on purpose, as the idle sweep does (_PackedSearch.stop_idle). The stop marks
        no death, and the next start comes at once, outside the respawn limit (_live)."""
        with self._lock:
            self.close()
            self.stopped = True

    def request(self, request: dict, timeout: float = 60) -> dict:
        with self._lock:
            proc = self._live()
            try:
                proc.stdin.write(json.dumps(request, separators=(",", ":")) + "\n")
                proc.stdin.flush()
                response = self._readline(proc, timeout)
                if not isinstance(response.get("ok"), bool):
                    raise RuntimeError("packed corpus reader returned an invalid response")
            except (OSError, RuntimeError, TimeoutError, ValueError):
                self._proc = None
                with contextlib.suppress(ProcessLookupError):
                    proc.kill()
                proc.wait()
                raise
        if not response.get("ok"):
            raise ValueError(response.get("error", "packed corpus request failed"))
        return response

    def close(self) -> None:
        proc, self._proc = self._proc, None
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=1)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


class _PackedSearch:
    """Verified resident v2/v3 readers: searches draw from a FIFO channel pool
    (VIEWER_PACKED_SEARCH_HELPERS), point ops use their own channel (VIEWER_PACKED_POINT_HELPER);
    every channel presents one manifest. The idle sweep may stop them all (stop_idle), and the next
    use starts them again (request, wake)."""

    def __init__(self, app, path: str):
        self.app = app
        self.path = path
        socket_path = None
        probes = self.app.corpus.probes
        if self.app.cfg.packed_shared_helper and probes.get_or_compute(
                "serves_socket", lambda: _helper_serves_socket(self.app)):
            probes.get_or_compute("swept", lambda: _sweep_stale_helper_sockets(self.app))
            socket_path = _new_socket_path(self.app)
        try:
            self._primary = _PackedChannel(self.app, path, socket_path)
        except Exception as exc:
            if socket_path is None:
                raise
            # Shared-helper failure falls back to per-channel processes and names the cause.
            print(f"WARNING: corpus helper socket unavailable for {path} "
                  f"({type(exc).__name__}: {exc}) — "
                  f"each channel gets its own process", file=sys.stderr)
            _remove_socket_dir(self.app, socket_path)
            self._primary = _PackedChannel(self.app, path)
        self.manifest = self._primary.manifest
        self.aux_manifest = self._primary.aux_manifest
        self._aux_entries = self._primary.aux_entries
        self._point: "_PackedChannel | None" = None
        self._extra: list[_PackedChannel] = []
        self._closed = False
        self._channels_started = False
        self._search_pool: "queue.Queue[_PackedChannel]" = queue.Queue()
        self._search_pool.put(self._primary)
        # What the idle stop reads, under _use_lock: the requests in flight, the last use
        # (time.monotonic), a start under way in the background (wake), and the channel spawn.
        self._use_lock = threading.Lock()
        self._busy = 0
        self._last_used = time.monotonic()
        self._waking = False
        self._spawner: "threading.Thread | None" = None
        self._stopped_b = 0     # what the helpers held when the idle sweep stopped them (stop_idle)

    @property
    def _socket_path(self) -> str | None:
        """The socket the helper serves its other channels on, or None. A start after an idle stop
        moves it to a new directory (_PackedChannel._live)."""
        return self._primary._socket_path

    def start_background_channels(self) -> None:
        """Spawn the point and extra search channels off-thread, after the warm, for accepted
        members only (each spawn re-verifies). Idempotent, and nothing while the idle sweep has the
        helper stopped: its next start spawns them again (_start_again)."""
        with self._use_lock:
            if self._channels_started or self._primary.stopped:
                return
            self._channels_started = True
            roles = ((["point"] if self.app.cfg.packed_point_helper else [])
                     + ["search"] * max(0, self.app.cfg.packed_search_helpers - 1))
            if roles:
                self._spawner = threading.Thread(target=self._spawn_channels, args=(roles,),
                                                 daemon=True, name="packed-channels")
                self._spawner.start()

    def _spawn_channels(self, roles: list[str]) -> None:
        try:
            for role in roles:
                if self._closed:
                    return
                socket_path = self._socket_path
                chan = _PackedChannel(self.app, self.path, socket_path, attach=bool(socket_path))
                ok = (chan.manifest == self.manifest
                      and chan.aux_manifest == self.aux_manifest
                      and not self._closed)
                if not ok:
                    chan.close()
                    continue
                if role == "point":
                    self._point = chan
                else:
                    self._extra.append(chan)
                    self._search_pool.put(chan)
        except Exception as exc:  # pragma: no cover - best-effort spawn
            print(f"WARNING: packed helper channel spawn failed for "
                  f"{self.path}: {exc}", file=sys.stderr)

    def has_aux(self, kind: str, shard: int) -> bool:
        return (kind, shard) in self._aux_entries

    @property
    def runtime_dead(self) -> bool:
        """True when the primary channel could not produce a live helper."""
        return self._primary.respawn_failed

    def supports(self, op: str) -> bool:
        """True when the resident helper build answers this op."""
        return op in self._primary.ops

    def request(self, request: dict, timeout: float = 60) -> dict:
        """One request on a channel. It counts itself in use until it ends, so the idle sweep never
        stops a helper under it, and a helper the sweep stopped starts again first, which this request
        waits for (within packed_start_timeout)."""
        with self._use_lock:
            self._busy += 1
            self._last_used = time.monotonic()
            stopped = self._primary.stopped
        try:
            if stopped:
                self._start_again()
            return self._request(request, timeout)
        finally:
            with self._use_lock:
                self._busy -= 1
                self._last_used = time.monotonic()

    def _request(self, request: dict, timeout: float) -> dict:
        if request.get("op") in ("search", "search_page"):
            try:
                chan = self._search_pool.get(timeout=30)
            except queue.Empty:
                raise RuntimeError(
                    "packed search is saturated — retry shortly")
            try:
                return chan.request(request, timeout)
            finally:
                self._search_pool.put(chan)
        point = self._point
        if point is not None:
            try:
                return point.request(request, timeout)
            except (OSError, RuntimeError, TimeoutError, ValueError):
                pass
        return self._primary.request(request, timeout)

    def wake(self) -> bool:
        """Whether the helper runs. One the idle sweep stopped starts again on a thread of its own, and
        until it is up this answers False at once, so a search can say so instead of waiting. A start
        that fails leaves a dead helper, which the next request meets as any other death."""
        with self._use_lock:
            self._last_used = time.monotonic()
            if not self._primary.stopped:
                return True
            if not self._waking:
                # Marked once the thread runs, so when no thread can be made the next search tries
                # again. The thread clears the mark under this lock, so never before this sets it.
                threading.Thread(target=self._wake, daemon=True,
                                 name="corpus-index-start").start()
                self._waking = True
            return False

    def _wake(self) -> None:
        try:
            self._start_again()
        except Exception as exc:
            print(f"WARNING: corpus-index helper for {self.path} did not start again: "
                  f"{type(exc).__name__}: {exc}", file=sys.stderr)
        finally:
            with self._use_lock:
                self._waking = False

    def _start_again(self) -> None:
        """Start the primary helper the idle sweep stopped, then the other channels it had. Under a
        ceiling, room for what they held when they stopped is made first and kept until the helper
        has loaded (memory.py room_for), because other loads may have taken the memory their stop
        gave back, and the other members a search wakes start at the same time. The start goes on
        even when the room cannot be made, as a helper that never stopped would have held it, and the
        next request's check (memory.py after_request) gives back what it can."""
        with MEM.room_for(self.app, self._stopped_b if self._primary.stopped else 0):
            self._primary.start()
        self.start_background_channels()

    def stop_idle(self, idle_s: float, now: float) -> bool:
        """Stop every helper process of this member when no request has used them for more than
        `idle_s` seconds before `now` (time.monotonic), and say whether they went. A request in
        flight, a start under way and a channel spawn keep them, and so does a helper that is not
        running, whose death the next request meets as before. The check and the stop are one step
        under _use_lock, where a request counts itself before it reads a channel, so a request either
        keeps its helper to its end or finds it stopped and starts it again. The member keeps its
        manifest, so the next start is verified against the same index."""
        with self._use_lock:
            if (self._closed or self._busy or self._waking or not self._primary.running
                    or now - self._last_used <= idle_s
                    or (self._spawner is not None and self._spawner.is_alive())):
                return False
            procs = [chan._proc for chan in (self._primary, self._point, *self._extra)
                     if chan is not None and isinstance(chan._proc, subprocess.Popen)]
            self._stopped_b = sum(MEM._pss_kib(proc.pid) for proc in procs) * 1024
            for chan in (self._point, *self._extra):
                if chan is not None:
                    chan.close()
            self._point, self._extra = None, []
            self._search_pool = queue.Queue()
            self._search_pool.put(self._primary)
            self._channels_started = False
            self._primary.stop()
            return True

    def close(self) -> None:
        self._closed = True
        for chan in [self._point, *self._extra, self._primary]:
            if chan is not None:
                chan.close()
        self._primary.remove_socket_dir()

    def __del__(self):  # pragma: no cover - interpreter shutdown is nondeterministic
        with contextlib.suppress(Exception):
            self.close()


def _example_words(root, meta, kernels):
    """The small example library carries verified words instead of distributing cubins."""
    seal = meta.get("example_words")
    if seal is None:
        return None
    bound = ("kernels.jsonl", "sass/00.txt", "index.tsv")
    if (seal.get("format") != "cudaexplorer/words@1" or len(kernels) != meta["kernels"]
            or any(EV.sha256_file(os.path.join(root, name)) != seal[name] for name in bound)):
        raise ValueError("the example words and listings belong to different builds")
    examples = {}
    for rec in kernels:
        name = (rec["cubin"], rec["function"])
        pairs = rec["instructions"]
        words = dict(pairs)
        if (name in examples or len(words) != len(pairs) or len(words) != rec["n_sass"]
                or any(type(addr) is not int or addr < 0 or addr % 16
                       or not re.fullmatch(r"0x[0-9a-f]{32}", word) for addr, word in pairs)):
            raise ValueError("incomplete or invalid instruction words in the example library")
        examples[name] = {"ic": words, "labels": {int(a): n for a, n in rec["labels"].items()}}
    return examples


def _marked_for_public_search(meta: dict) -> bool:
    return (isinstance(meta, dict) and meta.get("redistributable_filter") is True
            and meta.get("redistributable_keep_arr") is False)


class CorpusIndex:
    """Kernel metadata plus a packed reader (search.v3, else v2) or the legacy index.tsv and blob
    slicer."""

    def __init__(self, app, root: str):
        self.app = app
        self.root = root
        self._ok = None
        self.absent = False
        self.meta: dict = {}
        self.kernels: list[dict | None] = []
        self.index_tsv = os.path.join(root, "index.tsv")
        self.packed_paths = [os.path.join(root, name)
                             for name in ("search.v3", "search.v2")]
        self.packed_path = self.packed_paths[0]
        self.packed = False
        self._packed: _PackedSearch | None = None
        self._lock = threading.RLock()
        # whole per-shard tables, read only without the packed helper
        self._lm_cache: "LRU[int, dict]" = LRU(8)
        self._sm_cache: "LRU[int, dict]" = LRU(8)
        self._joined_ids: "tuple[tuple, list[int]] | None" = None

    @property
    def ok(self) -> bool:
        self._ensure()
        return bool(self._ok)

    def _ensure(self) -> None:
        if self._ok is not None:
            return
        with self._lock:
            if self._ok is None:
                try:
                    self._load()
                except Exception as exc:
                    # Always settle failed loads visibly; _ok=None means still warming.
                    self.error = ("corpus index load failed" if self.app.cfg.public
                                  else f"corpus index load failed: {exc!r}")
                    self._ok = False
                    print(f"WARNING: corpus index load FAILED at {self.root}:"
                          f" {exc!r}", file=sys.stderr)

    def _refuse(self, reason: str) -> None:
        self.error = reason
        self.absent = True
        self._ok = False
        print(f"WARNING: refusing corpus member {self.root}: {reason}", file=sys.stderr)

    def _load(self) -> None:
        self.cubin_digests: dict = {}
        meta_path = os.path.join(self.root, "meta.json")
        kern_path = os.path.join(self.root, "kernels.jsonl")
        legacy = os.path.exists(self.index_tsv)
        packed_paths = [path for path in self.packed_paths
                        if os.path.exists(path)]
        if not (os.path.exists(meta_path) and os.path.exists(kern_path)
                and (legacy or packed_paths)):
            # Missing index is configuration; a present incomplete directory is failure.
            if self.app.cfg.public:
                self.error = "public search needs meta.json, kernels.jsonl and a packed search index"
                self._ok = False
                return
            self.absent = not os.path.exists(self.root)
            print(f"Corpus index not found at {self.root} — Search tab will "
                  f"report 'index missing' (run tools/build_corpus_index.py, "
                  f"then restart: the index is looked for once, at startup)",
                  file=sys.stderr)
            self._ok = False
            return
        try:
            with open(meta_path) as fh:
                meta = json.load(fh)
        except (OSError, json.JSONDecodeError):
            meta = {}
        # Check every load, including a federation retry, before reading kernel names or starting a helper.
        if self.app.cfg.public and not _marked_for_public_search(meta):
            return self._refuse("public search requires redistributable_filter=true and "
                                "redistributable_keep_arr=false in meta.json")
        if self.app.cfg.public and not packed_paths:
            return self._refuse("public search requires a packed search index and cannot use index.tsv")
        self.meta = meta
        try:
            with open(os.path.join(self.root, "cubin_digests.json")) as fh:
                self.cubin_digests = (json.load(fh) or {}).get("digests") or {}
        except (OSError, json.JSONDecodeError, AttributeError):
            self.cubin_digests = {}
        kernels: list[dict | None] = []
        with open(kern_path) as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                kid = rec["id"]
                if kid >= len(kernels):
                    kernels.extend([None] * (kid + 1 - len(kernels)))
                kernels[kid] = rec
        packed_error = "packed search index or corpus-index helper unavailable"
        for packed_path in packed_paths if self.app.corpus.bin else ():
            try:
                helper = _PackedSearch(self.app, packed_path)
                manifest = helper.manifest
                mismatch = next((label for label, actual, expected in (
                    ("kernel metadata count", manifest.get("kernels"), len(kernels)),
                    ("meta instruction count", manifest.get("instructions"),
                     self.meta.get("instructions")),
                    ("kernel metadata SHA-256", manifest.get("kernels_sha256"),
                     EV.sha256_file(kern_path)),
                ) if actual != expected), None)
                if mismatch:
                    helper.close()
                    packed_error = f"packed/{mismatch} mismatch"
                    raise ValueError(packed_error)
                self._packed = helper
                self.packed_path = packed_path
                self.packed = True
                break
            except (OSError, RuntimeError, ValueError, TimeoutError,
                    json.JSONDecodeError) as exc:
                print(f"WARNING: rejecting packed corpus index {packed_path}: "
                      f"{exc}", file=sys.stderr)
        if not self.packed and (self.app.cfg.public or not legacy):
            if self.app.cfg.public:
                self.error = packed_error
            print(f"Packed corpus index at {self.root} needs a valid "
                  f"corpus-index helper; no v1 fallback is available", file=sys.stderr)
            self._ok = False
            return
        if not self.app.cfg.public:
            self._check_aux(kernels)
        self.example_words = _example_words(self.root, meta, kernels)
        self.kernels = kernels
        self._ok = True
        n = sum(1 for k in kernels if k is not None)
        print(f"Corpus index loaded: {n} kernels, "
              f"{self.meta.get('instructions', '?')} instructions, "
              f"{self.meta.get('cubins_ok', '?')} cubins "
              f"({os.path.basename(self.packed_path) if self.packed else 'index.tsv'} "
              f"{os.path.getsize(self.packed_path if self.packed else self.index_tsv)/1e6:.0f} MB)",
              file=sys.stderr)
        if not self.packed and not rg_ok(self.app):
            print(f"WARNING: ripgrep not found (RG_BIN={self.app.corpus.rg_bin}) — /api/search "
                  f"will fail. Install: cargo install ripgrep", file=sys.stderr)

    def _check_aux(self, kernels) -> None:
        """Keep only the auxiliary flags backed by a packed or loose shard."""
        @functools.cache
        def present(kind, shard):
            if self._packed and self._packed.has_aux(kind, shard):
                return True
            suffix = "json" if kind.endswith("map") else "txt"
            return os.path.isfile(os.path.join(self.root, kind, f"{shard:02d}.{suffix}"))

        for rec in kernels:
            if not rec:
                continue
            shard = rec.get("shard", 0)
            if "p_off" in rec and not present("ptx", rec.get("p_shard", shard)):
                del rec["p_off"]
            if "src_off" in rec and not present("src", rec.get("src_shard", shard)):
                del rec["src_off"]
            if rec.get("has_srcmap") and not present("srcmap", shard):
                del rec["has_srcmap"]
            if rec.get("has_linemap") and not present("linemap", shard):
                del rec["has_linemap"]

    def packed_search(self, query: str, nocase: bool, examples: int,
                      query_b: str | None = None,
                      arch: str | None = None) -> dict:
        """Search all packed rows (no 400k-line truncation, unlike v1)."""
        self._ensure()
        if not self.packed or self._packed is None:
            raise RuntimeError("packed corpus index is unavailable")
        return self._packed.request({
            "op": "search", "query": query, "query_b": query_b,
            "ignore_case": nocase, "examples": examples,
        })["result"]

    def packed_search_page(self, query: str, nocase: bool, examples: int,
                           query_b: str | None = None,
                           arch: str | None = None, limit: int = 100,
                           offset: int = 0, ptx: str = "either",
                           src: str = "either",
                           joined: "list[int] | tuple[int, ...] | None" = None,
                           keep: "list[int] | tuple[int, ...] | None" = None,
                           context: int = 0) -> dict:
        """Rank, filter and page in the helper; `keep` allow-lists local ids."""
        self._ensure()
        if not self.packed or self._packed is None:
            raise RuntimeError("packed corpus index is unavailable")
        if joined is None:
            joined = (self.joined_kernel_ids()
                      if ptx != "either" or src != "either" else ())
        request = {
            "op": "search_page", "query": query, "query_b": query_b,
            "ignore_case": nocase, "examples": examples,
            "limit": max(0, limit) + max(0, offset), "offset": 0,
            "arch": arch or "", "ptx": ptx, "src": src,
        }
        if joined:
            request["joined"] = list(joined)
        if keep:
            request["keep"] = list(keep)
        if context:
            request["context"] = int(context)
        return self._packed.request(request)["result"]

    @property
    def supports_search_page(self) -> bool:
        packed = self._packed
        return bool(self.packed and packed is not None
                    and packed.supports("search_page"))

    def joined_kernel_ids(self) -> list[int]:
        """Local ids of kernels with a source twin (_SrcJoin), cached per (kernel list, join map).
        Local ids of kernels with a source twin (_SrcJoin), cached per (kernel list, join map)."""
        self._ensure()
        if not self.app.corpus.src_join.count():
            return []
        key = (id(self.kernels), self.app.corpus.src_join.epoch())
        cached = self._joined_ids
        if cached is not None and cached[0] == key:
            return cached[1]
        with self._lock:
            ids = [kid for kid, rec in enumerate(self.kernels)
                   if rec is not None and self.app.corpus.src_join.has(rec)]
            self._joined_ids = (key, ids)
        return ids

    def get(self, kid: int) -> dict | None:
        self._ensure()
        if 0 <= kid < len(self.kernels):
            return self.kernels[kid]
        return None

    def member_of(self, rec: dict) -> CorpusIndex:
        """The member index that holds a kernel record: this one, the only member."""
        return self

    def close(self) -> None:
        if self._packed is not None:
            self._packed.close()

    @property
    def packed_aux(self) -> bool:
        return bool(self._packed and self._packed.aux_manifest)

    def runtime_dead(self) -> bool:
        packed = self._packed
        return bool(packed is not None and packed.runtime_dead)

    def wake(self, arch: str | None = None) -> bool:
        """Whether this index's helper runs. One the idle sweep stopped starts again in the
        background, and this answers False until it is up (_PackedSearch.wake). `arch` is
        CorpusFederation.wake's: one index covers every arch it holds."""
        packed = self._packed
        return packed is None or packed.wake()

    def read_sass(self, rec: dict) -> list[list]:
        """Return [[addr_int, sass_text], ...] for one kernel from its blob."""
        if self.packed and self._packed is not None:
            try:
                return self._packed.request({"op": "kernel", "id": rec["id"]})["rows"]
            except HELPER_ERRORS:
                return []
        block = self._blob(rec, "sass", "s")
        if block is None:
            return []
        rows = []
        for ln in block.splitlines():
            if "\t" not in ln:
                continue
            a, _, s = ln.partition("\t")
            try:
                rows.append([int(a, 16), s])
            except ValueError:
                rows.append([0, s])
        return rows

    def read_ptx(self, rec: dict) -> str | None:
        """One kernel's PTX, or None; blocks end in "\n\x00\x00\n"."""
        return self._aux_slice(rec, "ptx", "p",
                               lambda blk: blk.replace("\x00", "").rstrip("\n"))

    def read_srctext(self, rec: dict) -> dict | None:
        """{src_file: {line_str: text}} for one kernel, or None."""
        return self._aux_slice(
            rec, "src", "src",
            lambda blk: json.loads(blk.replace("\x00", "").strip()))

    def read_linemap(self, rec: dict) -> dict | None:
        return (self._aux_map(rec, "linemap", self._lm_cache)
                if rec.get("has_linemap") else None)

    def read_srcmap(self, rec: dict) -> dict | None:
        return (self._aux_map(rec, "srcmap", self._sm_cache)
                if rec.get("has_srcmap") else None)

    def _blob(self, rec: dict, kind: str, key: str) -> str | None:
        """One kernel's block of <root>/<kind>/<shard>.txt by its <key>_off/_len/_shard, or None."""
        shard = rec.get(key + "_shard", rec["shard"])
        try:
            with open(os.path.join(self.root, kind, f"{shard:02d}.txt"), "rb") as fh:
                fh.seek(rec[key + "_off"])
                return fh.read(rec[key + "_len"]).decode("utf-8", "replace")
        except (OSError, KeyError):
            return None

    def _aux_slice(self, rec: dict, kind: str, key: str, parse):
        """parse(block) of one kernel's `kind` block (helper shard, else files), or None."""
        if self.app.cfg.public or key + "_off" not in rec:
            return None
        shard = rec.get(key + "_shard", rec["shard"])
        if self.packed and self._packed and self._packed.has_aux(kind, shard):
            with contextlib.suppress(*HELPER_ERRORS):
                return parse(self._packed.request({
                    "op": "aux_slice", "kind": kind, "shard": shard,
                    "offset": rec[key + "_off"], "len": rec[key + "_len"],
                })["text"])
        blk = self._blob(rec, kind, key)
        if blk is None:
            return None
        try:
            return parse(blk)
        except json.JSONDecodeError:
            return None

    def _aux_map(self, rec: dict, kind: str, cache: LRU) -> dict | None:
        """One kernel's entry of the per-shard `kind` map."""
        if self.app.cfg.public:
            return None
        shard = rec["shard"]
        if self.packed and self._packed and self._packed.has_aux(kind, shard):
            with contextlib.suppress(*HELPER_ERRORS):
                return self._packed.request({
                    "op": "aux_map", "kind": kind, "shard": shard,
                    "id": rec["id"],
                })["value"]
        table = cache.lookup(shard)
        if table is None:
            with self._lock:
                table = cache.lookup(shard)
                if table is None:
                    path = os.path.join(self.root, kind, f"{shard:02d}.json")
                    try:
                        with open(path) as fh:
                            table = json.load(fh)
                    except (OSError, json.JSONDecodeError):
                        table = {}
                    cache.put(shard, table)
        return table.get(str(rec["id"]))


class MemberDemotedError(RuntimeError):
    """A member's helper died at runtime, so the member was demoted."""


class InvalidGallery(Exception):
    """A file of the local search library is missing or belongs to another build."""


class CorpusFederation:
    """One corpus over disjoint packed indexes with prefix-offset ids; an unscoped search fails
    closed on a missing, overlapping or foreign member."""

    _SUM_FIELDS = (
        "cubins_total", "cubins_ok", "cubins_failed", "cubins_empty",
        "kernels", "instructions", "ptx_kernels", "linemap_kernels",
        "srcmap_kernels", "index_bytes", "sass_blob_bytes",
        "ptx_blob_bytes", "src_blob_bytes", "build_seconds",
    )
    _MAP_FIELDS = ("arch_cubins", "arch_kernels")

    def __init__(self, app, roots: tuple[str, ...] | list[str]):
        self.app = app
        self.roots = tuple(roots)
        self.root = self.roots[0] if self.roots else ""
        self.index_tsv = os.path.join(self.root, "index.tsv")
        self.meta: dict = {}
        self.kernels: list[dict | None] = []
        self.packed = False
        self.error: str | None = None
        self.absent = not self.roots and (app.cfg.public or not app.cfg.corpus_expected)
        self._ok: bool | None = False if self.absent else None
        self._lock = threading.RLock()
        self._indexes = [CorpusIndex(self.app, root) for root in self.roots]
        self._members: list[tuple[int, CorpusIndex]] = []
        self._arch_members: dict[str, tuple[int, CorpusIndex]] = {}
        self.refusals: list[str] = []
        self.member_errors: dict[str, str] = {}
        self.member_error_arches: dict[str, str] = {}
        self._retry_started = False
        self._closed = False
        self._retry_wake = threading.Event()
        self.generation = 0

    @property
    def ok(self) -> bool:
        self._ensure()
        return bool(self._ok)

    def _ensure(self) -> None:
        if self._ok is not None:
            return
        with self._lock:
            if self._ok is None:
                try:
                    self._load()
                except Exception as exc:
                    self.close()
                    self.error = ("corpus federation load failed" if self.app.cfg.public else str(exc))
                    self._ok = False
                    print(f"WARNING: rejecting corpus index federation: {exc}",
                          file=sys.stderr)
        self._maybe_start_retry()

    @staticmethod
    def _arches(index: CorpusIndex) -> set[str]:
        meta = index.meta or {}
        declared = set(meta.get("selected_arches") or ())
        declared.update((meta.get("arch_cubins") or {}).keys())
        observed = {rec.get("arch", "") for rec in index.kernels if rec}
        observed.discard("")
        if declared and not observed <= declared:
            raise ValueError("kernel architecture is absent from member metadata")
        return declared or observed

    @staticmethod
    def _root_arch_hint(root: str) -> list[str]:
        """A member's arch from its path (…/sm_90a)."""
        return sorted(set(re.findall(r"sm_\d+[a-z]?", root or "")))

    def member_label(self, root: str) -> str:
        """Identify even two same-named members without publishing either path."""
        if not self.app.cfg.public:
            return root
        name = os.path.basename(os.path.normpath(root))
        number = self.roots.index(root) + 1
        return f"member {number} ({name})" if VC.ARCH_RE.fullmatch(name) else f"member {number}"

    def _member_failed(self, index: CorpusIndex, reason: str) -> None:
        """Record, never raise: the member is skipped and retried later."""
        self.member_errors[index.root] = reason
        try:
            arches = sorted(self._arches(index)) if index.meta else []
        except (AttributeError, TypeError, ValueError):
            arches = []
        hint = os.path.basename(index.root) if self.app.cfg.public else index.root
        for arch in arches or self._root_arch_hint(hint):
            if self.app.cfg.public and not (isinstance(arch, str) and VC.ARCH_RE.fullmatch(arch)):
                continue
            if arch not in self._arch_members:
                self.member_error_arches[arch] = reason
        print(f"WARNING: corpus member degraded (skipped, will retry): "
              f"{index.root}: {reason}", file=sys.stderr)

    def _admission_error(self, index: CorpusIndex) -> str | None:
        """Why `index` cannot join now, or None. Call with self._lock held."""
        try:
            member_ok = index.ok
        except Exception as exc:  # A member's failure stays its own.
            return "member probe failed" if self.app.cfg.public else f"member probe raised: {exc!r}"
        if not member_ok:
            return (getattr(index, "error", None)
                    or "member index is unavailable")
        if len(self.roots) > 1 and not index.packed:
            return "member index is not packed"
        meta = index.meta or {}
        if (not self.app.cfg.public and sum(meta.get(field, 0) or 0 for field in (
                "ptx_kernels", "linemap_kernels", "srcmap_kernels"))
                and not index.packed_aux):
            return "member packed auxiliary data is unavailable"
        try:
            arches = self._arches(index)
        except (AttributeError, ValueError, TypeError) as exc:
            if self.app.cfg.public:
                return "invalid member architecture metadata"
            return str(exc)
        if not arches:
            return "member index names no architecture"
        if self.app.cfg.public and not all(isinstance(a, str) and VC.ARCH_RE.fullmatch(a) for a in arches):
            return "invalid member architecture"
        overlap = arches & self._arch_members.keys()
        if overlap:
            arch = sorted(overlap)[0]
            return (f"architecture {arch} is already owned by "
                    f"{self.member_label(self._arch_members[arch][1].root)}")
        if self.app.cfg.public:
            # A public federation can serve unstamped release members together.
            if self._members and ("corpus" in meta) != ("corpus" in self._members[0][1].meta):
                return "member refers to a different corpus root"
            if ("corpus" not in meta and index.packed and _marked_for_public_search(meta)
                    and os.path.basename(index.packed_path) == "search.v3"):
                return None
        corpus = meta.get("corpus")
        if not isinstance(corpus, str) or not corpus:
            return "member index names no corpus root"
        if self.app.cfg.public:
            # Compare the stamps without resolving them or publishing one in the federation metadata.
            if self._members and os.path.normpath(corpus) != os.path.normpath(self._members[0][1].meta["corpus"]):
                return "member refers to a different corpus root"
            return None
        have = self.meta.get("corpus")
        if have and os.path.realpath(corpus) != have:
            return f"member refers to a different corpus root ({corpus})"
        return None

    def _blank_meta(self) -> dict:
        if self.app.cfg.public:
            return {"kernels": 0, "instructions": 0, "cubins_ok": 0,
                    "federated": len(self.roots) > 1, "index_count": 0, "selected_arches": []}
        agg = {field: 0 for field in self._SUM_FIELDS}
        agg.update({field: {} for field in self._MAP_FIELDS})
        agg.update({
            "corpus": None,
            "federated": len(self.roots) > 1,
            "index_count": 0,
            "selected_arches": [],
            "selected_sources": [],
        })
        return agg

    def _attach(self, index: CorpusIndex) -> None:
        """Splice an admissible member in, copy-on-write."""
        arches = sorted(self._arches(index))
        offset = len(self.kernels)
        new_kernels = list(self.kernels)
        for rec in index.kernels:
            new_kernels.append(None if rec is None
                               else {**rec, "id": offset + rec["id"]})
        agg = {**(self.meta or self._blank_meta())}
        self._merge_into(agg, index)
        new_arch_members = dict(self._arch_members)
        for arch in arches:
            new_arch_members[arch] = (offset, index)
        self._members = self._members + [(offset, index)]
        self.kernels = new_kernels
        self._arch_members = new_arch_members
        self.meta = agg
        self.packed = all(ix.packed for _, ix in self._members)
        self.generation += 1

    def _merge_into(self, agg: dict, index: CorpusIndex) -> None:
        """Fold one member's meta into an aggregate."""
        meta = index.meta or {}
        if self.app.cfg.public:
            for field in ("kernels", "instructions", "cubins_ok"):
                value = meta.get(field)
                if type(value) is int:
                    agg[field] += value
            agg["selected_arches"] = sorted(set(agg["selected_arches"]) | self._arches(index))
            agg["index_count"] += 1
            return
        for field in self._SUM_FIELDS:
            value = meta.get(field, 0)
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                agg[field] = (agg.get(field) or 0) + value
        for field in self._MAP_FIELDS:
            merged = dict(agg.get(field) or {})
            merged.update(meta.get(field) or {})
            agg[field] = merged
        agg["selected_sources"] = sorted(
            set(agg.get("selected_sources") or ())
            | set(meta.get("selected_sources") or ()))
        agg["selected_arches"] = sorted(
            set(agg.get("selected_arches") or ())
            | set(self._arches(index)))
        if not agg.get("corpus"):
            agg["corpus"] = os.path.realpath(meta["corpus"])
        agg["index_count"] = (agg.get("index_count") or 0) + 1

    def _remerge_meta(self) -> dict:
        """Re-aggregate meta from the current members after a demotion."""
        agg = self._blank_meta()
        for _, index in self._members:
            self._merge_into(agg, index)
        return agg

    def _demote_member(self, index: CorpusIndex, exc: Exception) -> bool:
        """Runtime mirror of a boot-time member failure: copy-on-write removal, its id range nulled
        so survivors keep their ids."""
        try:
            if not index.runtime_dead():
                return False
        except Exception:
            return False
        reason = ("member helper died at runtime" if self.app.cfg.public
                  else f"member helper died at runtime ({exc})")
        removed = False
        with self._lock:
            already = index.root in self.member_errors
            entry = next((m for m in self._members if m[1] is index), None)
            if entry is not None:
                offset = entry[0]
                span = len(index.kernels)
                new_kernels = list(self.kernels)
                new_kernels[offset:offset + span] = [None] * span
                lost = sorted(a for a, m in self._arch_members.items()
                              if m[1] is index)
                self._members = [m for m in self._members
                                 if m[1] is not index]
                self._arch_members = {
                    a: m for a, m in self._arch_members.items()
                    if m[1] is not index}
                self.kernels = new_kernels
                self.meta = self._remerge_meta()
                self.packed = all(ix.packed for _, ix in self._members)
                self.generation += 1
                self.member_errors[index.root] = reason
                for arch in lost:
                    self.member_error_arches[arch] = reason
                if not self._members:
                    self._ok = False
                    self.error = ("no corpus member available — all "
                                  "demoted; retrying in background")
                removed = True
        if removed:
            # Outside the federation lock (lock order).
            _invalidate_corpus_stats(self.app)
            with contextlib.suppress(Exception):
                index.close()
            print(f"WARNING: corpus member DEMOTED at runtime: "
                  f"{index.root}: {reason} — retrying in background",
                  file=sys.stderr)
            self._maybe_start_retry()
        return removed or already

    def _demote_and_raise(self, index: CorpusIndex,
                          exc: Exception) -> None:
        """Demote a member whose helper died, then raise MemberDemotedError; healthy members return.
        Demote a member whose helper died, then raise MemberDemotedError; healthy members return."""
        if not self._demote_member(index, exc):
            return
        try:
            names = ", ".join(sorted(self._arches(index)))
        except ValueError:
            names = ""
        raise MemberDemotedError(
            f"corpus member for "
            f"{names or os.path.basename(self.member_label(index.root))} became "
            f"unavailable and was demoted — the server retries "
            f"it in the background; other architectures remain "
            f"searchable") from exc

    _RETRY_BASE = 30.0  # Doubles per quiet round up to the cap.
    _RETRY_CAP = 600.0

    def _maybe_start_retry(self) -> None:
        with self._lock:
            if self._retry_started or not self.member_errors:
                return
            self._retry_started = True
        threading.Thread(target=self._retry_loop,
                         name="corpus-member-retry", daemon=True).start()

    def _retry_loop(self) -> None:
        delay = self._RETRY_BASE
        while True:
            if self._retry_wake.wait(delay):
                return
            with self._lock:
                if self._closed:
                    return
                failed = list(self.member_errors)
            if not failed:
                with self._lock:
                    self._retry_started = False
                print("corpus member retry: all members recovered — "
                      "retry thread exits", file=sys.stderr)
                return
            for root in failed:
                fresh = None
                attached = False
                try:
                    fresh = CorpusIndex(self.app, root)
                    try:
                        probe_ok = fresh.ok  # Blocking parse on this thread.
                    except Exception:
                        probe_ok = False
                    if not probe_ok:
                        if self.app.cfg.public and fresh.absent:
                            with self._lock:
                                self.member_errors.pop(root, None)
                                self.refusals.append(f"{self.member_label(root)}: {fresh.error}")
                                if not self._members and not self.member_errors:
                                    self.absent, self.error = True, "; ".join(self.refusals)
                        elif self.app.cfg.public:
                            with self._lock:
                                self.member_errors[root] = getattr(fresh, "error", "member index is unavailable")
                        fresh.close()
                        continue
                    with self._lock:
                        if self._closed:
                            fresh.close()
                            return
                        reason = self._admission_error(fresh)
                        if reason:
                            self.member_errors[root] = reason
                            fresh.close()
                            continue
                        self._attach(fresh)
                        if not self._ok:
                            self._ok = True
                            self.error = None
                    # Stats take their own lock; never nested under the federation lock.
                    _invalidate_corpus_stats(self.app)
                    with self._lock:
                        # A recovered member may die before warm completes.
                        still = any(m[1] is fresh for m in self._members)
                        if still:
                            self.member_errors.pop(root, None)
                            self.member_error_arches = {
                                a: r
                                for a, r in self.member_error_arches.items()
                                if a not in self._arch_members}
                    attached = True
                except Exception as exc:
                    # Retry-daemon surprises settle visibly rather than advertise retry forever.
                    if not attached:
                        with self._lock:
                            self.member_errors[root] = ("member retry failed" if self.app.cfg.public
                                                        else f"retry error: {exc}")
                        if fresh is not None:
                            try:
                                fresh.close()
                            except Exception:
                                pass
                    continue
                if still:
                    print(f"corpus member RECOVERED without restart: {root} "
                          f"— its architectures are searchable again",
                          file=sys.stderr)
            delay = min(delay * 2, self._RETRY_CAP)

    def _load(self) -> None:
        if not self.roots or any(not root for root in self.roots):
            raise ValueError("CORPUS_INDEXES contains an empty path")
        if len(set(self.roots)) != len(self.roots):
            raise ValueError("CORPUS_INDEXES contains a duplicate path")

        self.meta = self._blank_meta()
        self.kernels = []
        self._members = []
        self._arch_members = {}
        self.member_errors = {}
        self.member_error_arches = {}

        load_workers = min(
            len(self._indexes),
            self.app.cfg.packed_load_workers,
        )
        if load_workers > 1:
            with concurrent.futures.ThreadPoolExecutor(
                    max_workers=load_workers,
                    thread_name_prefix="packed-load") as pool:
                list(pool.map(lambda index: bool(index.ok), self._indexes))
        else:
            [bool(index.ok) for index in self._indexes]

        for index in self._indexes:
            # A licence refusal is final for this release. Only unavailable members need a retry.
            if self.app.cfg.public and index.absent:
                self.refusals.append(f"{self.member_label(index.root)}: {index.error}")
                continue
            reason = self._admission_error(index)
            if reason:
                self._member_failed(index, reason)
                continue
            self._attach(index)

        if not self._members:
            if self.refusals and not self.member_errors:
                self.absent, self.error, self._ok = True, "; ".join(self.refusals), False
                return
            if self.app.cfg.public:
                self.error, self._ok = "no corpus member loaded", False
                return
            detail = "; ".join(
                f"{os.path.basename(r) or r}: {e}"
                for r, e in self.member_errors.items())
            raise ValueError(
                f"no corpus member loaded — {detail or 'no members configured'}")
        self._ok = True
        degraded = (f" — DEGRADED: {len(self.member_errors)} member(s) "
                    f"failed, retrying in background"
                    if self.member_errors else "")
        print(f"Corpus federation loaded: {len(self._members)} of "
              f"{len(self._indexes)} indexes, "
              f"{len(self.meta.get('selected_arches') or ())} architectures, "
              f"{self.meta.get('instructions')} instructions{degraded}",
              file=sys.stderr)

    def _owner(self, rec: dict) -> tuple[CorpusIndex, dict] | None:
        self._ensure()
        kid = rec.get("id", -1)
        if not 0 <= kid < len(self.kernels):
            return None
        for offset, index in reversed(self._members):
            if kid >= offset:
                local = index.get(kid - offset)
                return (index, local) if local else None
        return None

    def get(self, kid: int) -> dict | None:
        self._ensure()
        return self.kernels[kid] if 0 <= kid < len(self.kernels) else None

    def member_of(self, rec: dict) -> CorpusIndex | None:
        """The member index that holds a kernel record (its folder and cubin digests), or None."""
        owner = self._owner(rec)
        return owner[0] if owner else None

    def _scope(self, arch: str | None) -> list:
        """Members a search covers: the owner of `arch`, none for an unowned arch, all without one.
        Members a search covers: the owner of `arch`, none for an unowned arch, all without one."""
        self._ensure()
        if not self._ok or not self.packed:
            raise RuntimeError(self.error
                               or "packed corpus federation is unavailable")
        return ([self._arch_members[arch]] if arch in self._arch_members
                else [] if arch else self._members)

    def _fan_out(self, members: list, call) -> list:
        """[(id base, call(member))] in member order, in parallel; a dead member is demoted."""
        def one(member: tuple[int, CorpusIndex]) -> tuple[int, dict]:
            base, index = member
            try:
                return base, call(index)
            except Exception as exc:
                self._demote_and_raise(index, exc)
                if self.app.cfg.public:
                    # Helper diagnostics can include the index or socket path.
                    raise RuntimeError("packed search request failed") from exc
                raise

        if len(members) == 1:
            return [one(members[0])]
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(members)) as pool:
            return list(pool.map(one, members))

    def wake(self, arch: str | None = None) -> bool:
        """Whether every member a search over `arch` covers (_scope) has its helper running. Each one
        the idle sweep stopped starts again in the background meanwhile, all at once. A federation
        with no member to search answers True, and the search itself says why."""
        try:
            members = self._scope(arch)
        except RuntimeError:
            return True
        return all([index.wake() for _, index in members])

    def packed_search(self, query: str, nocase: bool, examples: int,
                      query_b: str | None = None,
                      arch: str | None = None) -> dict:
        members = self._scope(arch)
        if not members:
            return {"instructions": 0, "matches": []}
        matches = []
        instructions = 0
        for base, result in self._fan_out(members, lambda index: index.packed_search(
                query, nocase, examples, query_b)):
            instructions += result.get("instructions", 0)
            matches.extend({**match, "id": base + match["id"]}
                           for match in result.get("matches", ()))
        return {"instructions": instructions, "matches": matches}

    @property
    def supports_search_page(self) -> bool:
        """True only when every attached member can answer a page request."""
        self._ensure()
        return bool(self._members) and all(
            index.supports_search_page for _, index in self._members)

    def packed_search_page(self, query: str, nocase: bool, examples: int,
                           query_b: str | None = None,
                           arch: str | None = None, limit: int = 100,
                           offset: int = 0, ptx: str = "either",
                           src: str = "either",
                           keep: "list[int] | tuple[int, ...] | None" = None,
                           context: int = 0) -> dict:
        """Merge one ranked page per member: disjoint prefix ranges make (-count, global id) a
        global sort."""
        members = self._scope(arch)
        if keep and len(members) != 1:
            raise ValueError("the cubin-name filter needs a single-member "
                             "arch scope")
        filtered = ptx != "either" or src != "either"
        merged: list[dict] = []
        tally: dict[str, int] = {}
        totals = {"instructions": 0, "total_kernels": 0, "total_matches": 0,
                  "arch_tally": tally, "page": merged}
        if not members:
            return totals
        for base, result in self._fan_out(members, lambda index: index.packed_search_page(
                query, nocase, examples, query_b, arch, limit, offset, ptx, src,
                index.joined_kernel_ids() if filtered else (), keep, context)):
            for field in ("instructions", "total_kernels", "total_matches"):
                totals[field] += result.get(field, 0)
            for name, count in (result.get("arch_tally") or {}).items():
                tally[name] = tally.get(name, 0) + count
            merged.extend({**row, "id": base + row["id"]}
                          for row in result.get("page", ()))
        merged.sort(key=lambda row: (-row["count"], row["id"]))
        return totals

    def _read(self, method: str, rec: dict):
        owner = self._owner(rec)
        if not owner:
            return None
        index, local = owner
        try:
            result = getattr(index, method)(local)
        except Exception as exc:
            if self._demote_member(index, exc):
                return None
            raise
        # The read paths swallow most death shapes: check again.
        if index.runtime_dead():
            self._demote_member(
                index, RuntimeError("helper died during a kernel read"))
        return result

    def read_sass(self, rec: dict) -> list[list]:
        return self._read("read_sass", rec) or []

    def read_ptx(self, rec: dict) -> str | None:
        return self._read("read_ptx", rec)

    def read_linemap(self, rec: dict) -> dict | None:
        return self._read("read_linemap", rec)

    def read_srcmap(self, rec: dict) -> dict | None:
        return self._read("read_srcmap", rec)

    def read_srctext(self, rec: dict) -> dict | None:
        return self._read("read_srctext", rec)

    def close(self) -> None:
        with self._lock:
            self._closed = True
        self._retry_wake.set()
        for index in self._indexes:
            index.close()
        # Retry-attached members need closing too.
        for _, index in self._members:
            index.close()


class _SrcJoin:
    """Lazy best-effort join of a primary kernel to its source twin."""

    def __init__(self, app) -> None:
        self.app = app
        self._map: dict[tuple, int] | None = None
        self._map_key: int | None = None
        self._union_counts: "LRU[tuple[int, int], int]" = LRU(4096)
        self._lock = threading.RLock()

    @staticmethod
    def key(rec: dict) -> tuple:
        return (rec.get("arch", ""), rec.get("function", ""),
                os.path.basename(rec.get("cubin", "")))

    def _ensure(self) -> dict[tuple, int]:
        # The example library is self-contained. Never open a second index
        # to fill gaps in the compiler's line information.
        ok = not getattr(self.app.corpus.index, "gallery", False) and self.app.corpus.src.ok
        kernels = self.app.corpus.src.kernels if ok else None
        key = id(kernels) if kernels is not None else None
        m = self._map
        if m is not None and self._map_key == key:
            return m
        with self._lock:
            if self._map is None or self._map_key != key:
                built: dict[tuple, int] = {}
                if ok and kernels:
                    for rec in kernels:
                        if not rec or not rec.get("has_srcmap"):
                            continue
                        if not self.app.corpus.src.read_srcmap(rec):
                            continue
                        built.setdefault(self.key(rec), rec["id"])
                    print(f"Source corpus joined: {len(built)} kernels carry "
                          f"CUDA source (from {self.app.corpus.src_path})",
                          file=sys.stderr)
                self._map = built
                self._map_key = key
            return self._map

    def src_kid(self, rec: dict) -> int | None:
        """Source-index kernel id for a primary kernel record, or None."""
        return self._ensure().get(self.key(rec))

    def has(self, rec: dict) -> bool:
        return self.key(rec) in self._ensure()

    def count(self) -> int:
        return len(self._ensure())

    def epoch(self) -> int:
        """Identity of the current join map. It is rebuilt, never mutated."""
        return id(self._ensure())

    def union_count(self, corpus) -> int:
        """Kernels with native or joined source, once per corpus (the two overlap)."""
        if not corpus.ok:
            return 0
        if getattr(corpus, "gallery", False):
            return corpus.meta["srcmap_kernels"]
        kernels = corpus.kernels
        key = (id(corpus), id(kernels))
        with self._lock:
            count = self._union_counts.lookup(key)
            if count is None:
                joined = self._ensure()
                count = sum(
                    1 for rec in kernels
                    if rec and (rec.get("has_srcmap")
                                or self.key(rec) in joined)
                )
                self._union_counts.put(key, count)
            return count


def _kernel_has_ptx(app, rec) -> bool:
    """The primary index has `p_off`, or a PTX-enabled source twin does."""
    return not app.cfg.public and bool(rec) and ("p_off" in rec or app.corpus.src_join.has(rec))


def _kernel_has_src(app, rec) -> bool:
    """True for integrated ``--src`` metadata or a legacy source twin."""
    return not app.cfg.public and bool(rec) and (bool(rec.get("has_srcmap")) or app.corpus.src_join.has(rec))


def _corpus_ready_nb(app) -> bool:
    """Non-blocking: the corpus can be queried (stats published, or loaded)."""
    return (app.corpus.arch_stats is not None
            or getattr(app.corpus.index, "_ok", None) is not None)


def corpus_refusal(app, warming: str) -> "dict | None":
    """A reading route's `warming` answer, or None once loaded."""
    if not _corpus_ready_nb(app) and not getattr(app.corpus.index, "gallery", False):
        return {"ok": False, "warming": True, "error": warming}
    if not app.corpus.index.ok:
        return {"ok": False, "error": getattr(app.corpus.index, "error", None)
                or "corpus index not built"}
    return None


def cubin_name(app, rec: dict) -> str:
    """Name visible to both the search filters and their results."""
    path = rec.get("cubin", "")
    return os.path.basename(path.replace("\\", "/")) if app.cfg.public else path


def kernel_ref(app, kid: int, rec: dict) -> dict:
    """The fields that name a kernel in an answer (`id` for /api/kernel)."""
    cubin = cubin_name(app, rec)
    return {"id": kid, "arch": rec.get("arch", ""),
            "function": rec.get("function", ""), "cubin": cubin,
            "cubin_base": os.path.basename(cubin),
            "n_sass": rec.get("n_sass", 0),
            "has_ptx": _kernel_has_ptx(app, rec)}


def rg_ok(app) -> bool:
    """ripgrep is installed (a v1 index is searched with it)."""
    return bool(app.corpus.rg_bin and os.path.exists(app.corpus.rg_bin))


def _arch_sort_key(arch: str):
    m = re.search(r"(\d+)", arch or "")
    return (int(m.group(1)) if m else -1, arch)


def _corpus_owner(app, corpus, arch: str):
    """The member owning ``arch``, or None (one index: its records decide)."""
    if not corpus.ok:
        return None
    if getattr(corpus, "gallery", False):
        return corpus if arch in corpus.meta["arch_kernels"] else None
    try:
        if isinstance(corpus, CorpusFederation):
            owner = corpus._arch_members.get(arch)
            return owner[1] if owner else None
        return corpus if arch in CorpusFederation._arches(corpus) else None
    except (AttributeError, KeyError, TypeError, ValueError):
        return None


def _corpus_arch_stats(app) -> dict[str, dict]:
    """Materialise truthful per-arch index counts once per server process."""
    if app.corpus.arch_stats is not None:
        return app.corpus.arch_stats
    with app.corpus.arch_stats_lock:
        if app.corpus.arch_stats is not None:
            return app.corpus.arch_stats
        stats: dict[str, dict] = {}
        cubins: dict[str, set[str]] = {}
        if app.corpus.index.ok:
            if getattr(app.corpus.index, "gallery", False):
                app.corpus.arch_stats = app.corpus.index.meta["stats"]
                return app.corpus.arch_stats
            for rec in app.corpus.index.kernels:
                if not isinstance(rec, dict):
                    continue
                arch = str(rec.get("arch") or "").strip().lower()
                if not VC.ARCH_RE.fullmatch(arch):
                    continue
                ent = stats.setdefault(arch, {
                    "kernels": 0, "instructions": 0,
                    "cubins": 0, "cubins_ok": 0,
                    "ptx_kernels": 0, "linemap_kernels": 0,
                    "source_kernels": 0, "source_join_kernels": 0,
                })
                ent["kernels"] += 1
                n_sass = rec.get("n_sass", 0)
                if isinstance(n_sass, int) and not isinstance(n_sass, bool):
                    ent["instructions"] += max(0, n_sass)
                if not app.cfg.public:
                    ent["ptx_kernels"] += int("p_off" in rec)
                    ent["linemap_kernels"] += int(bool(rec.get("has_linemap")))
                    ent["source_kernels"] += int(bool(rec.get("has_srcmap"))
                                                 and "src_off" in rec)
                cubin = rec.get("cubin")
                if isinstance(cubin, str) and cubin:
                    cubins.setdefault(arch, set()).add(cubin)
        for arch, paths in cubins.items():
            stats[arch]["cubins"] = len(paths)
            stats[arch]["cubins_ok"] = len(paths)

        if app.corpus.src.ok:
            source_keys: dict[str, set[tuple[str, str]]] = {}
            ptx_keys: dict[str, set[tuple[str, str]]] = {}
            for rec in app.corpus.src.kernels:
                if not isinstance(rec, dict):
                    continue
                arch = str(rec.get("arch") or "").strip().lower()
                if arch not in stats:
                    continue
                key = (str(rec.get("function") or ""),
                       os.path.basename(str(rec.get("cubin") or "")))
                if not all(key):
                    continue
                if rec.get("has_srcmap") and "src_off" in rec:
                    source_keys.setdefault(arch, set()).add(key)
                if "p_off" in rec:
                    ptx_keys.setdefault(arch, set()).add(key)
            for arch, keys in source_keys.items():
                stats[arch]["source_join_kernels"] = len(keys)
            for arch, keys in ptx_keys.items():
                stats[arch]["ptx_join_kernels"] = len(keys)

        app.corpus.arch_stats = stats
        return stats


def _invalidate_corpus_stats(app) -> None:
    """Drop the per-arch memo so a recovered member's arches reappear."""
    with app.corpus.arch_stats_lock:
        app.corpus.arch_stats = None


def _known_archs(app) -> list[str]:
    """Schema and corpus arches in numeric order; never blocks."""
    dropped = set(DROPPED_ARCHS)
    if not _corpus_ready_nb(app):
        return sorted(set(app.arch_paths) - dropped, key=_arch_sort_key)
    return sorted((set(app.arch_paths) | set(_corpus_arch_stats(app))) - dropped,
                  key=_arch_sort_key)


def _start_packed_channels(app) -> None:
    """Spawn every accepted member's fairness channels (startup warm)."""
    if getattr(app.corpus.index, "gallery", False):
        return
    for corpus in (app.corpus.index, app.corpus.src):
        try:
            if not corpus.ok:
                continue
            members = (corpus._indexes
                       if isinstance(corpus, CorpusFederation) else [corpus])
            for member in members:
                packed = getattr(member, "_packed", None)
                if packed is not None:
                    packed.start_background_channels()
        except Exception as exc:  # pragma: no cover - warm must not die
            print(f"packed channel spawn skipped: {exc}", file=sys.stderr)


def _member_name(index: CorpusIndex) -> str:
    """A member by its arches ("sm_90a", or "sm_100a+sm_103a" for a grouped one), else its folder."""
    try:
        arches = sorted(CorpusFederation._arches(index))
    except ValueError:
        arches = []
    return "+".join(arches) or os.path.basename(index.root)


class State:
    """The primary and source corpus indexes: CORPUS_INDEXES gives a federation (an empty entry is
    its error), else one index at CORPUS_INDEX."""

    def __init__(self, app):
        cfg = app.cfg
        self.roots = (cfg.corpus_indexes if cfg.corpus_indexes is not None
                      else (cfg.corpus_index,))
        self.index_path = self.roots[0] if self.roots else ""
        if cfg.corpus_indexes is not None:
            self.index = CorpusFederation(app, self.roots)
        elif not cfg.public and os.path.isfile(os.path.join(self.index_path, "catalog.json.zst")):
            from viewer.server.gallery import GalleryIndex
            self.index = GalleryIndex(app, self.index_path)
        else:
            self.index = CorpusIndex(app, self.index_path)
        # Source twins join byte-identical SASS by (arch, function, cubin basename); default
        # <CORPUS_INDEX>_src.
        self.src_path = cfg.src_corpus_index or (self.index_path + "_src")
        self.src_roots = (cfg.src_corpus_indexes if cfg.src_corpus_indexes is not None
                          else (self.src_path,))
        self.src = (CorpusFederation(app, self.src_roots) if cfg.src_corpus_indexes is not None
                    else CorpusIndex(app, self.src_path))
        self.src_join = _SrcJoin(app)
        # The helper socket directories this viewer made and has not removed yet (_new_socket_path),
        # which its exit removes. The hook holds the set alone, never the viewer.
        self.socket_dirs: set[str] = set()
        atexit.register(_remove_socket_dirs, self.socket_dirs)
        self.bin = _corpus_index_bin(app)
        self.rg_bin = (cfg.rg_bin or shutil.which("rg")
                       or os.path.expanduser("~/.cargo/bin/rg"))
        self.arch_stats: "dict[str, dict] | None" = None
        self.arch_stats_lock = threading.Lock()
        self.probes = LRU(16)

    def stop_idle(self, idle_s: float, now: float) -> list[str]:
        """Stop the helpers of each loaded member, of the primary and the source corpus, that no
        request has used for more than `idle_s` seconds before `now` (_PackedSearch.stop_idle), and
        name each member stopped, as memory.py:release_idle names what it gives back. It loads
        nothing: an index still loading has no helper to stop."""
        stopped = []
        for prefix, corpus in (("", self.index), ("source ", self.src)):
            members = ([index for _, index in corpus._members]
                       if isinstance(corpus, CorpusFederation) else [corpus])
            for index in members:
                packed = getattr(index, "_packed", None)
                if packed is not None and packed.stop_idle(idle_s, now):
                    stopped.append(f"{prefix}corpus-index {_member_name(index)}")
        return stopped

    def wake(self, arch: str | None = None) -> bool:
        """Whether the helpers a search over `arch` may read through run: those of the members it
        covers, and the source corpus's, whose maps its source filters and the source join read
        (_SrcJoin). Each one the idle sweep stopped starts again in the background meanwhile, all at
        once (CorpusIndex.wake, CorpusFederation.wake)."""
        index = not self.index.packed or self.index.wake(arch)
        # a source corpus reads only its maps, so any object with those will do, helper or none
        src = not getattr(self.src, "packed", False) or self.src.wake()
        return index and src
