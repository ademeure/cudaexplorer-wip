"""The capture runtime: dedupe, build, deliver, and never break the user's program.

:func:`Runtime.capture` skips cubins already captured (by sha256), builds the bundle at once
while sources are as built, and delivers on a background thread (at exit it waits up to
``KSCOPE_FLUSH_TIMEOUT`` seconds, default 60). Failures are one stderr warning per subject.
"""
from __future__ import annotations

import atexit
import hashlib
import os
import queue
import sys
import threading
import time
from . import assemble

PREFIX = "[kscope_capture]"


def say(msg: str) -> None:
    try:
        print(f"{PREFIX} {msg}", file=sys.stderr, flush=True)
    except Exception:       # a closed stderr is not the user's problem either
        pass


class Runtime:
    def __init__(self, sink=None, *, sync: bool = False, verbose: bool | None = None):
        self.sink = sink
        self.sync = sync
        self.verbose = (os.environ.get("KSCOPE_VERBOSE", "") not in ("", "0")
                        if verbose is None else verbose)
        self.seen: set[str] = set()
        self.warned: set[tuple[str, str]] = set()
        self.results: list[dict] = []          # what each delivery returned (tests, CLI)
        self._lock = threading.Lock()
        self._q: queue.Queue = queue.Queue()
        self._thread: threading.Thread | None = None
        self._atexit = False
        #: sha -> what the cubin's launch record needs
        self.cubins: dict[str, tuple[str, bytes, list]] = {}
        self._launches = None
        self._launches_init = False
        # Not self._lock: building the recorder can warn (a bad KSCOPE_LAUNCH), and warn_once takes self._lock.
        # One lock per process: a child forked while another thread built the recorder must not wait on a lock that
        # thread holds, and dict.setdefault hands every thread of one process the same lock.
        self._launches_locks: dict[int, threading.Lock] = {}

    # ── launches (docs §8.2) ────────────────────────────────────────────────
    @property
    def launches(self):
        """The :class:`~kscope_capture.launch.LaunchCapture`, or None (off, or no sink takes one)."""
        if not self._launches_init:
            with self._launches_locks.setdefault(os.getpid(), threading.Lock()):
                if not self._launches_init:
                    built = None
                    try:
                        from .launch import LaunchCapture
                        lc = LaunchCapture(self)
                        if lc.policy != "off" and (self.sink is None or hasattr(
                                self.sink, "deliver_launch")):
                            built = lc
                    except Exception as e:   # noqa: BLE001
                        say(f"launch capture is off: {type(e).__name__}: {e}")
                    # Marked built only now: another thread that asks meanwhile waits on the lock above, where reading
                    # None would skip its launch or cubin.
                    self._launches = built
                    self._launches_init = True
        return self._launches

    def _register(self, sha: str) -> None:
        lc = self.launches
        if lc is None or sha not in self.cubins:
            return
        subject, cubin, kernels = self.cubins[sha]
        try:
            lc.on_cubin(sha, subject, cubin, kernels)
        except Exception as e:   # noqa: BLE001
            self.warn_once(subject, "launch", f"launch capture is off for this cubin: "
                           f"{type(e).__name__}: {e}")

    def deliver_launch(self, subject: str, record: dict, files: dict) -> None:
        """Queue one launch record for the sink (after its bundle: one FIFO)."""
        if self.sink is None:
            self.warn_once(subject, "nosink", "no sink: set KSCOPE_URL or KSCOPE_SINK")
            return
        if self.sync:
            self._deliver_launch(subject, record, files)
        else:
            self._start()
            self._q.put(("launch", subject, record, files))

    def _deliver_launch(self, subject: str, record: dict, files: dict) -> None:
        import json as _json
        delays = [0.5, 1, 2, 4, 8]
        while True:
            try:
                reply = self.sink.deliver_launch(record, files)
                break
            except Exception as e:   # noqa: BLE001
                code = getattr(e, "code", None)
                if delays and code in ("not_imported", "unknown_cubin", "busy"):
                    time.sleep(delays.pop(0))
                    continue
                self.results.append({"subject": subject, "ok": False, "launch": True,
                                     "error": str(e)})
                self.warn_once(subject, "deliver_launch",
                               f"launch push to {self.sink.where} failed: {e}")
                return
        self.results.append({"subject": subject, "ok": True, "launch": True, "reply": reply})
        if self.verbose:
            n = len(_json.dumps(record))
            say(f"{subject}: sent a launch of {record['symbol'][:48]} "
                f"({record['captured']['via']}, {n} B) to {self.sink.where}")

    # ── warnings ────────────────────────────────────────────────────────────
    def warn_once(self, subject: str, kind: str, msg: str) -> None:
        with self._lock:
            if (subject, kind) in self.warned:
                return
            self.warned.add((subject, kind))
        say(f"{subject}: {msg}")

    # ── the one entry every hook uses ───────────────────────────────────────
    def capture(self, *, cubin: bytes, subject: str, **kw) -> bool:
        """Build and deliver one build. True if it was queued or delivered."""
        try:
            sha = hashlib.sha256(cubin).hexdigest()
            with self._lock:
                if sha in self.seen:
                    dup = True
                else:
                    dup = False
                    self.seen.add(sha)
            if dup:
                self._register(sha)      # a cache hit launches this cubin again
                return False
            files, notes = assemble.build(cubin=cubin, subject=subject, **kw)
            try:
                import json as _json
                kernels = _json.loads(files["bundle.json"])["kernels"]
            except Exception:    # noqa: BLE001
                kernels = []
            self.cubins[sha] = (subject, bytes(cubin), kernels)
            if notes:
                self.warn_once(subject, "notes", "shipped with placeholders: "
                               + "; ".join(notes[:4]) + (" …" if len(notes) > 4 else ""))
        except Exception as e:   # noqa: BLE001 - nothing may reach the user's code
            self.warn_once(subject, "build", f"could not build the bundle: "
                           f"{type(e).__name__}: {e}")
            return False
        if self.sink is None:
            self.warn_once(subject, "nosink", "no sink: set KSCOPE_URL or KSCOPE_SINK")
            self._register(sha)
            return False
        if self.sync:
            self._deliver(subject, sha, files)
        else:
            self._start()
            self._q.put(("bundle", subject, sha, files))
        # only now may a launch be recorded, so its record queues behind the bundle
        self._register(sha)
        return True

    def _deliver(self, subject: str, sha: str, files) -> None:
        t0 = time.monotonic()
        try:
            reply = self.sink.deliver(files)
        except Exception as e:   # noqa: BLE001
            self.results.append({"subject": subject, "ok": False, "error": str(e)})
            self.warn_once(subject, "deliver", f"push to {self.sink.where} failed: {e}")
            return
        self.results.append({"subject": subject, "ok": True, "reply": reply})
        if self.verbose:
            from .sinks import verdict_words
            v = reply.get("version_id") or reply.get("path") or "ok"
            verdict = verdict_words(reply)
            say(f"{subject}: sent {sha[:12]} to {self.sink.where} ({v}, "
                + (f"{verdict}, " if verdict else "")
                + f"{time.monotonic() - t0:.1f} s)")

    # ── the background queue ────────────────────────────────────────────────
    def _start(self) -> None:
        with self._lock:
            if self._thread is None or not self._thread.is_alive():
                self._thread = threading.Thread(target=self._run, name="kscope_capture",
                                                daemon=True)
                self._thread.start()
            if not self._atexit:
                atexit.register(self._at_exit)
                self._atexit = True

    def _run(self) -> None:
        while True:
            item = self._q.get()
            try:
                if item is None:
                    return
                if item[0] == "launch":
                    self._deliver_launch(*item[1:])
                else:
                    self._deliver(*item[1:])
            finally:
                self._q.task_done()

    def close(self, timeout: float | None = None) -> bool:
        """Send what is queued, then stop the delivery thread."""
        lc = self._launches
        if lc is not None:
            lc.flush()
            lc.close()
        ok = self.flush(timeout)
        with self._lock:
            t, self._thread = self._thread, None
        if t is not None and t.is_alive():
            self._q.put(None)
            t.join(timeout=5)
        return ok

    def _at_exit(self) -> None:
        lc = self._launches
        if lc is not None:
            lc.flush()                 # launches no hook window collected
            lc.close()
        self.flush()

    def flush(self, timeout: float | None = None) -> bool:
        """Wait for queued deliveries. False if some were still pending."""
        if timeout is None:
            try:
                timeout = float(os.environ.get("KSCOPE_FLUSH_TIMEOUT") or 60)
            except ValueError:
                timeout = 60.0
        deadline = time.monotonic() + timeout
        while self._q.unfinished_tasks:
            if time.monotonic() >= deadline:
                say(f"{self._q.unfinished_tasks} bundle(s) not sent after {timeout:.0f} s "
                    "(KSCOPE_FLUSH_TIMEOUT); giving up")
                return False
            time.sleep(0.02)
        return True

