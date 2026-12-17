"""Task-store reload scanning, serialized Volume committer, and trusted-batch evaluation."""
from __future__ import annotations

import contextlib
import importlib
import json
import os as _os
import re as _re
import sys
import threading
import time

from . import _artifact_seed
from . import _container_usage
from . import returns_store as _returns_store
from .staging_owner import public_path as _public_path, staged_fields as _staged_fields


def _ms():
    """The facade, kernelbox.modal_sandbox, imported here if no one has yet: a class that a container unpickles
    by value imports only the modules its methods name, which need not include the facade."""
    return sys.modules.get("kernelbox.modal_sandbox") or importlib.import_module("kernelbox.modal_sandbox")


# A payload that may read a staged file: a "file" key, or a distribution the worker lowercases
# to "file" (one_off_eval.py reads str(distribution).lower()), so the case does not matter, or
# an artifact seed (_artifact_seed.py).
_FILE_MARK_RE = _re.compile(r'"(?:file|artifact)"', _re.IGNORECASE)
# The "file" marker alone, a key's or a distribution's: _reload_refs finds those paths by their text.
_FILE_KEY_RE = _re.compile(r'"file"', _re.IGNORECASE)
# A staged path's text up to the end of its JSON string, or up to an escape it cannot read past.
_STAGING_TEXT_RE = _re.compile(r'staging/[^"\\]*')
# a staged blob, at the top of staging/ (older), in a client's own directory or a shared copy's
# (staging_owner)
_IMMUTABLE_BLOB_RE = _re.compile(
    r"staging/(?:(?:own|share)-[0-9a-f]{32}/)?blob-[0-9a-f]{64}\.bin")
# The only JSON escapes that can spell "file" or "staging/" past the text scans: an escaped
# slash, or a \u00XX for a printable ASCII character (0x20 to 0x7e). json.dumps writes neither;
# the \n, \", \\ and non-ASCII escapes it does write cannot hide either word.
_HIDING_ESCAPE_RE = _re.compile(r"\\(?:/|u00(?:[2-6][0-9a-fA-F]|7[0-9a-eA-E]))")
# What a result names when this call wrote it to the task store: a volume return (or a core dump)
# and an NCU report.
_VOLUME_FILE_WORDS = ("returns/blob-", "ncu_reports/")
# A head return's full store, exactly as returns_store.write_return names it.
_HEAD_FULL_FILE_RE = _re.compile(r"returns/" + _returns_store.WRITTEN_RE.pattern)
# A seed or expected with one of these fills, or with a pattern, never reads its ``file``
# (_run_buffers.py:_seed_raw_bytes, _check_output_recipes).
_FILE_FREE_FILLS = ("zeros", "page_side", "side_hash")


def _hides_by_escape(pj: str) -> bool:
    if "\\" not in pj:              # one memchr: most payloads have no backslash at all
        return False
    if "\\\\" in pj:
        # An escaped backslash is text, so a literal backslash before "/" or "u0041" hides
        # nothing. Drop each pair, left to right as JSON reads them, and a backslash left over
        # always starts an escape. On 16 MB this took 16 to 59 ms where a lookbehind regex
        # took about 490 ms.
        pj = pj.replace("\\\\", "")
    return _HIDING_ESCAPE_RE.search(pj) is not None


def _may_read_files(pj) -> bool:
    return isinstance(pj, str) and (_FILE_MARK_RE.search(pj) is not None or _hides_by_escape(pj))


def _scoped_paths(pj: str) -> set:
    """The staged paths a payload names in the fields the router scoped to its caller
    (staging_owner.staged_fields); none when it does not parse."""
    try:
        payload = json.loads(pj)
    except (ValueError, RecursionError):
        return set()
    return {spec[key] for spec, key, _where in _staged_fields(payload)
            if isinstance(spec[key], str)}


def _reload_refs(payloads_json: list) -> dict | None:
    """The staged files these payloads need a task-store reload for -> None when no reload is
    needed, else {item index: the paths that item names that this mount may not show}. A
    content-addressed blob is immutable, so it needs one only when it is missing here, and only
    when a field the router scoped to its caller names it (_scoped_paths): named anywhere else, it
    may be another client's blob, so it gets a reload whether it is here or not, and the reload
    stamp tells nothing of it. An upload name always needs one, and so does a path this text scan
    cannot name whole: one whose text does not end at its string's closing quote, or any in a
    payload with an escape that could hide one (_HIDING_ESCAPE_RE). A scan for a file marker
    skips most payloads."""
    mount = _ms()._TASK_STORE_MOUNT
    named, refs, mutable_ref = {}, set(), False
    for i, pj in enumerate(payloads_json):
        if not _may_read_files(pj):
            continue
        named[i] = []
        hidden = _hides_by_escape(pj)
        if hidden:
            mutable_ref = True            # it may spell a marker or a path this scan cannot see
        # Every staged path's text where a "file" may name one; an artifact's only where the
        # router scoped it (below), so naming another client's artifact elsewhere in the payload
        # gets a reload whether its files are there or not, which tells of neither.
        texts = _STAGING_TEXT_RE.finditer(pj) if hidden or _FILE_KEY_RE.search(pj) else ()
        scoped = None
        for m in texts:
            path = m.group(0)
            whole = pj[m.end():m.end() + 1] == '"'
            if whole and _IMMUTABLE_BLOB_RE.fullmatch(path):
                if scoped is None:          # parsed once, and only for a payload naming a blob
                    scoped = _scoped_paths(pj)
                if path in scoped:
                    refs.add(path)
                    if _os.path.isfile(_os.path.join(mount, path)):
                        continue
                else:
                    mutable_ref = True
            else:
                mutable_ref = True
            named[i].append(path)
        # an artifact seed's manifest and its shards, which only the manifest names, read from the
        # one field the router scoped (_artifact_seed.staged_paths)
        for path in _artifact_seed.staged_paths(pj, mount):
            refs.add(path)
            if not _os.path.isfile(_os.path.join(mount, path)):
                named[i].append(path)
    if not named:
        return None
    if not mutable_ref and refs and all(_os.path.isfile(_os.path.join(mount, r)) for r in refs):
        return None
    covered = {i: sorted(set(paths)) for i, paths in named.items() if paths}
    return covered or {i: [] for i in named}


def _maybe_reload_task_store(payloads_json: list) -> dict | None:
    """Best-effort task-store reload for ``distribution:"file"`` inputs: load-bearing for warm
    TrustedGpu, belt and braces for the single-use evaluator. A stale file still fails size
    checks. Returns the reload's stamps when the run needed one, else None.

    In modal 1.5.5 ``Volume.commit()`` holds the SDK's volume lock while it commits, with retries
    and no deadline, and reloads the mount itself after, so a warm container's reload never runs
    beside a commit: a trusted call first waits for the commits behind it
    (``_wait_for_commits_behind``), and a reload that still finds a commit in flight is skipped,
    whatever that commit's age, rather than wait on the lock. It says ``skipped_busy`` with the
    reason and the commit's age (``task_store_reload_why``), and the caller refuses the items
    that read a staged file rather than run them on a stale mount. The
    caller holds the committer first (``_Committer.held``), so no commit can begin between this
    check and the end of the evaluation, and a commit that is only queued, or a commit thread
    that cannot start, holds no lock and costs the reload nothing. A reload that raises says
    ``failed:`` with its error, and the caller refuses those items too, since the mount's
    freshness is then unknown. The known limit: while a commit is wedged, the items that read a staged file on
    that container are refused, each naming the commit's age, until the commit ends. Once it has
    been in flight for _STOP_BEHIND_WEDGED_COMMIT_S, the first call to see it asks Modal to stop
    the container gracefully (_wait_for_commits_behind), so inputs go to a fresh one; an input
    Modal hands over just after the request still runs here and is refused the same way."""
    ms = _ms()
    try:
        if ms._reload_refs(payloads_json) is None:
            return None
        committer = ms._COMMITTER          # None where nothing ever committed (the single-use class)
        age = committer.commit_in_flight() if committer is not None else None
        if age is not None:
            why = f"an earlier commit is still running (for {age:.1f} s)"
            print(f"[one_off] task-store volume reload skipped: {why}", file=sys.stderr)
            return {"task_store_reload": "skipped_busy", "task_store_reload_why": why}
        t0 = time.monotonic()
        ms._TASK_STORE_VOLUME.reload()
        return {"task_store_reload": "ok", "task_store_reload_s": round(time.monotonic() - t0, 3)}
    except Exception as exc:  # noqa: BLE001 — never fail an eval on reload
        print(f"[one_off] task-store volume reload failed: {exc}", file=sys.stderr)
        return {"task_store_reload": f"failed: {type(exc).__name__}: {str(exc)[:200]}"}


def _stamp_dict(parsed: dict, *, provenance=None, epochs=None, commit=None, container=None,
                reload=None) -> None:
    """Apply trusted provenance, epoch, commit, reload, and container stamps to ``parsed`` in place."""
    if provenance is not None:
        security = parsed.get("security")
        if not isinstance(security, dict):
            security = parsed["security"] = {}
        security["container"], security["posture"] = provenance
    if epochs is not None:
        timing = parsed.setdefault("timings", {})
        timing["fn_start_epoch"] = round(epochs[0], 4)
        timing["fn_end_epoch"] = round(epochs[1], 4)
    if commit is not None:
        # the batch's task-store commit, on every item as the epochs are
        timing = parsed.setdefault("timings", {})
        timing["task_store_commit"] = commit["status"]
        timing["task_store_commit_s"] = commit["seconds"]
        if "prev" in commit:
            # a commit left behind says how the last finished one went, nested so a reader
            # that folds every number in timings as a stage time skips its epoch
            prev = commit["prev"]
            timing["task_store_commit_prev"] = dict(prev) if prev else None
    if reload:
        # the wait for commits behind the call and the reload before the run, when any
        parsed.setdefault("timings", {}).update(
            {k: dict(v) if isinstance(v, dict) else v for k, v in reload.items()})
    if commit is not None and commit.get("stuck_s") is not None:
        # the age of a commit stuck past its bound, nested: it is not a time this call spent,
        # and the commit's own reading is later than the wait's; a stop request stays
        timing = parsed.setdefault("timings", {})
        stuck = timing.get("task_store_commit_stuck")
        timing["task_store_commit_stuck"] = {**(stuck if isinstance(stuck, dict) else {}),
                                             "age_s": commit["stuck_s"]}
    if container:
        # which container ran the call and whether it was warm (mark_call)
        parsed.setdefault("timings", {})["container"] = dict(container)


def _decode_result_slot(result):
    """Parse ``result`` once into ``(parsed_dict_or_none, was_json_text, raw_result)``."""
    if isinstance(result, dict):
        return result, False, result
    if isinstance(result, (str, bytes)):
        try:
            parsed = json.loads(result)
        except Exception:
            return None, True, result
        return (parsed if isinstance(parsed, dict) else None), True, result
    return None, False, result


def _stamp_results(results, *, provenance=None, epochs=None, commit=None, container=None,
                   reload=None):
    """``provenance``: the (container label, posture) a warm class stamps on every result."""
    out = []
    for result in results:
        parsed, _was_text, _raw = _decode_result_slot(result)
        if not isinstance(parsed, dict):
            if provenance is not None:
                print(f"[{provenance[1]}_gpu] non-JSON evaluator result; "
                      "posture provenance left unstamped", file=sys.stderr)
            out.append(result)
            continue
        _stamp_dict(parsed, provenance=provenance, epochs=epochs, commit=commit,
                    container=container, reload=reload)
        out.append(parsed if isinstance(result, dict) else json.dumps(parsed))
    return out


def _stamp_fn_epochs(results: list, t_start: float, t_end: float, commit=None,
                     container=None, reload=None) -> list:
    if container is not None:
        # the container's CPU-seconds and memory at the call's end, for the router's cost log
        container.update(_container_usage.container_usage())
    return _stamp_results(results, epochs=(t_start, t_end), commit=commit, container=container,
                          reload=reload)


def _stamp_trusted_provenance(results: list) -> list:
    """Stamp trusted provenance, errors included."""
    return _stamp_results(results, provenance=(_ms()._TRUSTED_CONTAINER_LABEL, "trusted"))


class _Committer:
    """A warm container's one task-store committer, made on first use (``_committer``) so the
    deploy, which pickles TrustedGpu's methods and the globals they name, never meets its lock.

    A call whose results name files it wrote asks for a commit and gets a generation number. The
    commit thread commits until it has caught up with the newest generation, so a call that finds
    a commit running chains behind it rather than skipping its own (a skipped commit let
    back-to-back calls read a stale mount).

    ``Volume.commit()`` also reloads the mount. modal 1.5.5's ``Volume.reload`` says a reload
    may implicitly commit files written meanwhile and fails while files are open, so commits
    stay off a call's reload, evaluation and spill. The call waits, up to _COMMIT_WAIT_S, until
    the committer is idle before it starts, and while it reloads and evaluates it holds the
    committer (``held``), so the thread starts no new commit. The one overlap left there is a
    commit that has been in flight for _COMMIT_WAIT_S: the call then runs beside it, skips its
    reload and refuses its items that read a staged file (``_maybe_reload_task_store``), and its
    result says ``task_store_commit_wait: "timeout"`` with that commit's age. A spill allows no
    overlap with this committer's commits at all (``_spill_reply``); Modal's own background
    commit is not this committer's, and no hold stops it. A head return's commit asked inside
    run_batch begins only once its reply is decided (``ask``, ``reply_follows``), so a reply that
    spills has one commit for the head stores and its own files.
    TrustedGpu takes one input at a time, so no call asks for a commit while another evaluates,
    and a call waits for commits only outside its own holds; each hold is still its own, so one
    call's end never ends another's hold, and a wait that sees a hold sees one an earlier call
    left behind (``held``)."""

    def __init__(self):
        self._volume = _ms()._TASK_STORE_VOLUME
        self._cv = threading.Condition()
        self._asked = 0               # the newest generation a call asked for
        self._done = 0                # every generation up to this one has had its commit
        self._commit_t0 = None        # when the commit in flight began (monotonic), else None
        self._holders: dict = {}      # the holds of calls reloading, evaluating or spilling ->
        #                               when each was taken (monotonic)
        self._thread = None           # the live commit thread, set only once it has started
        self._start_error = None      # why the last commit thread could not start, else None
        self._outcomes: list = []     # (generation, outcome) of the last finished commits
        self._last = None             # the last finished commit: status, seconds, end_epoch
        self._stop_asked = False      # a call asked Modal to stop this container (a wedge)
        self._reply_follows = False   # inside run_batch's reply_follows block
        self._reply_hold = None       # the hold a behind ask took there (ask), else None

    def _ensure_thread(self):
        """Under the lock: a live commit thread whenever commits are queued, restarted if the
        last one died -> None, or why no thread could start."""
        t = self._thread
        if t is not None and t.is_alive():
            return None
        self._thread = None
        if self._done >= self._asked:
            return None
        t = threading.Thread(target=self._run, name="kbox-task-store-commit", daemon=True)
        try:
            t.start()
        except Exception as exc:  # noqa: BLE001 — the call stamps it; it never raises there
            self._start_error = f"{type(exc).__name__}: {exc}"
            return self._start_error
        self._thread = t
        self._start_error = None
        return None

    def ask(self, *, behind: bool = False) -> tuple:
        """Ask for a commit of everything written so far -> (its generation, None), or the
        generation and why no commit thread could start. A later call starts one again.

        A ``behind`` ask (a result whose only files are head full stores) inside a
        ``reply_follows`` block (run_batch's) also holds the committer, in the same step, until
        the block's reply is decided (``_spill_reply``): a reply that spills then writes its files
        and has them committed with the head stores in one commit, where the head stores' commit
        would otherwise run first and the spill wait for it, two commits in a row."""
        with self._cv:
            self._asked += 1
            if behind and self._reply_follows and self._reply_hold is None:
                self._reply_hold = object()
                self._holders[self._reply_hold] = time.monotonic()
            return self._asked, self._ensure_thread()

    @contextlib.contextmanager
    def reply_follows(self):
        """The block of one warm call whose reply ``_spill_reply`` decides (run_batch). A behind
        ask inside it holds the committer (``ask``); the block's end ends that hold, whatever
        ended the block, so no hold outlives its call. profile_batch keeps its two commits: its
        source is part of what the warm profile guard's VERSION vouches for, and a profile's
        reply seldom names head stores."""
        with self._cv:
            self._reply_follows = True
        try:
            yield
        finally:
            self.release_reply_hold(block_end=True)

    def release_reply_hold(self, *, block_end: bool = False) -> None:
        """End the hold a behind ask took (``ask``), if it took one: its commit may begin. At the
        ``reply_follows`` block's end the block ends in the same locked step, so no later ask, a
        profile's say, takes a hold that no block will end. The token leaves the holds and the
        thread is woken before the attribute is cleared, so an interruption between those steps
        (Modal's InputCancellation can land on any line) leaves a token that the block's end
        releases again. One that lands while the block's end retakes the lock can still leave the
        hold behind, as ``held`` says of its own, and the next call's wait treats it the same way."""
        with self._cv:
            if block_end:
                self._reply_follows = False
            token = self._reply_hold
            if token is not None:
                self._holders.pop(token, None)
                self._cv.notify_all()
                self._reply_hold = None

    def _run(self) -> None:
        me = threading.current_thread()
        try:
            while True:
                with self._cv:
                    while self._holders and self._done < self._asked:
                        self._cv.wait()       # never begin a commit beside a reload, run or spill
                    if self._done >= self._asked:
                        self._thread = None   # under the lock, so the next ask starts a new one
                        return
                    target = self._asked
                    t0 = self._commit_t0 = time.monotonic()
                error = None
                try:
                    self._volume.commit()
                except Exception as exc:  # noqa: BLE001 — recorded, never raised
                    error = exc
                outcome = {"status": "ok" if error is None else
                           f"failed: {type(error).__name__}: {str(error)[:200]}",
                           "seconds": round(time.monotonic() - t0, 3),
                           "end_epoch": round(time.time(), 4)}
                if error is not None:
                    print(f"[trusted_gpu] task-store commit failed ({type(error).__name__}: "
                          f"{error}); its files wait for Modal's background commit",
                          file=sys.stderr)
                with self._cv:
                    self._commit_t0 = None
                    self._done = max(self._done, target)
                    self._last = outcome
                    self._outcomes = self._outcomes[-31:] + [(target, outcome)]
                    self._cv.notify_all()
        finally:
            with self._cv:
                if self._thread is me:        # it died on something it did not catch
                    self._thread = None
                    self._commit_t0 = None
                    self._cv.notify_all()

    def _held_up_since(self):
        """Under the lock: since when (monotonic) the commits have been held up -> the start of
        the commit in flight, else the start of the oldest hold, which a waiting call sees only
        when an earlier call left it (``held``), whether or not a commit is queued behind it yet;
        else None."""
        if self._commit_t0 is not None:
            return self._commit_t0
        if self._holders:
            return min(self._holders.values())
        return None

    def _wait(self, caught_up, bound: float) -> tuple:
        """Under the lock: wait until ``caught_up()``, at most ``bound`` seconds, and no longer
        than until the commits have been held up for _COMMIT_WAIT_S, by the commit in flight or
        by a hold (``_held_up_since``) -> (caught up, how long they had been
        held up when it gave up or None, why no commit thread could start or None). A call waits
        only outside its own holds, so a hold it sees was left by an earlier call (``held``), and
        its age counts as a wedged commit's does, up to the stop (_wait_for_commits_behind)."""
        commit_wait_s = _ms()._COMMIT_WAIT_S
        deadline = time.monotonic() + bound
        while not caught_up():
            error = self._ensure_thread()
            if error is not None:
                return False, None, error
            now = time.monotonic()
            left = deadline - now
            since = self._held_up_since()
            if since is not None:
                age = now - since
                if age >= commit_wait_s:
                    return False, round(age, 3), None
                left = min(left, commit_wait_s - age)
            if left <= 0:
                return False, None, None
            self._cv.wait(left)
        return True, None, None

    def wait_for(self, gen: int, bound: float) -> dict:
        """The first commit that covers ``gen`` -> {"outcome": ...}, {"timeout": True,
        "stuck_s": ...} or {"error": why no commit thread could start}."""
        with self._cv:
            done, age, error = self._wait(lambda: self._done >= gen, bound)
            if error is not None:
                return {"error": error}
            if not done:
                return {"timeout": True, "stuck_s": age}
            for g, outcome in self._outcomes:
                if g >= gen:
                    return {"outcome": outcome}
            return {"outcome": self._last}

    def wait_idle(self, bound: float):
        """Wait for every commit asked for so far, and for a hold an earlier call left (``held``)
        even with no commit queued behind it -> None when nothing was behind this call, else its
        stamps. The wait gives up once that hold is _COMMIT_WAIT_S (10 s) old, and the stop is
        asked only once it is _STOP_BEHIND_WEDGED_COMMIT_S (60 s) old (_wait_for_commits_behind),
        so a call that meets a hold 10 to 60 s old runs on, and its reply leaves without the
        commit it needs. The stamps: task_store_commit_wait ("ok", "timeout" or "failed: ..."),
        the seconds it waited and, when it gave up on commits held up too long, how long that was
        (task_store_commit_stuck.age_s: the commit in flight's age, or the hold's)."""
        t0 = time.monotonic()

        def caught_up():
            return self._done >= self._asked and self._commit_t0 is None and not self._holders
        with self._cv:
            if caught_up():
                return None
            done, age, error = self._wait(caught_up, bound)
        stamps = {"task_store_commit_wait": "ok" if done else
                  "timeout" if error is None else
                  f"failed: the commit thread did not start ({error})",
                  "task_store_commit_wait_s": round(time.monotonic() - t0, 3)}
        if age is not None:
            # nested: an age, not a time this call spent
            stamps["task_store_commit_stuck"] = {"age_s": age}
        return stamps

    def commit_in_flight(self):
        """The age in seconds of the commit in flight, which holds the SDK's volume lock, or None
        when there is none. Read inside a hold (``held``), a None stays true until the hold ends,
        because the thread begins a commit only while nobody holds the committer."""
        with self._cv:
            if self._commit_t0 is None:
                return None
            return time.monotonic() - self._commit_t0

    def idle(self) -> bool:
        with self._cv:
            return self._done >= self._asked and self._commit_t0 is None

    def claim_stop(self) -> bool:
        """True for the one call that may ask Modal to stop this container."""
        with self._cv:
            first, self._stop_asked = not self._stop_asked, True
            return first

    def release_stop(self) -> None:
        """The stop request failed, so a later call may ask again."""
        with self._cv:
            self._stop_asked = False

    @contextlib.contextmanager
    def held(self, wait_s: float | None = None):
        """While the block runs, the thread starts no commit. With ``wait_s``, the hold first waits
        up to that long for the commit in flight to end, whatever its age, and is taken in the
        same step, so none can begin between -> yields True; or it yields False and holds nothing
        when that commit is still running then. Each block's hold is its own token, with the time
        it was taken, added and removed inside the try, so another block's end never ends it and
        an exception in the block never leaves it. An interruption while the ``finally`` retakes
        the lock (Modal's InputCancellation can land on any line) can still leave it behind; the
        next call's wait then sees its age as a wedged commit's, whether or not a commit is
        queued, and once it is _STOP_BEHIND_WEDGED_COMMIT_S old, that call asks Modal to stop this
        container (``wait_idle``, _wait_for_commits_behind)."""
        token = object()
        try:
            with self._cv:
                if wait_s is not None:
                    deadline = time.monotonic() + wait_s
                    while self._commit_t0 is not None and time.monotonic() < deadline:
                        self._cv.wait(deadline - time.monotonic())
                got = self._commit_t0 is None or wait_s is None
                if got:
                    self._holders[token] = time.monotonic()
            yield got
        finally:
            with self._cv:
                self._holders.pop(token, None)
                self._cv.notify_all()

    def last(self):
        with self._cv:
            return dict(self._last) if self._last else None

    def drain(self, bound: float) -> bool:
        """Wait up to ``bound`` for every asked commit, one in flight included whatever its age
        (unlike ``_wait``, which gives up at once on a commit in flight for _COMMIT_WAIT_S: at an
        exit there is no later call to spare) -> whether they all finished."""
        deadline = time.monotonic() + bound
        with self._cv:
            while self._done < self._asked:
                left = deadline - time.monotonic()
                if self._ensure_thread() is not None or left <= 0:
                    return False
                self._cv.wait(left)
            return True


def _committer() -> _Committer:
    """This container's committer, made on first use. TrustedGpu takes one input at a time, so
    two callers never race to make it."""
    ms = _ms()
    committer = ms._COMMITTER
    if committer is None:
        committer = ms._COMMITTER = _Committer()
    return committer


def _wait_and_maybe_stop(stamps, stuck_key: str, min_age_s: float | None, stop_fn, after_fn=None):
    stuck = (stamps or {}).get(stuck_key)
    if stuck is not None and (min_age_s is None or stuck["age_s"] >= min_age_s):
        stuck.update(stop_fn(stuck["age_s"]))
        if after_fn is not None:
            after_fn(stuck["stop_asked"])
    return stamps


def _wait_for_commits_behind():
    """Before a trusted call reloads or evaluates: the commits earlier calls left behind, waited
    for up to _COMMIT_WAIT_S -> their stamps, or None when there were none. At most one commit's
    remainder for a call that follows a behind reply at once, nothing otherwise: commits took
    0.33-0.73 s, median about 0.47 s, and zero-gap calls waited 0.17 and 0.30 s in 2 of 5 pairs
    (kg-runspeed5). A
    commit in flight for _STOP_BEHIND_WEDGED_COMMIT_S, or a hold an earlier call left that long
    ago (``_Committer.held``), with or without commits queued behind it, also asks for this
    container's stop, and the stamps say so (task_store_commit_stuck.stop_asked)."""
    ms = _ms()
    return _wait_and_maybe_stop(
        ms._committer().wait_idle(ms._COMMIT_WAIT_S),
        "task_store_commit_stuck", ms._STOP_BEHIND_WEDGED_COMMIT_S,
        ms._stop_behind_wedged_commit)


def _wait_for_compare_compile():
    """Before a trusted call reloads or evaluates: the compare compile the last call's end
    started, waited for so it never runs beside this call -> its stamps, or None when none was
    running (_run_returns.wait_compare_kernels). A compile stuck past its bound also asks for
    this container's stop, as a wedged commit does, and the stamps say so
    (compare_compile_stuck.stop_asked), as does a compare that fails beside it."""
    from ._run_returns import note_stop_asked, wait_compare_kernels
    return _wait_and_maybe_stop(
        wait_compare_kernels(), "compare_compile_stuck", None,
        _ms()._stop_beside_stuck_compile, after_fn=note_stop_asked)


def _stop_behind_wedged_commit(age_s: float) -> dict:
    """Ask Modal, once per container, to stop it gracefully behind a wedged commit, or behind a
    hold an earlier call left, whether or not commits are queued behind that hold yet -> its
    stamp. The call that asks still gets its refusals."""
    return _ms()._ask_this_containers_stop(
        f"the task-store committer has been held up for {age_s:.1f} s, by a commit in flight or "
        "by a hold an earlier call left, with or without commits queued behind it",
        ", and neither can be ended from here, so this call asked Modal to stop this container "
        "gracefully: inputs after it go to a fresh container with a fresh mount")


def _stop_beside_stuck_compile(age_s: float) -> dict:
    """Ask Modal, once per container, to stop it gracefully beside a stuck compare compile ->
    its stamp. The calls until then still run, with their compares up to the CPU cap on the CPU
    and larger ones failed (_run_returns.compare_tensors)."""
    from ._run_returns import _COMPARE_WARMUP_WAIT_S
    return _ms()._ask_this_containers_stop(
        f"the compare kernels' compile has run for {age_s:.1f} s, past its "
        f"{_COMPARE_WARMUP_WAIT_S:g} s bound",
        ", so this call asked Modal to stop this container gracefully: inputs after it go to a "
        "fresh container, and until then compares run on the CPU up to its cap and fail above it")


def _ask_this_containers_stop(what: str, asked: str) -> dict:
    """Ask Modal, once per container whatever the reason, to stop it gracefully because of
    ``what`` -> the stamp, {"stop_asked": ...}; ``asked`` ends the log line that says it was
    asked. A request that failed or was cancelled lets a later call ask. The container's IdleStop
    does not know of this request, so it may ask once more, which is harmless, and its exit line
    says no idle stop was asked."""
    ms = _ms()
    committer = ms._committer()
    if not committer.claim_stop():
        return {"stop_asked": True}
    try:
        ms._stop_this_container()
    except BaseException as exc:  # noqa: BLE001 — a later call asks again whatever ended it
        committer.release_stop()
        if not isinstance(exc, Exception):
            raise                     # a cancellation (InputCancellation, CancelledError) goes on
        error = f"{type(exc).__name__}: {str(exc)[:200]}"
        print(f"[trusted_gpu] {what}, and the request to stop this container failed ({error})",
              file=sys.stderr)
        return {"stop_asked": False, "stop_error": error}
    print(f"[trusted_gpu] {what}{asked}", file=sys.stderr)
    return {"stop_asked": True}


def _drain_commits_at_exit() -> None:
    ms = _ms()
    committer = ms._COMMITTER
    if committer is None:
        return
    try:
        t0 = time.monotonic()
        if not committer.drain(ms._EXIT_COMMIT_WAIT_S):
            print(f"[trusted_gpu] task-store commit still behind after a "
                  f"{time.monotonic() - t0:.1f} s wait at exit; a graceful exit's own commit "
                  f"takes it, and a hard stop's may not", file=sys.stderr)
    except Exception as exc:  # noqa: BLE001 — the exit must still close the pool
        print(f"[trusted_gpu] task-store commit drain at exit failed: {exc}", file=sys.stderr)


def _names_file(text) -> bool:
    return any(w in str(text) for w in _VOLUME_FILE_WORDS)


def _count_named_files(node) -> tuple:
    """The task-store names in one parsed result -> (head full stores, every other name). A head
    full store is the ``full.file`` of an inline head entry, by returns_store's naming; a name
    anywhere else counts as other, so an odd place commits rather than guesses."""
    heads = others = 0
    stack = [node]
    while stack:
        n = stack.pop()
        if isinstance(n, dict):
            full = n.get("full")
            head = (isinstance(full, dict) and "head_bytes" in n
                    and n.get("encoding") == "zlib+b64"
                    and isinstance(full.get("file"), str)
                    and _HEAD_FULL_FILE_RE.fullmatch(full["file"]) is not None)
            for k, v in n.items():
                if _names_file(k):
                    others += 1
                if head and k == "full":
                    heads += 1
                    others += sum(1 for kk in v if _names_file(kk))
                    stack.extend(x for kk, x in v.items() if kk != "file")
                else:
                    stack.append(v)
        elif isinstance(n, (list, tuple)):
            stack.extend(n)
        elif n is None or isinstance(n, (bool, int, float)):
            continue
        elif _names_file(n):
            others += 1
    return heads, others


def _max_commit_policy(a, b):
    if a == "now" or b == "now":
        return "now"
    if a == "behind" or b == "behind":
        return "behind"
    return None


def _unrecorded_structured_policy(parsed: dict, receipt_paths: set[str]):
    """Detect structured volume artifact paths not already covered by ``receipt_paths``."""
    policy = None
    out_lists = []
    if isinstance(parsed.get("outputs"), list):
        out_lists.append(parsed["outputs"])
    salvage = parsed.get("salvage")
    if isinstance(salvage, dict) and isinstance(salvage.get("snapshots"), list):
        for snap in salvage["snapshots"]:
            if isinstance(snap, dict) and isinstance(snap.get("outputs"), list):
                out_lists.append(snap["outputs"])
    for outs in out_lists:
        for entry in outs:
            if not isinstance(entry, dict):
                continue
            f = entry.get("file")
            if f is not None and _names_file(f) and f not in receipt_paths:
                return "now"
            full = entry.get("full")
            if isinstance(full, dict):
                ff = full.get("file")
                if ff is not None and _names_file(ff) and ff not in receipt_paths:
                    head_shape = (
                        "head_bytes" in entry
                        and entry.get("encoding") == "zlib+b64"
                        and isinstance(ff, str)
                        and _HEAD_FULL_FILE_RE.fullmatch(ff) is not None
                    )
                    if not head_shape:
                        return "now"
                    policy = _max_commit_policy(policy, "behind")
    for slot_key, path_key in (("core", "file"), ("report", "relpath"), ("bundle", "file")):
        slot = parsed.get(slot_key)
        if isinstance(slot, dict):
            val = slot.get(path_key)
            if val is not None and _names_file(val) and val not in receipt_paths:
                return "now"
    coredump = parsed.get("coredump")
    if isinstance(coredump, dict):
        kept = coredump.get("kept")
        if isinstance(kept, dict):
            val = kept.get("file")
            if val is not None and _names_file(val) and val not in receipt_paths:
                return "now"
    return policy


def _commit_kind(results: list, *, _predecoded: bool = False, _record=None):
    """How this call's results need the task store committed -> None when they name no file it
    wrote, "behind" when every file they name is a head return's full store, else "now".

    When an instrumented evaluator ran (``_record.tracked`` is True), decide from producer-emitted
    receipts plus structured artifact slots (ignoring free-form stdout/error text false positives)
    while still enforcing unreadable-dict conservatism. Otherwise fall back to the legacy DFS."""
    policy = None
    receipt_paths: set[str] = set()
    if _record is not None:
        for rec in _record.receipts:
            receipt_paths.add(rec.relpath)
            policy = _max_commit_policy(policy, rec.commit_policy)
        if policy == "now":
            return "now"
    tracked = _record is not None and _record.tracked
    for r in results:
        if isinstance(r, (str, bytes, bytearray)):
            try:
                parsed = json.loads(r)
            except ValueError:            # not JSON, or not UTF-8: commit rather than guess
                return "now"
        else:
            if not _predecoded:
                try:
                    json.dumps(r, default=str)
                except (TypeError, ValueError):
                    return "now"
            parsed = r
        if tracked:
            if isinstance(parsed, dict):
                policy = _max_commit_policy(
                    policy, _unrecorded_structured_policy(parsed, receipt_paths))
            elif parsed is not None:
                # Non-null non-dict result under a tracked run: inspect conservatively.
                heads, others = _count_named_files(parsed)
                if others:
                    return "now"
                if heads:
                    policy = _max_commit_policy(policy, "behind")
        else:
            heads, others = _count_named_files(parsed)
            if others:
                return "now"
            if heads:
                policy = _max_commit_policy(policy, "behind")
        if policy == "now":
            return "now"
    return policy


def _commit_named_volume_files(results: list, *, _predecoded: bool = False, _record=None):
    """Commit the task store for the files this call's results name -> the commit's {"status",
    "seconds"} (plus "prev" when it is left behind, and "stuck_s" when the wait gave up on a
    commit in flight for _COMMIT_WAIT_S), or None when nothing was named. A warm container never
    exits after a call, so without a commit the router sees the file only after Modal's
    background commit or the container's exit, and a fetch_blob can ask first. So a
    result that names a file commits before it leaves, waiting for its own generation, and one
    whose commit fails, outlasts _COMMIT_WAIT_S or waits behind a commit that has been in flight
    that long leaves anyway: it never fails or holds the run. A result whose only files are head
    full stores leaves at once with status "behind" and the last finished commit as "prev", and
    the committer commits behind it: in run_batch right after the reply is decided, with the
    spill's own files when the reply spills (``_Committer.ask``)."""
    ms = _ms()
    kind = _commit_kind(results, _predecoded=_predecoded, _record=_record)
    if kind is None:
        return None
    committer = ms._committer()
    if kind == "behind":
        prev = committer.last()
        _gen, error = committer.ask(behind=True)
        if error is not None:
            committer.release_reply_hold()
            print(f"[trusted_gpu] task-store commit thread did not start ({error}); the files "
                  "wait for the next call's commit or Modal's", file=sys.stderr)
            return {"status": f"failed: the commit thread did not start ({error})",
                    "seconds": 0.0}
        return {"status": "behind", "seconds": 0.0, "prev": prev}
    return _commit_now(committer)


def _commit_now(committer, asked=None) -> dict:
    """Ask ``committer`` for a commit of everything written so far and wait for it, up to
    _COMMIT_WAIT_S -> its {"status", "seconds"}, plus "stuck_s" when the wait gave up on a commit
    in flight that long. ``asked``, an ask's (generation, error) made already, is waited for
    instead of a new one (``_spill_reply`` asks while its holds stand). It never raises: a commit
    that fails or does not end in time lets the caller's reply leave without it. One that does
    not end in time stays queued, and the thread finishes it after the reply; one that failed
    counts as done, and only a later ask commits its files (``_commit_spill`` asks again)."""
    ms = _ms()
    t0 = time.monotonic()
    gen, error = asked if asked is not None else committer.ask()
    got = {"error": error} if error is not None else committer.wait_for(gen, ms._COMMIT_WAIT_S)
    took = round(time.monotonic() - t0, 3)
    if "error" in got:
        print(f"[trusted_gpu] task-store commit thread did not start ({got['error']}); the result "
              "leaves without its commit", file=sys.stderr)
        return {"status": f"failed: the commit thread did not start ({got['error']})",
                "seconds": took}
    if got.get("timeout"):
        stuck = got.get("stuck_s")
        print(f"[trusted_gpu] task-store commit still running after a {took:.1f} s wait; "
              "the result leaves without it"
              + (f" (the commit in flight has run {stuck:.1f} s)" if stuck is not None else ""),
              file=sys.stderr)
        out = {"status": "timeout", "seconds": took}
        if stuck is not None:
            out["stuck_s"] = stuck
        return out
    return {"status": got["outcome"]["status"], "seconds": took}


def _spill_reply(results: list, *, budget=None, accept_zlib=False):
    """A warm call's reply: ``results`` as they are when they fit the call's inline ``budget``
    (the GPU method's ``reply_budget``, kernelbox.result_spill), else spilled to the task store
    (kernelbox.result_spill) and committed before the reply leaves, because a warm container has
    no exit commit after each call. The spilled results were stamped before
    the spill, so the reply says when the spill and its commit ended (``mark_spill_end``), and the
    router takes that as the function's end and shows the time after the stamps as
    ``task_store_spill_s``.

    No commit of this container's committer may run while the spill writes, because modal
    1.5.5's commit reloads the mount, which takes it away from a file being written or renamed
    (volume_gate.py). So the spill first waits, up to _SPILL_HOLD_WAIT_S, for the commit in flight
    to end (an older one: a head return's commit asked in this call has not begun, because the
    ask held the committer, ``_Committer.ask``), and holds the committer from that moment until it
    has written. A commit still running then means the reply cannot be written safely, so the
    reply is one small failure instead, as any spill that cannot write is
    (``_spill_unavailable``). Modal's own background commit is not this committer's, and the hold
    does not stop it. The spill asks for its commit while both holds still stand, so once they
    end the thread begins one commit that carries the spill and the head stores, where the head
    stores' commit used to run first and the spill wait for it (two commits in a row). A reply
    that fits, travels compressed inline, or that spill_results refuses whole in words, writes
    nothing, so it needs no commit of its own, and the head stores' commit begins at once. The mark also
    carries where the spill's time went (``spill_split``: the wait for a commit in flight, the
    writing, the commit). ``accept_zlib`` lets a reply past a spawned call's budget travel
    compressed inline instead (``inline_zlib``); a SYNC call's budget is past anything it packs."""
    from .result_spill import (_limits, _spilled_anything, inline_zlib, mark_spill_end,
                               spill_results, would_spill)
    if not would_spill(results, budget=budget):
        _release_reply_hold()
        return spill_results(results, budget=budget)
    if accept_zlib:
        inline = inline_zlib(results)
        if inline is not None:
            _release_reply_hold()
            return inline
    ms = _ms()
    committer = ms._committer()
    t0 = time.monotonic()
    with committer.held(wait_s=ms._SPILL_HOLD_WAIT_S) as free:
        t_held = time.monotonic()
        if not free:
            committer.release_reply_hold()
            return _spill_unavailable(committer.commit_in_flight())
        out = spill_results(results, budget=budget)
        t_written = time.monotonic()
        asked = committer.ask() if _spilled_anything(out) else None
        committer.release_reply_hold()      # the spill's own hold still keeps commits off
    out = _commit_spill(out, asked)
    t_end = time.monotonic()
    split = {"hold_s": round(t_held - t0, 3), "write_s": round(t_written - t_held, 3),
             "commit_s": round(t_end - t_written, 3)}
    return mark_spill_end(out, time.time(), split=split, cap=_limits(budget)[1])


def _release_reply_hold() -> None:
    """End the hold a head return's commit took (``_Committer.ask``) for a reply that writes
    nothing, so that commit may begin. Only a call that asked a commit made the committer, so
    with no facade loaded or no committer there is nothing to release, and no import is needed."""
    committer = getattr(sys.modules.get("kernelbox.modal_sandbox"), "_COMMITTER", None)
    if committer is not None:
        committer.release_reply_hold()


def _spill_unavailable(age) -> dict:
    """The reply of a call whose results could not be spilled beside a commit in flight for
    ``age`` seconds (None when it ended just then): result_spill's small failure, which the router
    raises in its words ("GPU result spill failed: spill_unavailable: ..."), with its code and
    that it may be run again, since nothing of it is lost but the time."""
    from .result_spill import ERROR_KIND
    why = f"has been in flight for {age:.1f} s" if age is not None else "was still in flight"
    print(f"[trusted_gpu] a reply past the inline cap was not spilled: a task-store commit {why}",
          file=sys.stderr)
    return {"kind": ERROR_KIND, "error_code": "spill_unavailable", "retryable": True,
            "error": (f"spill_unavailable: the batch ran, but its reply is past the inline "
                      f"cap and was not written to the task store, because a task-store commit "
                      f"{why}, and a commit takes the mount away from a file being written. Run "
                      f"it again.")}


def _commit_spill(out, asked=None):
    """A warm call's spilled reply ``out``, after its commit: the router sees a reference's file
    only once it is committed, so the task store is committed before the reply leaves. ``asked``
    is the first commit's ask when the caller made it already (``_commit_now``). A failed
    commit counts as done in the committer, so it is asked for again, up to _SPILL_COMMIT_TRIES
    commits in all. A commit that outlasts _COMMIT_WAIT_S is not asked again: it stays queued,
    the thread finishes it after the reply, and the router waits up to RESOLVE_WAIT_S for the
    files to show. If it then fails, its files (a run's head stores among them) wait for Modal's
    background commit, as those of a failed behind commit do, and the router fails the batch in
    words when they do not show. A commit that keeps failing lets the reply leave anyway, as a
    result naming a file does (_commit_named_volume_files)."""
    from .result_spill import _spilled_anything
    if not _spilled_anything(out):
        return out
    ms = _ms()
    committer = ms._committer()
    for attempt in range(1, ms._SPILL_COMMIT_TRIES + 1):
        status = _commit_now(committer, asked if attempt == 1 else None)["status"]
        if not status.startswith("failed"):
            break
        print(f"[trusted_gpu] the spilled reply's commit {attempt} of {ms._SPILL_COMMIT_TRIES} "
              f"failed ({status})", file=sys.stderr)
    return out


def _staged_path_ok(path) -> bool:
    """Whether the worker would read ``path`` at all: it refuses one that fails its own
    staged-path rule (one_off_eval.py:check_staged_path) before reading anything. Where that
    does not import, any staging/ text counts."""
    try:
        from kernelbox.one_off_eval import check_staged_path
    except ImportError:
        return isinstance(path, str) and path.startswith("staging/")
    try:
        check_staged_path(path, label="task-store scan")
    except ValueError:
        return False
    return True


def _staged_file_refs(payloads_json: list) -> tuple:
    """The staged files each item's worker would read -> ({item index: its staged paths}, the
    items whose payload cannot be read, so that a skipped reload cannot vouch for them). A
    reference is a ``distribution: "file"`` input's ``path``, a ``file`` anywhere, or a seed's
    ``artifact`` (its manifest). Left out
    are the ones the worker never reads: a null one, a cubin's ``file`` beside ``data_z64``, a
    seed's or expected's beside a ``pattern`` or a zeros, page_side or side_hash ``fill``, and
    one the worker refuses by its staged-path rule, with its own error, before it reads it."""
    refs, unread = {}, []
    for i, pj in enumerate(payloads_json):
        if not _may_read_files(pj):
            continue
        try:
            stack = [(None, json.loads(pj))]
        except ValueError:
            unread.append(i)
            continue
        paths = []
        while stack:
            key, n = stack.pop()
            if isinstance(n, dict):
                found = []
                read_free = (key in ("seed", "expected")
                             and (n.get("pattern") is not None
                                  or n.get("fill") in _FILE_FREE_FILLS)) \
                    or (key == "cubins_b64" and "data_z64" in n)
                if not read_free:
                    found.append(n.get("file"))
                if key == "seed":
                    found.append(n.get("artifact"))     # its manifest, which names its shards
                if str(n.get("distribution", "")).lower() == "file":
                    found.append(n.get("path"))
                paths.extend(p for p in found if p is not None and _staged_path_ok(p))
                stack.extend(n.items())
            elif isinstance(n, list):
                stack.extend((key, x) for x in n)
        if paths:
            refs[i] = sorted(set(paths))
    return refs, unread


def _stale_refusal(why: str, kind: str) -> dict:
    out = {"kind": kind, "ok": False, "error": f"TaskStoreReloadSkipped: {why}",
           "error_type": "TaskStoreReloadSkipped", "mode": "gpu_refused_stale_task_store"}
    if kind == "run_cubin_result@1":
        out["outputs"] = []
    return out


def _reload_problem(reload):
    """Why this call's mount may be stale -> (how its reload went, in words a refusal can carry,
    and when to run again), or None when the reload ran or none was needed."""
    status = reload.get("task_store_reload") if reload else None
    if status == "skipped_busy":
        busy = reload.get("task_store_reload_why") or "an earlier commit is still running"
        return (f"was skipped (task_store_reload skipped_busy) because {busy}",
                "Run it again once the committer is idle")
    if isinstance(status, str) and status.startswith("failed"):
        # the reload's own error, its type and message, already cut to 200 characters
        return f"failed ({status.removeprefix('failed: ')})", "Run it again"
    return None


def _item_refusal(paths: list, problem: tuple, kind: str) -> dict:
    """An item refused because the reload its staged files needed was skipped or failed."""
    what, again = problem
    paths = [_public_path(p) for p in paths]    # as the client named them, not its own directory
    files = ", ".join(f"'{p}'" for p in paths) or "its staged files"
    why = (f"the task-store reload this item needs for {files} {what} on this container, so "
           f"they may be missing or stale here; it was refused rather than run on them. {again}")
    # a missing content-addressed blob keeps the words KernelScope's re-stage retry matches
    missing = [p for p in paths if _IMMUTABLE_BLOB_RE.fullmatch(p)]
    if missing:
        why += "; " + "; ".join(f"'{p}' not found on the task-store volume" for p in missing)
    return _stale_refusal(why, kind)


def _evaluate_unless_stale(evaluate, payloads_json: list, reload, *, kind: str,
                           max_items: int | None = None) -> list:
    """Evaluate the batch, except that after a skipped or failed reload the items that read a
    staged file this mount may not show are refused, each with the reason. The whole batch is
    refused when its items refer to each other by index or one that may read a file cannot be
    parsed. A batch over ``max_items`` goes to the evaluator whole, which refuses it as it always
    did."""
    problem = _reload_problem(reload)
    if problem is None or (max_items is not None and len(payloads_json) > max_items):
        return evaluate(payloads_json)
    mount = _ms()._TASK_STORE_MOUNT
    refs, unread = _staged_file_refs(payloads_json)
    covered = {}
    for i, paths in refs.items():
        # a content-addressed blob is immutable, so one this mount shows is not stale, when a field
        # the router scoped names it: else whether it runs would tell of another client's blob
        scoped = _scoped_paths(payloads_json[i])
        stale = [p for p in paths if not (p in scoped and _IMMUTABLE_BLOB_RE.fullmatch(p)
                                          and _os.path.isfile(_os.path.join(mount, p)))]
        if stale:
            covered[i] = stale
    if not covered and not unread:
        return evaluate(payloads_json)
    from kernelbox._run_repeat import batch_reference_items
    parsed = []
    for p in payloads_json:
        try:
            parsed.append(json.loads(p) if isinstance(p, (str, bytes)) else p)
        except ValueError:
            parsed.append(None)
    linked = any(batch_reference_items(p) for p in parsed if isinstance(p, dict))
    n = len(payloads_json)
    if linked or unread:
        cause = (f"item(s) {unread} may read a staged file, but their payload cannot be parsed"
                 if unread else "this batch's items refer to each other (repeat.reference, "
                                "numscope.truth or outputs[].reference)")
        whole = _stale_refusal(
            f"refused with its batch: a task-store reload it needs {problem[0]}, and {cause}, so "
            "none of it runs", kind)
        return [json.dumps(_item_refusal(covered[i], problem, kind)) if covered.get(i)
                else json.dumps(whole) for i in range(n)]
    keep = [i for i in range(n) if i not in covered]
    got = evaluate([payloads_json[i] for i in keep]) if keep else []
    if len(got) != len(keep):
        if len(got) == 1:
            # the evaluator refused the subset whole: its own words go on every item
            return [got[0]] * n
        lost = json.dumps(_stale_refusal(
            f"no result for this item: the evaluator returned {len(got)} result(s) for the "
            f"{len(keep)} item(s) of this batch that read no stale staged file, after the "
            f"task-store reload the others needed {problem[0]}", kind))
        return [json.dumps(_item_refusal(covered[i], problem, kind)) if i in covered else lost
                for i in range(n)]
    out = [None] * n
    for i, r in zip(keep, got):
        out[i] = r
    for i in covered:
        out[i] = json.dumps(_item_refusal(covered[i], problem, kind))
    return out


def _trusted_batch(evaluate, payloads_json: list, container, *, kind: str,
                   max_items: int | None = None) -> list:
    """One trusted call: wait for the commits behind it and for a compare compile still running,
    reload file inputs, run, stamp provenance, commit the files the results name, then stamp
    epochs, the waits, the reload and the commit on every result, and ``container`` (mark_call's
    fields) on the first, in one pass. The committer starts no commit between the wait and the
    end of the evaluation. ``fn_start_epoch`` is taken first, so the router's modal_sched_s is
    Modal's scheduling and delivery alone, and the waits and the reload show in their own stamps;
    a spill after this shows in its own too (``_spill_reply``). The container block goes on the
    first result alone, as the single-use class's does, because a copy per item would push an
    ordinary batch onto the volume; the router copies it onto every other result before anything
    reads them (_gpu_client._share_container_block)."""
    from kernelbox import _receipts
    ms = _ms()
    t0 = time.time()
    waits = ms._wait_for_commits_behind()
    # a compare compile the last call's end started finishes before this call runs, never beside
    # its timed work (_run_returns.arm_compare_kernels)
    compile_wait = ms._wait_for_compare_compile()
    with ms._committer().held():
        reload = ms._maybe_reload_task_store(payloads_json)
        with _receipts.receipt_scope() as record:
            raw_out = _evaluate_unless_stale(evaluate, payloads_json, reload, kind=kind,
                                             max_items=max_items)
    slots = []
    provenance = (ms._TRUSTED_CONTAINER_LABEL, "trusted")
    decoded_views = []
    all_dicts = True
    for i in range(len(raw_out)):
        parsed, was_text, raw = _decode_result_slot(raw_out[i])
        raw_out[i] = None  # release original wire JSON strings incrementally
        if isinstance(parsed, dict):
            _stamp_dict(parsed, provenance=provenance)
            decoded_views.append(parsed)
            slots.append((parsed, was_text, None))
        else:
            all_dicts = False
            print(f"[{provenance[1]}_gpu] non-JSON evaluator result; "
                  "posture provenance left unstamped", file=sys.stderr)
            decoded_views.append(raw)
            slots.append((None, was_text, raw))
    commit = ms._commit_named_volume_files(
        decoded_views, _predecoded=all_dicts and all(wt for _, wt, _ in slots),
        _record=record)
    decoded_views.clear()
    if container is not None:
        container.update(_container_usage.container_usage())
    stamps = {**(waits or {}), **(compile_wait or {}), **(reload or {})}
    epochs = (t0, time.time())
    out = []
    block = container                     # for the first result that can carry it
    for i in range(len(slots)):
        parsed, was_text, raw = slots[i]
        slots[i] = None
        if isinstance(parsed, dict):
            _stamp_dict(parsed, epochs=epochs, commit=commit, container=block,
                        reload=stamps or None)
            block = None
            out.append(json.dumps(parsed) if was_text else parsed)
        else:
            out.append(raw)
    # the compare compile runs between calls, from the first call's end on
    # (_run_returns.arm_compare_kernels); a no-op once started, or where none need compiling
    import torch
    from ._run_returns import start_compare_kernels
    start_compare_kernels(torch)
    return out
