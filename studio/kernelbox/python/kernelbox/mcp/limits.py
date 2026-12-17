"""Per-agent limits: the token-bucket rate limiters (GPU work, storage calls and SASS tool
calls), the request body budget, and the submission tracker ``server_status`` reads back."""
import logging
import math
import threading
import time
from collections import defaultdict

from kernelbox.mcp import auth
from kernelbox.mcp import persist
from kernelbox.mcp import settings

log = logging.getLogger("kbox.mcp")


class _RateLimiter:
    """A per-agent token bucket. The GPU tools, the blob tools and the SASS tools each have one:
    on the GPU budget, a normal upload sweep (one 64 MiB pack group is ~40
    chunks) denied real submissions. Lightweight tools are unlimited.

    With ``persistence`` (a modal.Dict-like) the buckets survive a redeploy,
    which would otherwise hand every agent a fresh burst. Rows hold wall time
    ({"tokens", "last_wall_ts"}); in memory the clock is monotonic."""

    # An older row would have refilled to full anyway (even at rpm=1).
    _RESTORE_MAX_AGE_S = 300.0

    def __init__(self, rpm=30, burst=5, persistence=None,
                 label="_RateLimiter", persister=None,
                 token_mult=auth.TOKEN_RATE_MULT):
        self._rpm = rpm
        self._burst = float(burst)
        self._buckets: dict[str, list[float]] = {}  # agent -> [tokens, last_mono_ts]
        # under _lock: the next prune waits for this many buckets (twice what the last one left)
        self._prune_next = 0
        self._lock = threading.Lock()
        # The mirror keeps one pending row per key, the newest, and one write per key at a time
        # (_flush), so an older row never lands over a newer one and no lock is held over a put.
        self._unwritten: dict[str, "dict | None"] = {}  # under _lock: agent -> newest row (None: delete)
        self._flushing: set[str] = set()                # under _lock: agents with a write queued or running
        self._persistence = persistence
        # The server passes its persister; a limiter made without one (in tests) gets its own.
        self._persister = persister or (persistence is not None and persist._Persister())
        self._label = label
        # A subclients token's requests also draw a token-wide bucket of
        # ``token_mult`` times the rate and burst: a flood guard, in memory only.
        self._token_mult = max(1, int(token_mult))
        self._token_buckets: dict[str, list[float]] = {}
        if persistence is not None:
            self._restore_from_persistence()

    def _restore_from_persistence(self):
        """One poisoned row drops on its own, never the rows after it."""
        now_wall = time.time()
        now_mono = time.monotonic()
        restored = 0
        dropped = 0
        version_mismatch = 0
        for agent_id, raw in persist._persistence_rows(self._persistence, self._label):
            unwrapped = persist._unwrap_persistence_value(raw)
            # Counted apart, so "everyone got a fresh burst" after an upgrade is explained.
            if unwrapped is None and isinstance(raw, dict) \
                    and "_v" in raw:
                version_mismatch += 1
                self._persistence_pop(agent_id)
                continue
            if (not isinstance(unwrapped, dict)
                    or "tokens" not in unwrapped
                    or "last_wall_ts" not in unwrapped):
                self._persistence_pop(agent_id)
                dropped += 1
                continue
            try:
                last_wall = float(unwrapped["last_wall_ts"])
                persisted_tokens = float(unwrapped["tokens"])
                if not (math.isfinite(last_wall) and
                        math.isfinite(persisted_tokens)):
                    raise ValueError("non-finite")
            except (TypeError, ValueError) as exc:
                log.warning(
                    "%s restore: agent=%s has "
                    "non-numeric fields (%s) — dropping",
                    self._label, agent_id, exc)
                self._persistence_pop(agent_id)
                dropped += 1
                continue
            age = now_wall - last_wall
            if age < 0 or age > self._RESTORE_MAX_AGE_S:
                self._persistence_pop(agent_id)
                dropped += 1
                continue
            # The row's age is credited here once, so the bucket's clock starts now.
            tokens = min(
                self._burst,
                persisted_tokens + age * (self._rpm / 60.0))
            self._buckets[agent_id] = [tokens, now_mono]
            restored += 1
        log.info(
            "%s: restored %d bucket(s), dropped %d stale, "
            "%d envelope-version-mismatched",
            self._label, restored, dropped, version_mismatch)

    def _note(self, agent_id: str, row: "dict | None") -> None:
        """Under _lock: the newest row for the mirror (None deletes it), replacing any older one
        not yet written."""
        if self._persistence is not None:
            self._unwritten[agent_id] = row

    def _take(self, key: str) -> bool:
        """Mark the key's write as queued or running, unless it has one or nothing to write."""
        with self._lock:
            if key not in self._unwritten or key in self._flushing:
                return False
            self._flushing.add(key)
            return True

    def _write_soon(self, key: str) -> None:
        """After _lock: start the key's write unless one is queued or running, which takes up the
        newer row when it ends, so each key has one writer at a time."""
        if self._persistence is not None and self._take(key) and not self._persister.submit(
                f"{self._label} persistence({key})", self._flush, key):
            with self._lock:
                self._flushing.discard(key)     # the key's next check starts one again

    def _delete_soon(self, keys: list[str]) -> None:
        """After _lock: a prune's deletes, as one job that marks each key only when it comes to
        it, so a key checked again meanwhile goes out with its own write, not behind the batch.
        A refused delete is forgotten: the row it leaves was full and restores to full anyway."""
        if self._persistence is not None and keys and not self._persister.submit(
                f"{self._label} prune({len(keys)})", self._delete_each, keys):
            with self._lock:
                for key in keys:
                    if key not in self._flushing and self._unwritten.get(key, ()) is None:
                        del self._unwritten[key]

    def _delete_each(self, keys: list[str]) -> None:
        for key in keys:
            if self._take(key) and self._write_once(key) and not self._persister.queue(
                    f"{self._label} persistence({key})", self._flush, key):
                self._write_last(key)       # this job goes on, so its place is not free to give

    def _flush(self, key: str) -> None:
        """A key's write job, on a persister thread (or inline on a worker thread). If a newer row
        came during the put, the key goes to the back of the persister's queue in this job's
        place, so no caller waits on other requests' traffic and no thread is held by one key."""
        if self._write_once(key) and not self._persister.queue(
                f"{self._label} persistence({key})", self._flush, key, handover=True):
            self._write_last(key)

    def _write_last(self, key: str) -> None:
        """Where the persister refuses the key's next job (closed, or at its cap): write its newer
        rows here, at most three times, and leave any later one for the key's next check."""
        for attempt in range(3):
            if not self._write_once(key, last=attempt == 2):
                return

    def _write_once(self, key: str, *, last: bool = False) -> bool:
        """Write the key's newest row -> whether a newer one came meanwhile, in which case the key
        stays marked for the caller to write again (never with ``last``)."""
        with self._lock:
            row = self._unwritten.pop(key)
        written = finished = False
        try:
            written = self._write(key, row)
            finished = True
        finally:        # a cancellation (BaseException) too must not leave the key marked
            with self._lock:
                newer = key in self._unwritten
                if not newer and not written:
                    self._unwritten[key] = row          # the key's next check writes it again
                again = newer and finished and not last
                if not again:
                    self._flushing.discard(key)
        return again

    def _write(self, key: str, row: "dict | None") -> bool:
        if row is None:
            self._persistence_pop(key)
            return True
        try:
            self._persistence.put(key, persist._wrap_persistence_value(row))
            return True
        except Exception as exc:
            log.warning("%s persistence.put(%s) failed: %s: %s",
                        self._label, key, type(exc).__name__, exc)
            return False

    def _persistence_pop(self, agent_id: str):
        persist._persist_pop_best_effort(self._persistence, agent_id, self._label)

    #: Past this many buckets, the full ones are dropped (losslessly: a full
    #: bucket and a missing one behave the same), or sub-client keys pile up. The
    #: next prune waits until the table has doubled again, so a flood of fresh ids
    #: whose buckets are not yet full costs each new key at most two visits, not a
    #: scan of every bucket.
    _PRUNE_AT = 1024

    def _prune(self, now: float) -> list[str]:
        """Under _lock: drop the full buckets from memory -> their keys, whose mirror rows the
        caller deletes after it lets go of the lock."""
        full_after = self._burst / (self._rpm / 60.0) if self._rpm > 0 else None
        if full_after is None:
            return []
        pruned = []
        for key, (tokens, last) in list(self._buckets.items()):
            if now - last >= full_after:
                del self._buckets[key]
                pruned.append(key)
        return pruned

    def _bucket_check(self, agent_id: str, *, token_wide: bool) -> tuple[bool, float]:
        # Tools served on worker threads (app.py off_loop) check at once: refill and debit as one,
        # and the mirror writes after the lock, so the event loop never waits behind them.
        with self._lock:
            allowed, retry_after, tokens, pruned = self._bucket_take(
                agent_id, token_wide=token_wide)
            if token_wide:
                return allowed, retry_after
            for key in pruned:
                self._note(key, None)
            self._note(agent_id, {"tokens": tokens, "last_wall_ts": time.time()})
        self._write_soon(agent_id)
        self._delete_soon(pruned)
        return allowed, retry_after

    def _bucket_take(self, agent_id: str, *, token_wide: bool
                     ) -> tuple[bool, float, float, list[str]]:
        """-> (allowed, retry_after, tokens left, the keys a prune dropped)."""
        now = time.monotonic()
        buckets, rpm, burst = self._bucket_policy(token_wide)
        bucket = buckets.get(agent_id)
        pruned = []
        if bucket is None:
            if not token_wide and len(buckets) >= max(self._PRUNE_AT, self._prune_next):
                pruned = self._prune(now)
                self._prune_next = 2 * len(buckets)
            bucket = buckets[agent_id] = [burst, now]
        self._refill(bucket, rpm, burst, now)
        allowed = bucket[0] >= 1.0
        if allowed:
            bucket[0] -= 1.0
        retry_after = 0.0 if allowed else (1.0 - bucket[0]) / (rpm / 60.0)
        return allowed, retry_after, bucket[0], pruned

    def _bucket_policy(self, token_wide: bool):
        if token_wide:
            return (self._token_buckets, self._rpm * self._token_mult,
                    self._burst * self._token_mult)
        return self._buckets, self._rpm, self._burst

    @staticmethod
    def _refill(bucket, rpm, burst, now, *, credit=0.0):
        # A refund stays inside the burst cap: a rejection never grants an extra token.
        bucket[0] = min(burst, bucket[0]
                        + max(0.0, now - bucket[1]) * (rpm / 60.0) + credit)
        bucket[1] = now

    def _bucket_refund(self, agent_id: str, *, token_wide: bool) -> None:
        """Give one token back. On a limiter with no store, such as the self-host's, where person
        tokens live, a client bucket the refund fills goes, losslessly, so a refused call of a
        fresh id (the token-wide cap's refusal, or the queue's), whose bucket was full before it,
        leaves no bucket behind. With a store the bucket stays and its row is written, as
        before the reported case, so a refund never submits a delete, and a prune drops the bucket later."""
        now = time.monotonic()
        buckets, rpm, burst = self._bucket_policy(token_wide)
        with self._lock:
            bucket = buckets.get(agent_id)
            if bucket is None:
                return
            self._refill(bucket, rpm, burst, now, credit=1.0)
            if token_wide:
                return
            if self._persistence is None:
                if bucket[0] >= burst:
                    del buckets[agent_id]
                return
            self._note(agent_id, {"tokens": bucket[0], "last_wall_ts": time.time()})
        self._write_soon(agent_id)

    def check(self, agent_id: str) -> tuple[bool, float]:
        """-> (allowed, retry_after seconds)."""
        return self._bucket_check(agent_id, token_wide=False)

    def check_token(self, agent_id: str) -> tuple[bool, float]:
        return self._bucket_check(agent_id, token_wide=True)

    def refund(self, agent_id: str) -> None:
        """For a refusal before any GPU work; a timeout or backend error used the GPU and gets none."""
        self._bucket_refund(agent_id, token_wide=False)

    def refund_token(self, agent_id: str) -> None:
        self._bucket_refund(agent_id, token_wide=True)


class _SubmissionTracker:
    """Per-agent submission history ({"history", "gpu_seconds"}), mirrored to
    ``persistence`` so server_status keeps it across a redeploy. Entries older
    than ``retention_s`` drop on restore and on every record."""

    _DEFAULT_RETENTION_S = 24 * 3600
    # An error string cannot bloat a persisted row; the server log has the rest.
    _MAX_ERROR_MSG_LEN = 2048

    def __init__(self, max_per_agent=100, persistence=None,
                 retention_s: "float | None" = None, persister=None,
                 max_agents: "int | None" = None):
        self._max = max_per_agent
        # With a cap, the least recently recorded key goes first (the person tracker, whose
        # keys are sessions that come and go).
        self._max_agents = max_agents
        self._retention_s = (
            self._DEFAULT_RETENTION_S if retention_s is None
            else float(retention_s))
        self._history: dict[str, list[dict]] = defaultdict(list)
        self._gpu_seconds: dict[str, float] = defaultdict(float)
        # ``total`` is the capped window, so it cannot confirm a run landed: this can.
        self._recorded: dict[str, int] = defaultdict(int)
        self._persistence = persistence
        self._persister = persister
        if persistence is not None:
            self._restore_from_persistence()

    def _filter_stale(self, entries: list[dict]) -> tuple[list[dict], float]:
        """-> (kept, the dropped entries' seconds, to take off gpu_seconds)."""
        cutoff = time.time() - self._retention_s
        kept: list[dict] = []
        dropped_duration = 0.0
        for e in entries:
            ts = e.get("ts")
            if isinstance(ts, (int, float)) and ts >= cutoff:
                kept.append(e)
            else:
                try:
                    dropped_duration += float(e.get("duration_s", 0.0))
                except (TypeError, ValueError):
                    pass
        return kept, dropped_duration

    def _restore_from_persistence(self):
        restored = 0
        dropped = 0
        for agent_id, raw in persist._persistence_rows(self._persistence, "_SubmissionTracker"):
            raw = persist._unwrap_persistence_value(raw)
            if not isinstance(raw, dict):
                self._persistence_pop(agent_id)
                continue
            history = raw.get("history")
            if not isinstance(history, list):
                self._persistence_pop(agent_id)
                continue
            kept, dropped_duration = self._filter_stale(history)
            dropped += len(history) - len(kept)
            if len(kept) > self._max:
                kept = kept[-self._max:]
            if not kept:
                self._persistence_pop(agent_id)
                continue
            self._history[agent_id] = kept
            gpu_s = raw.get("gpu_seconds", 0.0)
            try:
                gpu_s = max(0.0, float(gpu_s) - dropped_duration)
            except (TypeError, ValueError):
                gpu_s = 0.0
            self._gpu_seconds[agent_id] = gpu_s
            if len(kept) != len(history):
                self._persist_agent(agent_id)
            restored += len(kept)
        log.info(
            "_SubmissionTracker: restored %d entry(s) across %d agent(s), "
            "dropped %d stale", restored, len(self._history), dropped)

    def _persist_agent(self, agent_id: str):
        if self._persistence is None:
            return
        # Off the request loop: Modal Dict calls block.
        persist._persist_best_effort(
            self._persister, f"_SubmissionTracker persistence.put({agent_id})",
            self._persistence.put,
            agent_id,
            persist._wrap_persistence_value({
                "history": list(self._history[agent_id]),
                "gpu_seconds": float(self._gpu_seconds[agent_id]),
            }),
        )

    def _persistence_pop(self, agent_id: str):
        persist._persist_pop_best_effort(
            self._persistence, agent_id, "_SubmissionTracker")

    def record(self, agent_id, submission_id, task, ok, duration_s, **extra):
        if "error" in extra and isinstance(extra["error"], str):
            err = extra["error"]
            if len(err) > self._MAX_ERROR_MSG_LEN:
                extra["error"] = err[:self._MAX_ERROR_MSG_LEN] + \
                    f"... [truncated; {len(err) - self._MAX_ERROR_MSG_LEN} "\
                    f"chars omitted]"
        entry = {
            "id": submission_id,
            "task": task,
            "ok": ok,
            "duration_s": round(duration_s, 3),
            "ts": time.time(),
        }
        entry.update(extra)
        hist = self._history[agent_id]
        hist.append(entry)
        self._recorded[agent_id] += 1
        # Here too: a container living past retention_s would grow forever.
        kept, dropped_duration = self._filter_stale(hist)
        if len(kept) != len(hist):
            hist[:] = kept
            self._gpu_seconds[agent_id] = max(
                0.0, self._gpu_seconds[agent_id] - dropped_duration)
        if len(hist) > self._max:
            hist[:] = hist[-self._max:]
        self._gpu_seconds[agent_id] += duration_s
        if self._max_agents is not None:
            self._history[agent_id] = self._history.pop(agent_id)     # the newest last
            while len(self._history) > self._max_agents:
                old = next(iter(self._history))
                for d in (self._history, self._gpu_seconds, self._recorded):
                    d.pop(old, None)
        self._persist_agent(agent_id)

    def agent_stats(self, agent_id):
        hist = self._history.get(agent_id, [])
        return {
            "total": len(hist),
            "window_max": self._max,
            "recorded_this_process": self._recorded.get(agent_id, 0),
            "passed": sum(1 for e in hist if e.get("ok")),
            "failed": sum(1 for e in hist if not e.get("ok")),
            "gpu_seconds": round(self._gpu_seconds.get(agent_id, 0), 2),
            "recent": hist[-5:],
            # The clients of one token share recent: later batches pushed other tools out.
            "by_tool": self._by_tool(hist),
        }

    _BY_TOOL_ERROR_CHARS = 300

    @classmethod
    def _by_tool(cls, hist: list[dict]) -> dict:
        out: dict[str, dict] = {}
        for e in hist:
            row = out.setdefault(str(e.get("task")),
                                 {"total": 0, "passed": 0, "failed": 0})
            row["total"] += 1
            row["passed" if e.get("ok") else "failed"] += 1
            last = {k: e[k] for k in ("id", "ok", "ts", "duration_s") if k in e}
            err = e.get("error")
            if isinstance(err, str) and err:
                last["error"] = err[:cls._BY_TOOL_ERROR_CHARS]
            row["last"] = last
        return out

    @property
    def global_stats(self):
        total = sum(len(v) for v in self._history.values())
        passed = sum(1 for v in self._history.values() for e in v if e.get("ok"))
        return {
            "total_submissions": total,
            "total_passed": passed,
            "active_agents": len(self._history),
            "total_gpu_seconds": round(
                sum(self._gpu_seconds.values()), 2),
        }


#: Persons the person tracker keeps at once; the least recently recorded goes first.
PERSON_TRACKER_KEYS = 1024


def record_call(st, agent, submission_id, task, *, ok, duration_s, **extra) -> None:
    """Count one GPU call (nothing before ``st.open()``). A person-tier token's call goes to the
    server's person tracker, in memory only, under its person's sub-client and with nothing but its
    id, tool, outcome and duration: the token's own history would show one person's runs, and their
    errors, to every other person, and an error's text can quote a user's kernel."""
    if auth._is_person():
        if st.person_tracker is not None:
            st.person_tracker.record(auth._client_key(), submission_id, task,
                                     ok=ok, duration_s=duration_s)
        return
    if st.tracker:
        st.tracker.record(agent, submission_id, task, ok=ok, duration_s=duration_s, **extra)


def your_stats(st, agent: str) -> dict:
    """server_status's ``your_stats``: a person-tier request reads its own sub-client's counts."""
    if auth._is_person() and st.person_tracker is not None:
        return st.person_tracker.agent_stats(auth._client_key())
    return st.tracker.agent_stats(agent)


def _retry_after_text(retry_after: float) -> str:
    # Rounded up: a client sleeping a rounded-down wait retried too early and lost the entry.
    return f"{math.ceil(retry_after * 10.0) / 10.0:.1f}"


def _bucket_owner() -> str:
    return "per client" if auth._client_sub_var.get() else "per agent"


_GPU_BATCH_ADVICE = ("A run_cubin_batch call counts once whatever its item "
                     "count, so batch items rather than looping run_cubin.")


#: How many largest request bodies (KBOX_MCP_MAX_REQUEST_MIB each) this server holds at once, all
#: requests together: past it a request is refused busy, so slow uploads cannot fill its memory.
BODIES_AT_ONCE = 4
#: The first bytes of each request's body that the budget does not count, so an ordinary tool call
#: is never refused while large uploads fill the budget.
FREE_BODY_BYTES = 1 << 20
#: The wait, in seconds, a busy refusal of a body asks for (its Retry-After).
BODY_BUSY_RETRY_S = 2


class BodyBytes:
    """The request body bytes this server holds, all requests together: each request's bytes past
    its first ``free`` count from their arrival until the request ends, and a chunk that would pass
    ``budget`` is refused (0: no budget). Used on the event loop only, so it needs no lock."""

    def __init__(self, budget: int, free: int = FREE_BODY_BYTES):
        self.budget = int(budget)
        self.free = int(free)
        self.held = 0

    def hold(self, receive, refuse):
        """-> (``receive`` that counts each body chunk against the budget and raises ``refuse()``
        past it, a function that gives back every byte it counted). Call the second once the
        request has ended."""
        seen = mine = 0

        async def held_receive():
            nonlocal seen, mine
            msg = await receive()
            if msg.get("type") == "http.request":
                seen += len(msg.get("body", b""))
            counted = max(0, seen - self.free) - mine
            if counted and self.budget > 0:
                if self.held + counted > self.budget:
                    raise refuse()
                self.held += counted
                mine += counted
            return msg

        def give_back():
            nonlocal mine
            self.held -= mine
            mine = 0

        return held_receive, give_back


class RateLimitExceeded(RuntimeError):
    """Raised before any GPU work, so a long job (a CompileIQ campaign) may
    sleep ``retry_after`` and resend. Clients match "Rate limit exceeded"."""

    _failure_code = "rate_limit_exceeded"

    def __init__(self, message: str, retry_after: float, per_token_s: float = 0.0):
        super().__init__(message)
        self.retry_after = retry_after
        #: seconds the bucket takes to refill one request (60 / rpm)
        self.per_token_s = per_token_s


def _take(limiter) -> tuple[bool, float, str, bool]:
    """Draw from the client's bucket, then a subclients token's token-wide one.
    -> (allowed, retry_after, the key a denial names, token-wide refused)."""
    key = auth._client_key()
    allowed, retry_after = limiter.check(key)
    if not allowed or not auth._agent_subclients_var.get():
        return allowed, retry_after, key, False
    agent = auth.agent_id_var.get()
    t_ok, t_retry = limiter.check_token(agent)
    if t_ok:
        return True, 0.0, key, False
    limiter.refund(key)  # the request did not run
    return False, t_retry, agent, True


def _refund_rate_limit(st, agent: str | None = None) -> None:
    """Give this request's GPU token back (refused before any GPU work); another
    ``agent`` gets only its own bucket refunded."""
    _refund_bucket(st, st.rate_limiter, agent)


def _refund_sass_rate_limit(st) -> None:
    """Give this request's SASS token back (_check_sass_rate_limit), refused before any work."""
    _refund_bucket(st, st.sass_rate_limiter)


def _refund_bucket(st, limiter, agent: str | None = None) -> None:
    if limiter is None:
        return
    if agent is not None and agent != auth.agent_id_var.get():
        limiter.refund(agent)               # its own request decided whether it is kept
        return
    if st.settings.human_rate_limit_exempt and auth._effective_actor_class() == "human":
        # No token was taken: a refund would be a free one for this client's background work.
        return
    limiter.refund(auth._client_key())
    if auth._agent_subclients_var.get():
        limiter.refund_token(auth.agent_id_var.get())


def _refund_token_rate_limit(st) -> None:
    """Give back only the token-wide charge of this request (the token's bucket, :func:`_take`), for a
    refusal that no one client of the token caused alone: the GPU line for all people being full
    (sched._admit_gpu). The client's own bucket keeps its charge."""
    if st.rate_limiter is None or not auth._agent_subclients_var.get():
        return
    if st.settings.human_rate_limit_exempt and auth._effective_actor_class() == "human":
        return                              # no token was taken
    st.rate_limiter.refund_token(auth.agent_id_var.get())


_SASS_BUCKET_NOTE = ("The SASS tools draw a bucket of their own, at the GPU bucket's rate and "
                     "burst, so they never spend your GPU runs.")


def _check_rate_limit(st):
    """Draw this request's token from the GPU bucket, which every GPU call and compile draws."""
    _check_bucket(st, st.rate_limiter, "rate_limit", "GPU requests", _GPU_BATCH_ADVICE)


def _check_sass_rate_limit(st):
    """Draw a SASS tool call's token (tools/sass.py) from the SASS bucket (st.sass_rate_limiter):
    the GPU bucket's rate and burst and its keys, but a bucket of its own, so a burst of SASS calls
    never spends the caller's GPU runs, as blob calls never do (_check_storage_rate_limit)."""
    _check_bucket(st, st.sass_rate_limiter, "sass_rate_limit", "SASS tool calls",
                  _SASS_BUCKET_NOTE)


def _check_bucket(st, limiter, label: str, what: str, advice: str) -> None:
    """Draw one token from ``limiter``, a bucket at the GPU bucket's rate and burst, or raise
    RateLimitExceeded in words that name ``what`` it counts and end with ``advice``."""
    if limiter is None:
        return
    # Opt-in: the priority scheduler already keeps humans fair.
    if st.settings.human_rate_limit_exempt and auth._effective_actor_class() == "human":
        return
    allowed, retry_after, who, token_wide = _take(limiter)
    if not allowed:
        log.warning(
            "%s: denied agent=%s%s retry_after=%.1fs",
            label, who, " (token-wide)" if token_wide else "", retry_after)
        rpm = st.server_config.get('rate_limit_rpm', 30)
        burst = st.server_config.get('rate_limit_burst')
        burst_text = f", burst {burst}" if burst is not None else ""
        per_token_s = 60.0 / max(float(getattr(limiter, "_rpm", 30) or 30), 1e-9)
        if token_wide:
            mult = getattr(limiter, "_token_mult", auth.TOKEN_RATE_MULT)
            raise RateLimitExceeded(
                f"Token-wide rate limit exceeded for agent '{who}' (all of "
                f"its sub-clients together). "
                f"Retry after {_retry_after_text(retry_after)}s. "
                f"Limit: {rpm * mult} {what}/min per "
                f"token, {rpm} per client. {advice}",
                retry_after, per_token_s / mult)
        raise RateLimitExceeded(
            f"Rate limit exceeded for agent '{who}'. "
            f"Retry after {_retry_after_text(retry_after)}s. "
            f"Limit: {rpm} {what}/min {_bucket_owner()}{burst_text}. "
            f"{advice}",
            retry_after, per_token_s)


def _check_storage_rate_limit(st):
    if st.storage_rate_limiter is None:
        return
    if st.settings.human_rate_limit_exempt and auth._effective_actor_class() == "human":
        return
    allowed, retry_after, agent, token_wide = _take(st.storage_rate_limiter)
    if not allowed:
        log.warning(
            "storage_rate_limit: denied agent=%s%s retry_after=%.1fs",
            agent, " (token-wide)" if token_wide else "", retry_after)
        rpm = st.server_config.get('storage_rate_limit_rpm',
                                   settings.DEFAULT_STORAGE_RPM)
        burst = st.server_config.get('storage_rate_limit_burst')
        if token_wide:
            mult = getattr(st.storage_rate_limiter, "_token_mult",
                           auth.TOKEN_RATE_MULT)
            limit = (f"{rpm * mult} storage requests/min per token, "
                     f"{rpm} per client")
        else:
            limit = (f"{rpm} storage requests/min {_bucket_owner()}"
                     f"{f', burst {burst}' if burst is not None else ''}")
        raise RuntimeError(
            f"Storage rate limit exceeded for agent '{agent}'"
            f"{' (token-wide, all of its sub-clients together)' if token_wide else ''}. "
            f"Retry after {_retry_after_text(retry_after)}s. "
            f"Limit: {limit}, separate from "
            f"the GPU budget. A stage_blob upload counts once (its first "
            f"chunk), a promote_blob or share_blob call once; every fetch_blob call "
            f"counts, so leave its max_bytes at the default (the largest "
            f"chunk).")
