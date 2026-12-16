"""The daily GPU spend cap (KBOX_GPU_USD_PER_DAY), on any server where it is set.

Each GPU dispatch reserves its worst case before it starts: its deadline plus the idle tail its
container may bill after it, times the GPU type's catalog price (``kerneltools.gpu_catalog``,
price_per_hour_usd). When it ends, the day takes what it used and the rest goes back, so
dispatches admitted together cannot pass the cap (``UsdBudget``). Past the cap a GPU call is refused with code ``budget`` until
00:00 UTC. On Modal the day's count lives in the Dict ``kbox-gpu-spend``: one key per UTC date and
router, holding numbers and nothing else, except that with a share per token
(KBOX_GPU_USD_PER_AGENT_DAY) each router's key also holds what each token spent, under an
unkeyed digest of the token's name (``_share_key``), and a token past its share is refused with
code ``budget`` too.

What it counts is Modal's GPU at the catalog's prices, not the router's CPU or memory, and
nothing on a local GPU, which no one bills per call:

- a dispatch's wall time from its admission to its end, which includes its container's start;
- the idle tail after it: the pool's window in force when the dispatch ends plus Modal's stop lag
  (``_gpu_warm.STOP_LAG_S``, measured on TrustedGpu), or the stop lag alone on a single-use
  container;
- a warm pool runs one container, so a dispatch that starts inside the tail already counted for its
  pool pays only past it, unless another dispatch of that pool ran beside it (then each counts its
  own run and tail in full, which can only count too much).

The window in force is a keep-warm window when one is set under the cap (gpu_warm set or reset, a
run's keep_warm_s, the page's ``/page/v1/gpu`` keep_warm and stop), because the idle time it keeps
a container up is billed GPU time. So a person may keep a GPU warm under a cap, and the cap counts
it: every such change goes through ``charged_window``, which counts a longer window at once for the
pool's idle containers, and each dispatch counts the window in force when it ends as its tail.

The page controls are one record of the spend Dict, CONTROLS_KEY: the limit in force and each
trusted pool's window, stamped with when it was set. Every read of the day's count lists the Dict
anyway, so a router sees a change at most about FRESH_S (2 s) after it was made, with no read of
its own, and a window set before the GPU app's last deploy is dropped, because that deploy put the
pool back on the deploy's window (``modal_sandbox.gpu_app_ready_at``). Writes of the record and the
reads that take it are serialised in this router, so a slow write never undoes a newer one.

The limit in force starts as KBOX_GPU_USD_PER_DAY and a page may change it (``set_limit``), from
just above 0 up to the ceiling, KBOX_GPU_USD_CEILING, or the installed limit itself when the
ceiling is unset (an install from before it), so a key that outlives a compromised page can never
raise what the GPU may cost past what the install allowed. A limit counts only under the installed
limit and ceiling it was set under, so an install with others starts from its own limit again.

A trusted gpu_warm boot sends its input outside the GPU queue, so ``charged_boot`` counts it as a
tail from now."""
from __future__ import annotations

import asyncio
import hashlib
import logging
import math
import re
import secrets
import threading
import time

from kernelbox.mcp.gpu_queue import GPURefusal, RETRY_AFTER_S

log = logging.getLogger("kbox.mcp")

#: The code a client branches on.
CODE = "budget"
#: The Modal Dict of the day's spend, keyed by UTC date and router: numbers only.
SPEND_DICT = "kbox-gpu-spend"
#: The key of SPEND_DICT that holds the page controls (the limit and the windows), beside the day
#: keys UsdBudget reads.
CONTROLS_KEY = "controls"
#: The code of a refusal that clears by itself, and the retry it suggests when what it waits for
#: ends in seconds.
BUSY_CODE = "busy"
BUSY_RETRY_S = 5


class LimitRefused(ValueError):
    """A new limit this KernelBox does not take (``set_limit``), with its code."""

    def __init__(self, code: str, error: str, hint: str = ""):
        self.code, self.error, self.hint = code, error, hint
        super().__init__(f"{code}: {error}")


class Busy(GPURefusal):
    """A refusal before any GPU work because the day's count cannot be trusted or other runs hold
    the rest of it. The text leads with the code, then says what is full in a few words and when to
    retry."""

    def __init__(self, error: str, hint: str, retry_after_s: float = BUSY_RETRY_S):
        self.code, self.error, self.hint = BUSY_CODE, error, hint
        super().__init__(f"{BUSY_CODE}: {error}. {hint}", retry_after_s=retry_after_s)


class CapReached(Busy):
    """The spend cap's refusal, before any GPU work. A ``Busy``, so every path that gives back a
    refused call's rate-limit token does so here too; its code is ``budget``."""

    def __init__(self, error: str, hint: str, retry_after_s: float):
        self.code, self.error, self.hint = CODE, error, hint
        GPURefusal.__init__(self, f"{CODE}: {error}. {hint}", retry_after_s=retry_after_s)


#: A key of the spend Dict: a UTC date, alone (the count before per-router keys) or with a router.
_DAY_KEY = re.compile(r"\d{4}-\d{2}-\d{2}(/|$)")


def _seconds(value) -> float:
    """A stored number, or 0 for anything else: a damaged key counts as nothing spent."""
    try:
        x = float(value)
    except (TypeError, ValueError):
        return 0.0
    return x if math.isfinite(x) and x > 0 else 0.0


class UsdBudget:
    """GPU spend in USD per UTC day, for every router of the deployment, and the page controls:
    ``limit_s`` is the limit in force, and ``windows`` each trusted pool's window set under the cap,
    by GPU type in upper case, as (seconds, when it was set in wall time). ``ceiling`` is the
    installed maximum a page may set. A dispatch reserves its worst case before it
    starts; the day's count takes what it used when it ends.

    ``attach`` keeps the count in a store (Modal's ``kbox-gpu-spend`` Dict, a local server's state
    dir). Modal's Dict has no atomic increment or compare-and-set, only get, put and put-if-absent, so each router writes
    its own key, ``<day>/<router>``, with what it has used and what it holds in reservations, and
    the day's count is the sum of the day's keys: a restarted or overlapping router never
    overwrites another's spend, and a router that stops leaves its reservations counted (once its
    key is STALE_S old, as used). Before it admits a GPU call, a router reads the other routers'
    keys when its copy is more than FRESH_S old (``fresh``), so routers that overlap pass the
    day's limit by at most what the others admitted since. The count fails closed: no GPU call
    is admitted while the other routers' keys cannot be read for GRACE_S, or this router's own
    spend has gone unwritten for GRACE_S; a failed or dropped write is tried again."""

    #: A router whose key has not changed for this long has stopped: its held seconds are used.
    STALE_S = 3600.0
    #: An admission reads the other routers' keys again when its copy is older than this.
    FRESH_S = 2.0
    #: How long the count may go unread, or this router's spend unwritten, before admissions stop.
    GRACE_S = 10.0
    #: How often a failed read or write is tried again (by an admission that comes by).
    READ_RETRY_S = 5.0
    #: Keys of the store that hold no day's count, which every read hands to ``_side``.
    SIDE_KEYS = frozenset((CONTROLS_KEY,))

    def __init__(self, usd_per_day: float, *, ceiling: float, wall=time.time,
                 per_agent: "float | None" = None):
        self.limit_s = float(usd_per_day)
        self.installed, self.ceiling = float(usd_per_day), float(ceiling)
        self.windows: dict = {}
        # Each token's share of the day in USD (KBOX_GPU_USD_PER_AGENT_DAY), or None for none.
        # This router's spend per token as {token: [used, held]}, and the other routers' as
        # {token: used plus held}, read with their totals.
        self.per_agent = None if per_agent is None else float(per_agent)
        self._agents: dict = {}
        self._others_agents: dict = {}
        # Held across a write of the record and across a read that takes it, so neither a slow
        # write nor a read from before a write can put back what a newer write replaced.
        self._controls = threading.Lock()
        self._wall = wall
        self._lock = threading.Lock()
        self._write_lock = threading.Lock()
        self._day = self._today()
        self._router = secrets.token_hex(6)
        self._used = 0.0                    # this router's, today, in USD
        self.reserved_s = 0.0               # this router's reservations
        self._others_used = self._others_held = 0.0
        self._known = True
        self._read_at = -math.inf           # when the other routers' keys were last read
        self._reading: "asyncio.Future | None" = None
        self._next_read = self._next_write = -math.inf
        # Changes made, and the last one written; when the oldest unwritten one was made.
        self._version = self._saved = 0
        self._unsaved_since: "float | None" = None
        self._retry: "threading.Timer | None" = None
        self._flush_queued = False
        self._past: list = []                # earlier days' keys, seen by the last read
        self._store = None
        self._persister = None

    @property
    def used_s(self) -> float:
        """Today's spend, by this router and the others (their reservations count once their
        router has stopped)."""
        return self._used + self._others_used

    @used_s.setter
    def used_s(self, value: float) -> None:
        self._used = float(value) - self._others_used

    def _today(self) -> str:
        return time.strftime("%Y-%m-%d", time.gmtime(self._wall()))

    def _to_midnight_s(self) -> float:
        return 86400.0 - (self._wall() % 86400.0)

    def _key(self, day: str) -> str:
        return f"{day}/{self._router}"

    def attach(self, store, persister=None) -> None:
        """Read today's count from ``store`` (dict-like: items, put) and write every change
        there. A failed read leaves the count unknown, which admits nothing until a later read
        works."""
        with self._lock:
            self._store, self._persister = store, persister
            self._day = self._today()
        try:
            self._take(self._day, self._read(self._day))
        except Exception as exc:                  # noqa: BLE001 — fail closed, say so
            with self._lock:
                self._known = False
                self._next_read = self._wall() + self.READ_RETRY_S
            log.warning("spend: cannot read the day's GPU spend from %s: %s; no GPU call runs "
                        "until it can", SPEND_DICT, type(exc).__name__)

    def _read(self, day: str) -> "tuple[float, float, dict]":
        """The other routers' (used, held, {token: used plus held}) spend of ``day`` in the store.
        Raises when the store cannot be read."""
        with self._controls:
            return self._read_locked(day)

    def _read_locked(self, day: str) -> "tuple[float, float, dict]":
        used = held = 0.0
        agents: dict = {}
        now, mine, past = self._wall(), self._key(day), []
        for key, value in list(self._store.items()):
            if key in self.SIDE_KEYS:
                self._side(key, value)
                continue
            if isinstance(key, str) and _DAY_KEY.match(key) and key[:10] < day:
                past.append(key)                # an earlier day's: the next write drops it
                continue
            if not isinstance(key, str) or key == mine or not (
                    key == day or key.startswith(day + "/")):
                continue
            if isinstance(value, dict):
                u, h = _seconds(value.get("used")), _seconds(value.get("held"))
                stale = now - _seconds(value.get("at")) >= self.STALE_S
                used, held = used + u + (h if stale else 0.0), held + (0.0 if stale else h)
                agents_of = value.get("agents")
                for agent, pair in (agents_of.items() if isinstance(agents_of, dict) else ()):
                    if isinstance(pair, (list, tuple)) and len(pair) == 2:
                        agents[agent] = agents.get(agent, 0.0) + _seconds(pair[0]) + _seconds(pair[1])
            else:                               # one number: the count before per-router keys
                used += _seconds(value)
        self._past = past
        return used, held, agents

    def _side(self, key: str, rec) -> None:
        """Take the page controls as the record holds them. Its limit counts only when it was set
        under this install's limit and ceiling, and a window only when it was set after the GPU
        app's last deploy."""
        if not isinstance(rec, dict):
            return
        usd, windows = rec.get("usd_per_day"), rec.get("windows")
        if rec.get("installed") != self.installed or rec.get("ceiling") != self.ceiling \
                or not _finite(usd) or usd <= 0:
            usd = self.installed
        windows = {str(k): (float(v[0]), float(v[1])) for k, v in windows.items()
                   if isinstance(v, (list, tuple)) and len(v) == 2 and all(map(_finite, v))} \
            if isinstance(windows, dict) else {}
        if windows:
            from kernelbox import modal_sandbox
            ready = modal_sandbox.gpu_app_ready_at()
            windows = {k: v for k, v in windows.items() if ready is None or v[1] >= ready}
        with self._lock:
            self.limit_s, self.windows = min(float(usd), self.ceiling), windows

    def _take(self, day: str, others: "tuple[float, float, dict]") -> None:
        with self._lock:
            if day == self._day:
                self._others_used, self._others_held, self._others_agents = others
                self._known = True
                self._read_at = self._wall()

    async def fresh(self) -> None:
        """Before an admission: read the other routers' keys, off the event loop, when this
        router's copy is more than FRESH_S old (one read at a time; the calls share it). A failed
        read leaves the copy as it was, and says so."""
        if self._store is None or self._wall() - self._read_at <= self.FRESH_S:
            return
        if self._reading is None or self._reading.done():
            self._reading = asyncio.ensure_future(asyncio.to_thread(self._refresh))
        try:
            await asyncio.shield(self._reading)
        except Exception as exc:                  # noqa: BLE001 — the copy stays; say so
            log.warning("spend: cannot read the day's GPU spend from %s: %s", SPEND_DICT,
                        type(exc).__name__)

    def _refresh(self) -> None:
        day = self._day
        self._take(day, self._read(day))

    def _ensure_known(self) -> None:
        """Try again, off the event loop when there is one, a read of the other routers' keys
        that failed or is old, and a write of this router's spend that failed or was dropped."""
        if self._store is None:
            return
        with self._lock:
            now = self._wall()
            read = (not self._known or now - self._read_at > self.FRESH_S) \
                and now >= self._next_read
            if read:
                self._next_read = now + self.READ_RETRY_S
            write = self._unsaved_since is not None and not self._flush_queued \
                and now >= self._next_write
            if write:
                self._flush_queued = True
                self._next_write = now + self.READ_RETRY_S
        if write:
            self._submit_write()
        if read:
            from kernelbox.mcp import persist
            persist._persist_best_effort(self._persister, f"{SPEND_DICT} read", self._refresh)

    def _closed(self, *, reserving: bool = False) -> "Busy | None":
        """Caller holds ``_lock``. Busy while the count cannot be trusted: never read, read too
        long ago (checked when reserving, which ``fresh`` precedes), or this router's spend
        unwritten for longer than GRACE_S."""
        now = self._wall()
        if self._store is None:
            return None
        if not self._known or (reserving and now - self._read_at > self.GRACE_S):
            return self._unknown()
        if self._unsaved_since is not None and now - self._unsaved_since > self.GRACE_S:
            return Busy("The server cannot record today's GPU time",
                        f"no GPU call runs until it can; retry in {RETRY_AFTER_S} s",
                        retry_after_s=RETRY_AFTER_S)
        return None

    def _unknown(self) -> Busy:
        return Busy("The server cannot read today's GPU time",
                    f"no GPU call runs until it can count it; retry in {RETRY_AFTER_S} s",
                    retry_after_s=RETRY_AFTER_S)

    def _roll(self) -> bool:
        """Caller holds ``_lock``. Start a new UTC day from its own count and say whether it rolled."""
        day = self._today()
        if day == self._day:
            return False
        self._day, self._used = day, 0.0
        self._others_used = self._others_held = 0.0
        # A run reserved before midnight still holds its reservation, in reserved_s and in its
        # token's share alike, until it settles into the new day.
        self._agents = {agent: [0.0, held] for agent, (_used, held) in self._agents.items() if held}
        self._others_agents = {}
        return True

    def used_up(self) -> "Busy | None":
        self._ensure_known()
        with self._lock:
            rolled = self._roll()
            out = self._closed() or (self._used_up() if self.used_s >= self.limit_s else None)
        if rolled:
            self._changed(read=True)
        return out

    def reserve(self, seconds: float, agent: "str | None" = None) -> float:
        """Reserve ``seconds`` of today's GPU time, or raise Busy (CapReached past the day's limit
        or ``agent``'s share of it). -> the seconds reserved."""
        seconds = max(0.0, float(seconds))
        self._ensure_known()
        with self._lock:
            rolled = self._roll()
            used = self.used_s
            closed = self._closed(reserving=True)
            if closed is not None:
                raise closed
            if used >= self.limit_s:
                raise self._used_up()
            if used + seconds > self.limit_s:
                raise self._over_left(used, seconds)
            share = agent is not None and self.per_agent is not None
            if share:
                spent = sum(self._agents.get(agent, (0.0, 0.0))) + self._others_agents.get(agent, 0.0)
                if spent + seconds > self.per_agent:
                    raise self._over_share(spent, seconds)
            if used + self.reserved_s + self._others_held + seconds > self.limit_s:
                raise Busy("The server is busy",
                           "other runs hold the rest of today's GPU time until they end; retry "
                           f"in {RETRY_AFTER_S} s", retry_after_s=RETRY_AFTER_S)
            self.reserved_s += seconds
            if share:
                self._agents.setdefault(agent, [0.0, 0.0])[1] += seconds
        self._changed(read=rolled)
        return seconds

    def _changed(self, read: bool = False) -> None:
        """Write this router's count, then read the others', off the event loop: one write at
        a time, of the count as it is then."""
        if self._store is None:
            return
        with self._lock:
            self._version += 1
            if self._unsaved_since is None:
                self._unsaved_since = self._wall()
            if self._flush_queued and not read:
                return
            self._flush_queued = True
        self._submit_write()

    def _submit_write(self) -> None:
        if self._persister is None:
            self._write()
        elif not self._persister.submit(f"{SPEND_DICT} put", self._write):
            with self._lock:                        # dropped: tried again
                self._flush_queued = False
            self._retry_later()

    def _write(self) -> None:
        try:
            self._flush()
        except Exception as exc:                    # noqa: BLE001 — tried again; say so
            log.warning("spend: %s put failed: %s", SPEND_DICT, type(exc).__name__)
            self._retry_later()

    def _retry_later(self) -> None:
        """Write again in READ_RETRY_S, even if nothing changes meanwhile (a change or an
        admission may try sooner), so an idle router's spend still lands."""
        with self._lock:
            if self._retry is not None:
                return
            self._retry = threading.Timer(self.READ_RETRY_S, self._retry_now)
            self._retry.daemon = True
            self._retry.start()

    def _retry_now(self) -> None:
        with self._lock:
            self._retry = None
            if self._unsaved_since is None or self._flush_queued:
                return
            self._flush_queued = True
        self._submit_write()

    def _flush(self) -> None:
        # A slow write never lands after a newer one: each writes the count as it is then.
        with self._write_lock:
            with self._lock:
                self._flush_queued = False
                day, version = self._day, self._version
                mine = {"used": round(self._used, 3), "held": round(self.reserved_s, 3),
                        "at": round(self._wall(), 3)}
                if self._agents:
                    mine["agents"] = {a: [round(u, 3), round(h, 3)] for a, (u, h) in self._agents.items()}
            self._store.put(self._key(day), mine)
            with self._lock:
                self._saved = max(self._saved, version)
                if self._saved >= self._version:
                    self._unsaved_since = None
            self._take(day, self._read(day))
            for key in self._past:
                self._store.pop(key, None)
            self._past = []

    def window_s(self, gpu_type) -> float:
        """The trusted pool's window in force: the one set under the cap, else the deploy's."""
        held = self.windows.get(str(gpu_type).upper())
        return _trusted_window_s() if held is None else held[0]

    def put_controls(self, *, usd_per_day=None, window=None) -> None:
        """Change the limit in force (``usd_per_day``) or one pool's window (``window``, a pair of
        the GPU type and its seconds, or None for the deploy's), in the store first so every
        router takes it. Raises when the store cannot keep it, and then nothing changed."""
        with self._controls:
            usd = self.limit_s if usd_per_day is None else float(usd_per_day)
            windows = dict(self.windows)
            if window is not None:
                gpu, seconds = str(window[0]).upper(), window[1]
                if seconds is None:
                    windows.pop(gpu, None)
                else:
                    windows[gpu] = (float(seconds), float(self._wall()))
            if usd == self.limit_s and windows == self.windows:
                return
            if self._store is not None:
                self._store.put(CONTROLS_KEY, {
                    "installed": self.installed, "ceiling": self.ceiling, "usd_per_day": usd,
                    "windows": {k: list(v) for k, v in windows.items()}})
            with self._lock:
                self.limit_s, self.windows = usd, windows

    def adopt_own(self) -> None:
        """Go on from what this router's own key in the store holds today (``attach``)."""
        try:
            rec = self._store.get(self._key(self._day), None)
        except Exception as exc:                    # noqa: BLE001 — the others' read decides
            log.warning("spend: reading this server's own spend failed: %s", type(exc).__name__)
            return
        if isinstance(rec, dict):
            agents = rec.get("agents")
            with self._lock:
                self._used = max(self._used, _seconds(rec.get("used")))
                # that process's reservations ended with it: only what each token used goes on
                for agent, pair in (agents.items() if isinstance(agents, dict) else ()):
                    if isinstance(pair, (list, tuple)) and len(pair) == 2:
                        mine = self._agents.setdefault(agent, [0.0, 0.0])
                        mine[0] = max(mine[0], _seconds(pair[0]))

    def settle(self, reserved: float, used: float, agent: "str | None" = None) -> None:
        """A reservation ends: the day takes all of ``used``, past the reservation too (a run that
        overran its deadline was billed for it), so the next admission sees the true total; so
        does ``agent``'s share when it reserved one."""
        with self._lock:
            rolled = self._roll()
            self.reserved_s = max(0.0, self.reserved_s - reserved)
            self._used += max(0.0, float(used))
            mine = self._agents.get(agent) if agent is not None else None
            if mine is not None:
                mine[0] += max(0.0, float(used))
                mine[1] = max(0.0, mine[1] - reserved)
        self._changed(read=rolled)

    def _used_up(self) -> CapReached:
        left = self._to_midnight_s()
        return CapReached(f"Today's GPU spend limit ({self.limit_s:g} USD) is reached",
                          f"It resets at 00:00 UTC, in {_until(left)}", retry_after_s=left)

    def _over_left(self, used: float, usd: float) -> CapReached:
        left = self._to_midnight_s()
        return CapReached(
            f"This run may cost more than is left of today's GPU spend limit ({self.limit_s:g} USD)",
            f"{max(0.0, self.limit_s - used):.2f} USD is left, and it may cost up to {usd:.2f} USD "
            f"(its deadline and the GPU's idle tail at the catalog price). A call with a shorter "
            f"timeout may fit now; the limit resets at 00:00 UTC, in {_until(left)}",
            retry_after_s=left)

    def _over_share(self, spent: float, usd: float) -> CapReached:
        left = self._to_midnight_s()
        return CapReached(
            f"This run may pass this agent's share of today's GPU spend ({self.per_agent:g} USD)",
            f"{max(0.0, self.per_agent - spent):.2f} USD of it is left, and the run may cost up to "
            f"{usd:.2f} USD. A call with a shorter timeout may fit now; the share resets at 00:00 "
            f"UTC, in {_until(left)}", retry_after_s=left)


def _until(seconds: float) -> str:
    minutes = math.ceil(max(0.0, seconds) / 60.0)
    return f"{minutes // 60} h {minutes % 60} min" if minutes >= 60 else f"{minutes} min"


def _finite(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


class Tails:
    """Per warm pool: until when its container's idle tail has been counted, and the dispatches
    running on it now (monotonic clock)."""

    def __init__(self, clock=time.monotonic):
        self._clock = clock
        self._lock = threading.Lock()
        self._pools: dict = {}

    def begin(self, key) -> dict:
        with self._lock:
            rec = self._pools.setdefault(key, {"to": -math.inf, "running": []})
            run = {"key": key, "t0": self._clock(), "beside": bool(rec["running"])}
            for other in rec["running"]:
                other["beside"] = True
            rec["running"].append(run)
            return run

    def end(self, run: dict, tail_s: float, *, shared: bool) -> float:
        """The seconds to charge for ``run``, which just ended (module docstring)."""
        with self._lock:
            now = self._clock()
            rec = self._pools[run["key"]]
            rec["running"].remove(run)
            to = now + tail_s
            if shared and not run["beside"]:
                charged = max(0.0, to - max(run["t0"], rec["to"]))
            else:
                charged = (now - run["t0"]) + tail_s
            rec["to"] = max(rec["to"], to)
            for key in [k for k, r in self._pools.items() if not r["running"] and r["to"] < now]:
                del self._pools[key]
            return charged


class Spend:
    """The cap's state, one per server (``ServerState.spend``): the day's count and page controls,
    the pools' counted tails, and one lock per trusted pool that its window changes take."""

    def __init__(self, usd_per_day: float, *, ceiling: float, wall=time.time,
                 clock=time.monotonic, per_agent: "float | None" = None):
        self.budget = UsdBudget(usd_per_day, ceiling=ceiling, wall=wall, per_agent=per_agent)
        self.tails = Tails(clock)
        self._lock = threading.Lock()
        self._window_locks: dict = {}

    def window_lock(self, gpu_type) -> asyncio.Lock:
        with self._lock:
            return self._window_locks.setdefault(str(gpu_type).upper(), asyncio.Lock())


def ceiling_of(s) -> "float | None":
    """The highest limit a page may set (KBOX_GPU_USD_CEILING), or with none (an install from
    before it) the installed KBOX_GPU_USD_PER_DAY, so that limit can be lowered but never raised.
    None when no cap is set."""
    if s.gpu_usd_per_day is None:
        return None
    return s.gpu_usd_per_day if s.gpu_usd_ceiling is None else s.gpu_usd_ceiling


def of(st) -> "Spend | None":
    """This server's cap, or None when KBOX_GPU_USD_PER_DAY is unset."""
    cap = st.settings.gpu_usd_per_day
    if cap is None:
        return None
    if st.spend is None:
        st.spend = Spend(cap, ceiling=ceiling_of(st.settings),
                         per_agent=st.settings.gpu_usd_per_agent_day)
    return st.spend


def attach(st, store, persister=None, *, router_id: "str | None" = None) -> None:
    """Keep the day's count in ``store`` (Modal's ``kbox-gpu-spend`` Dict, a local server's state
    dir); without it the count lives in this process. A ``router_id`` that stays the same across
    restarts (a local server's) makes what an earlier process of it counted its own: it goes on
    from that process's spend, and that process's reservations, which ended with it, hold
    nothing."""
    sp = of(st)
    if sp is None:
        return
    if router_id is not None:
        sp.budget._router = router_id
    sp.budget.attach(store, persister)
    if router_id is not None:
        sp.budget.adopt_own()


def _price(gpu_type: str) -> float:
    from kerneltools.gpu_catalog import gpu_price_per_hour
    price = gpu_price_per_hour(gpu_type)
    if price is None:
        raise CapReached(f"The GPU catalog has no price for {gpu_type}, so the spend cap cannot "
                         "count it", "Choose a GPU type that gpu_catalog prices",
                         retry_after_s=BUSY_RETRY_S)
    return float(price)


def _trusted_window_s() -> float:
    """The deploy's trusted window (KBOX_TRUSTED_GPU_IDLE_S), which modal_sandbox reads; a server
    without Modal has no billed pool, and counts the default."""
    try:
        from kernelbox import modal_sandbox
    except ImportError:
        return 5.0
    return float(modal_sandbox.TRUSTED_GPU_SCALEDOWN)


def _pool(posture, gpu_type: str) -> "tuple[tuple, bool]":
    """(pool key, whether one container serves its dispatches)."""
    if posture == "trusted":
        return ("trusted", gpu_type), True
    return ("untrusted", gpu_type), False


def _tail_s(sp: Spend, key: tuple) -> float:
    """A pool's idle tail in seconds: its window in force plus Modal's stop lag, or the stop lag
    alone on a single-use container."""
    from kernelbox._gpu_warm import STOP_LAG_S
    if key[0] == "trusted":
        return sp.budget.window_s(key[1]) + STOP_LAG_S
    return STOP_LAG_S


def _share_key() -> "str | None":
    """The key of this request's token in the share per token, or None for an admin's token, which
    has no share: a digest of the token's name, so the spend Dict holds no name as written. The
    digest has no key, so whoever may list the Dict can test a name they guess against it."""
    from kernelbox.mcp import auth
    if auth._is_admin():
        return None
    return hashlib.sha256(auth.agent_id_var.get().encode("utf-8")).hexdigest()[:16]


def _gpu_type(gpu_type) -> str:
    from kernelbox.backends import get_config
    return gpu_type or get_config().modal_gpu_type


class Charge:
    """One GPU dispatch's claim on the cap. sched.py drives it: the cap is looked at before the call
    waits in line, the worst case is reserved at ``start``, and ``release`` settles once."""

    def __init__(self, sp: Spend, gpu_type: str, posture):
        self.sp = sp
        # the token whose share this dispatch counts against, when there is a share per token
        self.agent = None if sp.budget.per_agent is None else _share_key()
        self.gpu_type = gpu_type
        try:
            self.price, self._unpriced = _price(gpu_type), None
        except CapReached as exc:
            # Raised where the caller gives back a refused call's rate-limit token.
            self.price, self._unpriced = 0.0, exc
        self.key, self.shared = _pool(posture, gpu_type)
        self.tail_s = _tail_s(sp, self.key)
        self._reserved = 0.0
        self._run: "dict | None" = None
        self._released = False

    def enter(self) -> None:
        refused = self._unpriced or self.sp.budget.used_up()   # no wait for a refused call
        if refused is not None:
            raise refused

    async def fresh(self) -> None:
        await self.sp.budget.fresh()

    def start(self, deadline_s: float) -> None:
        """Reserve the worst case, deadline plus tail, in USD."""
        if self._unpriced is not None:
            raise self._unpriced
        self.tail_s = _tail_s(self.sp, self.key)
        usd = (max(0.0, float(deadline_s)) + self.tail_s) * self.price / 3600.0
        self._reserved = self.sp.budget.reserve(usd, agent=self.agent)
        self._run = self.sp.tails.begin(self.key)

    def release(self, *, ran: bool = True) -> None:
        """The dispatch has ended: the day takes its run and tail (``ran``), or nothing. The tail
        is the pool's window in force now, which a keep-warm set during the run may have changed."""
        if self._released:
            return
        self._released = True
        if self._run is not None:
            tail = _tail_s(self.sp, self.key) if ran else 0.0
            seconds = self.sp.tails.end(self._run, tail, shared=self.shared)
            self.sp.budget.settle(self._reserved, seconds * self.price / 3600.0 if ran else 0.0,
                                  agent=self.agent)
        elif self._reserved:
            self.sp.budget.settle(self._reserved, 0.0, agent=self.agent)


def on_modal() -> bool:
    """Whether this server's GPU is Modal's, the one GPU with warm pools and windows and the only
    one billed per call: a local GPU costs nothing per call, and its yielding batches hand the GPU
    over mid-call (sched.py), which this count does not see."""
    from kernelbox.backends import get_gpu
    return type(get_gpu()).__name__ == "ModalGPU"


def admission(st, gpu_type, posture) -> "Charge | None":
    """This request's GPU call's claim on the cap, when one is set and the GPU is Modal's, else
    None."""
    sp = of(st)
    if sp is None or not on_modal():
        return None
    return Charge(sp, _gpu_type(gpu_type), posture)


async def charged_boot(st, posture: str, gpu_type, send):
    """Run ``send`` (a trusted gpu_warm boot, outside the GPU queue) under the cap: its tail is
    reserved first, and counted only when an input went out."""
    sp = of(st)
    if sp is None or not on_modal():
        return await send()
    charge = Charge(sp, _gpu_type(gpu_type), posture)
    await charge.fresh()
    charge.start(0.0)
    spawned = False
    try:
        res = await send()
        spawned = bool(isinstance(res, dict) and res.get("spawned"))
        return res
    finally:
        charge.release(ran=spawned)


def applied(res) -> bool:
    """Whether a gpu_warm set or reset reply applied its window, and recorded it where the pool's
    containers read it (a ``state_error`` means they keep the window they had)."""
    return bool(isinstance(res, dict) and res.get("ok") and res.get("supported", True)
                and "state_error" not in res)


def _idle(gpu_type: str) -> int:
    from kernelbox import modal_sandbox
    return modal_sandbox.trusted_idle(gpu_type)


def _retrieved(fut) -> None:
    if not fut.cancelled():
        fut.exception()


async def charged_window(st, posture, gpu_type, keep_warm_s, apply):
    """Apply a trusted pool's window under the cap, one change of that pool at a time and to its end
    even when the caller leaves: ``apply()`` runs gpu_warm set, or reset when ``keep_warm_s`` is
    None. A longer window is charged at once for the pool's idle containers, (new - old window) x
    price x (runners - running inputs), refused with ``budget`` when that does not fit and given
    back when the change fails, while a dispatch admitted or running pays it at its own end, so the
    cap can be passed by at most one window per dispatch in flight, as by a run that overruns its
    deadline. A shorter window counts nothing."""
    sp = of(st)
    if sp is None or not on_modal() or posture != "trusted":
        return await apply()
    from kernelbox._gpu_warm import GPU_WARM_OFF_WINDOW_S
    gpu_type = _gpu_type(gpu_type)
    new = _trusted_window_s() if keep_warm_s is None else max(GPU_WARM_OFF_WINDOW_S, keep_warm_s)
    window = (gpu_type, None if keep_warm_s is None else new)

    async def change():
        async with sp.window_lock(gpu_type):
            await sp.budget.fresh()                 # another router's window and spend, too
            old = sp.budget.window_s(gpu_type)
            if new <= old:
                res = await apply()
                if applied(res):
                    await asyncio.to_thread(sp.budget.put_controls, window=window)
                return res
            price, idle = _price(gpu_type), await asyncio.to_thread(_idle, gpu_type)
            usd = (new - old) * price * idle / 3600.0
            held = sp.budget.windows.get(gpu_type.upper())
            reserved, cost, res, written = sp.budget.reserve(usd), 0.0, None, False
            try:
                # The record first, so a dispatch that ends meanwhile counts the longer window.
                await asyncio.to_thread(sp.budget.put_controls, window=window)
                written, cost = True, usd
                res = await apply()
                return res
            finally:
                try:
                    # put back whatever it cost, even nothing (no container idle), so the record
                    # never holds a window that was not applied and a retry pays again
                    if written and not applied(res):
                        await asyncio.to_thread(sp.budget.put_controls,
                                                window=(gpu_type, held and held[0]))
                        cost = 0.0
                finally:
                    sp.budget.settle(reserved, cost)
    task = asyncio.ensure_future(change())
    task.add_done_callback(_retrieved)
    return await asyncio.shield(task)


def set_limit(st, usd_per_day) -> None:
    """Make ``usd_per_day`` the daily limit in force (the page's ``limit``): above 0 and at most
    the ceiling (``ceiling_of``), else LimitRefused. It is kept in the store first, and a store
    that fails raises with nothing changed. The next admission checks against it."""
    sp = of(st)
    if sp is None:
        raise LimitRefused("no_cap", "This KernelBox has no daily GPU spend cap to change",
                           "Its install sets one (KBOX_GPU_USD_PER_DAY).")
    if isinstance(usd_per_day, bool) or not isinstance(usd_per_day, (int, float)) \
            or not math.isfinite(usd_per_day) or usd_per_day <= 0:
        raise LimitRefused("limit_out_of_range",
                           f"The daily limit must be a number of US dollars above 0, not "
                           f"{str(usd_per_day)[:40]}",
                           "To stop every GPU cost now, use stop (Disconnect).")
    ceiling = sp.budget.ceiling
    if usd_per_day > ceiling:
        raise LimitRefused("above_ceiling", f"Your KernelBox allows at most {ceiling:g} USD a day",
                           "A run of the install script sets the ceiling, at most 100 USD a day.")
    sp.budget.put_controls(usd_per_day=float(usd_per_day))
    log.info("spend: the daily GPU spend limit is now %g USD (ceiling %g)", usd_per_day, ceiling)


def status(st) -> dict:
    """The limit in force, its ceiling and today's spend, for the page's status: numbers only."""
    sp = of(st)
    now = time.time()
    resets_at = int(now - now % 86400.0 + 86400.0)
    if sp is None:
        return {"usd_per_day": None, "usd_today": None, "resets_at": resets_at,
                "usd_ceiling": None}
    sp.budget.used_up()                              # rolls the day over, and retries a read
    return {"usd_per_day": sp.budget.limit_s, "usd_today": round(sp.budget.used_s, 4),
            "resets_at": resets_at, "usd_ceiling": sp.budget.ceiling}
