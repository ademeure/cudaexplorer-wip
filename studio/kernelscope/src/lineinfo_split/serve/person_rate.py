"""Each signed-in person's request rate at the personal front: a token bucket per person key.

Nothing else bounds how many requests a second one signed-in person sends. The door and the gateway have no rate for
a signed person, and the front handles each request in its one Python process: it rewrites the person's activity clock
(people.py:_write_clock), reads and parses a body of up to the serve's limit, and relays it. So one script with a
person's cookie or an agent's token could slow everyone. The front judges each of a person's requests here first
(people.py:PersonalFront._proxy), before it reads the body, starts their serve or waits in admission, and past the rate
refuses it with 429 ``too_fast`` and a Retry-After (TooFast), in the hourly budget's shape (people.send_over_budget).
What counts, and what does not, is said where the front asks.

Each person's bucket holds ``burst`` requests and refills at ``rate`` a second, so a page load's burst goes at once and
a loop is held to ``rate``. The front keys the bucket by the person (people.PersonalFront.target), so all of a person's
tabs and agents share it. A request takes one token, and one more for each COST_BYTES of the body it declares
(request_cost), so a script cannot make the front take bodies of megabytes at the rate of small ones; the fair large
bodies, a recompile of about 250 KiB of CUDA or a SASS draft of 6,300 instructions, cost one, and a draft of 75,600
instructions (3 MiB) costs three.

A part of an own-GPU run's answer (a POST of own_gpu.ANSWER_PATH of up to own_gpu.PART_MAX_BYTES) costs one token
whatever its size. The page sends a KernelBox answer back to the person's serve in parts of 4 MiB, one after another
(webui/kboxlink.js), up to 24 for the largest, which at a token a MiB took 120 tokens: its last parts met the rate, and
the page ended a GPU call whose run was already paid for. That route holds its own bounds, at most 24 parts of 4 MiB an
answer, each for a call the person's serve is waiting on (own_gpu.PageCalls.answer), and the front forwards its bodies
unparsed (people.PARSE_MAX_BYTES), at most people.HELD_BYTES_PER_PERSON of a person's at once. So on that route alone a
script can send the front 4 MiB a token, 80 MiB a second at the default rate, against about 1 MiB a token on any other.
A request the rate refuses is read whole before its connection closes (people.send_too_fast), so the door in front reads
its 429, which the page waits out, rather than a reset.

One setting, KSCOPE_PERSON_REQUEST_RATE: "RATE,BURST" (requests a second, then a whole bucket size), or "0" for none,
read once at the front's start (rate_from_env). Unset, it is DEFAULT, "20,150", which tests/test_person_rate.py shows
our own use never comes near. The page's largest bursts, read from its code, are a load, about 35 to 45 counted
requests in its first second and 45 to 55 in its first 6 s, and the diff pane's version reads, about 51; the tests send
a load's 55 at once. An agent's usual burst is its MCP handshake of 3 requests and then 5 to 10 calls at once. Two tabs
that load at the same moment and one agent's burst take 123 tokens, past a bucket of 120, so the bucket is 150, which
also holds a page load beside a Workflow of 8 agents that each send 11 (143). Eight agents that each call 2.5 times a
second without a pause would spend the whole refill of 20 a second, and an agent reads the refusal's tool error and
tries again. A SASS draft's checks while a person types for ten minutes, a recompile every second and an own-GPU run's
largest answers stay well within the default too. A malformed value, or one past the bounds RATE_MIN and BURST_MAX,
keeps the default and says so once in the front's log, so a typo neither stops the front nor turns the rate off.

The table holds, by person key (people.guest_id), a token count and a monotonic time, in memory only: never written,
and gone when the front stops. Keys are people the door made, at most studio/cloud/door_people.py:PEOPLE_MAX at once.
A bucket that is full again says nothing a new one would not, so such entries are dropped when a new person's arrival
finds the table twice as large as after the last such sweep (RequestRate._sweep), which keeps the cost per request
constant on average: one dictionary lookup and a few float operations under the table's lock."""
from __future__ import annotations

import math
import os
import re
import sys
import threading
import time
from dataclasses import dataclass

SETTING = "KSCOPE_PERSON_REQUEST_RATE"
CODE = "too_fast"
SENTENCE = "Too many requests from your workspace at once; wait a second and try again."
# the rate when the setting names none (rate_from_env)
DEFAULT = "20,150"
# RATE (requests a second, a decimal number) and BURST (a whole number) in ASCII digits, "20,150"
_SETTING_RE = re.compile(r"([0-9]+(?:\.[0-9]+)?)\s*,\s*([0-9]+)")
# The setting's bounds. The slowest rate is one token every 100 seconds, so a refusal's wait stays finite (a tiny rate
# made it infinite): at most 100 seconds for a request without a body, the shell's load among them, and since a request
# takes up to min(9, BURST) tokens (request_cost of an 8 MiB body), at most 900 seconds. The largest bucket stays an
# exact float (a 309-digit one overflowed float()).
RATE_MIN = 0.01
BURST_MAX = 1_000_000
# A request's body costs one token more for each this many bytes of it, up to the bucket's size (request_cost). The
# front parses no body over 256 KiB, so a large body costs it only its read and its forward, and a MiB a token
# lets a 3 MiB SASS draft be checked every 600 ms well within DEFAULT, and within a rate of "20,120" too.
COST_BYTES = 1 << 20
# The table is swept no sooner than when it holds this many people, so a front with few people never sweeps.
SWEEP_FLOOR = 256


def parse_rate(value: str) -> tuple[float, int] | None:
    """(rate, burst) from a setting "RATE,BURST", or None when it is not one: RATE a finite number of at least
    RATE_MIN and BURST a whole number from 1 to BURST_MAX."""
    match = _SETTING_RE.fullmatch(value.strip())
    if match is None:
        return None
    try:
        rate, burst = float(match[1]), int(match[2])
    except ValueError:
        return None                 # past the interpreter's digit limit for int()
    return (rate, burst) if RATE_MIN <= rate < math.inf and 1 <= burst <= BURST_MAX else None


def rate_from_env(environ=None) -> RequestRate | None:
    """The front's request rate from KSCOPE_PERSON_REQUEST_RATE in ``environ`` (the process's by default): DEFAULT when
    it is unset, blank or malformed, a malformed one said in the log, and None, no rate, when it is "0"."""
    environ = os.environ if environ is None else environ
    raw = (environ.get(SETTING) or "").strip()
    if raw == "0":
        return None
    parsed = parse_rate(raw or DEFAULT)
    if parsed is None:
        print(f"[people] WARNING: {SETTING}={raw!r} is not RATE,BURST (at least {RATE_MIN} requests a second, then a "
              f"whole bucket size from 1 to {BURST_MAX}, such as {DEFAULT}) or 0, so the front keeps its default of "
              f"{DEFAULT}", file=sys.stderr, flush=True)
        parsed = parse_rate(DEFAULT)
    return RequestRate(*parsed)


def request_cost(length: int, answer_part: bool = False) -> int:
    """The tokens a request with a ``length``-byte body takes: one, and one more for each COST_BYTES, but one alone for
    a part of an own-GPU answer (``answer_part``, people._rate_cost), whatever its size, as the module says why."""
    return 1 if answer_part else 1 + length // COST_BYTES


@dataclass(frozen=True)
class TooFast:
    """A request refused because its person's bucket is empty: their next request may go in ``wait_s`` seconds."""
    wait_s: float

    @property
    def retry_after_s(self) -> int:
        return max(1, math.ceil(self.wait_s))

    def payload(self) -> dict:
        """The refusal's JSON, in the shape of the front's other refusals (people.send_refused)."""
        return {"ok": False, "stage": "request", "code": CODE, "error": SENTENCE, "retry_after_s": self.retry_after_s}


class RequestRate:
    """Each person's bucket of ``burst`` requests, refilled at ``rate`` a second on the monotonic ``clock``."""

    def __init__(self, rate: float, burst: int, clock=time.monotonic):
        self.rate, self.burst, self.clock = float(rate), float(burst), clock
        self._mu = threading.Lock()         # the table and _sweep_at, which every counted request takes for a moment
        self._buckets = {}                  # {person key: (tokens left, the monotonic time they were left at)}
        self._sweep_at = SWEEP_FLOOR        # the table's size at which a new person's arrival sweeps it

    def take(self, person: str, cost: int = 1) -> TooFast | None:
        """Count one request of ``person``'s, of ``cost`` tokens (request_cost) -> None when it may go, or TooFast,
        and then nothing is counted. A cost past the bucket's size takes a full bucket, so every request can go."""
        cost = min(cost, self.burst)
        with self._mu:
            # read under the lock: read before it, a request that waited for the lock would store an older time than
            # the one that went first, which its bucket reads as tokens spent, and refuse it falsely
            now = self.clock()
            bucket = self._buckets.get(person)
            if bucket is not None:
                tokens = min(self.burst, bucket[0] + (now - bucket[1]) * self.rate)
            else:
                if len(self._buckets) >= self._sweep_at:
                    self._sweep(now)
                tokens = self.burst
            if tokens >= cost:
                self._buckets[person] = (tokens - cost, now)
                return None
            self._buckets[person] = (tokens, now)
        return TooFast((cost - tokens) / self.rate)

    def peek(self, person: str, cost: int = 1) -> TooFast | None:
        """What take would answer for a request of ``person``'s of ``cost`` tokens now, counting nothing: the front's
        question before it answers Expect: 100-continue (people.PersonalFront.refuses_before_continue)."""
        cost = min(cost, self.burst)
        with self._mu:
            now = self.clock()
            bucket = self._buckets.get(person)
            tokens = self.burst if bucket is None else min(self.burst, bucket[0] + (now - bucket[1]) * self.rate)
        return None if tokens >= cost else TooFast((cost - tokens) / self.rate)

    def forget(self, person: str) -> None:
        """Drop a deleted account's bucket."""
        with self._mu:
            self._buckets.pop(person, None)

    def _sweep(self, now):
        """Drop every person whose bucket is full again at ``now``, under _mu. The next sweep waits for the table to
        double, so each new person pays for at most two entries' look on average."""
        self._buckets = {person: (tokens, at) for person, (tokens, at) in self._buckets.items()
                         if tokens + (now - at) * self.rate < self.burst}
        self._sweep_at = max(SWEEP_FLOOR, 2 * len(self._buckets))
