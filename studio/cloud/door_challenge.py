"""The captcha: click the one unplugged cable in a picture of a server rack (door_rack.py).

It is a speed bump. The page gets only the picture and an id, so a script has to read the picture to pass, which a
determined one can. The door's existing limits run first and remain the real defence."""
from __future__ import annotations

import base64
import hashlib
import math
import secrets
import threading
import time
from collections import Counter, deque
from dataclasses import dataclass
from typing import Literal

PATH = "/_kg/challenge"
HEADER = "X-KG-Pass"
REQUIRED = {"code": "challenge_required", "error": "Please solve a fresh captcha before signing in."}
CLI_REQUIRED = dict(REQUIRED, error="Use the studio page for password sign-in and a token for command-line access.")
WRONG_WAIT_S = 10        # A wrong click closes the captcha to its network for this long.
WRONG = {"code": "wrong", "wait": WRONG_WAIT_S,
         "error": "Oops!\nNVLink crashed your trillion-dollar training run, better luck next time!\n"
                  "(remember to focus on the defective cable, not the port)"}
EXPIRED = {"code": "expired", "wait": 2, "error": "That picture has expired. Here comes a new one."}
TOO_MANY = {"code": "too_many", "wait": 30, "error": "Too many tries on your network. Trying again in 30 seconds."}
RACKS_READY = 16         # About 7 MB of pictures drawn ahead.
FAIR_SHARE = 3           # A network that had this many in the last minute leaves half of the ready ones to others.
LIFETIME_S = 120
MAX_TICKETS = 4096
MAX_PASSES = 4096        # Only a new pass can evict a live pass.
PER_NETWORK = 64         # Leave room for other networks even if one keeps all its passes.
MAX_NETWORKS = 4096      # Bound each network history independently of outstanding tickets.
ISSUE_WINDOW_S = 60      # Count a rolling minute, including pictures already spent.
ISSUES_PER_MINUTE = 20   # Allow retries on a shared network while slowing turnover of the pool.
# At this rate it takes longer than a picture's lifetime to cycle MAX_TICKETS, so a flood cannot evict a live one.
EMPTY_ISSUES_PER_MINUTE = 240
OWED_S = 3600            # Forget a wrong try after the same hour as the password wait.


def draw_rack():
    import door_rack     # numpy loads with the first picture, not with the door
    return door_rack.draw(secrets.SystemRandom())


class Racks:
    """Racks drawn ahead of need. One takes about a second to draw, and no request waits for that."""

    def __init__(self):
        self._ready = deque()
        self._artist: threading.Thread | None = None

    def take(self, leave=0):
        """A rack that nobody has seen, or None while no more than ``leave`` are ready. Its caller holds a lock."""
        rack = self._ready.popleft() if len(self._ready) > leave else None
        if self._artist is None or not self._artist.is_alive():      # one thread draws, however many visitors ask
            self._artist = threading.Thread(target=self._draw, daemon=True, name="door-racks")
            self._artist.start()
        return rack

    def _draw(self):
        while len(self._ready) < RACKS_READY:
            self._ready.append(draw_rack())


@dataclass(frozen=True)
class _Ticket:
    key: str
    network: str
    issued: float
    loose: object = None                   # where the picture's loose cable is (door_rack.LooseEnd). None in a pass.

    @property
    def digest(self) -> bytes:
        return hashlib.sha256(self.key.encode("ascii")).digest()


@dataclass(frozen=True)
class _Mark:
    until: float


@dataclass(frozen=True)
class Reservation:
    network: str
    created: _Mark | None
    paid: bool                             # whether the try spent a pass


class Challenges:
    """Pictures out with visitors and passes have separate tables but share each network's allowance.
    No username and no click stays here."""

    def __init__(self, *, clock=time.monotonic, total=MAX_TICKETS, per_network=PER_NETWORK,
                 max_passes=MAX_PASSES, max_failed=MAX_NETWORKS):
        self.clock, self.total, self.per_network = clock, total, per_network
        self.max_passes, self.max_failed = max_passes, max_failed
        self._lock = threading.Lock()
        self._racks = Racks()
        self._tickets: dict[bytes, _Ticket] = {}
        self._passes: dict[bytes, _Ticket] = {}
        self._counts = Counter()
        self._issued: dict[str, list[float]] = {}
        self._empty_issued: list[float] = []
        self._missed: dict[str, float] = {}          # when each network last clicked wrong, oldest first
        self._failed: dict[str, _Mark] = {}

    def _drop(self, table, ticket: _Ticket):
        del table[ticket.digest]
        self._counts[ticket.network] -= 1
        if not self._counts[ticket.network]:
            del self._counts[ticket.network]

    def _put(self, network, now, loose=None):
        table, limit = (self._passes, self.max_passes) if loose is None else (self._tickets, self.total)
        if len(table) >= limit:
            self._drop(table, next(iter(table.values())))
        ticket = _Ticket(secrets.token_hex(32), network, now, loose)
        table[ticket.digest] = ticket
        self._counts[network] += 1
        return ticket.key

    def _take(self, table, key, network, now):
        if not isinstance(key, str) or len(key) != 64 or not key.isascii():
            return None
        # Look up a digest so the table never compares a supplied id to the stored one itself.
        ticket = table.get(hashlib.sha256(key.encode("ascii")).digest())
        if not ticket or not secrets.compare_digest(key, ticket.key):
            return None
        self._drop(table, ticket)
        if ticket.network == network and now - ticket.issued < LIFETIME_S:
            return ticket
        return None

    def answer(self, network: str, request: dict) -> tuple[int, dict]:
        """The status and the JSON for one POST of the page: {} asks for a picture, {id, x, y} is a click on one.
        "wait" in a reply is how many seconds the page waits before it asks again. It sends the same request when the
        code is "wait" too, because the door has not looked at it, and else asks for a new picture."""
        if not request:
            return self._issue(network)
        if set(request) != {"id", "x", "y"} or not all(
                type(request[axis]) is int and 0 <= request[axis] < 10_000 for axis in "xy"):
            raise ValueError("a click is {id, x, y}")
        return self._solve(network, request["id"], request["x"], request["y"])

    def _wait(self, network, now):
        """The reply to a network that clicked wrong in the last WRONG_WAIT_S seconds, or None. Visitors whose network
        the door cannot see are not held, because one's wrong click would hold them all. Their page still waits."""
        while self._missed and now - next(iter(self._missed.values())) >= WRONG_WAIT_S:
            del self._missed[next(iter(self._missed))]
        if network and network in self._missed:
            return 429, {"code": "wait", "wait": math.ceil(self._missed[network] + WRONG_WAIT_S - now)}
        return None

    def _issue(self, network):
        with self._lock:
            now = self.clock()
            for table in (self._tickets, self._passes):
                while table:
                    oldest = next(iter(table.values()))
                    if now - oldest.issued < LIFETIME_S:
                        break
                    self._drop(table, oldest)
            if wait := self._wait(network, now):
                return wait
            if network and self._counts[network] >= self.per_network:
                return 429, TOO_MANY
            # Visitors without a public address share one rate, independent of the visible network histories.
            times = self._issued.get(network, ()) if network else self._empty_issued
            limit = ISSUES_PER_MINUTE if network else EMPTY_ISSUES_PER_MINUTE
            recent = [t for t in times if now - t < ISSUE_WINDOW_S]
            if len(recent) >= limit:
                return 429, TOO_MANY
            # A few networks that ask as fast as they may must not take every picture from everyone else.
            rack = self._racks.take(leave=RACKS_READY // 2 if network and len(recent) >= FAIR_SHARE else 0)
            if rack is None:
                return 429, {"code": "wait", "wait": 1}
            recent.append(now)
            if network:
                self._issued.pop(network, None)
                self._issued[network] = recent
                if len(self._issued) > MAX_NETWORKS:
                    del self._issued[next(iter(self._issued))]
            else:
                self._empty_issued = recent
            key = self._put(network, now, rack.loose)
        return 200, {"id": key, "image": base64.b64encode(rack.png).decode(), "expires_in": LIFETIME_S}

    def _solve(self, network, key, x, y):
        with self._lock:
            now = self.clock()
            # During the wait a click is not judged and its picture stays good, so a script that holds many pictures
            # cannot try them all at once.
            if wait := self._wait(network, now):
                return wait
            ticket = self._take(self._tickets, key, network, now)
            if ticket is None:
                return 403, EXPIRED
            if ticket.loose.on_cable(x, y):
                return 200, {"pass": self._put(network, now)}
            self._missed.pop(network, None)
            self._missed[network] = now
            return 403, WRONG

    def spend(self, network: str, key: str, *, login=False, known=False) -> bool | Reservation | None:
        with self._lock:
            now = self.clock()
            if not login:
                return self._take(self._passes, key, network, now) is not None
            owed = self._owed(network, now)
            pays = bool(key) or (owed and not known)
            if pays and self._take(self._passes, key, network, now) is None:
                return None
            # Even a known browser marks a clear network before hashing so strangers need a pass.
            created = self._mark(network, now) if network and not owed else None
            return Reservation(network, created, pays)

    def _mark(self, network: str, now: float) -> _Mark:
        self._failed.pop(network, None)
        mark = _Mark(now + OWED_S)
        self._failed[network] = mark
        if len(self._failed) > self.max_failed:
            del self._failed[next(iter(self._failed))]
        return mark

    def _owed(self, network: str, now: float) -> bool:
        if network in self._failed and self._failed[network].until <= now:
            del self._failed[network]
        return network in self._failed

    def owed(self, network: str) -> bool:
        with self._lock:
            return self._owed(network, self.clock())

    def finish(self, reservation: Reservation, outcome: Literal["right", "wrong", "unchecked"]) -> None:
        network = reservation.network
        if not network:
            return
        with self._lock:
            if outcome == "wrong":
                self._mark(network, self.clock())
            elif outcome == "right" and reservation.paid:
                self._failed.pop(network, None)
            elif reservation.created is not None and self._failed.get(network) is reservation.created:
                # Any other try can undo only its own mark, even if two marks have the same expiry. Otherwise a known
                # browser's right password, which needs no pass, would lift the mark of a guess at someone else's login.
                del self._failed[network]
