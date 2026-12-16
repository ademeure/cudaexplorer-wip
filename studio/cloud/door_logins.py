"""The front door's logins: a username and a password for a person
of the registry (door_people.py), or for the owner.

A login is how its holder signs in from any browser. It is kept in ``logins.json`` beside the
registry (mode 600, written whole), one row per username: the username as typed, whose it is (a
person's id, or ``owner``), a random salt, the scrypt hash of the password and the scrypt
parameters that made it. The password itself is never kept, logged or put in an error.

There is no recovery. Nothing here replaces a person's password, and the owner has no call that
does: a person who loses theirs gets a new invite and a new workspace. The owner alone may set
their own login again, typing the password it replaces (Door._account). Setting it, the first time
or again, ends every owner session made before it (Logins.owner_since, Door._session).
"""
from __future__ import annotations

import hashlib
import hmac
import ipaddress
import json
import re
import secrets
import threading
import time
from collections import deque
from pathlib import Path

from door_people import PeopleRefusal

LOGINS_FILE = "logins.json"
LOGINS_SCHEMA = "kernelgod-logins@1"
OWNER = "owner"
USERNAME_RE = re.compile(r"[A-Za-z0-9_-]{3,32}")
#: names a person may not take, so nobody signs up as someone who seems to run the studio
RESERVED = frozenset((
    "owner", "admin", "administrator", "root", "system", "sysadmin", "support", "staff", "moderator",
    "kernelgod", "kernelscope", "kernelbox", "guest", "anonymous", "nobody", "null", "none", "undefined",
    "me", "api", "login", "signin", "signup", "join", "invite", "account", "security"))
PASSWORD_MIN = 10
PASSWORD_MAX = 1024             # characters: a bound on what one sign-in costs to hash, far past any real one
#: said to an owner's sign-in, or change of their login, that the owner's login was set again while it ran
OWNER_LOGIN_CHANGED = ("The studio owner's username and password were changed meanwhile. Sign in again, with a new "
                       "sign-in link if you came by one.")
#: scrypt at 32 MiB a hash (128 * n * r bytes), about 0.1 s. Each row keeps the values that made it,
#: so these may rise later and old rows still verify.
SCRYPT_N, SCRYPT_R, SCRYPT_P, SCRYPT_LEN = 1 << 15, 8, 1, 32
_MAXMEM = 256 << 20
#: the hashes running at once, so a burst of sign-ins costs 64 MiB and not 32 MiB a thread
_HASHING = threading.BoundedSemaphore(2)
HASH_WAIT_S = 10.0
#: the passwords in _scrypt at once, hashing or waiting for a slot. One more is refused as busy at once, so the
#: sign-ins the door holds stay bounded even when the proxy in front lets go of a request whose client left.
#: It is about what the two slots hash in HASH_WAIT_S, and as many connections as the host's gateway takes at once
#: (GW_MAX_CONNECTIONS 256), so behind that gateway the cap bites only past what the gateway lets in, except in one
#: case. A sign-in whose client left still waits here for its slot, so 256 such sign-ins can fill the cap just
#: before their waits end, and a new sign-in is then refused at once although a short wait would have served it. A
#: door with no such gateway in front, such as the Modal app's, refuses the 257th sign-in in the hash at once.
HASH_HOLD_MAX = 256
_IN_HASH = threading.BoundedSemaphore(HASH_HOLD_MAX)
ROW_KEYS = ("username", "subject", "salt", "hash", "n", "r", "p", "created")
SUBJECT_RE = re.compile(r"owner|p[a-z2-7]{12}")


def fold(username: str) -> str:
    """The key a username is unique by: usernames differ without regard to case."""
    return username.lower()


def check_username(username, owner: bool = False) -> str:
    """``username`` as kept, or a refusal: 3 to 32 of letters, digits, ``-`` and ``_``, and for a
    person not a reserved name."""
    if not isinstance(username, str) or not USERNAME_RE.fullmatch(username):
        raise PeopleRefusal("bad_username", "A username is 3 to 32 letters, digits, - or _.")
    if not owner and fold(username) in RESERVED:
        raise PeopleRefusal("username_taken", "That username is taken. Choose another.", 409)
    return username


def check_password(password) -> str:
    if not isinstance(password, str) or len(password) < PASSWORD_MIN:
        raise PeopleRefusal("bad_password", f"A password is at least {PASSWORD_MIN} characters.")
    if len(password) > PASSWORD_MAX:
        raise PeopleRefusal("bad_password", f"A password is at most {PASSWORD_MAX} characters.")
    return password


def _scrypt(password: str, salt: bytes, n: int, r: int, p: int) -> bytes:
    """The hash, or a refusal (busy, 503) at once when HASH_HOLD_MAX passwords are in here already, or after
    HASH_WAIT_S when neither of the two slots came free for this password in that time, because other passwords
    held both, one after another, for the whole wait."""
    busy = PeopleRefusal("busy", "The studio is busy signing people in. Try again in a minute.", 503)
    if not _IN_HASH.acquire(blocking=False):
        raise busy
    try:
        if not _HASHING.acquire(timeout=HASH_WAIT_S):
            raise busy
        try:
            return hashlib.scrypt(password.encode("utf-8", "surrogatepass"), salt=salt, n=n, r=r, p=p,
                                  maxmem=_MAXMEM, dklen=SCRYPT_LEN)
        finally:
            _HASHING.release()
    finally:
        _IN_HASH.release()


def hash_password(password: str) -> dict:
    """A new row's salt, hash and parameters for ``password``."""
    salt = secrets.token_bytes(16)
    return {"salt": salt.hex(), "hash": _scrypt(password, salt, SCRYPT_N, SCRYPT_R, SCRYPT_P).hex(),
            "n": SCRYPT_N, "r": SCRYPT_R, "p": SCRYPT_P}


def _row(raw, where: str) -> dict:
    if not isinstance(raw, dict) or tuple(sorted(raw)) != tuple(sorted(ROW_KEYS)):
        raise PeopleRefusal("logins_malformed", f"{where} is not an object of exactly {', '.join(ROW_KEYS)}")
    ints = all(isinstance(raw[k], int) and not isinstance(raw[k], bool) for k in ("n", "r", "p", "created"))
    hexes = all(isinstance(raw[k], str) and re.fullmatch(r"(?:[0-9a-f]{2}){16,64}", raw[k]) for k in ("salt", "hash"))
    if not (ints and hexes and isinstance(raw["username"], str) and USERNAME_RE.fullmatch(raw["username"])
            and isinstance(raw["subject"], str) and SUBJECT_RE.fullmatch(raw["subject"])
            # the bounds keep a hand-damaged file from asking for gigabytes at a sign-in
            and 1 << 10 <= raw["n"] <= 1 << 20 and raw["n"] & (raw["n"] - 1) == 0
            and 1 <= raw["r"] <= 32 and 1 <= raw["p"] <= 16
            and 128 * raw["n"] * raw["r"] <= _MAXMEM):
        raise PeopleRefusal("logins_malformed", f"{where} is not a login row as this door writes one")
    return dict(raw)


def parse_logins(text: str, source: str) -> "dict[str, dict]":
    """The rows of a logins file by folded username, or a refusal that names the first thing wrong."""
    try:
        doc = json.loads(text)
    except ValueError as exc:
        raise PeopleRefusal("logins_malformed", f"{source} is not JSON ({exc})") from None
    if not isinstance(doc, dict) or set(doc) != {"schema", "logins"} or doc["schema"] != LOGINS_SCHEMA \
            or not isinstance(doc["logins"], list):
        raise PeopleRefusal("logins_malformed", f"{source} is not a {LOGINS_SCHEMA} file")
    out, subjects = {}, set()
    for i, raw in enumerate(doc["logins"]):
        row = _row(raw, f"{source} entry {i}")
        if fold(row["username"]) in out or row["subject"] in subjects:
            raise PeopleRefusal("logins_malformed", f"{source} entry {i} repeats a username or a person")
        out[fold(row["username"])] = row
        subjects.add(row["subject"])
    return out


def _owner_created(rows: "dict[str, dict]") -> int:
    """When the owner's login row was made (its ``created``), or 0 when there is none."""
    return next((r["created"] for r in rows.values() if r["subject"] == OWNER), 0)


class Logins:
    """The logins in ``directory``, beside the registry. A file that is not as this class writes it
    refuses to load, because starting empty would let anyone with an invite take a name whose
    holder then could not sign in."""

    def __init__(self, directory: Path):
        self.path = Path(directory) / LOGINS_FILE
        self._lock = threading.Lock()          # guards _rows and every write of the file
        try:
            text = self.path.read_text(encoding="utf-8")
        except FileNotFoundError:
            self._rows: "dict[str, dict]" = {}
        except (OSError, UnicodeDecodeError) as exc:
            raise PeopleRefusal("logins_unreadable", f"{self.path} cannot be read ({exc})") from None
        else:
            self._rows = parse_logins(text, str(self.path))
        self._owner_since = _owner_created(self._rows)     # kept beside the rows: every owner request asks
        # what a sign-in with an unknown username is checked against, so it costs what a wrong password costs
        self._decoy = hash_password(secrets.token_urlsafe(24))

    def username_of(self, subject: str) -> "str | None":
        with self._lock:
            return next((r["username"] for r in self._rows.values() if r["subject"] == subject), None)

    def taken(self, username: str) -> bool:
        with self._lock:
            return fold(username) in self._rows

    def subject_of(self, username: str) -> "str | None":
        """Whose login ``username`` is now (a person's id, or OWNER), or None."""
        with self._lock:
            row = self._rows.get(fold(username))
            return row["subject"] if row is not None else None

    def owner_since(self) -> int:
        """The second the owner's login was last set at (its row's ``created``), or 0 when they have none. The door
        takes an owner session only when it is dated after this (Door._session), so setting or changing the login
        signs every other owner session out. A change takes a second after the current one and after the last
        change's (add), so two changes in one second differ, and no session minted before a change is dated after
        it. The value is published before the file is written (_commit), so from then on no session made before
        it counts, and it never goes back but when the write fails."""
        return self._owner_since

    def verify(self, username, password) -> "str | None":
        """Whose login ``username`` and ``password`` are (a person's id, or OWNER), or None. A wrong
        username and a wrong password take the same path: one scrypt and one constant-time compare."""
        if not isinstance(username, str) or not isinstance(password, str) or len(password) > PASSWORD_MAX:
            username, password = "", ""
        with self._lock:
            row = self._rows.get(fold(username))
        known = row or self._decoy
        got = _scrypt(password, bytes.fromhex(known["salt"]), known["n"], known["r"], known["p"])
        same = hmac.compare_digest(got, bytes.fromhex(known["hash"])[:len(got)])
        return row["subject"] if row is not None and same else None

    def add(self, username: str, hashed: dict, subject: str, clock=time.time,
            expect_since: "int | None" = None) -> int:
        """Give ``subject`` the login ``username`` with ``hashed`` (hash_password), written before this
        returns -> the row's ``created``. A username someone else holds is refused. A person who has a login keeps
        it (no reset); the owner's is replaced, and its ``created`` is a second after ``clock``'s (the door's clock,
        which the owner's sessions are judged by) and after the last change's (owner_since). With ``expect_since``
        the owner's change is refused, OWNER_LOGIN_CHANGED, when the login was set again since the caller read it,
        so a change let in before another one cannot undo it."""
        with self._lock:
            key = fold(username)
            held = self._rows.get(key)
            if held is not None and not (subject == OWNER and held["subject"] == OWNER):
                raise PeopleRefusal("username_taken", "That username is taken. Choose another.", 409)
            mine = next((k for k, r in self._rows.items() if r["subject"] == subject), None)
            if mine is not None and subject != OWNER:
                raise PeopleRefusal("has_login", "This person already has a username and password.", 409)
            if subject == OWNER and expect_since is not None and expect_since != self._owner_since:
                raise PeopleRefusal("owner_login_changed", OWNER_LOGIN_CHANGED, 409)
            rows = {k: r for k, r in self._rows.items() if k != mine}
            made = int(clock())
            if subject == OWNER:
                made = max(made + 1, self._owner_since + 1)
            rows[key] = dict(hashed, username=username, subject=subject, created=made)
            self._commit(rows, "so no login was made")
            return made

    def remove(self, subject: str) -> None:
        """Drop ``subject``'s login, if any (the owner forgot the person, or their sign-up was undone)."""
        with self._lock:
            if any(r["subject"] == subject for r in self._rows.values()):
                self._commit({k: r for k, r in self._rows.items() if r["subject"] != subject},
                             "so the login is still listed")

    def keep(self, subjects: "set[str]") -> None:
        """Drop the rows of anyone not in ``subjects`` (a start does, with the registry's people)."""
        with self._lock:
            if any(r["subject"] not in subjects for r in self._rows.values()):
                self._commit({k: r for k, r in self._rows.items() if r["subject"] in subjects},
                             "so a login of nobody's is still listed")

    def _commit(self, rows: "dict[str, dict]", unchanged: str) -> None:
        """Write ``rows`` and take them, with the lock held. The owner's new login time is taken before the write,
        so no owner session made before the change counts while the write runs, and given back if it fails. It
        never goes back otherwise, a removed owner row included, so no ended session counts again."""
        from rsi_core.io import atomic_write_text
        doc = {"schema": LOGINS_SCHEMA, "logins": sorted(rows.values(), key=lambda r: (r["created"], r["username"]))}
        before = self._owner_since
        self._owner_since = max(before, _owner_created(rows))
        try:
            atomic_write_text(self.path, json.dumps(doc, indent=1) + "\n", encoding="utf-8", create_mode=0o600,
                              fsync=True, fsync_dir=True)
        except OSError as exc:
            self._owner_since = before
            raise PeopleRefusal("logins_unwritable", f"{self.path} could not be written ({exc}), {unchanged}",
                                500) from None
        self._rows = rows


#: failed sign-ins within Fails' window that limit an address, and a username. The username's is the higher,
#: so one address alone, which the address limit stops first, cannot lock a person out of their own login.
#: Where the door knows the client's network, the username's count refuses only the networks that failed on
#: that name, and Delays slows each of them.
ADDRESS_FAILS, USERNAME_FAILS = 10, 30


#: how often a Fails table without max_keys drops the keys whose tries have all aged out
_PRUNE_S = 60.0


class Fails:
    """Failed sign-ins by key (an address, a username): once ``limit`` of them fall within ``window_s`` a key
    is limited until its oldest failure ages out. A try is counted before it is checked (take) and given
    back when it turns out right (refund), so tries made at the same moment cannot all slip under the limit.
    Each key's times are in the order they were counted, read from the clock under the lock, so the expired ones
    go from the front: a key with thousands of tries in its window (the door's whole arming budget, frontdoor.py
    ClaimTable.may_arm) costs a try no copy of them.

    A table with ``max_keys`` keeps that many keys at most, and a try that would make one more drops the key
    used longest ago. The door's table of addresses is one, because its keys are cheap to make (a new IPv6
    network, or a "username taken" answer, which needs no hash), and so are the sign-up and claim tables.

    A table with ``max_keys=None`` drops a key only once all of its tries have aged out. That is the door's table
    of usernames (frontdoor.py Door.name_fails), where a count stays for as long as it limits anyone, so a guesser
    cannot push a username's count out with tries on other names. Each rule weighed before for a full table let a
    guesser drop the count they chose: the key used longest ago (4fec432e); the key used longest ago among those not
    yet spent, and once every other key was spent the key used longest ago (ff1c7854); and the key with the fewest
    tries.

    What bounds the table's size is what makes a key in it: a wrong password from a browser the door does not know,
    of a client it cannot place (a known browser's tries go to NameTries). The try is counted before its hash, and
    given back when the password was right or no hash came within HASH_WAIT_S. So a key with a try in its window
    stands for a wrong password hashed in the last 10 minutes, or one still in the hash, of which there are at most
    HASH_HOLD_MAX (256) at once whatever the proxy in front holds, because a gateway lets go of a request whose
    client left while the door's work on it goes on. A try refused as busy is given back. The door hashes
    two passwords at a time, at about 0.1 s each, so that is about 12,000 keys. A key whose tries have all aged out
    stays until the first try at least _PRUNE_S after the last pass, so a busy table holds about 1,200 of those at
    most as well, and an idle one keeps what it has until its next try."""

    def __init__(self, window_s: float = 600.0, max_keys: "int | None" = 4096):
        self.window_s, self.max_keys = window_s, max_keys
        self._times: "dict[str, deque[float]]" = {}
        self._pruned_at = 0.0               # when a table without max_keys last dropped its aged-out keys
        self._lock = threading.Lock()

    def take(self, key: str, limit: int) -> bool:
        """Count one try for ``key``, or False, counting nothing, when it has used up its ``limit``."""
        return self.take_at(key, limit) is not None

    def take_at(self, key: str, limit: int) -> "float | None":
        """take, answering when the try was counted (for refund's ``at``), or None when it was not."""
        with self._lock:
            now = time.monotonic()
            times = self._times.pop(key, None) or deque()
            while times and now - times[0] >= self.window_s:
                times.popleft()
            ok = len(times) < limit
            if ok:
                times.append(now)
            if times:
                self._times[key] = times
            if self.max_keys is None:
                if now - self._pruned_at >= _PRUNE_S:
                    self._pruned_at = now
                    for aged in [k for k, t in self._times.items() if not t or now - t[-1] >= self.window_s]:
                        del self._times[aged]
            else:
                while len(self._times) > self.max_keys:
                    del self._times[next(iter(self._times))]
            return now if ok else None

    def spent(self, key: str, limit: int) -> bool:
        """Whether ``key`` has used up its ``limit`` now, counting nothing and keeping no key for it."""
        now = time.monotonic()
        with self._lock:
            return sum(now - t < self.window_s for t in self._times.get(key, ())) >= limit

    def forget(self, key: str) -> None:
        """Drop ``key``'s count (a deleted person's username, so whoever takes it next starts with none)."""
        with self._lock:
            self._times.pop(key, None)

    def refund(self, key: str, at: "float | None" = None) -> None:
        """Give back a try of ``key``, which was no failure: the one counted at ``at`` (take_at), else the newest."""
        with self._lock:
            times = self._times.get(key)
            if times:
                if at in times:
                    times.remove(at)
                elif at is None:
                    times.pop()
                if not times:
                    del self._times[key]


#: The successful sign-ups a door allows (settings of these names, with these defaults): from one address in an
#: hour and in a day, so one holder of a public invite cannot spend all of its uses, and by everyone in a minute,
#: so a crowd starts no more starting-kernels builds at once than the box holds.
SIGNUP_LIMITS = {"signups_per_address_hour": 3, "signups_per_address_day": 6, "signups_per_minute": 6}
_SIGNUP_WINDOWS_S = {"signups_per_address_hour": 3600.0, "signups_per_address_day": 86400.0,
                     "signups_per_minute": 60.0}


_NAT64 = ipaddress.ip_network("64:ff9b::/96")


def network_of(address: str) -> str:
    """What sign-ups from ``address`` are counted under: an IPv4 address, or an IPv6 address's /64, because one
    home or phone line holds a whole /64. '' for an address that may stand for many clients: one that is not a
    global address (a loopback, private or link-local one is a proxy's or a bridge's as likely as a client's, and
    one count for all of its clients would let three sign-ups stop everyone's), or one that is no address. The
    door's network tags make the same choice (door_seen.client_network)."""
    try:
        ip = ipaddress.ip_address(address)
    except ValueError:
        return ""
    if ip.version == 6:
        # the forms that carry an IPv4 address count as it, on every Python alike: mapped, 6to4, and NAT64's
        # well-known prefix (one 6to4 address holds 65,536 /64s, and a translator's clients would share one)
        ip = ip.ipv4_mapped or ip.sixtofour or (
            ipaddress.ip_address(int(ip) & 0xFFFFFFFF) if ip in _NAT64 else ip)
    if not ip.is_global:
        return ""
    return str(ip) if ip.version == 4 else str(ipaddress.ip_network((int(ip) >> 64 << 64, 64)).network_address)


class Signups:
    """The door's limits on successful sign-ups (SIGNUP_LIMITS). A sign-up is counted before its account is made
    (take) and given back when none was (refund), as Fails counts tries, so sign-ups sent at the same moment
    cannot all pass. A client with no network ('' from network_of) is held by the whole door's limit alone. The
    counts live in memory, so a restart of the door forgets them.

    A sign-up over any limit is counted nowhere and keeps no key, so the tables hold only networks whose sign-ups
    the whole door's limit let through, and a table sized for those never pushes out a count that still limits
    someone, however many refused posts arrive."""

    def __init__(self, settings: "dict | None" = None):
        """``settings`` may hold any of SIGNUP_LIMITS' names (an install's settings do); a value that is not a
        whole number of at least 1 leaves the default, so a mistyped setting never opens the door wider."""
        given = {k: v for k, v in (settings or {}).items()
                 if k in SIGNUP_LIMITS and isinstance(v, int) and not isinstance(v, bool) and v >= 1}
        self.limits = dict(SIGNUP_LIMITS, **given)
        # each table holds every network that can sign up within its window at the whole door's rate, so no
        # count that still limits someone is ever pushed out by other networks' sign-ups
        self._counts = {name: Fails(window_s, max_keys=max(4096, int(self.limits["signups_per_minute"] * window_s / 60)))
                        for name, window_s in _SIGNUP_WINDOWS_S.items()}
        self._lock = threading.Lock()          # one take at a time: all of its limits are checked, then all counted

    @staticmethod
    def _keys(network: str) -> list:
        return [(name, "door" if name == "signups_per_minute" else network) for name in SIGNUP_LIMITS]

    def _spent_locked(self, keys: list) -> str:
        for name, key in keys:
            if key and self._counts[name].spent(key, self.limits[name]):
                return name
        return ""

    def spent(self, network: str) -> str:
        """The name of the limit a sign-up from ``network`` would meet now, or '', counting nothing: what a page's
        check of whether it could make an account reads (frontdoor's visitor state)."""
        with self._lock:
            return self._spent_locked(self._keys(network))

    def take(self, network: str) -> "tuple[list, str]":
        """Count one sign-up from ``network``: (what was counted, for refund, ''), or ([], the name of the limit
        that is used up) with nothing counted."""
        keys = self._keys(network)
        with self._lock:
            used_up = self._spent_locked(keys)
            if used_up:
                return [], used_up
            return [(name, key, self._counts[name].take_at(key, self.limits[name])) for name, key in keys if key], ""

    def refund(self, taken: list) -> None:
        """Give back exactly what a take counted, and no other sign-up's count: no account was made."""
        for name, key, at in taken:
            self._counts[name].refund(key, at)



def wide_network_of(address: str) -> str:
    """network_of with an IPv6 address counted as its /48, for the counts that must not be walked around:
    a home line is often given a /56 and a site a /48, each of them hundreds of /64s."""
    network = network_of(address)
    return str(ipaddress.ip_network(f"{network}/48", strict=False).network_address) if ":" in network else network




#: wrong passwords for one username from one place: the first DELAY_FREE cost nothing, then each one
#: doubles the wait before that place's next try on the name, from 1 s up to DELAY_MAX_S. A right password
#: starts over, and so does DELAY_FORGET_S without a wrong try. Guessing without a pause gets 156 tries a day
#: at one username; bursts with an hour's rest between them get the most, fewer than 300 a day.
DELAY_FREE, DELAY_MAX_S, DELAY_FORGET_S = 3, 600, 3600
#: a username's wrong tries per window from each kind of place, which together are USERNAME_FAILS, as before
KIND_FAILS = USERNAME_FAILS // 3


class NameTries:
    """Wrong passwords by username and by the place a try comes from, on a door that is told its clients'
    addresses, and for a browser that signed in before on any door.

    Fails' count per username refused everyone once anyone had failed USERNAME_FAILS times, so a stranger
    could keep a person out of their own login from anywhere. Here a try comes from one of these:

    - a browser that signed in to this login before (the door's kg_known cookie). It has a wait of its own
      and falls under no count, so nobody else's wrong tries reach it. Nothing else still tells people
      apart when every client arrives from one address (a proxy that forwards none).
    - any other browser, which falls under one of three counts of KIND_FAILS per window: a network with a
      wrong try on the name in the last hour ("failed"), a network with none ("new"), or a client the door
      sees no network for ("none": a tailnet or private address). Whoever fails from a network moves from
      "new" to "failed" for that hour. So a stranger with a few addresses spends "failed" and a little of
      "new", and the person, on a network or at an address the stranger does not share, is under another
      count.

    A network (wide_network_of) also earns a wait of its own on the name, which grows with every wrong try
    (DELAY_*) and slows nobody else.

    So a username takes at most USERNAME_FAILS wrong tries per window from all strangers together, 4,320 a
    day as before, and fewer than 300 a day from any one network or known browser. Keeping out a person
    whose browser the door does not know now takes KIND_FAILS networks every window that have had no wrong
    try on the name for an hour, 60 networks an hour in turn (an IPv6 /48 is one network), where three
    addresses did it before; a person on a known browser cannot be kept out by anyone else. A person who
    mistyped their own password on a browser the door does not know is among the networks that failed for
    the hour after.

    The counts are a bound only while their rows are kept. Pushing a username's rows out of the tables takes
    thousands of counted tries on other names, each of which costs its network one of its own 10 per window.

    One lock holds each decision whole, and a try is counted as wrong before it is checked (take) and given
    back when it was not (give_back), so tries made at the same moment cannot all pass."""

    def __init__(self, window_s: float = 600.0, max_keys: int = 4096, clock=time.monotonic):
        self.window_s, self.max_keys, self.clock = window_s, max_keys, clock
        self._waits: "dict[tuple[str, str], tuple[int, float]]" = {}   # (name, place) -> (wrong tries, last at)
        self._counts: "dict[tuple[str, str], list[float]]" = {}        # (name, kind of place) -> times
        self._lock = threading.Lock()

    @staticmethod
    def wait_after(wrong: int) -> float:
        """The seconds between a place's ``wrong``-th wrong try in a row on a name and its next try."""
        return 0.0 if wrong <= DELAY_FREE else float(min(2 ** (wrong - DELAY_FREE - 1), DELAY_MAX_S))

    def take(self, name: str, place: str, known: bool = False) -> "tuple[float, tuple | None]":
        """Count one try of ``name`` as wrong: (0, what give_back takes). Or (the seconds to wait, None),
        counting nothing: the place's own wait is not over, or the count it falls under is spent. ``place``
        is a network, '' for a client the door sees no network for, or with ``known`` a browser's id."""
        now = self.clock()
        with self._lock:
            wait = self._waits.pop((name, place), None)
            if wait is not None and now - wait[1] >= DELAY_FORGET_S:
                wait = None
            if wait is not None:
                self._waits[name, place] = wait                    # and it is the most recent key again
                left = wait[1] + self.wait_after(wait[0]) - now
                if left > 0:
                    return left, None
            kind = None if known else "none" if not place else "failed" if wait is not None else "new"
            if kind is not None:
                times = [t for t in self._counts.pop((name, kind), ()) if now - t < self.window_s]
                if times:
                    self._counts[name, kind] = times
                if len(times) >= KIND_FAILS:
                    return times[0] + self.window_s - now, None
                self._counts[name, kind] = times + [now]
            if place:                                # the clients with no network share a count, and no wait
                self._waits[name, place] = ((wait[0] if wait else 0) + 1, now)
            for table in (self._waits, self._counts):
                while len(table) > self.max_keys:
                    del table[next(iter(table))]
            return 0.0, (kind, now, wait[1] if wait else None)

    def give_back(self, name: str, place: str, taken: tuple, right: bool) -> None:
        """The try ``take`` counted was no wrong one: the password was ``right``, which starts the place
        over on the name, or it was never checked (a captcha was needed or the door was busy hashing)."""
        kind, at, previous = taken
        with self._lock:
            times = self._counts.get((name, kind))
            if times and at in times:
                times.remove(at)
                if not times:
                    del self._counts[name, kind]
            wait = self._waits.pop((name, place), None)
            if wait is not None and not right and wait[0] > 1:
                # A refusal cannot restart an elapsed wait or rewind a later try's clock.
                last = previous if wait[1] == at and previous is not None else wait[1]
                self._waits[name, place] = (wait[0] - 1, last)

    def forget(self, name: str) -> None:
        """Drop everything kept for ``name`` (a deleted person's username, so whoever takes it next starts
        with none)."""
        with self._lock:
            for table in (self._waits, self._counts):
                for key in [k for k in table if k[0] == name]:
                    del table[key]
