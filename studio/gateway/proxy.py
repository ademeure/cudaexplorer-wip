#!/usr/bin/env python3
"""Hardened public reverse proxy for the loopback-only dev UIs (sass-isa viewer,
kernelscope serve): non-default port, a secret path prefix (everything else is a blank
404), constant-time HTTP basic auth and TLS. Config comes from gateway.env (gitignored).

The proxied apps can compile code and run kernels on GPUs, so anyone holding both the
prefix and the credentials can do the same: treat them like an SSH key.

Apps mount under /<prefix>/<app>/, but the ISA viewer (the app "viewer") under /<prefix>/isa/ (_MOUNTS); an
injected shim keeps their absolute /api/... calls inside the mount. Stdlib only.

kg-edge, the same gateway in Rust (kg-edge/), runs in this process's place unless gateway.env says GW_EDGE=0
(_edge_binary, at the end of this file). The Python gateway is LEGACY: this file is to shrink to that launcher once kg-edge has
replaced it everywhere.
"""

from __future__ import annotations

import base64
import binascii
import gzip
import hashlib
import hmac
import html
import http.client
import ipaddress
import json
import math
import os
import posixpath
import threading
import time
import re
import select
import signal
import socket
import ssl
import stat
import sys
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import quote, unquote, urlsplit

HERE = Path(__file__).resolve().parent


def _private_holder(mode: int, owner: int, me: int) -> bool:
    """Whether a secret file of ``mode``, owned by ``owner``, is as it should be for a gateway running as ``me``: a
    regular file that is ``me``'s with no group or other bits (mode 600 or less, as setup.sh writes it), or root's with
    at most read for its group (mode 640 or less, as a service install keeps it for a gateway in that group). kg-edge's
    config.rs secret_file_ok is the same rule."""
    if not stat.S_ISREG(mode):
        return False
    return (owner == me and not mode & 0o077) or (owner == 0 and not mode & 0o037)


def _not_private(path) -> str:
    """What gateway.env and key.pem should be, said when one is not; kg-edge's config.rs not_private says the same."""
    return (f"{path} should be a regular file, not a link, that only its owner may read (chmod 600), or root's file "
            "that only the gateway's group may also read (chown root:<that group>, chmod 640); the gateway reads it "
            "anyway, and setup.sh refuses it")


def _read_secret(path: Path, warn: bool = True) -> bytes:
    """gateway.env's or key.pem's bytes. One that is a link, or that other users could read or change
    (_private_holder), is still read, with one WARNING line naming the fix unless ``warn`` is False, so a running
    gateway keeps serving after an update; setup.sh refuses such a file (README.md, "Use it"). Raises SystemExit,
    naming the file and never anything it holds, when it is missing or is not a regular file."""
    link = path.is_symlink()
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK)
    except FileNotFoundError:
        raise SystemExit(f"missing {path}; run ./setup.sh first") from None
    except OSError as e:
        raise SystemExit(f"cannot read {path}: {e.strerror}") from None
    st = os.fstat(fd)
    if not stat.S_ISREG(st.st_mode):         # before open(), which would refuse a directory naming only the fd
        os.close(fd)
        raise SystemExit(f"{path} is not a regular file")
    if warn and (link or not _private_holder(st.st_mode, st.st_uid, os.geteuid())):
        print(f"WARNING: {_not_private(path)}", file=sys.stderr, flush=True)
    with open(fd, "rb") as f:
        return f.read()


def _load_env(path: Path | None = None, warn: bool = True) -> dict:
    path = path or (HERE / "gateway.env")
    env = {}
    for lineno, line in enumerate(_read_secret(path, warn).decode().splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if "=" not in line:
            raise SystemExit(f"bad {path.name}:{lineno}: expected KEY=value")
        k, _, v = line.partition("=")
        key = k.strip()
        if not re.fullmatch(r"[A-Z][A-Z0-9_]*", key):
            raise SystemExit(f"bad {path.name}:{lineno}: invalid key {key!r}")
        env[key] = v.strip()
    return env


#: The values older releases shipped filled in in gateway.env.example, which every reader of the repository knows
#: (lib.sh:warn_example_values holds the same list for setup.sh and funnel.sh).
OLD_EXAMPLE_VALUES = {"GW_PREFIX": "deadbeefcafe0123456789ab", "GW_USER": "a1b2c3",
                      "GW_PASS": "some-generated-password", "GW_ACTOR_KEY": "another-generated-secret"}


def _warn_example_values(cfg: dict) -> None:
    """Say loudly which of OLD_EXAMPLE_VALUES ``cfg`` still holds. A live gateway keeps starting with them, as an
    installed one runs this file with no start.sh, until its owner makes new values."""
    old = [key for key, value in OLD_EXAMPLE_VALUES.items() if cfg.get(key) == value]
    if old:
        print(f"WARNING: gateway.env still holds the published example's value of {' '.join(old)}, which anyone "
              "who has read the repository knows. Replace each with a new random value as setup.sh makes them "
              "(a setting not named here keeps its value), then restart the gateway and "
              "the serve it signs for.", file=sys.stderr, flush=True)


CFG: dict = {}
PORT = 0
PREFIX = ""
USER = ""
PASS = ""
# Key for the signed identity header (GW_ACTOR_KEY); empty derives it from GW_PASS.
ACTOR_KEY = ""
BIND = "0.0.0.0"
BACKENDS: dict = {}
# GW_LINEINFO_DOOR=1: the lineinfo app is a self-host install's door (studio/cloud/frontdoor.py),
# which does its own sign-in. GW_LINEINFO_PUBLIC=1: start.sh runs lineinfo as a public serve.
# Either one closes the lineinfo app's /mcp at the gateway (_mcp_blocked).
LINEINFO_DOOR = False
LINEINFO_PUBLIC = False
# GW_LINEINFO_PREVIEW=1, which needs GW_LINEINFO_DOOR=1: a visitor, who has neither Basic nor a door's session,
# reaches the door's paths too, and the door shows them its preview snapshot and refuses everything else
# (Handler._visitor; studio/cloud/door_preview.py).
LINEINFO_PREVIEW = False
MAX_REQUEST_BODY = 8 * 1024 * 1024
# Idle bound between requests (and while headers arrive) versus the in-flight transfer deadline.
IDLE_TIMEOUT = 60.0
ACTIVE_TIMEOUT = 300.0
# Total budget for one request line and its headers: IDLE/ACTIVE are inactivity bounds, and a
# client sending a byte every 59 s would otherwise hold a handler indefinitely.
HEADER_DEADLINE = 20.0
# The upstream wait must outlast the serve's longest op (a ktime: KSCOPE_KTIME_TIMEOUT_MAX_S
# plus its kill grace) so the serve's own 504 reaches the client instead of a bare 502.
KTIME_TIMEOUT_MAX_DEFAULT_S = 1800.0
KTIME_REPLY_GRACE_S = 10.0
_UPSTREAM_MARGIN_S = 120.0


def upstream_timeout_s() -> float:
    """The serve's ktime maximum plus kill grace plus a margin, never under 1800 s."""
    raw = os.environ.get("KSCOPE_KTIME_TIMEOUT_MAX_S", "").strip()
    try:
        ktime_max_s = float(raw) if raw else KTIME_TIMEOUT_MAX_DEFAULT_S
    except ValueError:
        ktime_max_s = KTIME_TIMEOUT_MAX_DEFAULT_S
    if not math.isfinite(ktime_max_s) or ktime_max_s <= 0:
        ktime_max_s = KTIME_TIMEOUT_MAX_DEFAULT_S
    return max(1800.0, ktime_max_s + KTIME_REPLY_GRACE_S + _UPSTREAM_MARGIN_S)


_UPSTREAM_TIMEOUT_S = upstream_timeout_s()
# ThreadingHTTPServer has no ceiling and the timeouts are inactivity
# bounds, so a dribbling scanner could pin unbounded threads. Above the cap
# a connection closes at accept, before TLS; a browser needs ~6 per tab.
MAX_CONNECTIONS = int(os.environ.get("GW_MAX_CONNECTIONS", "64") or 64)
# One address may hold this many of them, so a client that never authenticates cannot take them
# all: 16, or half of a smaller global cap; a browser holds about 6 per host across all its
# tabs. Loopback is exempt, because behind Tailscale Funnel every client is 127.0.0.1.
MAX_PER_ADDRESS = int(os.environ.get("GW_MAX_PER_ADDRESS", "") or min(16, max(1, MAX_CONNECTIONS // 2)))
# Connections closed at accept are counted by the cap that closed them, and a log line gives the counts:
# at once for the first close after a quiet spell, then at most this often while closes go on
# (GatewayServer._closed_at_accept), so the owner sees a burst the caps turn away.
_CLOSED_LOG_S = 60.0
_DIGITS = re.compile(r"[0-9]+")


def _length_value(digits: str) -> int:
    """A Content-Length that _DIGITS matches, as a number: past 18 digits, leading zeros aside, it is more than any
    limit here, so it counts as 10**18 and gets the answer any body too long gets (int() refuses 4,300 digits)."""
    digits = digits.strip().lstrip("0") or "0"
    return int(digits) if len(digits) <= 18 else 10**18
# The two paths served without the Basic credentials: a KernelBox bundle at the KernelScope
# server's secret path, lineinfo/kbox/bundle/<token>/<sha256>.tar.gz, and its install script,
# lineinfo/kbox/script/<token>/<sha256>/kbox_install.py (lineinfo/lineinfo/... when lineinfo is a
# door), which a person's own terminal fetches for "Your Modal GPU" (uv run). The token is
# the capability, because the sha256 is public: the gateway passes the path only when its token is
# the one in GW_KBOX_BUNDLE_TOKEN_FILE (the serve's own KSCOPE_KBOX_BUNDLE_TOKEN_FILE), and the
# request goes unsigned. Without that file no path passes, and a wrong token is any other path.
_PUBLIC_BUNDLE = re.compile(
    r"/lineinfo((/lineinfo)?/kbox/(?:bundle/([0-9a-f]{64})/[0-9a-f]{64}\.tar\.gz"
    r"|script/([0-9a-f]{64})/[0-9a-f]{64}/kbox_install\.py))")
BUNDLE_TOKEN = ""

# The door's own sign-in (GW_LINEINFO_DOOR only). The door's join page, lineinfo/_kg/join, and its
# sign-in page, lineinfo/_kg/login, pass without Basic: a GET serves the page, and a POST trades an
# invite's code (from the URL fragment, which never reaches us), a username and a password, or the
# owner's code or token for the door's kg_session cookie. That cookie then stands in for Basic on the
# door's own paths, once the door's GET /_kg/gate says it is a session of the door's (204). A browser
# with neither gets the guest IDE or sign-in, never a Basic prompt. A door that does not answer the
# gate has said neither, so that request gets a 503 to come back shortly (Handler._gate_unanswered).
_JOIN_PATH = "/lineinfo/_kg/join"
_LOGIN_PATH = "/lineinfo/_kg/login"
_LINE_PATH = "/lineinfo/_kg/line"
_CHALLENGE_PATH = "/lineinfo/_kg/challenge"
_JOIN_MAX_BODY = 4096
# The game's script and small POSTs pass unsigned. Playing a round spends no sign-in attempt.
# The sign-out, lineinfo/_kg/logout: the gate
# turns a request away also when it cannot ask the door (down or slow, a 503; an address out of gate
# questions) and for a suspended person, and a sign-out stopped here never ends the session or expires its
# cookie. The temporary account, lineinfo/_kg/temporary, only on a gateway that shows visitors the preview
# (LINEINFO_PREVIEW), because anywhere else its session would stand in for Basic for someone with no login: a visitor
# has no session to show the gate, and the door makes one only on a door whose preview is public, from its own page,
# counted against the visitor's network as a sign-up is (studio/cloud frontdoor.py Door._temporary).
_LOGOUT_PATH = "/lineinfo/_kg/logout"
_TEMPORARY_PATH = "/lineinfo/_kg/temporary"
# Failed join and sign-in POSTs per client address, counted together: past the limit within the
# window, that address's POSTs to both get 429 without reaching the door, so a password is guessed
# no faster than an invite's code. The table keeps the most recent addresses only.
_JOIN_FAIL_LIMIT = 10
_JOIN_FAIL_WINDOW_S = 600.0
_JOIN_FAIL_MAX_ADDRS = 4096
_JOIN_FAILS: dict = {}           # address -> monotonic times of its recent failures, oldest first
_JOIN_LOCK = threading.Lock()
# Wrong Basic logins (Handler._basic, _BasicTries), counted as studio/cloud's door_logins.NameTries counts wrong
# passwords, by username and by the client address a try comes from, for the addresses the gateway counts (_counted).
# A loopback peer is never counted, because a forwarder there gives all its clients its own address, so the limit
# belongs in the forwarder. No header names the address: the gateway reads no forwarding header. The rules, each with
# the door's or the join's numbers:
# - per address and username, the first _BASIC_FREE wrong tries are free, then each doubles the wait before that
#   address's next try on the name, from 1 s up to _BASIC_WAIT_MAX_S; a right password, or _BASIC_FORGET_S with no
#   wrong try, starts it over (door_logins' DELAY_FREE, DELAY_MAX_S and DELAY_FORGET_S).
# - per address over all usernames, _JOIN_FAIL_LIMIT wrong tries in _JOIN_FAIL_WINDOW_S, so a new username does not
#   start an address over.
# - per username, _BASIC_NAME_FAILS wrong tries in that window from addresses that already had a wrong try on it in
#   the last _BASIC_FORGET_S (door_logins.USERNAME_FAILS, its "failed" kind). An address with no wrong try of its own
#   on the name is never held by it, so nobody can keep the owner out from another address.
# - a wrong password that repeats the one its address last got wrong on the name, within _BASIC_FORGET_S of that
#   wrong try, counts in none of these, right logins in between included, so a tab that keeps sending the password
#   from before a change counts once, beside a tab that has the new one. Only a 128-bit keyed tag of that last wrong
#   password is kept, in memory, and the next try from any counted address after its _BASIC_FORGET_S deletes it.
# Each try is decided whole under one lock, its compare included, so tries sent at once count as tries in a row.
_BASIC_FREE, _BASIC_WAIT_MAX_S, _BASIC_FORGET_S = 3, 600.0, 3600.0
_BASIC_NAME_FAILS = 30
_BASIC_MAX_KEYS = 4096           # in each of _BasicTries' three tables
# The door's positive gate answers, keyed by the sha256 of the Cookie header so no cookie is kept;
# a negative answer is never cached, so a signed-out or revoked cookie fails on its next request.
_GATE_TTL_S = 30.0
_GATE_TIMEOUT_S = 5.0
_GATE_CACHE_MAX = 1024
_GATE_CACHE: dict = {}           # sha256 hex -> (monotonic expiry, account), oldest first
_GATE_LOCK = threading.Lock()
# At most this many gate calls are in flight at once, half of the connection cap, so a door that answers slowly holds
# at most half of the gateway's connections in them. Past it a request whose session has no confirmation from the last
# _GATE_TTL_S gets the 503 of a door that did not answer, at once (_person_session; kg-edge config.rs gate_asking_max).
_GATE_ASKING_MAX = max(1, MAX_CONNECTIONS // 2)
_gate_asking = 0                 # gate calls in flight, under _GATE_LOCK
_KG_SESSION = re.compile(r"(?:^|;)\s*kg_session=")
# The accounts a door's gate names in X-KG-Account (frontdoor.py Door._gate): its owner, or guest-<id> for a person,
# whose id is door_people.PERSON_ID_RE's. A 204 that names none comes from an older door, and one
# that names any other value from a door whose ids this gateway does not know; either way the session is then its
# own account, "cookie:<the sha256 of its kg_session value>" (_person_session).
_GATE_ACCOUNT = re.compile(r"owner|guest-p[a-z2-7]{12}")
# The door's answers to whether it shows a visitor its preview (_preview_admits), keyed by the sha256 of the
# visitor's kg_preview cookie ('' for none) and fresh for _PREVIEW_TTL_S less _PREVIEW_GRACE_S, a no as well as a
# yes. The answer for no cookie is never pushed out for another, so a crowd without a cookie shares it and asks the
# door again only when it has no fresh one, with at most _PREVIEW_ASKING_MAX calls at once. Every call is counted
# against its address (except where _counted counts no address). A no other than the one for no cookie never pushes
# out a yes that still stands (_preview_push_out). A yes the door has since taken back (an invite used up, withdrawn
# or expired) lets a visitor reach the door for at most _PREVIEW_TTL_S, and the door refuses them itself. The
# gateway learns the door's preview mode only from these answers.
_PREVIEW_COOKIE = "kg_preview"
_PREVIEW_TTL_S = 30.0
_PREVIEW_GRACE_S = 5.0          # the last part of an answer's _PREVIEW_TTL_S, used only while the gate is busy
_PREVIEW_GATE: dict = {}         # sha256 hex -> (monotonic end of freshness, the door's answer), oldest first
_NO_PREVIEW_COOKIE = hashlib.sha256(b"").hexdigest()   # the answer for no cookie: never dropped for another

# A visitor's requests (GW_LINEINFO_PREVIEW). The door answers a visitor from a snapshot in its memory and counts
# them by address itself, but every request it refuses still costs it a parse and a reply, so the gateway counts a
# visitor's requests too: at most _VISITOR_LIMIT per address in a window of _VISITOR_WINDOW_S, the door's own
# numbers (door_preview.VISITS and WINDOW_S), because a first visit loads about 250 files. A request with a
# kg_session cookie the gate has not confirmed lately (_GATE_CACHE) costs the door a gate call, and those are
# counted in their own window: at most _GATE_ASK_LIMIT per address. A call that confirms a person, or that finds the
# door down, is given back, so only forged, stale or signed-out cookies, and a door too slow or failing, use them
# up. Past the limit the gate is still asked, so a real person is still told apart from a forged session,
# but each call is paid for with one of the address's visitor requests, given back on the same terms, and a cookie
# the gate refuses goes the visitor's way, counted once. So a forged cookie costs what a visitor's request
# costs and gets what a visitor gets: a seat, the visitor's deadlines and body caps, and only the visitor's paths.
# A real person is never counted, and a crowd has to spend the gate calls and the visitor requests, as it would
# with no cookie, before a person there whose confirmation has lapsed gets the 429. _take mirrors
# door_preview.Visits rather than importing it, because proxy.py runs alone on the standard library: one small list
# per address, [window start, count], since a visitor makes hundreds of requests and _JOIN_FAILS keeps a time for
# each; a table keeps the newest _VISITOR_MAX_ADDRS addresses.
_VISITOR_LIMIT = 3000
_GATE_ASK_LIMIT = 300
_VISITOR_WINDOW_S = 600.0
_VISITOR_MAX_ADDRS = 4096
_VISITS: dict = {}               # address -> [monotonic start of its window, visitor requests in it], oldest first
_GATE_ASKS: dict = {}            # address -> [monotonic start of its window, unconfirmed gate calls], oldest first
_COUNTS_LOCK = threading.Lock()
_SINGLE_RESPONSE_HEADERS = frozenset({"strict-transport-security", "access-control-allow-origin"})
# The gate calls about the preview (_preview_admits) have a budget of their own, so that link visitors and made-up
# kg_preview cookies never spend the gate calls a signed-in person at the same address needs (_GATE_ASKS): past
# those, each call about the person's session would cost one of the address's visitor requests. A call the door
# answers yes is given back, as one that confirms a person is, so only the calls it answers no, or does not answer,
# use them up. At most _PREVIEW_ASKING_MAX of them are in flight at once: each holds its request's connection while
# the door answers, before any visitor seat is taken, so a slow door and a crowd of misses would otherwise hold
# every connection of the gateway. While that many are in flight, a request with no fresh answer gets a no at once,
# unless it has a yes from the last _PREVIEW_TTL_S.
_PREVIEW_ASK_LIMIT = 300
_PREVIEW_ASKS: dict = {}         # address -> [monotonic start of its window, preview gate calls said no], oldest first
_PREVIEW_ASKING_MAX = 4
_PREVIEW_ASKING = threading.BoundedSemaphore(_PREVIEW_ASKING_MAX)
# The door paths a visitor's request may name, besides the door's root: the door's snapshot bases, which mirror
# door_preview.BASES, and /isa/, the ISA viewer's new base there, let through ahead of the door's own move to it
# (until then the door refuses a visitor there as signed out). Only these, spelled exactly as the door matches
# them, pass, so that a visitor never reaches the door's own pages (/_kg/...: sign-in, join, account, console, API),
# whose limits the gateway keeps on their exact paths only (_join), nor the KernelBox bundle path, which keeps its own
# rules (_public_bundle).
_VISITOR_BASES = ("/lineinfo/", "/isa/", "/viewer/")
_PRINTABLE = re.compile(r"[\x21-\x7e]*")      # all http.client will put in a request line
# The largest body a visitor may POST. It mirrors door_preview.MAX_BODY, the largest body the door reads from a
# visitor (the page's reads are a few hundred bytes of JSON), so a larger one is refused here without reading it.
_VISITOR_MAX_BODY = 16 * 1024
# On a door whose preview lets visitors build, a visitor's build and its two SASS columns post one file's source: on
# these paths alone the cap is door_preview.MAX_BUILD_BODY, the most the door reads of them (door_preview.GUEST_PATHS).
_VISITOR_BUILD_PATHS = ("/lineinfo/api/guest_build", "/lineinfo/api/sass_pane", "/lineinfo/api/sass_pipes")
_VISITOR_BUILD_MAX_BODY = 96 * 1024
# A build or a pane read whose JSON is over that comes gzipped (Content-Encoding: gzip), and the door reads up to
# door_preview.MAX_PACKED_BODY of one, so a visitor can build every link the store keeps; the gateway lets as much through
# (kg-edge: config.rs VISITOR_PACKED_MAX_BODY).
_VISITOR_PACKED_PATHS = ("/lineinfo/api/guest_build", "/lineinfo/api/sass_pane")
_VISITOR_PACKED_MAX_BODY = 960 * 1024
# Visitors share the gateway's MAX_CONNECTIONS with everyone, so they may hold only a few of them once their request
# line is read. A connection takes one of the visitor seats (GW_VISITOR_CONNECTIONS, 16 by default) for a preview
# request it forwards and keeps it between such requests; any other request on it (the prefix root, a join, a
# sign-in, Basic, a person's session, a refusal) gives the seat back before it is handled, and a seat held
# _VISITOR_SEAT_S closes its connection after the next reply (Handler._route). When every seat is taken, one of half
# as many passing places serves a single request and then closes the connection, and as many visitors again may
# wait up to _VISITOR_PASS_WAIT_S for one; anyone else gets a 503 at once (GatewayServer, Handler._visitor). Seats,
# passing places and waiters together are at most half of MAX_CONNECTIONS (_configure). A seated connection waits
# for its next request only _VISITOR_IDLE_TIMEOUT, not IDLE_TIMEOUT, so an idle visitor gives its seat back soon, and
# one address holds at most _VISITOR_SEATS_PER_ADDRESS seats, a browser's worth, when the gateway can tell addresses
# apart (_counted); its other requests pass.
_VISITOR_SEATS = 16
_VISITOR_IDLE_TIMEOUT = 5.0
_VISITOR_SEAT_S = 30.0
_VISITOR_SEATS_PER_ADDRESS = 6
_SEATED: dict = {}               # address -> visitor seats its connections hold (counted addresses only)
_SEATED_LOCK = threading.Lock()
# A visitor's request must arrive whole within _VISITOR_BODY_S of its head, and its reply must be written within
# _VISITOR_REPLY_S of its first byte, so a client that sends or reads slowly cannot keep a seat or a passing place.
# A person's request body, one let in by the door's cookie, must arrive within _VISITOR_BODY_S and one second more for
# each _PERSON_BODY_BYTES_PER_S it declares (_person_body_s), so one account cannot hold connections by sending bodies
# slowly. Everything else keeps ACTIVE_TIMEOUT, an inactivity bound.
_VISITOR_BODY_S = 10.0
_VISITOR_REPLY_S = 30.0
# The rate is the slowest link the web UI plans for: kboxlink.js gives a 4 MiB answer part 120 s, about 0.3 Mbit/s,
# and such a body gets 138 s here. Each read still waits at most IDLE_TIMEOUT (_DeadlineReader).
_PERSON_BODY_BYTES_PER_S = 32 * 1024
# A visitor who finds no seat waits up to _VISITOR_PASS_WAIT_S for a passing place, which a request frees within
# milliseconds, rather than getting a 503 at once: a browser does not retry a script, so one 503 breaks the page.
# A waiter holds its connection and thread for at most that long, and no more may wait than there are passing places.
_VISITOR_PASS_WAIT_S = 1.0
# A person's requests, counted by the account the door's gate confirmed their cookie as (_person_session), from every
# address, loopback's too: behind Funnel every client is 127.0.0.1, but an account is one person's. At most
# _ACCOUNT_REQUESTS_MAX of an account's requests are handled at once, and at most _ACCOUNT_WAITERS_MAX more wait up to
# _ACCEPT_WAIT_S for a place, as a new connection past an address's cap waits; a request past both gets a 503 at once,
# and a waiter that finds no place in time gets it then (Handler._take_account_place, _try_again_soon). Behind Funnel
# Tailscale opens one connection to the gateway for each request in flight, so a cold page load can send well over a
# hundred requests at once, and a browser does not retry a script that got a 503. The waiters are MAX_CONNECTIONS less
# a quarter of it rounded down, less the cap, and at least one (160 at 256, 16 at the default 64), so the requests of
# one account that hold a place or wait for one leave a quarter of MAX_CONNECTIONS, rounded down, clear of them. What
# is bounded is those requests, not the account's connections: one idle between requests, or one whose request is
# still arriving or still being confirmed, counts only against MAX_CONNECTIONS and MAX_PER_ADDRESS. The cap
# is 32, or half of a smaller MAX_CONNECTIONS, whatever MAX_PER_ADDRESS says: three tabs' long polls (up to 9) and a
# linked-GPU operation with its answer parts (about 3) leave 20 places for a page load's burst. kg-edge's config.rs
# account_requests_max and account_waiters_max are the same.
_ACCOUNT_REQUESTS_MAX = max(1, min(32, MAX_CONNECTIONS // 2))
_ACCOUNT_WAITERS_MAX = max(1, MAX_CONNECTIONS - MAX_CONNECTIONS // 4 - _ACCOUNT_REQUESTS_MAX)
_ACCOUNT_REQUESTS: dict = {}     # account -> its _AccountRequests, under _ACCOUNT_FREED
_ACCOUNT_FREED = threading.Condition()       # notified when a request gives its account's place back


class _AccountRequests:
    """One account's requests: how many hold one of its places, and how many wait for one."""

    __slots__ = ("held", "waiting")

    def __init__(self):
        self.held = 0
        self.waiting = 0


def _person_body_s(length: int) -> float:
    """How long a person's request body of ``length`` bytes may take to arrive, in all: about 4 and a half minutes at
    the 8 MiB most (kg-edge router.rs person_body_time)."""
    return _VISITOR_BODY_S + length / _PERSON_BODY_BYTES_PER_S


# The peer address of Tailscale Funnel's front, which opens its own connection to the gateway at 127.0.0.1
# (funnel.sh: `tailscale funnel ... https+insecure://127.0.0.1:<port>`). Linux gives a connection to 127.0.0.1 the
# source 127.0.0.1 unless the program binds another, so every Funnel client has it. It is public, as BIND is,
# because the door's tests in studio/cloud set it.
FRONT_PEER = "127.0.0.1"


def _counted(addr: str) -> bool:
    """Whether the counts by client address (failed joins and sign-ins, wrong Basic logins, visitors' requests, gate
    calls and seats) apply to ``addr``. A forwarder on this box that connects from its own address, as Funnel's front
    does, gives all its clients that address, and one count for them all would let any of them use up everyone's. So
    two kinds of peer are never counted. One is 127.0.0.1 (FRONT_PEER) or ::1, on any bind, because Funnel's front
    connects from 127.0.0.1, as does any other forwarder here whose connections come from a loopback address (this
    gateway listens on IPv4 alone, so ::1 is for kg-edge's rule, config.rs counted_addr). The other is, as before, any
    127.x peer of a gateway whose GW_BIND is a 127.x address. Every other peer address keeps its count. What still
    bounds the clients left uncounted, and what does not, is in the README's paragraphs on Funnel's front."""
    if addr in (FRONT_PEER, "::1"):
        return False
    return not (BIND.startswith("127.") and addr.startswith("127."))


def _take(table: dict, addr: str, limit: int) -> "list | None":
    """Count one request from ``addr`` in ``table`` and give back the row of the window it was counted in, which
    _give_back takes, or None when that window already holds ``limit``. Its entry moves to the end, so the cap drops
    the address seen longest ago."""
    now = time.monotonic()
    with _COUNTS_LOCK:
        row = table.pop(addr, None)
        if row is None or now - row[0] >= _VISITOR_WINDOW_S:
            row = [now, 0]
        table[addr] = row
        while len(table) > _VISITOR_MAX_ADDRS:
            del table[next(iter(table))]
        if row[1] >= limit:
            return None
        row[1] += 1
        return row


def _give_back(row: list) -> None:
    """Give back one count to the window ``row`` that _take counted it in: the gate call it was taken for confirmed a
    person, or said the door shows its preview to that cookie. A window that has ended since keeps its count, so a
    late refund never takes one from the window after it."""
    with _COUNTS_LOCK:
        if row[1]:
            row[1] -= 1


def _join_failed(addr: str, limit: "int | None" = None) -> bool:
    """Count one failed join or sign-in for ``addr``, or with ``limit`` count it only when ``addr``
    has failures to spare, and say whether it was counted. Its entry moves to the end, so the cap
    drops the address that failed longest ago."""
    now = time.monotonic()
    with _JOIN_LOCK:
        times = [t for t in _JOIN_FAILS.pop(addr, ()) if now - t < _JOIN_FAIL_WINDOW_S]
        counted = limit is None or len(times) < limit
        if counted:
            times.append(now)
        if times:
            _JOIN_FAILS[addr] = times[-_JOIN_FAIL_LIMIT:]
        while len(_JOIN_FAILS) > _JOIN_FAIL_MAX_ADDRS:
            del _JOIN_FAILS[next(iter(_JOIN_FAILS))]
        return counted


def _join_refund(addr: str) -> None:
    """Give back the newest count of ``addr``: the POST it was taken for did not fail."""
    with _JOIN_LOCK:
        times = _JOIN_FAILS.get(addr)
        if times:
            times.pop()
            if not times:
                del _JOIN_FAILS[addr]


def _ns(seconds: float) -> int:
    """``seconds`` in whole nanoseconds, so _BasicTries does its time arithmetic in integers as kg-edge's Durations do.
    The timestamps it takes differences of are still floats from time.monotonic(), so _ns cannot recover bits they
    have lost. A difference of an hour or less, which every boundary here is, comes out exact while the clock is
    under about 2^22 s, about 48 days of uptime; past that it can be off by a nanosecond, and by a few more as the
    clock grows, so a try within those nanoseconds of an exact tie or the exact hour can get a Retry-After 1 s apart
    from kg-edge's, or be held by one gateway and not the other."""
    return round(seconds * 1e9)


class _BasicTries:
    """A gateway's counts of wrong Basic logins, by the rules at _BASIC_FREE, in door_logins.NameTries' shape (proxy.py
    runs on the standard library alone, so it cannot import it). Each try is decided in one step under one lock
    (decide): its holds, then, when none holds it, its password's compare, then the outcome recorded. So tries sent at
    the same moment are held exactly as tries sent one after another, and no try is ever counted before its compare is
    known. Each table keeps at most _BASIC_MAX_KEYS keys, dropping the one used longest ago, and the counts live in
    memory, so a restart forgets them. kg-edge's state.rs BasicTries is the same.

    It also keeps the log line's counts (log): one line, never naming an address or a username, on the accept cap's
    terms (GatewayServer._closed_at_accept): at once after a quiet _CLOSED_LOG_S, then at most once in each
    _CLOSED_LOG_S while tries go on, written by a timer, and the last counts at close. The same lock guards those
    counts, but log, _log_later and close hold it only to count and to take a line or claim the timer: they start
    the timer, cancel it and write the line after letting it go."""

    def __init__(self):
        self._waits: dict = {}      # (name, address) -> (wrong tries in a row on the name from it, the last's time)
        self._counts: dict = {}     # ("address", address) or ("name", name) -> times of its wrong tries in the window
        # (name, address) -> (the _wrong_tag of its last counted wrong password, that try's time), oldest first: a tag
        # is set only by a counted wrong try and never moved, so _forget_tags drops the old ones from the front
        self._tags: dict = {}
        self._tag_key = os.urandom(32)      # _wrong_tag's key, made at start and kept in memory only
        self._lock = threading.Lock()
        self._wrong = self._held = 0        # since the last log line
        self._quiet_until = 0.0             # no other line before this monotonic time
        self._timer = None                  # the timer that writes the next line, while one is due
        self._closing = False

    @staticmethod
    def wait_after(wrong: int) -> float:
        """The seconds between an address's ``wrong``-th wrong try in a row on a name and its next try."""
        return 0.0 if wrong <= _BASIC_FREE else float(min(2 ** (wrong - _BASIC_FREE - 1), _BASIC_WAIT_MAX_S))

    @staticmethod
    def retry_after(hold_ns: int) -> int:
        """The Retry-After of a hold of ``hold_ns`` nanoseconds: rounded to whole milliseconds, half up, then up to
        whole seconds, at least 1 (kg-edge's state.rs basic_retry_after is the same)."""
        ms = (hold_ns + 500_000) // 1_000_000
        return max(1, -(-ms // 1000))

    def _wrong_tag(self, password: str) -> bytes:
        """A wrong login's password tag, which tells a repeat of the last wrong one from a new one: the first 128 bits
        of its HMAC-SHA256 under a key made at start and kept in memory only, so no table holds a password, or a hash
        that a guess could be checked against away from this process. It is never logged (kg-edge's state.rs
        basic_wrong_tag)."""
        return hmac.digest(self._tag_key, password.encode(), "sha256")[:16]

    def _forget_tags(self, now: float) -> None:
        """Drop each tag whose wrong try is _BASIC_FORGET_S old, when that try is forgotten as its address's run on
        the name is. The oldest are at the front (_tags), so one pass from there finds them all."""
        old = []
        for key, (_, at) in self._tags.items():
            if _ns(now - at) < _ns(_BASIC_FORGET_S):
                break
            old.append(key)
        for key in old:
            del self._tags[key]

    def _window(self, key, now: float) -> list:
        """The times of ``key`` still in the window, kept as its count and made the most recent key."""
        times = [t for t in self._counts.pop(key, ()) if _ns(now - t) < _ns(_JOIN_FAIL_WINDOW_S)]
        if times:
            self._counts[key] = times
        return times

    def decide(self, name: str, address: str, password: str, password_ok) -> "str | int":
        """Decide one try of the username whose hash is ``name``, with ``password``, from ``address``: the Retry-After
        seconds when a rule holds the address, from the longest of its holds, without calling ``password_ok``; else
        "ok" or "wrong", from ``password_ok()``, the constant-time compare. A wrong try is counted in its address's
        window, and in the username's when the address had already failed on it, and grows its address's run on the
        name, unless its password is the one the address last got wrong on the name in the last _BASIC_FORGET_S, right
        logins in between included: such a repeat is "wrong" and counted nowhere, so a tab that keeps sending a
        password from before a change counts once. A right login starts its address over on the name and is never
        tagged. Each time difference is taken in whole nanoseconds (_ns), so a boundary falls where kg-edge's falls,
        except for the float clock's error that _ns describes."""
        with self._lock:
            now = time.monotonic()
            self._forget_tags(now)
            hold = 0                                            # nanoseconds
            wait = self._waits.pop((name, address), None)
            if wait is not None and _ns(now - wait[1]) >= _ns(_BASIC_FORGET_S):
                wait = None
            if wait is not None:
                self._waits[name, address] = wait               # and it is the most recent key again
                hold = _ns(self.wait_after(wait[0])) - _ns(now - wait[1])
            # each rule: its key, its limit, and its address's last wrong try on the name, whose forgetting ends it
            rules = [(("address", address), _JOIN_FAIL_LIMIT, None)]
            if wait is not None:                                # an address that failed on the name before
                rules.append((("name", name), _BASIC_NAME_FAILS, wait[1]))
            windows = []
            for key, limit, failed_at in rules:
                times = self._window(key, now)
                if len(times) >= limit:
                    left = _ns(_JOIN_FAIL_WINDOW_S) - _ns(now - times[0])
                    if failed_at is not None:
                        left = min(left, _ns(_BASIC_FORGET_S) - _ns(now - failed_at))
                    hold = max(hold, left)
                windows.append(times)
            if hold > 0:
                return self.retry_after(hold)
            if password_ok():
                self._waits.pop((name, address), None)
                return "ok"
            tag = self._wrong_tag(password)
            if self._tags.get((name, address), (None,))[0] == tag:
                return "wrong"                                  # the same wrong password again: counted once
            for (key, _, _), times in zip(rules, windows):
                self._counts.pop(key, None)                     # each counted key the most recent, in the rules'
                self._counts[key] = times + [now]               # order, as kg-edge's tables keep them
            self._waits[name, address] = ((wait[0] if wait else 0) + 1, now)
            self._tags.pop((name, address), None)
            self._tags[name, address] = (tag, now)
            for table in (self._counts, self._waits, self._tags):
                while len(table) > _BASIC_MAX_KEYS:
                    del table[next(iter(table))]
            return "wrong"

    def log(self, held: bool) -> None:
        """Count a wrong try, or with ``held`` a held one, for the log line, and write the line when one is due."""
        line = timer = None
        with self._lock:
            if held:
                self._held += 1
            else:
                self._wrong += 1
            if self._timer is not None:
                return                                          # a line is due already
            wait = self._quiet_until - time.monotonic()
            if wait > 0 and not self._closing:
                self._timer = timer = threading.Timer(wait, self._log_later)
                timer.daemon = True
            else:
                line = self._line()
        if timer is not None:
            try:
                timer.start()           # after the lock: starting a thread can wait, and no decision should
            except RuntimeError:        # no thread to be had: the counts wait for the next call, or for close
                with self._lock:
                    if self._timer is timer:
                        self._timer = None
        if line:
            print(line, file=sys.stderr, flush=True)

    def _log_later(self) -> None:
        with self._lock:
            self._timer = None
            line = self._line()
        if line:
            print(line, file=sys.stderr, flush=True)

    def close(self) -> None:
        """Write the tries not logged yet (GatewayServer.server_close, at SIGTERM)."""
        with self._lock:
            self._closing = True
            timer, self._timer = self._timer, None
            line = self._line()
        if timer is not None:
            timer.cancel()
        if line:
            print(line, file=sys.stderr, flush=True)

    def _line(self) -> "str | None":
        """Called under the lock: the line for the tries counted since the last one, or None when there were none."""
        if not (self._wrong or self._held):
            return None
        line = f"gateway: wrong Basic logins since the last such line: {self._wrong} wrong, {self._held} held"
        self._wrong = self._held = 0
        self._quiet_until = time.monotonic() + _CLOSED_LOG_S
        return line


def _cookie_key(cookie: str) -> str:
    """The sha256 of a Cookie header, which keys _GATE_CACHE so that no cookie is kept, or of a kg_session value,
    which names the account of a session whose gate answer named no account or one this gateway does not know
    (_person_session)."""
    return hashlib.sha256(cookie.encode("latin-1", "replace")).hexdigest()


def _gate_cached(cookie: str) -> str:
    """The account the door's gate confirmed for ``cookie`` within the last _GATE_TTL_S, or ''."""
    key = _cookie_key(cookie)
    with _GATE_LOCK:
        expiry, account = _GATE_CACHE.get(key, (0.0, ""))
        if expiry > time.monotonic():
            return account
        _GATE_CACHE.pop(key, None)
        return ""


def _ask_gate(cookie: str, host_header: str) -> "tuple[int | None, str, bool, str]":
    """The door's answer to GET /_kg/gate with ``cookie`` ('' sends no Cookie): its status, its X-KG-Preview
    header, whether the call cost the door nothing, because nothing listened on its port (down or restarting) or
    it is not on this machine (_LocalConnection), so nothing was sent, and its X-KG-Account header. The status is
    None when the door said nothing HTTP: refused, slower than _GATE_TIMEOUT_S, broken off, or not on this machine."""
    host, port = BACKENDS["lineinfo"]
    conn = None
    try:
        conn = _LocalConnection(host, port, timeout=_GATE_TIMEOUT_S)
        # Only the cookie and Host as the browser sent it, which the door reads, and Connection: close, as on every
        # request the gateway makes to a backend (_proxy).
        conn.putrequest("GET", "/_kg/gate", skip_host=True, skip_accept_encoding=True)
        conn.putheader("Host", host_header or f"{host}:{port}")
        if cookie:
            conn.putheader("Cookie", cookie)
        conn.putheader("Connection", "close")
        conn.endheaders()
        # The answer's head is all the gateway needs, and the connection closes after it, so a body is never read,
        # and a door that sent one slowly cannot stretch the call with it. The head itself has _GATE_TIMEOUT_S for
        # each read, as every read of a backend here has its timeout.
        resp = conn.getresponse()
        return resp.status, resp.getheader("X-KG-Preview") or "", False, resp.getheader("X-KG-Account") or ""
    except (ConnectionRefusedError, _NotLocal):
        return None, "", True, ""
    except (OSError, http.client.HTTPException):
        return None, "", False, ""              # too slow, or the door broke off
    finally:
        if conn is not None:
            conn.close()


def _person_session(cookie: str, host_header: str, ask: "list | None" = None) -> "str | None":
    """The account of ``cookie`` when the door's GET /_kg/gate takes it as a session of its own, a person's or
    the owner's (204), '' for any other answer below 500, or None when the door did not answer (down or
    restarting, slower than _GATE_TIMEOUT_S, or a 5xx), which is neither. Only a yes is cached. The account is
    the one the 204 names in X-KG-Account (_GATE_ACCOUNT), or else "cookie:<the sha256 of its kg_session value>",
    so that each such session is an account of its own, and cookies added beside it make it no other.
    ``ask`` is the window this gate call was counted in (_take's row: of _GATE_ASKS, or of _VISITS past the
    address's gate calls), if any: the call is given back when it confirms a person, or when it cost the door
    nothing, because nothing listened on its port (down or restarting) or the door is not on this machine. A no, a slow answer or a 5xx, which cost the door work, keeps it spent. At most _GATE_ASKING_MAX
    calls are in flight at once; past them the answer is None at once, as for a door that did not answer, and ``ask``
    is given back, because no call was made."""
    global _gate_asking
    account = _gate_cached(cookie)
    if account:
        if ask is not None:
            _give_back(ask)
        return account
    with _GATE_LOCK:
        full = _gate_asking >= _GATE_ASKING_MAX
        if not full:
            _gate_asking += 1
    if full:
        if ask is not None:
            _give_back(ask)
        return None
    key = _cookie_key(cookie)
    asked = time.monotonic()                       # the door decides after this, so the yes counts from here
    try:
        status, _, refused, named = _ask_gate(cookie, host_header)
    finally:
        with _GATE_LOCK:
            _gate_asking -= 1
    if ask is not None and (status == 204 or refused):
        _give_back(ask)
    if status is None or status >= 500:
        return None
    if status != 204:
        return ""
    session = _cookie_value(cookie, "kg_session") or ""
    account = named if _GATE_ACCOUNT.fullmatch(named) else "cookie:" + _cookie_key(session)
    with _GATE_LOCK:
        _GATE_CACHE.pop(key, None)
        _GATE_CACHE[key] = (asked + _GATE_TTL_S, account)
        while len(_GATE_CACHE) > _GATE_CACHE_MAX:
            del _GATE_CACHE[next(iter(_GATE_CACHE))]
    return account


def _cookie_value(header: str, name: str) -> "str | None":
    """The value of cookie ``name`` in one Cookie header, found as the door finds it (frontdoor.py Door._cookie:
    the first part of that name), or None when there is none."""
    for part in header.split(";"):
        key, _, value = part.strip().partition("=")
        if key == name:
            return value
    return None


def _preview_admits(value: str, host_header: str, addr: str) -> bool:
    """Whether the door shows its preview to a visitor whose kg_preview cookie is ``value`` ('' for a visitor with
    none), as the door's gate last said within _PREVIEW_TTL_S. A door whose preview is public says yes to '', one
    that shows it to invite links only says yes to a cookie it minted for a valid invite, and a door with no preview
    says no to all. A value with no fresh answer asks the gate, and the call is counted against ``addr`` in
    _PREVIEW_ASKS, where _counted counts it, and given back when the door says yes. Past that address's limit, or
    when the door does not answer, the answer is no and nothing is kept, and a full table may not keep a new no
    (_preview_push_out). When _PREVIEW_ASKING_MAX calls are already in flight, a yes in its last _PREVIEW_GRACE_S
    stands, so none outlives _PREVIEW_TTL_S, else the answer is no."""
    key = hashlib.sha256(value.encode("latin-1", "replace")).hexdigest()
    now = time.monotonic()
    with _GATE_LOCK:
        row = _PREVIEW_GATE.get(key)
        if row is not None and row[0] > now:
            return row[1]
    lately = row is not None and row[0] + _PREVIEW_GRACE_S > now and row[1]
    if not _PREVIEW_ASKING.acquire(blocking=False):
        return lately
    try:
        counted = _counted(addr)
        charged = _take(_PREVIEW_ASKS, addr, _PREVIEW_ASK_LIMIT) if counted else None
        if counted and charged is None:
            return False
        asked = time.monotonic()                   # the door decides after this, so the answer counts from here
        status, said, _, _ = _ask_gate(f"{_PREVIEW_COOKIE}={value}" if value else "", host_header)
    finally:
        _PREVIEW_ASKING.release()
    if status is None:
        return False
    ok = said == "1"
    if ok and charged is not None:
        _give_back(charged)
    with _GATE_LOCK:
        _PREVIEW_GATE.pop(key, None)
        _PREVIEW_GATE[key] = (asked + _PREVIEW_TTL_S - _PREVIEW_GRACE_S, ok)
        while len(_PREVIEW_GATE) > _GATE_CACHE_MAX:
            out = _preview_push_out(key, ok)
            del _PREVIEW_GATE[out]
            if out == key:                         # the new answer was not kept, so nothing more goes for it
                break
    return ok


def _preview_push_out(kept: str, kept_ok: bool) -> str:
    """The answer a full _PREVIEW_GATE drops, under _GATE_LOCK. It is the oldest answer that is a no, or a yes past
    its last use (_PREVIEW_GRACE_S after it went stale), other than ``kept``, the answer just stored, and the one
    for a visitor with no cookie, which every such visitor reads. With none such, it is ``kept`` itself when that is
    a no other than the one for no cookie, so such a no never pushes out a yes that still stands, and else the
    oldest yes, or ``kept`` when nothing else is left to drop. On a door that shows its preview to invite links
    only, made-up cookies get noes, and uncounted behind Funnel's front (_counted) they could fill the table, so a
    flood of them pushes out only noes and yeses past their last use, never a yes that still stands."""
    now = time.monotonic()
    oldest_yes = None
    for key, (fresh_until, ok) in _PREVIEW_GATE.items():
        if key in (kept, _NO_PREVIEW_COOKIE):
            continue
        if not ok or fresh_until + _PREVIEW_GRACE_S <= now:
            return key
        if oldest_yes is None:
            oldest_yes = key
    if oldest_yes is None or (not kept_ok and kept != _NO_PREVIEW_COOKIE):
        return kept
    return oldest_yes


def _host_only_cookie(set_cookie: str) -> bool:
    """Whether a Set-Cookie names a ``__Host-`` cookie, which a browser takes only with ``Path=/``,
    ``Secure`` and no ``Domain``. Browsers match the prefix without regard to case."""
    return set_cookie.lstrip().lower().startswith("__host-")


def _claim_cookie(set_cookie: str) -> bool:
    """Whether a Set-Cookie sets the door's sign-up claim (frontdoor.py CLAIM_COOKIE), whatever its case. Only the
    door may: the gateway drops it from any other backend's answer, so no other app behind the gateway can plant a
    claim in a browser."""
    return set_cookie.split("=", 1)[0].strip().lower() == "__host-kg_signup"


def _scope_cookie(value: str) -> str:
    """A door Set-Cookie with ``Path=/`` scoped to ``/<PREFIX>/`` instead, so it covers every
    request the page makes under the prefix and no other gateway's door on the same host. A
    ``__Host-`` cookie keeps ``Path=/``, or the browser would drop it: the door gives that prefix
    to a cookie no other domain may set (the sign-up claim, frontdoor.py CLAIM_COOKIE), and signs
    it so that another door on the same host takes nothing from it."""
    if _host_only_cookie(value):
        return value
    parts = value.split(";")
    for i, attr in enumerate(parts[1:], 1):
        name, sep, path = attr.partition("=")
        if sep and name.strip().lower() == "path" and path.strip() == "/":
            parts[i] = f" Path=/{PREFIX}/"
    return ";".join(parts)


# The path an app is served at under the prefix, where it is not the app's name in GW_APPS. The ISA viewer, the app
# named "viewer", is served at /<prefix>/isa/, so a gateway.env that names it needs no change. Its old path
# answers with a 308 to the same place under the new one (Handler._moved), which keeps the method and the body, so a
# KernelScope page that kept an old .../viewer/ base still posts its decodes. No app may be named as a mount
# (_parse_backends), so a mount never hides an app.
_MOUNTS = {"viewer": "isa"}
_MOUNTED = {mount: app for app, mount in _MOUNTS.items()}


def _mount(app: str) -> str:
    """The path segment under the prefix that ``app`` is served at."""
    return _MOUNTS.get(app, app)


def _parse_backends(spec: str) -> dict:
    """GW_APPS = 'name:host:port,...' -> {name: (host, port)}; host defaults to 127.0.0.1."""
    out = {}
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        bits = item.split(":")
        if len(bits) == 2:
            name, port = bits
            host = "127.0.0.1"
        elif len(bits) == 3:
            name, host, port = bits
        else:
            raise SystemExit(f"bad GW_APPS entry: {item!r} (want name[:host]:port)")
        name, host = name.strip(), host.strip()
        if not re.fullmatch(r"[A-Za-z0-9_-]+", name):
            raise SystemExit(f"bad GW_APPS app name {name!r}: use letters, "
                             "digits, '_' or '-'")
        if name in _MOUNTED:
            raise SystemExit(f"bad GW_APPS app name {name!r}: the gateway serves "
                             f"the app {_MOUNTED[name]!r} at /<prefix>/{name}/")
        if name in out:
            raise SystemExit(f"duplicate GW_APPS app name {name!r}")
        if not host:
            raise SystemExit(f"bad GW_APPS entry {item!r}: host is empty")
        try:
            port_i = int(port)
        except ValueError:
            raise SystemExit(f"bad GW_APPS entry {item!r}: port is not an int")
        if not 1 <= port_i <= 65535:
            raise SystemExit(f"bad GW_APPS entry {item!r}: port must be 1..65535")
        out[name] = (host, port_i)
    if not out:
        raise SystemExit("GW_APPS is empty — nothing to serve")
    return out


# LEGACY: the Python gateway's configuration, request handler, server and main, which run only with GW_EDGE=0
# and go once kg-edge has replaced them everywhere (the module docstring).
def _configure(path: Path | None = None) -> None:
    """Load and validate configuration, outside import time so tests need no real credentials."""
    global CFG, PORT, PREFIX, USER, PASS, BIND, BACKENDS, ACTOR_KEY
    global LINEINFO_DOOR, LINEINFO_PUBLIC, LINEINFO_PREVIEW, BUNDLE_TOKEN
    cfg = _load_env(path)
    if cfg.get("GW_TRUSTED_PROXY", "").strip():
        # only kg-edge reads the visitor's address that such a proxy names (README.md, "Behind a proxy that names each
        # visitor"); this gateway would count every visitor as the proxy, so it does not start
        raise SystemExit("GW_TRUSTED_PROXY needs kg-edge, which reads the X-KG-Client-IP that the proxy sends: remove "
                         "GW_EDGE=0 to run kg-edge, or remove GW_TRUSTED_PROXY")
    missing = [k for k in ("GW_PORT", "GW_PREFIX", "GW_USER", "GW_PASS")
               if not cfg.get(k)]
    if missing:
        raise SystemExit(f"gateway.env is missing required values: {', '.join(missing)}")
    try:
        port = int(cfg["GW_PORT"])
    except ValueError:
        raise SystemExit("GW_PORT must be an integer")
    if not 1 <= port <= 65535:
        raise SystemExit("GW_PORT must be in 1..65535")
    prefix = cfg["GW_PREFIX"].strip("/")
    if not re.fullmatch(r"[A-Za-z0-9_-]{8,128}", prefix):
        raise SystemExit("GW_PREFIX must be 8..128 letters, digits, '_' or '-'")
    user = cfg["GW_USER"]
    # the Basic login's name and the X-KScope-Actor the gateway signs, which this gateway writes as Latin-1 and
    # kg-edge as UTF-8, so only ASCII is the same name on every path (kg-edge's config.rs refuses the same)
    if ":" in user or not (user.isascii() and user.isprintable()):
        raise SystemExit("GW_USER must be printable ASCII without ':', because it is both the Basic login's name and "
                         "the name the gateway signs for the serve")

    CFG, PORT, PREFIX, USER, PASS = cfg, port, prefix, user, cfg["GW_PASS"]
    ACTOR_KEY = cfg.get("GW_ACTOR_KEY", "")
    # 0.0.0.0 is the direct-public-IP case; Funnel overrides it to loopback. OS env wins.
    BIND = os.environ.get("GW_BIND") or cfg.get("GW_BIND", "0.0.0.0")
    BACKENDS = _parse_backends(
        os.environ.get("GW_APPS")
        or cfg.get("GW_APPS", "viewer:8765,lineinfo:8321"))
    LINEINFO_DOOR = _switch(cfg, "GW_LINEINFO_DOOR")
    LINEINFO_PUBLIC = _switch(cfg, "GW_LINEINFO_PUBLIC")
    preview = _switch(cfg, "GW_LINEINFO_PREVIEW")
    if preview and not LINEINFO_DOOR:
        # only a door shows a preview: any other lineinfo app would hand a visitor the whole serve
        raise SystemExit("GW_LINEINFO_PREVIEW=1 needs GW_LINEINFO_DOOR=1: only a door shows visitors a preview")
    if preview:
        _configure_visitor_seats(os.environ.get("GW_VISITOR_CONNECTIONS", "").strip())
    LINEINFO_PREVIEW = preview
    token_file = cfg.get("GW_KBOX_BUNDLE_TOKEN_FILE", "").strip()
    # a relative name is this directory's, as start.sh reads it for the serve
    BUNDLE_TOKEN = ""
    if token_file:
        try:
            BUNDLE_TOKEN = _read_bundle_token(
                os.path.join(os.path.dirname(os.path.abspath(__file__)), token_file))
        except SystemExit as e:
            # a bad file closes only the bundle path, not every app behind the gateway
            print(f"{e}; the KernelBox bundle path stays closed", file=sys.stderr, flush=True)


def _configure_visitor_seats(value: str) -> None:
    """The visitor seats GW_VISITOR_CONNECTIONS asks for, half as many passing places and as many waiters for one,
    read only when the preview is on, so that a bad value never stops a gateway that shows none. Together they may
    hold at most half of MAX_CONNECTIONS, so visitors can never take the whole gateway; unset, the seats are 16 or
    the most that fits, and a value that does not fit refuses to start."""
    room = MAX_CONNECTIONS // 2
    most = max(seats for seats in range(room + 1) if seats + 2 * (seats // 2) <= room)
    rule = (f"visitor seats, their passing places and the visitors waiting for one, half as many each, may hold "
            f"at most half of the gateway's {MAX_CONNECTIONS} connections (GW_MAX_CONNECTIONS)")
    if most < 1:
        raise SystemExit(f"GW_LINEINFO_PREVIEW=1 needs a larger GW_MAX_CONNECTIONS: {rule}")
    if value and not (_DIGITS.fullmatch(value) and len(value) <= 6 and 1 <= int(value) <= most):
        raise SystemExit(f"GW_VISITOR_CONNECTIONS must be a whole number from 1 to {most}: {rule}")
    seats = int(value) if value else min(_VISITOR_SEATS, most)
    GatewayServer._visitor_seats = threading.BoundedSemaphore(seats)
    GatewayServer._visitor_passes = threading.BoundedSemaphore(seats // 2)
    GatewayServer._visitor_waits = threading.BoundedSemaphore(seats // 2)


def _read_bundle_token(name: str) -> str:
    """The 64 hex digits in GW_KBOX_BUNDLE_TOKEN_FILE. A file that is not this user's alone, or
    that holds anything else, raises SystemExit; no message names the token."""
    try:
        fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except OSError as e:
        raise SystemExit(f"GW_KBOX_BUNDLE_TOKEN_FILE cannot be read ({e.strerror})")
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or st.st_uid != os.geteuid() or st.st_mode & 0o077:
            raise SystemExit("GW_KBOX_BUNDLE_TOKEN_FILE must be a regular file only this user "
                             "may read (mode 600)")
        text = os.read(fd, 129).decode("ascii", "replace").strip()
    finally:
        os.close(fd)
    if not re.fullmatch(r"[0-9a-f]{64}", text):
        raise SystemExit("GW_KBOX_BUNDLE_TOKEN_FILE must hold 64 lowercase hex digits")
    return text


def _public_bundle(rest: str) -> "str | None":
    """The lineinfo backend path of a KernelBox bundle or install script request with the right
    token, else None."""
    m = _PUBLIC_BUNDLE.fullmatch(rest)
    if m is None or not BUNDLE_TOKEN or bool(m.group(2)) != LINEINFO_DOOR:
        return None
    return m.group(1) if hmac.compare_digest(m.group(3) or m.group(4), BUNDLE_TOKEN) else None


def _switch(cfg: dict, key: str, default: bool = False) -> bool:
    """A 0/1 setting: unset or empty is ``default`` (off unless said), and any other value refuses to start."""
    value = cfg.get(key, "")
    if value not in ("", "0", "1"):
        raise SystemExit(f"{key} must be 0 or 1, not {value!r}")
    return default if value == "" else value == "1"


# The longest chain of percent-encodings _canonical_path undoes before it gives up.
_MAX_DECODES = 4


def _canonical_path(raw: str) -> str | None:
    """``raw`` without its query or fragment, percent-decoded until it stops changing and
    normalised the way KernelScope's static file server resolves a path (the serve's
    ``serve/page_surface.py:canonical``, which decodes once), so ``/%6dcp``, ``//mcp``,
    ``/mcp/``, ``/x/../mcp`` and a double encoding all come out as ``/mcp``. None means the path
    did not decode (bad UTF-8, or still changing after _MAX_DECODES rounds), and callers refuse it.
    Case is kept, because the serve matches ``/mcp`` case-sensitively."""
    p = raw.split("#", 1)[0].split("?", 1)[0]
    for _ in range(_MAX_DECODES):
        try:
            decoded = unquote(p, errors="strict")
        except UnicodeDecodeError:
            return None
        if decoded == p:
            break
        p = decoded
    else:
        return None
    # posixpath.normpath keeps a leading "//" (POSIX allows it), so strip leading slashes first.
    return posixpath.normpath("/" + p.lstrip("/"))


def _door_path(rest: str, query: str, visitor: bool = False) -> "str | None":
    """The path at the door, with ``query``, that ``rest`` names, when ``rest`` (a path under the prefix) spells it
    exactly as the door matches its own paths, else None. ``rest`` must be /lineinfo, the door's root, or a path under
    /lineinfo/, and with its query be printable ASCII, with no doubled slash and no dot segment, plain or encoded. Any
    other spelling could take one of the door's pages that the gateway limits on its exact path (_join) to the door
    as another, and http.client refuses to send a request line with a byte outside printable ASCII. A ``visitor``
    may name only the door's root and paths under the door's snapshot bases (_VISITOR_BASES), never the KernelBox
    paths under them."""
    if rest in ("/lineinfo", "/lineinfo/"):
        path = "/"
    elif rest.startswith("/lineinfo/"):
        path = rest[len("/lineinfo"):]
        if ("//" in path or {".", ".."} & set(path.split("/"))
                or re.search(r"%(2e|2f|5c)", path, re.IGNORECASE)
                or (visitor and (not path.startswith(_VISITOR_BASES) or path.startswith("/lineinfo/kbox/")))):
            return None
    else:
        return None
    if query:
        path += "?" + query
    return path if _PRINTABLE.fullmatch(path) else None


def _guest_fallback(rest: str, page: bool) -> bool:
    """Keep controls and workspace paths at sign-in as in _frontdoor_auth.py. The queue can return to the
    public IDE both on a page load and when a poll or press finds that the session ended."""
    if rest == _LINE_PATH:
        return True
    if not page:
        return False
    path = _canonical_path(rest.removeprefix("/lineinfo"))
    return path is not None and not re.match(
        r"^/(?:lineinfo/|isa/)?(?:_kg|account|owner|admin|console|api|data|mcp|kbox)(?:/|$)", path)


def _mcp_blocked(app: str, backend_path: str) -> bool:
    """Whether a request for ``backend_path`` on ``app`` reaches a KernelScope /mcp the gateway
    keeps closed. Only the lineinfo app with GW_LINEINFO_DOOR or GW_LINEINFO_PUBLIC on is checked.
    A door also hands ``/lineinfo/mcp`` to the serve it supervises as ``/mcp``, so in door mode
    that path is closed too. A path that cannot be normalised counts as blocked."""
    if app != "lineinfo" or not (LINEINFO_DOOR or LINEINFO_PUBLIC):
        return False
    path = _canonical_path(backend_path)
    if path is None:
        return True
    blocked = {"/mcp", "/lineinfo/mcp"} if LINEINFO_DOOR else {"/mcp"}
    return path in blocked
APP_LABELS = {
    "viewer": "sass-isa — SASS ISA Viewer",
    "lineinfo": "CUDA Explorer — source ↔ SASS live editor",
}
APP_DETAILS = {
    "viewer": (
        "ISA", "SASS ISA Viewer",
        "Browse, decode, assemble and search instruction schemas, variants, "
        "bit fields and PTX↔SASS evidence."),
    "lineinfo": (
        "CE", "CUDA Explorer",
        "Navigate source↔SASS attribution, live edits, lane waveforms, "
        "cross-version differences and correlation maps."),
}

_HOP_BY_HOP = {
    "connection", "keep-alive", "proxy-authenticate", "proxy-authorization",
    "proxy-connection", "te", "trailer", "trailers", "transfer-encoding",
    "upgrade", "content-length",
}
_OWN_RESPONSE_HEADERS = {
    "x-content-type-options", "referrer-policy", "x-frame-options",
    # Ours alone: a backend sending the same name would
    # duplicate the header and fetch would join the values.
    "x-gw-connect-ms", "x-gw-upstream-ms", "x-gw-headers-ms",
    "x-gw-body-ms", "x-gw-prepare-ms", "x-gw-gzip-ms", "x-gw-backend-status",
    # the door's word to the gateway alone (_DOOR_CLOSE), never passed on, and a browser's own is dropped (_proxy)
    "x-kg-close",
    # the door's gate names its account for the gateway alone (_person_session), so the gateway passes it to no
    # browser, and drops a browser's own (_proxy)
    "x-kg-account",
}
# A door answer that says this ends the client's connection after it, as the door's line does (studio/cloud
# frontdoor.py CLOSE_HEADER): a page that waits for a seat asks again every few seconds,
# and with its connection kept between asks a few hundred such pages would hold every one of MAX_CONNECTIONS.
_DOOR_CLOSE = "X-KG-Close"
# The people a self-host door seats by default (studio/cloud/frontdoor.py SEATS), and the connections a signed-in
# person's open page holds at most while it loads (studio/gateway README).
_DOOR_SEATS, _PAGE_CONNECTIONS = 20, 6


def _seats_warning() -> "str | None":
    """The start line's warning when a door's seated people and the visitors' half could not fit in MAX_CONNECTIONS
   : each seated page loads on about _PAGE_CONNECTIONS connections, and the visitors
    may hold up to half, so the cap wants 2 x _PAGE_CONNECTIONS x the seats. A connection past the cap is closed at
    accept with no answer, which no waiting page can say anything about."""
    want = 2 * _PAGE_CONNECTIONS * _DOOR_SEATS
    if not LINEINFO_DOOR or MAX_CONNECTIONS >= want:
        return None
    return (f"gateway: WARNING: GW_MAX_CONNECTIONS is {MAX_CONNECTIONS}, under {want} (2 x {_PAGE_CONNECTIONS} "
            f"connections x the door's {_DOOR_SEATS} seats by default): when the seated people load their pages "
            "beside the visitors' half, a new connection past the cap is closed with no answer")


def _caps_lines() -> "list[str]":
    """The start's lines on the connection caps in force, for the deploy check. Behind Tailscale Funnel every
    client arrives from 127.0.0.1, which no per-address cap counts, so all its accounts share MAX_CONNECTIONS. While
    MAX_CONNECTIONS connections are busy, the gateway closes each new connection after its wait for a slot
    (_ACCEPT_WAIT_S), before TLS and with no HTTP answer (_admit), so a request that needs a new connection gets no
    answer from the gateway at all."""
    lines = [f"gateway: caps: {MAX_CONNECTIONS} connections in all (GW_MAX_CONNECTIONS) and {MAX_PER_ADDRESS} from "
             f"one client address (GW_MAX_PER_ADDRESS), bind {BIND} (GW_BIND); a 127.x or ::1 client, as behind "
             "Funnel, has no per-address cap, so all accounts there share the cap in all"]
    if MAX_CONNECTIONS < 8:
        lines.append(f"gateway: WARNING: GW_MAX_CONNECTIONS is {MAX_CONNECTIONS}, under 8, and behind Funnel all "
                     f"accounts share it: while {MAX_CONNECTIONS} connections are busy, the gateway closes each "
                     "new connection after a wait of up to 2 s, before TLS and with no HTTP answer, so a request that "
                     "needs a new connection gets no answer from the gateway at all")
    return lines
# A streamed answer is passed on as it arrives, never read whole first: "Your Modal GPU"'s relay (serve/own_gpu.py)
# sends each KernelBox call to the page in the middle of one NDJSON answer and the page answers it on another
# request, so a buffered answer would wait for itself until the call times out.
_STREAMED_TYPES = {"application/x-ndjson", "text/event-stream"}
# The longest reply the gateway holds whole, to give a page its shim or to compress it: a longer one goes on as
# it arrives, as the backend sent it (_small_body).
_STREAM_BODY_THRESHOLD = 1024 * 1024
# When the gateway is full, a connection that has waited this long for its client's next request, or its first, may be
# closed to make room for a new one (GatewayServer._evict_idle), and the new one waits up to _ACCEPT_WAIT_S for a
# place before it is closed at accept.
_IDLE_BEFORE_EVICT_S = 1.0
_ACCEPT_WAIT_S = 2.0
_BODY_BUDGET_BYTES = 512 * 1024 * 1024
_BODY_BUDGET_PER_ADDR_BYTES = 64 * 1024 * 1024
_COMPRESSIBLE_TYPES = (
    "text/",
    "application/javascript",
    "application/x-javascript",
    "application/json",
    "application/xml",
    "image/svg+xml",
)


def _accepts_gzip(headers) -> bool:
    wildcard = None
    for item in (headers.get("Accept-Encoding") or "").split(","):
        bits = [part.strip() for part in item.split(";")]
        coding = bits[0].lower()
        quality = 1.0
        for param in bits[1:]:
            key, sep, value = param.partition("=")
            if key.strip().lower() != "q" or not sep:
                continue
            try:
                quality = float(value.strip())
            except ValueError:
                quality = 0.0
        if coding == "gzip":
            return quality > 0
        if coding == "*":
            wildcard = quality > 0
    return wildcard is True


# Headers about the backend's bytes, dropped when the gateway changes them: integrity digests, and
# Accept-Ranges, since a later Range request would count the backend's bytes.
_BYTE_BOUND_HEADERS = {"content-digest", "repr-digest", "digest", "content-md5", "accept-ranges"}


_QUOTED = re.compile(r'"(?:[^"\\]|\\.)*"')
_ENTITY_TAG = re.compile(r'(W/)?"([^"]*)"')


def _page_etag(etag: str) -> str:
    """The validator of a page the gateway rewrote: weak, because the bytes are the gateway's, and marked."""
    m = _ENTITY_TAG.fullmatch(etag.strip())
    if not m:
        return etag
    opaque = m.group(2).removesuffix(_PAGE_ETAG_MARK)
    return f'W/"{opaque}{_PAGE_ETAG_MARK}"'


def _backend_validators(headers: dict, fetch_mode: str) -> bool:
    """Turn a request's validators into the backend's, in place, and say whether it revalidates a page the
    gateway rewrote. Marked tags lose the mark, so the backend sees its own. A navigation whose entity tags
    are all unmarked can hold a page cached before the gateway marked its pages, without today's shim (the
    viewer tags every page), so it goes to the backend unconditional and gets the whole page again. A
    navigation with only If-Modified-Since keeps it, because a page without a tag (KernelScope's reports) is
    never marked and would otherwise lose its 304 for good."""
    inm = next((k for k in headers if k.lower() == "if-none-match"), None)
    tags = list(_ENTITY_TAG.finditer(headers[inm])) if inm else []
    if any(t.group(2).endswith(_PAGE_ETAG_MARK) for t in tags):
        headers[inm] = _ENTITY_TAG.sub(
            lambda t: (t.group(1) or "") + '"' + t.group(2).removesuffix(_PAGE_ETAG_MARK) + '"', headers[inm])
        return True
    if tags and fetch_mode.strip().lower() == "navigate":
        for k in [k for k in headers if k.lower() in ("if-none-match", "if-modified-since")]:
            del headers[k]
    return False


def _header_tokens(values) -> set[str]:
    """The lower-case tokens of a comma-separated header such as Vary or Cache-Control, each without
    a ``=value`` part. A quoted value's commas do not split it."""
    return {item.partition("=")[0].strip().lower()
            for value in values for item in _QUOTED.sub('""', value).split(",")}


# A page's leading doctype, after any BOM and white space.
_DOCTYPE = re.compile(rb"(?:\xef\xbb\xbf)?\s*<!doctype[^>]*>", re.IGNORECASE)
# A nonce or hash source, or 'strict-dynamic', in a script directive makes browsers ignore 'unsafe-inline'.
# Only a well-formed source counts (CSP3's base64 value): a malformed one does not override 'unsafe-inline'.
_CSP_INLINE_OFF = re.compile(r"^'(?:nonce-|sha256-|sha384-|sha512-)[a-z0-9+/_-]+={0,2}'$|^'strict-dynamic'$")


def _csp_forbids_inline_scripts(values) -> bool:
    """Whether a page's Content-Security-Policy headers keep an inline <script> from running. Each policy's
    script directive is script-src-elem, else script-src, else default-src, and it forbids them when it lacks
    'unsafe-inline' or names a nonce, a hash or 'strict-dynamic' beside it. Every policy a page sends applies,
    so one that forbids is enough, and a policy with none of those directives allows them."""
    for value in values:
        for policy in value.split(","):
            directives = {}
            for part in policy.split(";"):
                tokens = part.lower().split()
                if tokens:
                    directives.setdefault(tokens[0], tokens[1:])   # a repeated directive is ignored
            for name in ("script-src-elem", "script-src", "default-src"):
                if name in directives:
                    sources = directives[name]
                    if "'unsafe-inline'" not in sources or any(_CSP_INLINE_OFF.match(x) for x in sources):
                        return True
                    break
    return False


def _is_compressible(content_type: str) -> bool:
    media_type = content_type.partition(";")[0].strip().lower()
    return any(media_type.startswith(prefix) for prefix in _COMPRESSIBLE_TYPES)


def _small_body(resp, method: str) -> "tuple[bytes, bool]":
    """The backend's answer body and False when it is small enough to hold whole, else the bytes read of it so far and
    True, and the caller passes the answer on as it arrives, after those bytes. An answer of a streamed type,
    or one whose length is over _STREAM_BODY_THRESHOLD, is never held whole, whatever its status and type, so no
    download or export can make the gateway hold it. One with no length is read up to that bound, which is all a page
    needs for its shim or its compression, unless nothing here would rewrite or compress it (an encoded answer, or a
    type that does not compress, that is no page), and that one goes on at once. kg-edge decides the same way
    (upstream.rs proxy_request)."""
    if method == "HEAD" or resp.status < 200 or resp.status in (204, 304):
        return resp.read(), False                   # no body
    ctype = resp.getheader("Content-Type", "")
    if ctype.split(";", 1)[0].strip().lower() in _STREAMED_TYPES:
        return b"", True
    if resp.length is not None:
        return (b"", True) if resp.length > _STREAM_BODY_THRESHOLD else (resp.read(), False)
    if "text/html" not in ctype and (resp.getheader("Content-Encoding") or not _is_compressible(ctype)):
        return b"", True
    head = resp.read(_STREAM_BODY_THRESHOLD + 1)
    return head, len(head) > _STREAM_BODY_THRESHOLD


# The largest page the gateway decodes to give it the shim; a bigger one keeps its encoding and goes without.
# The viewer's largest page is about 150 KB, and a decode holds the page about three times over until the
# response is sent, so the cap stays small.
_MAX_DECODED_HTML = 8 * 1024 * 1024


def _gunzip_page(data: bytes) -> bytes | None:
    """The page inside one gzip member, or None when ``data`` is anything else or decodes past
    _MAX_DECODED_HTML, so that the caller forwards it untouched."""
    d = zlib.decompressobj(16 + zlib.MAX_WBITS)
    try:
        page = d.decompress(data, _MAX_DECODED_HTML)
    except zlib.error:
        return None
    if not d.eof or d.unused_data or d.unconsumed_tail:
        return None
    return page


def _shim(base: str) -> bytes:
    return (
        "<script>(function(){var B=%s;"
        "function fix(u){return (typeof u==='string'&&u.charAt(0)==='/'"
        "&&u.substr(0,2)!=='//'&&u.indexOf(B+'/')!==0)?B+u:u;}"
        "var of=window.fetch;window.fetch=function(u,o){return of.call(window,fix(u),o);};"
        "var ox=XMLHttpRequest.prototype.open;"
        "XMLHttpRequest.prototype.open=function(m,u){var a=[].slice.call(arguments);"
        "a[1]=fix(u);return ox.apply(this,a);};})();</script>"
        % json.dumps(base)
    ).encode()


# The gateway's mark on the validator of a page it rewrites. It is made from the shim, so a new shim gets a new
# mark and browsers fetch such pages again rather than keep the older rewrite; bump _PAGE_REWRITE when the rewrite
# itself changes (what gets the shim, or how a page is decoded).
_PAGE_REWRITE = 3
_PAGE_ETAG_MARK = "-gw" + hashlib.sha256(b"%d\0" % _PAGE_REWRITE + _shim("")).hexdigest()[:10]


def _landing() -> bytes:
    cards = []
    for name in BACKENDS:
        mark, title, detail = APP_DETAILS.get(
            name, (name[:3].upper(), APP_LABELS.get(name, name),
                   "Open the authenticated workspace."))
        href = html.escape(_mount(name), quote=True) + "/"
        cards.append(
            f"<article class=card><a href='{href}' aria-label='Open "
            f"{html.escape(title, quote=True)}'>"
            f"<span class=mark>{html.escape(mark)}</span>"
            f"<span class=copy><strong>{html.escape(title)}</strong>"
            f"<small>{html.escape(detail)}</small>"
            f"<span class=launch>Open workspace <b>→</b></span></span>"
            f"</a></article>")
    cards_html = "".join(cards)
    return (
        "<!doctype html><html lang=en><meta charset=utf-8>"
        "<meta name=viewport content='width=device-width,initial-scale=1'>"
        "<title>GPU inspection tools</title><style>"
        ":root{color-scheme:dark;--bg:#080c12;--panel:#101722;--line:#253249;"
        "--fg:#dce8f7;--muted:#8499b5;--blue:#58a6ff;--green:#56d364}"
        "*{box-sizing:border-box}body{margin:0;min-height:100vh;background:"
        "radial-gradient(circle at 72% 0,#12315a55,transparent 42%),var(--bg);"
        "color:var(--fg);font:14px/1.5 ui-monospace,SFMono-Regular,Menlo,"
        "Consolas,monospace}main{width:min(980px,calc(100% - 36px));margin:auto;"
        "padding:clamp(54px,10vh,110px) 0}.status{display:inline-flex;"
        "align-items:center;gap:8px;color:#9db0c8;font-size:11px;text-transform:"
        "uppercase;letter-spacing:.1em}.status i{width:8px;height:8px;border-radius:"
        "50%;background:var(--green);box-shadow:0 0 14px #56d364}.hero{max-width:"
        "720px;margin-bottom:38px}h1{margin:14px 0 5px;font:800 clamp(42px,7vw,"
        "72px)/1 system-ui,sans-serif;letter-spacing:-.05em}p{margin:0;color:"
        "var(--muted);font:16px/1.6 system-ui,sans-serif}.grid{display:grid;"
        "grid-template-columns:repeat(auto-fit,minmax(min(100%,390px),1fr));"
        "gap:16px}.card{border:1px solid var(--line);border-radius:14px;"
        "background:linear-gradient(145deg,#141c29dd,#0d131ddd);overflow:hidden;"
        "box-shadow:0 18px 55px #0006;transition:.18s transform,.18s border-color}"
        ".card:hover{transform:translateY(-3px);border-color:#4d6f9c}.card a{"
        "display:grid;grid-template-columns:58px 1fr;gap:17px;padding:24px;"
        "color:inherit;text-decoration:none}.mark{display:grid;place-items:center;"
        "height:58px;border:1px solid #36577f;border-radius:12px;background:"
        "#102947;color:#8bc6ff;font-weight:900;letter-spacing:.08em}.copy{display:"
        "grid;gap:8px}.copy strong{font:700 20px system-ui,sans-serif}.copy small{"
        "min-height:66px;color:var(--muted);font:13px/1.55 system-ui,sans-serif}"
        ".launch{color:var(--blue);font-size:11px;text-transform:uppercase;"
        "letter-spacing:.07em}.launch b{font-size:16px}footer{margin-top:28px;"
        "padding-top:18px;border-top:1px solid #1b2637;color:#63758d;font-size:"
        "10px}@media(max-width:520px){.card a{grid-template-columns:1fr}.mark{"
        "width:58px}.copy small{min-height:0}}</style><body><main>"
        "<header class=hero><span class=status><i></i>gateway online · "
        "authenticated TLS</span><h1>tools</h1><p>Low-level GPU inspection, "
        "live kernel analysis and cross-version debugging from one workspace."
        "</p></header><section class=grid aria-label='Available tools'>" +
        cards_html +
        "</section><footer>Loopback backends remain isolated behind this "
        "authenticated gateway.</footer></main></body></html>"
    ).encode()


def _login_location(back: str) -> str:
    """The mounted sign-in page with the door's own path and query as the way back."""
    return f"/{PREFIX}{_LOGIN_PATH}?next={quote(back, safe='/')}"


def _mount_location(base: str, location: str) -> str:
    """Mount a backend-local absolute redirect exactly once."""
    if not location.startswith("/") or location.startswith("//"):
        return location
    if (location == base or location.startswith(base + "/")
            or location.startswith(base + "?") or location.startswith(base + "#")):
        return location
    return base + location


def _connection_tokens(headers) -> set[str]:
    """Headers named by Connection are hop-by-hop too (RFC 9110 §7.6.1)."""
    return {
        token.strip().lower()
        for value in headers.get_all("Connection", [])
        for token in value.split(",")
        if token.strip()
    }


class _DeadlineReader:
    """rfile for the header phase, and for a body with a deadline in all (a visitor's, Handler._visitor; a door POST's
    or a person's, Handler._proxy_in_time): every read times out at min(IDLE_TIMEOUT, time left), so a request
    dribbling one byte at a time still ends with the total budget.
    """

    def __init__(self, raw, sock, deadline):
        self.raw = raw
        self._sock = sock
        self._deadline = deadline

    def _arm(self):
        left = self._deadline - time.monotonic()
        if left <= 0:
            raise TimeoutError("the request exceeded its deadline")
        try:
            self._sock.settimeout(min(IDLE_TIMEOUT, left))
        except OSError:
            pass

    def readline(self, limit=-1):
        # One dribbled line is one blocking readline, and the socket timeout is an inactivity
        # bound, so walk the buffer ourselves.
        out = bytearray()
        while limit < 0 or len(out) < limit:
            self._arm()
            avail = self.raw.peek(1)
            if not avail:
                break                                    # EOF
            nl = avail.find(b"\n")
            take = (nl + 1) if nl >= 0 else len(avail)
            if limit >= 0:
                take = min(take, limit - len(out))
            out += self.raw.read(take)                   # buffered: no wait
            if nl >= 0 and take == nl + 1:
                break
        return bytes(out)

    def read(self, size=-1):
        # One buffered read of ``size`` bytes waits on the socket many times, each with the timeout set before
        # it, so take what arrives piece by piece and arm the time left before each piece.
        if size is None or size < 0:
            self._arm()
            return self.raw.read()
        out = bytearray()
        while len(out) < size:
            self._arm()
            piece = self.raw.read1(size - len(out))
            if not piece:
                break                                    # EOF
            out += piece
        return bytes(out)

    def __getattr__(self, name):
        return getattr(self.raw, name)


class _DeadlineWriter:
    """wfile for a visitor's reply (Handler._visitor): the whole reply, its head included, must be written within
    ``seconds`` of its first byte, so a client that reads slowly cannot hold its connection. The reply goes out in
    pieces, each written with the time left as its socket timeout; a socket's sendall, and an SSL socket's write,
    keep one deadline for the whole call."""
    _PIECE = 16384

    def __init__(self, raw, sock, seconds):
        self.raw = raw
        self._sock = sock
        self._seconds = seconds
        self.deadline = None                       # the monotonic time the reply must be out by, from its first byte

    def start(self) -> float:
        """The reply's deadline, started now if no byte has gone out yet: an HTTP/0.9 reply sends no head, so its
        first byte can come after a wait for the backend."""
        if self.deadline is None:
            self.deadline = time.monotonic() + self._seconds
        return self.deadline

    def write(self, data):
        self.start()
        view = memoryview(data)
        for at in range(0, len(view), self._PIECE):
            left = self.deadline - time.monotonic()
            if left <= 0:
                raise TimeoutError("the reply exceeded its deadline")
            self._sock.settimeout(left)
            self.raw.write(view[at:at + self._PIECE])
        return len(view)

    def __getattr__(self, name):
        return getattr(self.raw, name)


class _ClientGone(ConnectionAbortedError):
    """The client closed its TCP connection, or the sending half of it, while the gateway waited for the backend's
    answer."""


# What a client's connection reports once the client has closed it: the end of its stream (POLLRDHUP, which Linux
# has), or a hang-up or an error, which poll reports whatever it is asked to watch.
_CLIENT_CLOSED = getattr(select, "POLLRDHUP", 0) | select.POLLHUP | select.POLLERR
# poll takes its timeout as a C int of milliseconds, so a longer wait is polled in pieces of at most this.
_POLL_MAX_MS = 2**31 - 1


class _BackendSocket(socket.socket):
    """The gateway's socket to a backend, for one request. A read that must wait for the backend also watches the
    client's connection, so a request whose client has gone ends at once, though the backend's next bytes may not
    come for as long as the hop's timeout (_UPSTREAM_TIMEOUT_S). Without this, a tab closed or reloaded on a long
    poll, an event stream or a slow operation would keep its connection and slot at least as long as the backend
    kept the gateway waiting. The read raises _ClientGone, and the gateway closes the hop and writes nothing
    more to the client. A client that shuts down only the sending half of its TCP connection after its request is
    taken as gone too. A TLS close_notify alone, with the TCP connection left open, is not seen. The wait is still
    the socket's timeout, per read, as before, but never past ``deadline`` when one is set: a visitor's stream sets
    its reply's (Handler._stream), so a backend that pauses, or sends its framing a byte at a time, cannot hold the
    visitor's seat past it. A read that the buffer above the socket answers does not wait, so it watches nothing and
    costs nothing."""

    deadline = None

    @classmethod
    def watching(cls, sock: socket.socket, client) -> "_BackendSocket":
        """``sock``, connected to a backend, as a _BackendSocket that watches the client's ``client`` socket."""
        timeout = sock.gettimeout()
        watched = cls(sock.family, sock.type, sock.proto, fileno=sock.detach())
        watched.settimeout(timeout)
        watched._client = client.fileno()
        watched._poller = select.poll()
        watched._poller.register(watched, select.POLLIN)
        watched._poller.register(client, _CLIENT_CLOSED)
        return watched

    def recv_into(self, buffer, nbytes=0, flags=0):
        timeout = self.gettimeout()
        end = None if timeout is None else time.monotonic() + timeout
        if self.deadline is not None:
            if time.monotonic() >= self.deadline:
                raise TimeoutError("the reply's deadline passed")      # even with bytes waiting
            end = self.deadline if end is None else min(end, self.deadline)
        while True:
            wait_ms = -1 if end is None else min(_POLL_MAX_MS, math.ceil(max(0.0, end - time.monotonic()) * 1000))
            ready = dict(self._poller.poll(wait_ms))
            if self._client in ready:
                raise _ClientGone("the client closed its connection while the backend had its request")
            if ready:
                return super().recv_into(buffer, nbytes, flags)
            if end is not None and time.monotonic() >= end:
                raise TimeoutError("timed out")


# A backend's hop is plain HTTP and carries sign-in bodies, cookies and the operator's signed identity, so the gateway
# sends nothing to one whose connection does not end on this machine (README.md, "Configure which apps are exposed";
# kg-edge upstream.rs is_local_peer).
_NOT_LOCAL = "it is not on this machine, so nothing was sent"
_not_local_said = False


def _is_local_peer(peer: str, local: str) -> bool:
    """Whether a connection's far end ``peer`` is this machine: a loopback address, or ``local``, the address the
    connection leaves from, which a connection to one of the machine's own addresses has at both ends."""
    peer_ip, local_ip = ipaddress.ip_address(peer), ipaddress.ip_address(local)
    peer_ip = getattr(peer_ip, "ipv4_mapped", None) or peer_ip
    local_ip = getattr(local_ip, "ipv4_mapped", None) or local_ip
    return peer_ip.is_loopback or peer_ip == local_ip


class _NotLocal(ConnectionError):
    """A backend connection that does not end on this machine (_is_local_peer), closed before a byte was sent."""


class _LocalConnection(http.client.HTTPConnection):
    """An HTTP connection to a backend, or to the door's gate, that sends nothing unless it ends on this machine. The
    first time one does not, one line says so, since a gate call refused this way shows the browser only a 503."""

    def connect(self):
        global _not_local_said
        super().connect()
        if not _is_local_peer(self.sock.getpeername()[0], self.sock.getsockname()[0]):
            self.sock.close()
            self.sock = None
            if not _not_local_said:
                _not_local_said = True
                print(f"gateway: the backend at {self.host}:{self.port} is not on this machine, so the gateway sends "
                      'it nothing (README.md, "Configure which apps are exposed")', file=sys.stderr, flush=True)
            raise _NotLocal(_NOT_LOCAL)


class _BackendConnection(_LocalConnection):
    """An HTTP connection to a backend that watches the client's connection while it waits for the backend's answer
    (_BackendSocket)."""

    def __init__(self, host: str, port: int, timeout: float, client):
        super().__init__(host, port, timeout=timeout)
        self._watched = client

    def connect(self):
        super().connect()
        self.sock = _BackendSocket.watching(self.sock, self._watched)


# LEGACY
class Handler(BaseHTTPRequestHandler):
    server_version = "gw"
    protocol_version = "HTTP/1.1"
    # Every response is two writes; with Nagle the body waits for the
    # header's delayed ACK (measured 3.06x RTT per kept-alive GET, 1.03x
    # with TCP_NODELAY). SSLSocket passes the flag to the TCP socket.
    disable_nagle_algorithm = True
    # The visitor seat this connection holds (the semaphore it was taken from) or None, the address it counts
    # against (None when the gateway cannot tell addresses apart) and when it was first taken; see _visitor. While
    # a request is handled, _seated_since is when the seat _route gave back for it was first taken, or None.
    _seat = None
    _seat_addr = None
    _seat_since = 0.0
    _seated_since = None
    # Whether _proxy answered this request with its own 502 because it could not connect to the backend, so
    # the backend never had the request (_join gives back the failed try it took for it).
    _backend_unreached = False
    _served = 0
    # The table and account whose place the request being handled holds (_take_account_place), or None.
    _account = None
    # What the request's Basic login came to (_basic), decided once, because deciding counts the try: None until then,
    # "ok", "none", "wrong", or the whole seconds a held try must wait (its Retry-After). handle_one_request starts
    # each request afresh.
    _basic_said = None

    def log_message(self, *a):  # quiet; no path logging (paths are secret)
        pass

    def finish(self):
        # The connection is over, however it ended (an error in handle() included, since the stdlib calls this
        # from a finally, before the socket is closed), so its visitor seat goes back, once.
        try:
            super().finish()
        finally:
            self._release_seat()

    def _take_seat(self, since: "float | None") -> bool:
        """Take a visitor seat for this connection, unless every seat is taken or the client's address already
        holds _VISITOR_SEATS_PER_ADDRESS of them. ``since`` is when the connection's seat was first taken, when
        _route gave it back for this request, so that taking it again does not make it young."""
        addr = self.client_address[0] if _counted(self.client_address[0]) else None
        seats = self.server._visitor_seats
        with _SEATED_LOCK:
            if addr is not None and _SEATED.get(addr, 0) >= _VISITOR_SEATS_PER_ADDRESS:
                return False
            if not seats.acquire(blocking=False):
                return False
            if addr is not None:
                _SEATED[addr] = _SEATED.get(addr, 0) + 1
        self._seat, self._seat_addr, self._seat_since = seats, addr, since or time.monotonic()
        return True

    def _release_seat(self) -> None:
        seat, self._seat = self._seat, None
        if seat is None:
            return
        seat.release()
        if self._seat_addr is not None:
            with _SEATED_LOCK:
                left = _SEATED.pop(self._seat_addr) - 1
                if left:
                    _SEATED[self._seat_addr] = left

    def _take_account_place(self, account: str) -> bool:
        """Take one of ``account``'s places for the person's request being handled (_ACCOUNT_REQUESTS). When its
        requests hold _ACCOUNT_REQUESTS_MAX already, wait up to _ACCEPT_WAIT_S for one to give its place back, as a new
        connection past an address's cap waits (GatewayServer._admit), and say False if none does in time, or at once
        when _ACCOUNT_WAITERS_MAX of its requests wait already. _dispatch gives the place back once the request is
        handled."""
        table = _ACCOUNT_REQUESTS        # the place goes back to the table it came from (_release_account_place)
        deadline = time.monotonic() + _ACCEPT_WAIT_S
        with _ACCOUNT_FREED:
            # the clock is read under the lock before every take, the first one included, so a place given back after
            # the deadline is never taken (kg-edge state.rs account_turn and AccountWaiter's try_take)
            if time.monotonic() >= deadline:
                return False
            requests = table.setdefault(account, _AccountRequests())
            if requests.held >= _ACCOUNT_REQUESTS_MAX:
                if requests.waiting >= _ACCOUNT_WAITERS_MAX:
                    return False
                requests.waiting += 1
                try:
                    while True:
                        left = deadline - time.monotonic()
                        if left <= 0 or requests.held < _ACCOUNT_REQUESTS_MAX:
                            break
                        _ACCOUNT_FREED.wait(left)
                finally:
                    requests.waiting -= 1
                if left <= 0:
                    if requests.held == 0 and requests.waiting == 0:
                        del table[account]
                    return False
            requests.held += 1
        self._account = (table, account)
        return True

    def _release_account_place(self) -> None:
        taken, self._account = self._account, None
        if taken is None:
            return
        table, account = taken
        with _ACCOUNT_FREED:
            requests = table[account]
            requests.held -= 1
            if requests.held == 0 and requests.waiting == 0:
                del table[account]
            _ACCOUNT_FREED.notify_all()

    def send_response(self, code, message=None):
        self._status = code         # what a join answered, for the failure count
        super().send_response(code, message)

    def send_error(self, code, message=None, explain=None):
        # Unknown methods reach the stdlib before our router: apply the same
        # concealment/auth boundary, keeping its 501 inside the authenticated
        # mount. Every error closes: the stdlib does not always set
        # close_connection, and the unread body would parse as the next request.
        self.close_connection = True
        path = urlsplit(getattr(self, "path", "")).path
        if code == 501:
            if not self._prefix_ok(path):
                self._blank(404)
                return
            if not self._authed():
                self._need_auth()
                return
        super().send_error(code, message, explain)

    def end_headers(self):
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("X-Frame-Options", "SAMEORIGIN")
        if self.close_connection:
            self.send_header("Connection", "close")
        super().end_headers()

    def _hop_headers(self, t_gw0, connect_ms):
        """Hop timings on every answer. connect is where a full backend accept queue shows
        (dropped SYNs wait out 1/3/7/15/31 s); upstream is the whole backend exchange.
        Lets the page tell a slow server from a slow network.
        """
        if connect_ms is not None and connect_ms >= 0:
            self.send_header("X-Gw-Connect-Ms", str(connect_ms))
        self.send_header("X-Gw-Upstream-Ms",
                         str(int((time.monotonic() - t_gw0) * 1000)))

    def _respond(self, code, data=b"", headers=(), *, hop=None, length=None):
        """Write a fully framed response. HEAD describes the GET representation; 204/304
        have no length, and neither has a HEAD whose ``length`` is negative (a GET length the
        gateway cannot know without the body); repeated fields such as Set-Cookie are kept.
        """
        self.send_response(code)
        if hop is not None:
            self._hop_headers(*hop)
        for name, value in headers:
            self.send_header(name, value)
        if code not in (204, 304) and (length is None or length >= 0):
            self.send_header("Content-Length", str(len(data) if length is None else length))
        self.end_headers()
        if self.command != "HEAD" and code not in (204, 304):
            self.wfile.write(data)

    def _stream(self, resp, hop, base, backend, door=False, prefix=b"", sign=False):
        """Pass a streamed answer on as it arrives, after ``prefix``, its first bytes, which were read already: the
        backend's headers less the hop-by-hop ones and ours, nothing rewritten or compressed. As with a buffered
        answer (_proxy), a backend's 401 to a request that passed Basic (``sign``) is a marked 403, and a door's
        _DOOR_CLOSE closes the connection after it. An HTTP/1.1 client gets it chunked; an HTTP/1.0 client,
        which chunked framing would corrupt, gets the raw bytes and the close ends them. A backend that
        breaks off (a reset, a cut chunked answer, or fewer bytes than its Content-Length) and a client
        that leaves both close the connection without the last chunk, so the client sees a cut answer.
        An answer that ends by close cannot be told from a whole one here; NDJSON's own last line tells
        the page. A failure while the headers go out is the client's, so it closes and writes nothing."""
        chunked = self.request_version not in ("HTTP/1.0", "HTTP/0.9")
        status = 403 if resp.status == 401 and sign else resp.status
        try:
            self.send_response(status)
            self._hop_headers(*hop)
            response_hop = _HOP_BY_HOP | _connection_tokens(resp.headers)
            seen_single: set[str] = set()
            for k, v in resp.getheaders():
                kl = k.lower()
                if kl in response_hop or kl in _OWN_RESPONSE_HEADERS:
                    continue
                if status != resp.status and kl == "www-authenticate":
                    continue
                if kl in _SINGLE_RESPONSE_HEADERS:
                    if kl in seen_single:
                        continue
                    seen_single.add(kl)
                if kl == "set-cookie" and not door and _claim_cookie(v):
                    continue
                if door and kl == "set-cookie":
                    v = _scope_cookie(v)
                self.send_header(k, _mount_location(base, v) if kl == "location" else v)
            if status != resp.status:
                self.send_header("X-Gw-Backend-Status", str(resp.status))
            if door and resp.getheader(_DOOR_CLOSE) == "1":
                self.close_connection = True
            if chunked:
                self.send_header("Transfer-Encoding", "chunked")
            else:
                # the backend's length, when it gave one, is how a 1.0 client tells a cut answer from a whole one
                if resp.length is not None:
                    self.send_header("Content-Length", str(resp.length))
                self.close_connection = True
            self.end_headers()
            if isinstance(self.wfile, _DeadlineWriter):
                backend.deadline = self.wfile.start()      # a visitor's: no read from the backend outlasts the reply's
            if prefix:
                self.wfile.write(b"%x\r\n%s\r\n" % (len(prefix), prefix) if chunked else prefix)
                self.wfile.flush()
            while chunk := resp.read1(65536):
                self.wfile.write(b"%x\r\n%s\r\n" % (len(chunk), chunk) if chunked else chunk)
                self.wfile.flush()
            if resp.length:         # read1 ends quietly short of a Content-Length: the backend broke off
                raise http.client.IncompleteRead(b"", resp.length)
            if chunked:
                self.wfile.write(b"0\r\n\r\n")
                self.wfile.flush()
        except (OSError, http.client.HTTPException):
            self.close_connection = True

    def _blank(self, code=404):
        self._respond(code, headers=(("Cache-Control", "no-store"),))

    def _has_unread_body(self) -> bool:
        """Does this request declare bytes not yet read? An answer before the body leaves
        bytes that the next keep-alive parse would read as a request line. Only a
        plain-digit zero Content-Length counts as bodyless; any doubt is a body.
        """
        if self.headers.get("Transfer-Encoding") is not None:
            return True
        for value in self.headers.get_all("Content-Length", []):
            if not _DIGITS.fullmatch(value.strip()) or _length_value(value) > 0:
                return True
        return False

    def _plain_length(self):
        """The body length this request declares in one Content-Length of plain digits (0 without one), or None when
        it declares a Transfer-Encoding, more than one length or a length of anything but digits: a body that no
        answer here reads, because the gateway and a backend could disagree about where it ends."""
        lengths = self.headers.get_all("Content-Length", [])
        if (self.headers.get("Transfer-Encoding") is not None
                or len(lengths) > 1
                or (lengths and not _DIGITS.fullmatch(lengths[0].strip()))):
            return None
        return _length_value(lengths[0]) if lengths else 0

    def _answer_without_body(self) -> None:
        """Call before answering without reading the body: close if a body was declared."""
        if self._has_unread_body():
            self.close_connection = True

    def _reject(self, code=404):
        """Answer, then close: every rejection leaves the body unread, so one rule covers
        the whole rejection surface (at the cost of one handshake on the opening 401).
        """
        self.close_connection = True
        self._blank(code)

    def _authed(self) -> bool:
        return self._basic() == "ok"

    def _basic(self):
        """What this request's Basic login comes to: "ok", "none" (no Basic header, or one that does not decode),
        "wrong", or the seconds a held try must wait. It is decided once per request, because deciding counts the try
        (_BasicTries), for a client address the gateway counts (_counted): a loopback forwarder gives all its clients
        its own address, so their tries are compared and never counted, and the forwarder is where they are limited.
        The hold is decided from the username's hash, the address and the counts, before the password is compared and
        whatever it is, and a held try is never compared, so the 429 it gets (_basic_held) says nothing about the
        password. A wrong password that repeats the one its address last got wrong on the name counts once
        (_BasicTries.decide). kg-edge's router.rs basic is the same."""
        if self._basic_said is None:
            self._basic_said = self._decide_basic()
        return self._basic_said

    def _decide_basic(self):
        hdr = self.headers.get("Authorization", "")
        if not hdr.startswith("Basic "):
            return "none"
        try:
            raw = base64.b64decode(hdr[6:], validate=True).decode("utf-8")
        except (binascii.Error, UnicodeDecodeError, ValueError):
            return "none"
        if ":" not in raw:
            return "none"
        u, p = raw.split(":", 1)
        addr = self.client_address[0]
        if not _counted(addr):
            return "ok" if self._right_login(u, p) else "wrong"
        tries = self.server._basic_tries
        name = hashlib.sha256(u.encode()).hexdigest()[:32]     # so no table holds what was typed as a username
        said = tries.decide(name, addr, p, lambda: self._right_login(u, p))
        if said != "ok":
            tries.log(held=said != "wrong")
        return said

    @staticmethod
    def _right_login(user: str, password: str) -> bool:
        """Whether a Basic login is the gateway's, compared in constant time. As bytes: compare_digest refuses a str
        with a character above ASCII, which a client may send."""
        user_ok = hmac.compare_digest(user.encode(), USER.encode())
        pass_ok = hmac.compare_digest(password.encode(), PASS.encode())
        return user_ok and pass_ok

    def _basic_held(self) -> bool:
        """Answer a held Basic login (_basic) with a 429 in place of the 401 or the sign-in redirect that a request with
        no login gets, and say whether it did. It carries no challenge, so no browser prompt loops on it."""
        seconds = self._basic_said
        if not isinstance(seconds, int):
            return False
        self.close_connection = True   # a rejection; see _reject
        self._respond(429, f"Too many wrong logins from here. Try again in {seconds} second"
                           f"{'' if seconds == 1 else 's'}.\n".encode(),
                      (("Content-Type", "text/plain; charset=utf-8"), ("Retry-After", str(seconds)),
                       ("Cache-Control", "no-store")))
        return True

    def _need_auth(self):
        if self._basic_held():
            return
        self.close_connection = True   # a rejection; see _reject
        self._respond(401, headers=(("WWW-Authenticate", 'Basic realm="tools"'),
                                    ("Cache-Control", "no-store")))

    def _prefix_ok(self, path: str) -> bool:
        seg = path.split("?", 1)[0]
        if not PREFIX or not seg.startswith("/"):
            return False
        first, _, _ = seg[1:].partition("/")
        return hmac.compare_digest(first.encode("latin-1", "replace"), PREFIX.encode("latin-1", "replace"))

    def parse_request(self):
        ok = super().parse_request()
        # Headers are in: drop the header-phase deadline and restore the long transfer deadline.
        if isinstance(self.rfile, _DeadlineReader):
            self.rfile = self.rfile.raw
        try:
            self.connection.settimeout(ACTIVE_TIMEOUT)
        except OSError:
            pass
        return ok

    def handle_one_request(self):
        # Waiting for a request holds a thread: the first byte must arrive within IDLE_TIMEOUT,
        # then the whole request line and headers within HEADER_DEADLINE. A visitor's seat is held only
        # _VISITOR_IDLE_TIMEOUT between requests.
        self._basic_said = None
        sock = self.connection
        idle_key = None
        if hasattr(self.server, "_register_idle"):
            # until its first byte comes, the connection may be evicted when the gateway is full
            idle_key = self.server._register_idle(sock, self.client_address[0], served=self._served >= 1)
        try:
            sock.settimeout(IDLE_TIMEOUT if self._seat is None else _VISITOR_IDLE_TIMEOUT)
            # Probe the buffered reader, not the socket, so pipelined bytes return at once.
            first = self.rfile.peek(1)
        except (TimeoutError, OSError, ValueError):
            self.close_connection = True                  # idle: hang up
            return
        finally:
            if idle_key is not None:
                self.server._unregister_idle(idle_key)
        if not first:
            self.close_connection = True                  # EOF
            return
        if not isinstance(self.rfile, _DeadlineReader):
            self.rfile = _DeadlineReader(self.rfile, sock,
                                         time.monotonic() + HEADER_DEADLINE)
        try:
            super().handle_one_request()
            if not self.close_connection:
                self._served += 1
        except (ConnectionResetError, BrokenPipeError, ssl.SSLError):
            self.close_connection = True
        finally:
            if isinstance(self.rfile, _DeadlineReader):
                self.rfile = self.rfile.raw

    def _dispatch(self):
        try:
            self._route(self.command)
        finally:
            self._release_account_place()       # however the request ended

    do_GET = do_POST = do_HEAD = do_OPTIONS = do_PUT = do_PATCH = do_DELETE = _dispatch

    def _route(self, method: str):
        # Keep-alive stays on for every request fully read and answered,
        # POST included (a TLS handshake per bit-editor POST cost ~190 ms).
        # Every path answering without reading a declared body closes.
        # One rule for every request on a seated connection (_visitor): a seat held _VISITOR_SEAT_S ends its
        # connection after this reply, and the seat is given back now, before this request is handled, so that no
        # other kind of request (the bare root, a join or sign-in, Basic, a person's, a refusal) holds it while it is
        # read or answered. _visitor takes one again, as old as this one, for a preview request it forwards, so only
        # connections whose requests are preview requests stay seated.
        self._seated_since = None
        if self._seat is not None:
            if time.monotonic() - self._seat_since >= _VISITOR_SEAT_S:
                self.close_connection = True
            self._seated_since = self._seat_since
            self._release_seat()
        parsed = urlsplit(self.path)
        path = parsed.path
        if path == "/" or path == "":
            if method in ("GET", "HEAD"):
                self._answer_without_body()
                self._blank(200)
            else:
                self._reject(404)
            return
        # Outside the secret prefix -> indistinguishable blank 404.
        if not self._prefix_ok(path):
            self._reject(404)
            return
        rest = path[len("/" + PREFIX):]  # e.g. "" or "/" or "/isa/..."
        public = _public_bundle(rest)
        # A client that sent Basic takes the signed path below instead, so the 401 that _proxy gives a
        # bundle request it cannot serve never makes a browser forget its saved login.
        if (public is not None and method == "GET" and not parsed.query
                and "?" not in self.path and "#" not in self.path and "lineinfo" in BACKENDS and not self.headers.get("Content-Length")
                and self.headers.get("Transfer-Encoding") is None and not self._authed()):
            self._proxy(method, "lineinfo", public, sign=False, bundle=True)
            return
        door = LINEINFO_DOOR and "lineinfo" in BACKENDS
        if door and (rest in (_JOIN_PATH, _LOGIN_PATH) or rest == _CHALLENGE_PATH and method in ("GET", "HEAD")):
            self._join(method, parsed, rest[len("/lineinfo"):])
            return
        if door and method == "POST" and (rest in (_LOGOUT_PATH, _CHALLENGE_PATH)
                                          or rest == _TEMPORARY_PATH and LINEINFO_PREVIEW):
            self._ungated_post(parsed, rest[len("/lineinfo"):])
            return
        # A request without Basic may still be a person the door signed in: its cookie stands in for
        # Basic on the door's own paths and the prefix root, never on another app or the landing page.
        person = False
        counted = False                    # already counted with its address's visitor requests (_VISITS)
        if not self._authed():
            cookies = self.headers.get_all("Cookie", [])
            in_scope = rest in ("", "/") or rest.lstrip("/").split("/", 1)[0] == "lineinfo"
            visitor = door and in_scope and LINEINFO_PREVIEW
            # one Cookie field only, so the cookie the gate checks is the one the door gets
            if door and in_scope and len(cookies) == 1 and _KG_SESSION.search(cookies[0]):
                host, addr = self.headers.get("Host", ""), self.client_address[0]
                if not visitor:
                    person = _person_session(cookies[0], host)
                elif account := _gate_cached(cookies[0]):
                    person = account               # confirmed lately: no gate call, and never counted
                elif not _counted(addr):
                    person = _person_session(cookies[0], host)
                elif charged := _take(_GATE_ASKS, addr, _GATE_ASK_LIMIT):
                    # a gate call this address may spend, given back when it confirms a person or the door
                    # was down, so an outage never uses up a person's calls
                    person = _person_session(cookies[0], host, ask=charged)
                elif charged := _take(_VISITS, addr, _VISITOR_LIMIT):
                    # past its gate calls, an address pays for each with one of its visitor requests, given back
                    # on the same terms: a made-up cookie costs what a visitor's request costs and goes the
                    # visitor's way, and a real person is still asked about, confirmed and never counted
                    person = _person_session(cookies[0], host, ask=charged)
                    counted = True
                else:
                    self._visits_spent()           # the address has spent its visitor requests too
                    return
            if person is None:
                self._gate_unanswered()
                return
            if not person:
                if visitor:
                    self._visitor(method, parsed, rest, counted=counted)
                else:
                    self._no_login()
                return
        # From here a request without Basic is a person's, and its cookie stands in for Basic.
        by_cookie = bool(person)
        # A person's request holds one of its account's places while it is handled (``person`` is the account), waiting
        # up to _ACCEPT_WAIT_S for one unless too many wait already. One that gets none gets a 503 to come back
        # shortly, with its body unread.
        if by_cookie and not self._take_account_place(person):
            self._try_again_soon(b"This account has too many requests in progress. Try again in a moment.\n")
            return

        if rest in ("", "/"):
            if method not in ("GET", "HEAD"):
                self._reject(405)
                return
            if by_cookie:
                self._answer_without_body()
                self._respond(302, headers=(("Location", f"/{PREFIX}/lineinfo/"),
                                            ("Cache-Control", "no-store")))
                return
            data = _landing()
            self._answer_without_body()
            self._respond(200, data, (("Content-Type", "text/html; charset=utf-8"),
                                      ("Cache-Control", "no-store")))
            return

        parts = rest.lstrip("/").split("/", 1)
        if parts[0] in _MOUNTS and parts[0] in BACKENDS:
            self._moved(parts, parsed.query)            # an app's old path, after the same login as its new one
            return
        app = _MOUNTED.get(parts[0], parts[0])
        if app not in BACKENDS:
            self._reject(404)
            return
        # Ensure trailing slash so the app's relative assets resolve under mount.
        if len(parts) == 1 and not rest.endswith("/"):
            self._answer_without_body()
            location = path + "/"
            if parsed.query:
                location += "?" + parsed.query
            self._respond(301, headers=(("Location", location),))
            return
        backend_path = "/" + (parts[1] if len(parts) > 1 else "")
        if parsed.query:
            backend_path += "?" + parsed.query
        if _mcp_blocked(app, backend_path):
            # Closed for every method, before the body is read or the backend is reached.
            self._reject(403)
            return
        if app == "lineinfo" and LINEINFO_DOOR:
            canon = _canonical_path(backend_path)
            raw_bpath = backend_path.split("?", 1)[0].lower()
            if canon is None or (
                (canon == "/_kg" or canon.startswith("/_kg/"))
                and ("//" in rest or "//" in raw_bpath or "%2f" in raw_bpath or "%2f" in rest.lower())
            ):
                # Double-slash or encoded-slash spellings to the door control path are refused after auth.
                self._reject(403)
                return
        if by_cookie:
            # a request let in by its cookie goes unsigned, because the actor signature says the owner's Basic sign-in,
            # and its body has a deadline in all (_person_body_s); a Basic request's body keeps ACTIVE_TIMEOUT
            self._proxy_in_time(method, app, backend_path, _person_body_s(self._plain_length() or 0))
        else:
            self._proxy(method, app, backend_path)

    def _moved(self, parts: list, query: str) -> None:
        """Answer a request for an app's old path, ``parts`` (its old name and the rest of the path), with a 308 to
        the same place under its mount (_MOUNTS), which keeps the method, the body and the query. The Location is
        the prefix, the mount and the rest, so whatever the request named it is a path on this origin that starts
        /<prefix>/<mount>/: the rest and the query come from urlsplit, which leaves out any scheme, host and
        fragment, and a rest that is not all printable ASCII gets the 404 of an unknown path. A declared body is read
        first, as _proxy reads one, so the client gets the 308 before the connection could close under its unread
        bytes, and may reuse the connection. Nothing stores the 308 (no-store), so a gateway put back to one without
        the mount answers the old path again at once, but a page opened at the mount in the meantime gets the 404 of
        an unknown path until it is opened at the old path again."""
        rest = (parts[1] if len(parts) > 1 else "") + ("?" + query if query else "")
        if not _PRINTABLE.fullmatch(rest):
            self._reject(404)
            return
        length = self._plain_length()
        if length is None or length > MAX_REQUEST_BODY:
            self._answer_without_body()               # a body _proxy would refuse stays unread, and the answer closes
        elif length and len(self.rfile.read(length)) != length:
            self._reject(400)
            return
        self._respond(308, headers=(("Location", f"/{PREFIX}/{_mount(parts[0])}/{rest}"),
                                    ("Cache-Control", "no-store")))

    def _no_login(self, *, check_preview=False) -> None:
        """Only a visitor refused before the preview gate needs its answer here. A public door accepts the
        empty cookie. A link alone never changes the destination. Other apps keep the Basic prompt."""
        if self._basic_held():
            return
        parsed = urlsplit(self.path)
        rest, query, method = parsed.path[len("/" + PREFIX):], parsed.query, self.command
        if not (LINEINFO_DOOR and "lineinfo" in BACKENDS
                and (rest in ("", "/") or rest.lstrip("/").split("/", 1)[0] == "lineinfo")):
            self._need_auth()
            return
        self.close_connection = True   # a rejection; see _reject
        accept = self.headers.get("Accept", "")
        page = method in ("GET", "HEAD") and "text/html" in accept
        guest = (check_preview and _guest_fallback(rest, page)
                 and _preview_admits("", self.headers.get("Host", ""), self.client_address[0]))
        if page:
            if guest:
                location = f"/{PREFIX}/lineinfo/"
            else:
                back = (rest[len("/lineinfo"):] if rest.startswith("/lineinfo") else "") or "/"
                if query:
                    back += "?" + query
                location = _login_location(back)
            self._respond(302, headers=(("Location", location), ("Cache-Control", "no-store")))
            return
        # An expired queue poll or press stops here. Give it the same mark as the door's own 401.
        headers = [("Cache-Control", "no-store")]
        if guest:
            headers.append(("X-KG-Preview", "1"))
        self._respond(401, headers=headers)

    def _gate_unanswered(self) -> None:
        """Answer a request whose session cookie the door's gate could not judge, because the door did not
        answer (_person_session). That is neither a yes nor a no, so the request gets a 503 that says to come
        back in two seconds, never the 401 or the sign-in page of a cookie the door refused, which would make
        everyone working while the door restarts look signed out. The body is plain text, which the web UI
        reads as a proxy saying that the serve is gone for the moment (livebuild.js, filewatch.js), and its
        reads try again after Retry-After (app_traces.js)."""
        self._try_again_soon(b"The studio did not answer in time. Try again in a moment.\n")

    def _try_again_soon(self, body: bytes) -> None:
        """A 503 that says to come back in two seconds, with ``body`` in plain text. Whether the web UI asks again
        depends on the operation: a build reports the server unreachable (livebuild.js), and a linked GPU's answer part
        is sent once more (kboxlink.js), as README.md says. kg-edge's router.rs try_again_soon is the same."""
        self._answer_without_body()
        self._respond(503, body, (("Content-Type", "text/plain; charset=utf-8"), ("Retry-After", "2"),
                                  ("Cache-Control", "no-store")))

    def _visit_counted(self) -> bool:
        """Count this request with its address's visitor requests (_VISITS), unless the gateway cannot tell the
        address apart from others (_counted), which is never counted. When the address has made _VISITOR_LIMIT of
        them in this window, answer it with a 429 and say False."""
        addr = self.client_address[0]
        if not _counted(addr) or _take(_VISITS, addr, _VISITOR_LIMIT) is not None:
            return True
        self._visits_spent()
        return False

    def _visits_spent(self) -> None:
        """The 429 for an address that has made all its visitor requests in this window."""
        self.close_connection = True               # a rejection; see _reject
        self._respond(429, headers=(("Retry-After", "60"), ("Cache-Control", "no-store")))

    def _visitor(self, method: str, parsed, rest: str, counted: bool = False) -> None:
        """A visitor's request for the door's paths or the prefix root (GW_LINEINFO_PREVIEW): it carries neither
        Basic nor a session the door's gate accepts. What a visitor may read is the door's to decide, from its
        preview snapshot, and the door refuses everything else itself. The gateway counts the request by address
        before anything else, and keeps visitors cheap and out of everything but the preview: only the prefix root
        (a redirect), the door's root and paths under _VISITOR_BASES, spelled as the door matches them in printable
        ASCII (_door_path) with no fragment, and only a bodiless GET or HEAD, or a POST of at most _VISITOR_MAX_BODY
        bytes (_VISITOR_BUILD_MAX_BODY on _VISITOR_BUILD_PATHS, _VISITOR_PACKED_MAX_BODY for a gzipped one on
        _VISITOR_PACKED_PATHS), with one Cookie field at most, reach the door, unsigned, on a seat or a passing place, within the
        visitor's deadlines. Anything else is answered as any request without a login is (_no_login), as it was
        before the preview. ``counted`` says the request was counted already, for the gate call it paid for."""
        if not counted and not self._visit_counted():
            return
        addr = self.client_address[0]
        door_path = _door_path(rest, parsed.query, visitor=True)
        if method in ("GET", "HEAD"):
            allowed = not self._has_unread_body()
        elif method == "POST":
            # exactly one length, of digits only, and no chunks
            lengths = self.headers.get_all("Content-Length", [])
            length = lengths[0].strip() if len(lengths) == 1 else ""
            packed = door_path in _VISITOR_PACKED_PATHS and self.headers.get_all("Content-Encoding", []) == ["gzip"]
            most = (_VISITOR_PACKED_MAX_BODY if packed else _VISITOR_BUILD_MAX_BODY if door_path in _VISITOR_BUILD_PATHS
                    else _VISITOR_MAX_BODY)
            allowed = (self.headers.get("Transfer-Encoding") is None and _DIGITS.fullmatch(length) is not None
                       and _length_value(length) <= most)
        else:
            allowed = False
        root = rest in ("", "/")
        if (not allowed or "#" in self.path or len(self.headers.get_all("Cookie", [])) > 1
                or not (root or door_path is not None) or (root and method == "POST")):
            self._no_login(check_preview=True)
            return
        if root:
            # the prefix root leads to the door, as it does for a person, and holds no seat: the connection closes
            self.close_connection = True
            self._respond(302, headers=(("Location", f"/{PREFIX}/lineinfo/"), ("Cache-Control", "no-store")))
            return
        # Only a visitor the door would show its preview to goes on: anyone on a door whose preview is public, and on
        # a door that shows it to invite links only, a browser whose kg_preview cookie the door minted for an invite
        # that is still good. Everyone else is answered here, from the door's cached answer.
        host, value = self.headers.get("Host", ""), _cookie_value(self.headers.get("Cookie", ""), _PREVIEW_COOKIE)
        if not (_preview_admits("", host, addr) or (value is not None and _preview_admits(value, host, addr))):
            self._no_login()
            return
        if _mcp_blocked("lineinfo", door_path):
            self._reject(403)                      # closed for a visitor as for everyone
            return
        # The connection's seat, else a passing place for this one request, after which the connection closes, else
        # a short wait for one when fewer visitors wait than there are passing places, else come back shortly.
        reader, writer, passing = self.rfile, self.wfile, None
        try:
            if not self._take_seat(self._seated_since):
                passes, waits = self.server._visitor_passes, self.server._visitor_waits
                got = passes.acquire(blocking=False)
                if not got and waits.acquire(blocking=False):
                    try:
                        got = passes.acquire(timeout=_VISITOR_PASS_WAIT_S)
                    finally:
                        waits.release()
                if not got:
                    self.close_connection = True   # a rejection; see _reject
                    self._respond(503, headers=(("Retry-After", "2"), ("Cache-Control", "no-store")))
                    return
                passing = passes
                self.close_connection = True
            self.rfile = _DeadlineReader(reader, self.connection, time.monotonic() + _VISITOR_BODY_S)
            self.wfile = _DeadlineWriter(writer, self.connection, _VISITOR_REPLY_S)
            # Unsigned: the actor signature says the owner's Basic sign-in, and a visitor is nobody. _proxy never
            # forwards Authorization, writes X-Forwarded-For itself, and passes the Cookie to the door, which
            # decides by it whether this is someone after all.
            self._proxy(method, "lineinfo", door_path, sign=False)
        except TimeoutError:
            self.close_connection = True           # past a deadline: the answer, if any, is cut off
        finally:
            self.rfile, self.wfile = reader, writer
            if passing is not None:
                passing.release()

    def _join(self, method: str, parsed, door_path: str) -> None:
        """The door's join or sign-in page (``door_path``), without Basic: a bodiless GET or HEAD, or a
        POST of at most _JOIN_MAX_BODY bytes from an address with failed joins and sign-ins to spare,
        goes to the door unsigned. Only the sign-in page's GET takes a query (where to go afterwards,
        and its own question of whether the browser is signed in)."""
        # (a query of printable ASCII only: http.client refuses to send any other request line)
        get_query = (door_path == "/_kg/login" and method in ("GET", "HEAD") and "#" not in self.path
                     and re.fullmatch(r"[\x21-\x7e]*", parsed.query) is not None)
        if method not in ("GET", "HEAD", "POST") or (not get_query and (
                parsed.query or "?" in self.path or "#" in self.path)):
            self._reject(404)
            return
        if method != "POST":
            if self._has_unread_body():
                self._reject(400)
                return
            self._proxy(method, "lineinfo", door_path + ("?" + parsed.query if parsed.query else ""), sign=False)
            return
        lengths = self.headers.get_all("Content-Length", [])
        if (self.headers.get("Transfer-Encoding") is not None or len(lengths) != 1
                or not _DIGITS.fullmatch(lengths[0].strip()) or len(self.headers.get_all("Cookie", [])) > 1):
            self._reject(400)
            return
        if _length_value(lengths[0]) > _JOIN_MAX_BODY:
            self._reject(413)
            return
        addr = self.client_address[0]
        counted = _counted(addr)      # never behind a proxy on this box, which gives everyone its address
        # The try is counted before it is made and given back when it did not fail, so POSTs sent
        # at the same moment cannot all pass under the limit.
        if counted and not _join_failed(addr, _JOIN_FAIL_LIMIT):
            self._reject(429)
            return
        self._status, self._backend_unreached, self._challenge_required = 0, False, False
        try:
            self._door_post(door_path)
        finally:
            # it stays counted when the reply's write fails (no status): a client that resets the
            # connection before reading the refusal would otherwise never use up its failed joins. A try
            # the door never got (down or restarting, so the gateway answered it with its own 502) is not
            # a failed one, but a door that took the POST and broke off may have checked it, so that counts.
            if counted and (0 < self._status < 400 or self._backend_unreached or self._challenge_required):
                _join_refund(addr)

    def _ungated_post(self, parsed, door_path: str) -> None:
        """The door's game, sign-out, or temporary account where visitors see the preview (LINEINFO_PREVIEW), without
        Basic and without the gate: a POST of exactly that path, with no query or fragment, one plain Content-Length of at most _JOIN_MAX_BODY bytes and
        at most one Cookie field, goes to the same door path (``door_path``) and nowhere else, unsigned. The door
        refuses another site's sign-out, ends only the session its cookie names (a suspended person's too) and
        always answers with that cookie expired. It makes a temporary account only for its own page, on a door
        whose preview is public, which shows a visitor that page anyway, and within the sign-ups its network has
        left. A game issues no session."""
        if parsed.query or "?" in self.path or "#" in self.path:
            self._reject(404)
            return
        lengths = self.headers.get_all("Content-Length", [])
        if (self.headers.get("Transfer-Encoding") is not None or len(lengths) != 1
                or not _DIGITS.fullmatch(lengths[0].strip()) or len(self.headers.get_all("Cookie", [])) > 1):
            self._reject(400)
            return
        if _length_value(lengths[0]) > _JOIN_MAX_BODY:
            self._reject(413)
            return
        self._door_post(door_path)

    def _door_post(self, door_path: str) -> None:
        """A door POST that passes without Basic (a join, a sign-in, a game, a sign-out or a temporary account) goes to the
        door unsigned, and its body has a visitor's deadline, _VISITOR_BODY_S in all, as _visitor gives one."""
        self._proxy_in_time("POST", "lineinfo", door_path, _VISITOR_BODY_S)

    def _proxy_in_time(self, method: str, app: str, backend_path: str, seconds: float) -> None:
        """_proxy, unsigned, for a request whose body must arrive within ``seconds`` in all, not per read: a door POST
        that passes without Basic, or a person's request. A client that sends its body slowly holds its connection no
        longer, and past the deadline the connection closes with no answer and nothing reaches the backend."""
        reader = self.rfile
        try:
            self.rfile = _DeadlineReader(reader, self.connection, time.monotonic() + seconds)
            self._proxy(method, app, backend_path, sign=False)
        except TimeoutError:
            self.close_connection = True
        finally:
            self.rfile = reader

    def _proxy(self, method: str, app: str, backend_path: str, sign: bool = True,
               bundle: bool = False):
        """Forward the request to ``app`` and relay its answer. A ``bundle`` request passed without
        Basic, so any answer but a 200 (a digest the serve does not offer, a backend that is down)
        is the answer an unknown path gets (_no_login), and only a real bundle tells the token was right."""
        host, port = BACKENDS[app]
        base = "/" + PREFIX + "/" + _mount(app)
        length = self._plain_length()
        if length is None:
            self._reject(400)
            return
        if length > MAX_REQUEST_BODY:
            self._reject(413)
            return
        budget_addr = None
        if length and hasattr(self.server, "_take_body_budget"):
            addr = self.client_address[0]
            if not self.server._take_body_budget(addr, _counted(addr), length):
                self.close_connection = True
                self._respond(503, b"gateway request-body budget reached; retry",
                              (("Content-Type", "text/plain"), ("Retry-After", "5")))
                return
            budget_addr = (addr, _counted(addr), length)
        conn = resp = None
        body = None
        try:
            body = self.rfile.read(length) if length else None
            if body is not None and len(body) != length:
                self._reject(400)
                return
            if body is not None:
                # The body is in, so a deadline it had (_DeadlineReader) is over: the reply gets ACTIVE_TIMEOUT, as
                # parse_request gives the body after the head, or a visitor's own deadline (_DeadlineWriter).
                self.connection.settimeout(ACTIVE_TIMEOUT)
            # The request is fully consumed, so the connection may be reused; every buffered response
            # below is re-framed with our own Content-Length, and a streamed one (_stream) is chunked.
            # Time both halves of the hop: an overflowing backend accept
            # queue makes connect() wait out SYN backoff for a request
            # the backend never saw, so every log says the op was fast.
            t_gw0 = time.monotonic()
            connect_ms = -1
            try:
                conn = _BackendConnection(host, port, _UPSTREAM_TIMEOUT_S, self.connection)
                conn.connect()          # explicit, so the connect is measurable
                # kept here: once an answer that closes the connection is read, conn.sock is None and the answer holds it
                backend = conn.sock
                connect_ms = int((time.monotonic() - t_gw0) * 1000)
                # The Basic creds authenticate the client to the
                # proxy and must not reach backend handlers or logs.
                # Every header that says where a request came from is the gateway's to write, so no client's copy
                # (Forwarded, X-Real-IP, any X-Forwarded-*) goes on.
                _drop = (_HOP_BY_HOP | _connection_tokens(self.headers)
                         | {"host", "authorization", "cookie", "expect", "forwarded", "x-real-ip",
                            "x-kscope-actor", "x-kscope-actor-sig",
                            "x-kscope-actor-ts", "x-kg-account", "x-kg-close",
                            # the visitor's address that a proxy named in GW_TRUSTED_PROXY gives kg-edge (README.md).
                            # This gateway never reads it, and no backend gets a client's.
                            "x-kg-client-ip",
                            # kg-edge's word to the door that the gateway compresses a page (relay.rs). This
                            # gateway never says it, and decodes the door's gzip itself, so it only drops a client's.
                            "x-kg-edge-relay"})
                door = app == "lineinfo" and LINEINFO_DOOR
                if door:
                    # A self-host door keeps its own sign-in in a cookie and checks that a
                    # cookie mutation's Origin matches https://<Host>, so it needs both as the
                    # browser sent them. It drops them itself before its serve.
                    _drop = _drop - {"cookie", "host"}
                headers = {k: v for k, v in self.headers.items()
                           if k.lower() not in _drop and not k.lower().startswith("x-forwarded-")}
                revalidates_page = _backend_validators(headers, self.headers.get("Sec-Fetch-Mode", ""))
                if not (door and self.headers.get("Host")):
                    headers["Host"] = f"{host}:{port}"
                headers["X-Forwarded-Prefix"] = base
                headers["X-Forwarded-Proto"] = "https"
                # The client's own address, so a serve that trusts this local proxy
                # (KSCOPE_TRUST_XFF=1) keys its per-address limits on each person rather
                # than on 127.0.0.1 for everyone. The client's copy was dropped above.
                headers["X-Forwarded-For"] = self.client_address[0]
                # One request per connection to the backend, said so: a backend that answers without reading the body
                # (the door does for some pages) then never reads the body as a next request, which would pass none of
                # the gateway's rules and carry the client's own X-Forwarded-For. The connection is closed after
                # this answer anyway, so nothing is lost.
                headers["Connection"] = "close"
                # Signed identity for the lineinfo backend (the serve verifies with
                # KSCOPE_ACTOR_KEY), and for no other app, which may not be the
                # operator's own and could replay it within the serve's 5 minutes.
                # Client copies of these headers were dropped above, so they cannot be
                # forged; only authenticated requests are signed. The MAC covers
                # "<unix ts>\n<user>" and the serve enforces freshness. Deploy gateway
                # and serve together: an old serve resolves the actor as unknown.
                if sign and app == "lineinfo":
                    ts = str(int(time.time()))
                    headers["X-KScope-Actor"] = USER
                    headers["X-KScope-Actor-Ts"] = ts
                    headers["X-KScope-Actor-Sig"] = hmac.new(
                        (ACTOR_KEY or PASS).encode(), f"{ts}\n{USER}".encode(),
                        "sha256").hexdigest()
                t_headers = time.monotonic()
                conn.request(method, backend_path, body=body, headers=headers)
                body = None
                if budget_addr is not None:
                    self.server._release_body_budget(*budget_addr)
                    budget_addr = None
                resp = conn.getresponse()
                # With the preview disabled here, an expired tab cannot reach the door's guest IDE.
                if door and not LINEINFO_PREVIEW:
                    del resp.headers["X-KG-Preview"]
                    # The queue page sends a redirect instead of the poll's marked 401.
                    if (resp.status == 302 and method == "GET" and backend_path.partition("?")[0] == "/_kg/line"
                            and "text/html" in self.headers.get("Accept", "") and resp.headers.get("Location") == "/"):
                        resp.headers.replace_header("Location", _login_location(backend_path))
                headers_ms = (time.monotonic() - t_headers) * 1000
                t_body = time.monotonic()
                # a bundle's answer other than a 200 is refused below, so its body is never read
                data, streamed = (b"", False) if bundle and resp.status != 200 else _small_body(resp, method)
                if streamed:
                    self._stream(resp, (t_gw0, connect_ms), base, backend, door, prefix=data, sign=sign)
                    return
                body_ms = (time.monotonic() - t_body) * 1000
            except _ClientGone:
                self.close_connection = True       # the client has gone: it gets no answer
                return
            except (ConnectionRefusedError, socket.error, http.client.HTTPException) as e:
                if bundle:
                    self._no_login()
                    return
                # the connect itself failed, so the backend never had the request
                self._backend_unreached = connect_ms < 0
                msg = f"backend '{app}' unavailable: {e}".encode()
                self._respond(502, msg, (("Content-Type", "text/plain"),),
                              hop=(t_gw0, connect_ms))
                return
        finally:
            body = None
            if budget_addr is not None:
                self.server._release_body_budget(*budget_addr)
            # A backend answer that closes its connection takes the hop's socket from conn, so both are closed.
            if resp is not None:
                resp.close()
            if conn is not None:
                conn.close()

        if bundle and resp.status != 200:
            self._no_login()
            return
        if resp.status < 200:
            # http.client swallows only 100 Continue: a 103 Early Hints leaves the real response
            # unread on a closed socket. Nothing honest to forward, so 502 and close.
            msg = (f"backend '{app}' sent an interim {resp.status} response "
                   f"the proxy cannot follow").encode()
            self.close_connection = True
            self._respond(502, msg, (("Content-Type", "text/plain"),),
                          hop=(t_gw0, connect_ms))
            return
        # The door asked for a game before checking the password. Read its code before compression.
        if (door and method == "POST" and backend_path == "/_kg/login" and resp.status == 403
                and len(data) <= _JOIN_MAX_BODY):
            try:
                reply = json.loads(data)
                self._challenge_required = isinstance(reply, dict) and reply.get("code") == "challenge_required"
            except (ValueError, RecursionError):
                pass
        t_prepare = time.monotonic()
        ctype = resp.getheader("Content-Type", "")
        encoding = resp.getheader("Content-Encoding")
        # A HEAD's backend length, which describes the GET: a GET longer than _STREAM_BODY_THRESHOLD goes on as it is
        # (_small_body), so neither it nor its HEAD is rewritten.
        head_length = 0
        if method == "HEAD":
            try:
                head_length = max(0, int(resp.getheader("Content-Length", "")))
            except ValueError:
                pass
        # Cache-Control: no-transform forbids changing the body, and a partial response's Content-Range
        # counts the backend's bytes, so the gateway rewrites and compresses neither.
        rewritable = (resp.status != 206 and head_length <= _STREAM_BODY_THRESHOLD
                      and "no-transform" not in _header_tokens(resp.headers.get_all("Cache-Control", [])))
        # A page whose own Content-Security-Policy forbids inline scripts (KernelScope's) would only refuse the
        # shim, and it uses relative URLs and needs none. A policy that allows them gets it: the self-host door's
        # login page posts to the root-relative /_kg/login, which without the shim leaves the mount.
        shim_page = (rewritable and "text/html" in ctype
                     and not _csp_forbids_inline_scripts(resp.headers.get_all("Content-Security-Policy", [])))
        # A self-host door (GW_LINEINFO_DOOR) gzips the viewer pages it serves under lineinfo/viewer/, and
        # without the shim their /api/ calls leave the mount, so a gzip page is decoded here, given the shim
        # and, for a GET from a client that takes gzip, compressed again below whatever its size, so that a
        # HEAD or a 304 that says gzip still describes it. Any other encoding, or a body that is not one gzip
        # member, is forwarded untouched and without the shim.
        decoded = False
        if shim_page and data and (encoding or "").strip().lower() == "gzip":
            page = _gunzip_page(data)
            if page is not None:
                data, encoding, decoded = page, None, True
        inject_html = shim_page and not encoding
        if inject_html and data:
            shim = _shim(base)
            low = data.lower()
            i = low.find(b"<head>")
            if i != -1:
                data = data[:i + 6] + shim + data[i + 6:]
            else:
                # after a leading doctype, which must come first or the browser renders in quirks mode (the
                # door's login page has no <head>)
                m = _DOCTYPE.match(data)
                at = m.end() if m else 0
                data = data[:at] + shim + data[at:]
        gzip_response = (
            method == "GET"
            and rewritable
            and (len(data) >= 1024 or decoded)
            and not encoding
            and _is_compressible(ctype)
            and _accepts_gzip(self.headers)
        )
        t_gzip = time.monotonic()
        if gzip_response:
            data = gzip.compress(data, compresslevel=6, mtime=0)
        gzip_ms = (time.monotonic() - t_gzip) * 1000
        prepare_ms = (time.monotonic() - t_prepare) * 1000

        headers = [(f"X-Gw-{name}-Ms", f"{value:.3f}") for name, value in (
            ("Headers", headers_ms), ("Body", body_ms),
            ("Prepare", prepare_ms), ("Gzip", gzip_ms))]
        response_length = len(data)
        # A HEAD or a 304 has no body, but its metadata describes what this client's GET gets: a shim page's GET
        # is rewritten, and a gzip page's GET is decoded and comes back gzip only to a client that takes gzip.
        bodiless = method == "HEAD" or resp.status == 304
        gzip_page = shim_page and bodiless and (encoding or "").strip().lower() == "gzip"
        page_rewritten = shim_page and (decoded or inject_html or gzip_page)
        rewritten = page_rewritten or gzip_response
        drop_encoding = decoded or (gzip_page and not _accepts_gzip(self.headers))
        if method == "HEAD":
            response_length = head_length
            # GET injects the shim into non-empty unencoded
            # HTML; HEAD metadata must describe that GET.
            if inject_html and response_length:
                response_length += len(_shim(base))
            # a gzip page's GET is decoded, given the shim and compressed again, to a length that only
            # the body decides, so its HEAD sends no length rather than the backend's
            elif gzip_page and response_length:
                response_length = -1
        response_hop = _HOP_BY_HOP | _connection_tokens(resp.headers)
        # Chromium forgets a cached Basic login when a request that carried it gets any 401, whatever scheme the 401
        # challenges with, so the door's own 401 for an expired sign-in would cost the owner the gateway's password
        # too. A request that passed Basic (``sign``) gets it as a 403 with the same body and no challenge,
        # marked X-Gw-Backend-Status: 401 so a page can still tell that it was signed out.
        status = 403 if resp.status == 401 and sign else resp.status
        vary_encoding = False
        seen_single: set[str] = set()
        for k, v in resp.getheaders():
            kl = k.lower()
            if kl in response_hop or kl in _OWN_RESPONSE_HEADERS:
                continue
            if kl in _SINGLE_RESPONSE_HEADERS:
                if kl in seen_single:
                    continue
                seen_single.add(kl)
            if status != resp.status and kl == "www-authenticate":
                continue
            if drop_encoding and kl == "content-encoding":
                continue                    # this client's GET is not the backend's encoding
            if rewritten and kl in _BYTE_BOUND_HEADERS:
                continue                    # they describe the backend's bytes, not these
            # a 304 vouches for the copy the browser holds, which is the gateway's only if it sent a marked tag
            if kl == "etag" and (revalidates_page if resp.status == 304 else page_rewritten):
                v = _page_etag(v)
            if kl == "location":
                v = _mount_location(base, v)
            if kl == "set-cookie" and not door and _claim_cookie(v):
                continue
            if kl == "set-cookie" and door:
                v = _scope_cookie(v)
            if kl == "vary" and "accept-encoding" in _header_tokens([v]):
                vary_encoding = True
            headers.append((k, v))
        if gzip_response:
            headers.append(("Content-Encoding", "gzip"))
        # a gzip page's encoding now follows the client's Accept-Encoding, whatever the backend's did
        if (gzip_response or decoded or gzip_page) and not vary_encoding:
            headers.append(("Vary", "Accept-Encoding"))
        if status != resp.status:
            headers.append(("X-Gw-Backend-Status", str(resp.status)))
        if door and resp.getheader(_DOOR_CLOSE) == "1":
            self.close_connection = True
        self._respond(status, data, headers, hop=(t_gw0, connect_ms),
                      length=response_length)


def _tls_context() -> ssl.SSLContext:
    cert, key = HERE / "cert.pem", HERE / "key.pem"
    if not cert.is_file() or not key.is_file():
        raise SystemExit("missing cert.pem/key.pem; run ./setup.sh first")
    # read first as gateway.env is (_read_secret), for its WARNING when others could read the key or it is a link; ssl
    # then loads it by its name, because the standard library cannot load a key from memory
    _read_secret(key)
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.minimum_version = ssl.TLSVersion.TLSv1_2
    try:
        ctx.load_cert_chain(cert, key)
    except (OSError, ssl.SSLError) as e:
        raise SystemExit(f"could not load cert.pem/key.pem: {e}")
    return ctx


# LEGACY
def main():
    _configure()
    ctx = _tls_context()
    if sys.argv[1:] == ["--check"]:
        print(f"configuration OK: bind={BIND} port={PORT} "
              f"apps={','.join(BACKENDS)}")
        return
    if sys.argv[1:]:
        raise SystemExit("usage: proxy.py [--check [KG_EDGE]]")
    httpd = GatewayServer((BIND, PORT), Handler)
    httpd.ssl_context = ctx
    _where = "127.0.0.1" if BIND == "127.0.0.1" else CFG.get('GW_PUBLIC_IP', '0.0.0.0')
    # never the prefix: this line lands in the journal, and the prefix is the address
    print(f"gateway up on https://{_where}:{PORT}/ (bind {BIND})", file=sys.stderr, flush=True)
    for line in _caps_lines():
        print(line, file=sys.stderr, flush=True)
    seats_line = _seats_warning()
    if seats_line:
        print(seats_line, file=sys.stderr, flush=True)

    # systemd and stop.sh stop the gateway with SIGTERM, whose default ends Python at once, so the finally
    # below would never have server_close write the closes at accept not logged yet. SystemExit raised here,
    # on the thread that runs serve_forever, unwinds it into that finally instead (calling shutdown() from
    # here would wait forever for the loop this handler interrupted), and a second SIGTERM ends it at once.
    def stop(signum, frame):
        signal.signal(signal.SIGTERM, signal.SIG_DFL)
        raise SystemExit(0)
    before = signal.signal(signal.SIGTERM, stop)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
        if before is not None:                          # (None: a handler set outside Python, kept as it is)
            signal.signal(signal.SIGTERM, before)


# LEGACY
class GatewayServer(ThreadingHTTPServer):
    daemon_threads = True
    # A slot is held for the whole connection, TLS handshake included.
    _slots = threading.BoundedSemaphore(MAX_CONNECTIONS)
    # Open connections per client address other than loopback, guarded by _per_address_lock.
    _per_address: dict = {}
    _per_address_lock = threading.Lock()
    # Visitors' seats, passing places and places to wait for one (Handler._visitor), which _configure sizes from
    # GW_VISITOR_CONNECTIONS when the preview is on: a seat is held between preview requests until its connection
    # closes or has held it _VISITOR_SEAT_S (Handler._route), a passing place for one request, a place to wait for up
    # to _VISITOR_PASS_WAIT_S. Together they are at most half of MAX_CONNECTIONS, so the other connections stay free
    # for everyone else.
    _visitor_seats = threading.BoundedSemaphore(_VISITOR_SEATS)
    _visitor_passes = threading.BoundedSemaphore(_VISITOR_SEATS // 2)
    _visitor_waits = threading.BoundedSemaphore(_VISITOR_SEATS // 2)
    # Browsers open several connections while booting the viewer; the default backlog of 5
    # causes intermittent fetch failures on a public TLS endpoint.
    request_queue_size = max(128, MAX_CONNECTIONS)
    ssl_context: ssl.SSLContext | None = None  # set in main(); tests run plaintext

    def __init__(self, *args, **kwargs):
        # Connections closed at accept since the last log line, by the cap that closed them; the monotonic
        # time before which no other line may be written; the timer that writes the next line, None while
        # none is due; and whether server_close has run, after which no timer starts. All guarded by
        # _per_address_lock (_closed_at_accept).
        self._closed = {"total": 0, "address": 0}
        self._closed_quiet_until = 0.0
        self._closed_log = None
        self._closing = False
        # Its wrong Basic logins (Handler._basic), whose log line server_close writes too.
        self._basic_tries = _BasicTries()
        # Guarded by _slot_cond, which a connection's end notifies: the connections that wait for their client
        # (_register_idle), the admitted connections by address, the connections waiting for a place (_admit), and
        # the request bodies held (_take_body_budget).
        self._slot_cond = threading.Condition()
        self._idle = {}
        self._conn_counts = {}
        self._waiting = 0
        self._body_bytes = 0
        self._body_per_addr = {}
        super().__init__(*args, **kwargs)

    def server_close(self):
        # The closes not logged yet go to the log now rather than with the process. A rejecting thread still
        # running (daemon threads are not waited for) finds _closing set and writes its line at once.
        super().server_close()
        with self._per_address_lock:
            self._closing = True
            timer, self._closed_log = self._closed_log, None
            line = self._closed_line()
        if timer is not None:
            timer.cancel()
        if line:
            print(line, file=sys.stderr, flush=True)
        self._basic_tries.close()

    def get_request(self):
        sock, addr = super().get_request()
        sock.settimeout(30.0)  # bounds the TLS handshake below and all later I/O
        return sock, addr

    def _register_idle(self, sock, addr: str, served: bool):
        """Mark ``sock``'s connection as waiting for its client, in its TLS handshake or for a request, so that it may
        be evicted (_evict_idle) until _unregister_idle; ``served`` says it has answered a request already."""
        key = id(sock)          # the entry holds sock, so no other live entry has its id
        with self._slot_cond:
            self._idle[key] = (time.monotonic(), addr, sock, served)
        return key

    def _unregister_idle(self, key) -> None:
        with self._slot_cond:
            self._idle.pop(key, None)

    def _take_body_budget(self, addr: str, counted: bool, length: int) -> bool:
        with self._slot_cond:
            if self._body_bytes + length > _BODY_BUDGET_BYTES:
                return False
            if counted and self._body_per_addr.get(addr, 0) + length > _BODY_BUDGET_PER_ADDR_BYTES:
                return False
            self._body_bytes += length
            if counted:
                self._body_per_addr[addr] = self._body_per_addr.get(addr, 0) + length
            return True

    def _release_body_budget(self, addr: str, counted: bool, length: int) -> None:
        with self._slot_cond:
            self._body_bytes = max(0, self._body_bytes - length)
            if counted:
                left = self._body_per_addr.get(addr, 0) - length
                if left > 0:
                    self._body_per_addr[addr] = left
                else:
                    self._body_per_addr.pop(addr, None)

    def _evict_idle(self, new_addr: str, same_addr_only: bool) -> bool:
        """Close a connection that has waited _IDLE_BEFORE_EVICT_S or more for its client, to make room for a new one
        from ``new_addr``, and say whether one was closed. With ``same_addr_only`` it is one of that address's own.
        Otherwise it is its own or one of an address holding at least two more connections than it would, the one
        holding the most, or its own when it would hold about as many. Among those a connection that has served no
        request yet goes first, since its client has shown nothing and loses only a reconnect, so silent sockets never
        outlast a signed-in person's idle one; then the one idle longest. kg-edge's state.rs evict_idle is the same."""
        with self._slot_cond:
            now = time.monotonic()
            count = self._conn_counts.get
            new_cnt = count(new_addr, 0) + 1             # with the new connection
            allowed = [(since, addr, sock, served) for since, addr, sock, served in self._idle.values()
                       if now - since >= _IDLE_BEFORE_EVICT_S
                       and (addr == new_addr or not same_addr_only and count(addr, 0) >= new_cnt + 2)]
            if not allowed:
                return False
            if any(not served for *_, served in allowed):
                allowed = [e for e in allowed if not e[3]]
            cands = allowed
            if not same_addr_only:
                most = max(count(addr, 0) for _, addr, _, _ in allowed)
                same = [e for e in allowed if e[1] == new_addr]
                cands = same if same and new_cnt + 2 > most else [e for e in allowed if count(e[1], 0) == most]
            _, _, sock, _ = min(cands, key=lambda e: e[0])
            del self._idle[id(sock)]
        try:
            # the TCP socket's shutdown: an SSLSocket's would also drop its TLS state under the thread that uses it
            socket.socket.shutdown(sock, socket.SHUT_RDWR)
        except OSError:
            return False                                 # closed already: its slot is on its way back
        return True

    def _admit(self, slots, addr: str, counted: bool) -> "str | None":
        """Take a place for a new connection from ``addr``: one of the address's MAX_PER_ADDRESS when it is
        ``counted``, and one of ``slots``, both or neither. Past either cap the connection waits up to _ACCEPT_WAIT_S
        for a place: a connection that ends frees one, and once an idle one may be evicted for it
        (_evict_idle), one is. At most MAX_CONNECTIONS connections wait at once, so a flood of them holds no more
        threads than the admitted ones; one past them is refused at once. Returns None once admitted, else the cap
        that refused it, "total" or "address"."""
        deadline = time.monotonic() + _ACCEPT_WAIT_S
        waiting = evicted = False
        with self._slot_cond:
            try:
                while True:
                    with self._per_address_lock:
                        room = not counted or self._per_address.get(addr, 0) < MAX_PER_ADDRESS
                        if room and slots.acquire(blocking=False):
                            if counted:
                                self._per_address[addr] = self._per_address.get(addr, 0) + 1
                            self._conn_counts[addr] = self._conn_counts.get(addr, 0) + 1
                            return None
                    if not waiting:
                        if self._waiting >= MAX_CONNECTIONS:
                            break
                        self._waiting, waiting = self._waiting + 1, True
                    left = deadline - time.monotonic()
                    if left <= 0:
                        break
                    evicted = evicted or self._evict_idle(addr, same_addr_only=not room)
                    # woken when a connection ends, and at least every 0.1 s, as an idle one may come of age
                    self._slot_cond.wait(min(left, 0.1))
            finally:
                if waiting:
                    self._waiting -= 1
        return "total" if room else "address"

    def process_request_thread(self, request, client_address):
        # No place: close before any TLS work. This runs on the
        # connection's own thread, so its wait never blocks the accept loop.
        slots = self._slots          # the same object is released below
        addr = client_address[0]
        counted = not addr.startswith("127.") and addr != "::1"
        refused = self._admit(slots, addr, counted)
        if refused:
            # counted before the close, so a client that sees it closed finds it in the count
            self._closed_at_accept(refused)
            try:
                self.shutdown_request(request)
            except OSError:
                pass
            return
        try:
            self._process_request_thread_inner(request, client_address)
        finally:
            slots.release()
            with self._slot_cond:
                if counted:
                    with self._per_address_lock:
                        left = self._per_address.pop(addr) - 1
                        if left:
                            self._per_address[addr] = left
                left = self._conn_counts.pop(addr, 0) - 1
                if left > 0:
                    self._conn_counts[addr] = left
                self._slot_cond.notify_all()

    def _closed_at_accept(self, cap: str) -> None:
        """Count a connection closed at accept by ``cap``, "total" (MAX_CONNECTIONS) or "address"
        (MAX_PER_ADDRESS), and see that a log line says so. Only a closed connection comes here, so an
        admitted one costs nothing more. The first close after a quiet _CLOSED_LOG_S is written at once; the
        closes after it wait for a timer that writes them together once _CLOSED_LOG_S has passed since that
        line, so a burst makes one line a minute however long it lasts, and server_close writes any that are
        still waiting."""
        line = timer = None
        with self._per_address_lock:
            self._closed[cap] += 1
            if self._closed_log is not None:
                return                                  # a line is due already
            wait = self._closed_quiet_until - time.monotonic()
            if wait > 0 and not self._closing:
                timer = self._closed_log = threading.Timer(wait, self._log_closed)
            else:
                line = self._closed_line()
        if timer is not None:
            timer.daemon = True
            timer.start()
        elif line:
            print(line, file=sys.stderr, flush=True)

    def _log_closed(self) -> None:
        """The timer's line: the closes counted since the last line."""
        with self._per_address_lock:
            self._closed_log = None
            line = self._closed_line()
        if line:
            print(line, file=sys.stderr, flush=True)

    def _closed_line(self) -> "str | None":
        """Called under _per_address_lock: the log line for the closes counted since the last one, with the
        caps that made them and never an address, or None when there were none. The counts start again, and
        no other line may follow for _CLOSED_LOG_S."""
        total, address = self._closed["total"], self._closed["address"]
        if not (total or address):
            return None
        self._closed = {"total": 0, "address": 0}
        self._closed_quiet_until = time.monotonic() + _CLOSED_LOG_S
        return (f"gateway: new connections closed at accept since the last such line: {total} at the cap "
                f"of {MAX_CONNECTIONS} in all (GW_MAX_CONNECTIONS) and {address} at the cap of "
                f"{MAX_PER_ADDRESS} from one address (GW_MAX_PER_ADDRESS)")

    def _process_request_thread_inner(self, request, client_address):
        # Handshake on the connection's own thread, never the accept loop, where one stalled
        # client would block everyone; it is bounded by the 30 s timeout.
        if self.ssl_context is not None:
            try:
                request = self.ssl_context.wrap_socket(request, server_side=True, do_handshake_on_connect=False)
            except OSError:
                return  # wrap_socket already closed the fd
            # the handshake waits on the client, so meanwhile the connection may be evicted, as one that has served no
            # request yet (_evict_idle)
            key = self._register_idle(request, client_address[0], served=False)
            try:
                request.do_handshake()
                shaken = True
            except OSError:                                 # ssl.SSLError among them
                shaken = False
            self._unregister_idle(key)
            if not shaken:
                request.close()
                return
            # The 30 s pre-handshake deadline is tight, but large assets on a slow link must
            # not be truncated. handle_one_request lowers this to IDLE_TIMEOUT while
            # waiting; parse_request restores it.
            request.settimeout(ACTIVE_TIMEOUT)
        super().process_request_thread(request, client_address)


# ---- which gateway runs: GW_EDGE ----

def _edge_binary(cfg: dict, staged: "Path | None" = None) -> "Path | None":
    """The kg-edge binary that runs this gateway in place of the Python code above, or None when GW_EDGE=0.

    GW_EDGE is a 0/1 setting in gateway.env, on when unset or empty. kg-edge (kg-edge/, README "kg-edge, the Rust
    gateway") is this gateway in Rust: it reads the same gateway.env, cert.pem and key.pem and answers every request as
    this file does. The binary is kg-edge beside this file (an installed gateway's layout), else this checkout's
    `make kg-edge` build. Only `proxy.py --check KG_EDGE` names another (``staged``): the release routes check a staged
    kg-edge that way before they rename it beside this file. No environment variable picks the binary, so the kg-edge
    that runs is always the one a release checked and put beside this file. With no binary there the gateway refuses
    to start rather than run the Python one, so the setting always says which gateway runs."""
    if not _switch(cfg, "GW_EDGE", default=True):
        return None
    places = [staged] if staged else [HERE / "kg-edge", HERE / "kg-edge" / "target" / "release" / "kg-edge"]
    for place in places:
        if place.is_file() and os.access(place, os.X_OK):
            return place
    raise SystemExit(f"kg-edge runs unless GW_EDGE=0, but no kg-edge binary is at {' or '.join(map(str, places))}: "
                     "build one with `make kg-edge`, or set GW_EDGE=0 to run the Python gateway (LEGACY)")


if __name__ == "__main__":
    # `--check KG_EDGE` checks with a staged kg-edge (_edge_binary); taking it out of argv leaves main() and kg-edge
    # the plain --check. A deploy script can read the usage line below to know a release takes KG_EDGE.
    staged = None
    if len(sys.argv) == 3 and sys.argv[1] == "--check" and not sys.argv[2].startswith("-"):
        staged = Path(sys.argv.pop(2))
    if sys.argv[1:] not in ([], ["--check"]):
        raise SystemExit("usage: proxy.py [--check [KG_EDGE]]")
    cfg = _load_env(warn=False)      # the gateway that runs, kg-edge or main(), reads it again and says any WARNING
    _warn_example_values(cfg)
    edge = _edge_binary(cfg, staged)
    if edge is not None:
        # the same process becomes kg-edge, so start.sh's pid file, stop.sh and systemd keep following it
        os.execv(edge, [str(edge), "gateway", "--dir", str(HERE), *sys.argv[1:]])
    main()
