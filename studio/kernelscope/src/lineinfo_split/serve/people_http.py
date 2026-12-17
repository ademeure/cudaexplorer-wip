"""HTTP body-holding caps, refusal responses, and retry/removed pages for the personal front."""
from __future__ import annotations

import contextlib
import json
import socket
import sys
import threading
import time
import urllib.parse

from . import admission, person_budget, person_rate, queued_presses, release_notice


def _people():
    from . import people
    return people


HELD_BUSY = "held_bodies_busy"
LARGE_BUSY = "large_bodies_busy"
REQUESTS_BUSY = "requests_busy"
BUSY_CODES = (HELD_BUSY, LARGE_BUSY, REQUESTS_BUSY)
REQUEST_REFUSAL_CODES = (person_rate.CODE, person_budget.CODE)

# The arguments that make GPU work of each op whose body decides it (gpu_ops.gpu_use): how the front judges a body it
# did not parse for a release's notice (PersonalFront._gpu_run), as the costliest request its route allows, but for
# what its first bytes set for certain (person_budget.unread_arguments).
_ANY_GPU_BODY = {"early_run": {}, "run": {}, "action": "init", "include": ["cubin_ref"]}

_ANSWERED = object()

# A page that asks again by itself after ``again`` seconds, for a browser's page load the front cannot answer yet:
# one that waits for room (send_waiting) or one past its person's request rate (send_too_fast_page).
_RETRY_PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><meta name="color-scheme" content="light dark">
<meta http-equiv="refresh" content="{again}"><title>{title} - CUDA Explorer</title><style>
:root{{--bg:#f6f7f9;--fg:#16191d;--muted:#59616d;--card:#fff;--line:#d8dce2}}
@media (prefers-color-scheme:dark){{:root{{--bg:#111418;--fg:#e6e8eb;--muted:#9aa3ad;--card:#1a1e24;--line:#2e343c}}}}
body{{margin:0;min-height:100vh;display:grid;place-items:center;background:var(--bg);color:var(--fg);
font:15px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif}}
main{{box-sizing:border-box;width:calc(100% - 32px);max-width:460px;padding:24px;border:1px solid var(--line);
border-radius:10px;background:var(--card)}}
h1{{font-size:19px;margin:0 0 8px}}p{{margin:0 0 16px}}.h{{font-size:13px;color:var(--muted);margin:16px 0 0}}
</style></head><body><main><h1>{heading}</h1><p>{sentence}</p>
<p class="h">{hint}</p>
</main></body></html>
"""

_PENDING = "Your old workspace is still being cleared, so a new one cannot start yet. Try again in a minute."
_REMOVED_PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><meta name="color-scheme" content="light dark">
<meta name="referrer" content="same-origin"><!-- under the serve's no-referrer a form POST says Origin: null,
which the front door refuses as cross-origin; same-origin sends the page's own origin with it -->
<title>Your workspace was removed - CUDA Explorer</title><style>
:root{{--bg:#f6f7f9;--fg:#16191d;--muted:#59616d;--card:#fff;--line:#d8dce2;--accent:#2b6cb0;--on:#fff;--warn:#8a5a00}}
@media (prefers-color-scheme:dark){{:root{{--bg:#111418;--fg:#e6e8eb;--muted:#9aa3ad;--card:#1a1e24;--line:#2e343c;
--accent:#5b9ee6;--on:#0b0d10;--warn:#e0b050}}}}
body{{margin:0;min-height:100vh;display:grid;place-items:center;background:var(--bg);color:var(--fg);
font:15px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif}}
main{{box-sizing:border-box;width:calc(100% - 32px);max-width:460px;padding:24px;border:1px solid var(--line);
border-radius:10px;background:var(--card)}}
h1{{font-size:19px;margin:0 0 8px}}p{{margin:0 0 16px}}.w{{color:var(--warn)}}
button{{font:inherit;padding:9px 16px;border:0;border-radius:6px;background:var(--accent);color:var(--on);cursor:pointer}}
.h{{font-size:13px;color:var(--muted);margin:16px 0 0}}
</style></head><body><main><h1>Your workspace was removed</h1><p>{sentence}</p>{pending}
<form method="post" action="start-again"><button>Start a new workspace</button></form>
<p class="h">If you are asked to sign in, use your username and password, or ask the studio's owner for a new invite.
</p></main></body></html>
"""


class Unavailable(RuntimeError):
    def __init__(self, code, text):
        super().__init__(text)
        self.code = code


class Capped(Unavailable):
    """A cap of the person's cgroup stopped their serve or failed their request (person_cgroups.py:hit)."""


def _bare(refused):
    """A refusal (an Unavailable or an admission.Refused) as a new one of its code and text only, to keep past its
    except clause. The caught one's traceback holds the frames it passed, the keeper's among them, so keeping it makes
    a cycle that holds those frames' locals, a received body's buffer among them, until a cyclic collection, long
    after the held bytes were given back."""
    kind = admission.Refused if isinstance(refused, admission.Refused) else Unavailable
    return kind(refused.code, str(refused))


class _LoadTurn:
    """One request's turn on its person's start or page load (Backend.load), as _await_load let it through. Several
    requests share one load, the page loads of a reload let through again among them (Admission._page_again): each
    one's end holds the load's room from then (_page_loaded), and the load is done once none of them is still
    beginning (_turn_ended)."""
    __slots__ = ("action",)

    def __init__(self, action):
        self.action = action


class Resting(Exception):
    """A page's own poll of ``path`` (page_poll) while its person's serve is stopped: the front answers it
    (resting_answer) rather than start the serve."""

    def __init__(self, path):
        super().__init__(path)
        self.path = path


class Removed(Unavailable):
    """The person's workspace was removed, by the owner or after ``ttl_hours`` without use; ``pending`` while the
    old one is still being cleared. Its text is the one sentence the page and the API refusal both say."""
    def __init__(self, why, ttl_hours, pending=False):
        if why == "owner":
            said = "The studio's owner removed your workspace, so its kernels and results are gone."
        else:
            from .server import _hours
            said = f"Your workspace was removed after {_hours(ttl_hours)} without use, so its kernels and results are gone."
        super().__init__("workspace_removed", said)
        self.why, self.pending = why, pending


def _costliest(path, op, headers, body=None, read=None):
    """How the front judges a POST whose body it did not parse (PARSE_MAX_BYTES): as the costliest request its route
    allows, so a large body never buys a cheaper judgement than its parse would. An MCP call is judged as the costliest
    call of the tool ``op`` its first bytes name (person_budget.called_tool), the only tool its serve then runs (none,
    for a retired or unknown name, which is judged as main judged it), or when they name none, charged as the costliest
    tool's and admitted as the costliest action. ``body``: a SASS edit's,
    received before its charge, which its bytes decide (person_budget.SCANNED_OP); ``read``: what its first bytes set
    for certain (person_budget.head_arguments). -> (it is an action, it builds, it runs in a worker, its charge on the
    hourly budget, and what its serve must find in it for that charge, as person_budget.unread_arguments says)."""
    if path == "/mcp" and op is None:
        return True, True, True, person_budget.unread_charge(person_budget.COSTLIEST_TOOL, headers), {}
    arguments, stamp = person_budget.unread_arguments(op, body, read)
    # whether its costliest arguments build: every BUILD_OPS op's do, a plain run's do not, and a ref_compare naming
    # no ref does (it compares against this source's reference when nothing is pinned)
    return (admission.may_act(op), admission.builds(op, arguments), admission.may_fork_worker(op),
            person_budget.charge(op, arguments, headers), stamp)


def _resends(path, op, post, unread):
    """Whether the front keeps a request's body past its forward, to send it once more as a build of the kernel its
    serve names (UNADMITTED_BUILD_HEADER, _admit_as_build): a POST of a collect (admission.COLLECT_OPS) or of an op
    that may collect a manual build's proof before it runs (phased.AUTO_VERIFY_OPS), an MCP tool by the op it runs,
    whose body the front parsed whole. The front cannot tell which of them will, so it keeps every such body: in
    HeldBodies until its serve's answer begins, which for an op its serve answers only once it ends is the whole op,
    and it counts against its person's held bytes meanwhile. A larger body is given back at its forward, as every other
    is, and a 409 its serve answers to it goes on to its client."""
    from .gpu_ops import MCP_NAMED_OPS
    from .phased import AUTO_VERIFY_OPS
    if not (post and not unread and isinstance(op, str)):
        return False
    name = MCP_NAMED_OPS.get(op, op) if path == "/mcp" else op
    return name in admission.COLLECT_OPS or name in AUTO_VERIFY_OPS


def _named_build(response, header):
    """The kernel a person's serve names in its reply's ``header`` when that is a kernel's name, else None: the build
    this request must first be let through as (UNADMITTED_BUILD_HEADER, _admit_as_build), or the build its reply
    leaves parked (PARKED_BUILD_HEADER, admission.Admission.release's ``parks``). The serve is the person's own
    process, so its word moves only that person's own admission."""
    from ..items import family
    kernel = response.getheader(header)
    return kernel if family.kernel_ok(kernel) else None


def _front_held_most(length):
    """The most the front may hold of everyone's bodies once it takes a body of ``length`` bytes: all of HELD_BYTES
    for a small body, and all but HELD_SMALL_RESERVE for one over PARSE_MAX_BYTES."""
    p = _people()
    return p.HELD_BYTES - p.HELD_SMALL_RESERVE if length > p.PARSE_MAX_BYTES else p.HELD_BYTES


def _held_busy():
    """The refusal of a body past a cap of held bytes (HeldBodies)."""
    p = _people()
    return Unavailable(HELD_BUSY, f"The studio already holds as much of your requests' content as it holds at once "
                                  f"({p.HELD_BYTES_PER_PERSON >> 20} MiB of yours, {p.HELD_BYTES >> 20} MiB in all).")


def _requests_busy(agent, bodyless, to_answer=False):
    """The refusal of one more of a person's requests held at the front: before its forward, of their own or their
    agent's, with a body or without one (HELD_REQUESTS_PER_PERSON, HELD_BODYLESS_PER_PERSON), or, when ``to_answer``,
    of either kind and either side together until its answer (HELD_TO_ANSWER_PER_PERSON)."""
    p = _people()
    if to_answer:
        return Unavailable(REQUESTS_BUSY, f"The studio is already taking in or holding {p.HELD_TO_ANSWER_PER_PERSON} "
                                          f"of your requests and your agent's together, as many as it holds at once.")
    most = p.HELD_BODYLESS_PER_PERSON if bodyless else p.HELD_REQUESTS_PER_PERSON
    which = "requests without a body" if bodyless else "requests"
    whose = "your agent's" if agent else "your"
    return Unavailable(REQUESTS_BUSY, f"The studio is already taking in or holding {most} of {whose} {which}, as many "
                                      f"as it holds at once.")


class HeldBodies:
    """The request bodies the front holds now, each from the first byte it reads until its person's serve has it (or
    until that serve's answer begins, for a body the front may send once more, _resends), held to
    HELD_BYTES_PER_PERSON and HELD_BYTES of bytes (bodies over PARSE_MAX_BYTES to all of HELD_BYTES but
    HELD_SMALL_RESERVE), and LARGE_RECEIVES_PER_PERSON and LARGE_RECEIVES of bodies over PARSE_MAX_BYTES while they
    are received, and how often each cap refused one and the most held, since the front started (status); the
    connections lingering before their close, of which what they read is dropped (_linger, start_linger); and the
    requests the front holds: before their forward, of each person's own and their agent's apart,
    HELD_REQUESTS_PER_PERSON with a body and HELD_BODYLESS_PER_PERSON without one at most, and until their answer,
    HELD_TO_ANSWER_PER_PERSON of both kinds and both sides together at most (hold_request)."""

    def __init__(self):
        self._mu = threading.Lock()
        self._held = {}                 # {connection: (person key, body bytes, whether it is still being received)}
        self._lingering = {}            # {person key: their connections lingering now}
        self._requests = {}             # {(person key, an agent's, bodyless): such requests held before their forward}
        self._to_answer = {}            # {person key: their requests and their agent's held until their answer}
        self.refused = {HELD_BUSY: 0, LARGE_BUSY: 0, REQUESTS_BUSY: 0}
        self.most_bytes = self.most_bytes_of_one = self.most_to_answer_of_one = 0

    def take(self, connection, person, length, counted=True):
        """Count ``person``'s body of ``length`` bytes on ``connection`` as held until give_back, and as received until
        received(), in place of what was counted of it before (the first bytes of an MCP call), or raise Unavailable,
        HELD_BUSY or LARGE_BUSY, past a cap, and then count no more than before. ``counted`` False: such a refusal
        is not counted in ``refused``, for the first bytes of a call refused and counted already, which are read only
        for its id (PersonalFront._call_at_hand), so that no refusal is counted twice."""
        self._judge(connection, person, length, take=True, counted=counted)

    def check(self, connection, person, length):
        """Raise what take() would for ``person``'s body of ``length`` bytes on ``connection`` now, and count nothing:
        a body received after its checks meets a full cap before it waits for its serve and its room, not after."""
        self._judge(connection, person, length, take=False)

    def _judge(self, connection, person, length, take, counted=True):
        p = _people()
        parse_max = p.PARSE_MAX_BYTES
        large_per = p.LARGE_RECEIVES_PER_PERSON
        large_all = p.LARGE_RECEIVES
        bytes_per = p.HELD_BYTES_PER_PERSON
        with self._mu:
            others = [record for held_on, record in self._held.items() if held_on is not connection]
            theirs = [(n, coming) for key, n, coming in others if key == person]
            held = sum(n for _key, n, _coming in others)
            if length > parse_max and (
                    sum(n > parse_max and coming for n, coming in theirs) >= large_per
                    or sum(n > parse_max and coming for _key, n, coming in others) >= large_all):
                refused = Unavailable(LARGE_BUSY, f"This request is over {parse_max >> 10} KiB, and the "
                                      f"studio is already taking in as many of those as it takes at once "
                                      f"({large_per} of yours, {large_all} in all).")
            elif (sum(n for n, _coming in theirs) + length > bytes_per
                  or held + length > _front_held_most(length)):
                refused = _held_busy()
            else:
                if take:
                    self._held[connection] = (person, length, True)
                    self.most_bytes = max(self.most_bytes, held + length)
                    self.most_bytes_of_one = max(self.most_bytes_of_one, sum(n for n, _coming in theirs) + length)
                return
            if counted:
                self.refused[refused.code] += 1
        raise refused

    def resize(self, connection, length):
        """Count the body on ``connection`` at ``length`` bytes from now, the size of one the front rewrote in its
        place, or, when it is larger and passes a cap, raise Unavailable HELD_BUSY and count it as before: every
        rewrite, as JSON's numbers may grow when written again."""
        bytes_per = _people().HELD_BYTES_PER_PERSON
        with self._mu:
            if connection not in self._held:
                return
            person, before, coming = self._held[connection]
            others = [record for held_on, record in self._held.items() if held_on is not connection]
            theirs = sum(n for key, n, _coming in others if key == person) + length
            held = sum(n for _key, n, _coming in others) + length
            if length > before and (theirs > bytes_per or held > _front_held_most(length)):
                self.refused[HELD_BUSY] += 1
                raise _held_busy()
            self._held[connection] = (person, length, coming)
            self.most_bytes, self.most_bytes_of_one = max(self.most_bytes, held), max(self.most_bytes_of_one, theirs)

    def received(self, connection, length):
        """The ``length`` bytes on ``connection`` that were being received have come: they no longer count against the
        bodies received at once, and count on as held until give_back. They are the whole body, or the first bytes of
        a large MCP call, whose whole length was counted while they came (people.PersonalFront._take_in)."""
        with self._mu:
            if connection in self._held:
                self._held[connection] = (self._held[connection][0], length, False)

    def give_back(self, connection):
        """Count the body on ``connection`` held no longer, if it is: its serve has it, or never will."""
        with self._mu:
            self._held.pop(connection, None)

    def start_linger(self, person) -> bool:
        """Count one more of ``person``'s connections lingering before its close (_linger) -> True, or False when
        LINGER_PER_PERSON of theirs or LINGER_AT_ONCE in all linger now, and it closes at once instead."""
        p = _people()
        return self._count_one(self._lingering, person, p.LINGER_PER_PERSON, p.LINGER_AT_ONCE)

    def end_linger(self, person):
        self._uncount_one(self._lingering, person)

    def hold_request(self, person, agent, bodyless):
        """Count one more of ``person``'s requests held at the front (PersonalFront._hold), their agent's when
        ``agent``, and one without a body when ``bodyless``, both before its forward and, with their agent's, until its
        answer -> what it counts as, for release_request and release_to_answer. Raises Unavailable REQUESTS_BUSY, and
        counts the refusal, when as many of those are held now as are held at once (HELD_REQUESTS_PER_PERSON,
        HELD_BODYLESS_PER_PERSON, HELD_TO_ANSWER_PER_PERSON)."""
        p = _people()
        limit = p.HELD_BODYLESS_PER_PERSON if bodyless else p.HELD_REQUESTS_PER_PERSON
        to_answer_limit = p.HELD_TO_ANSWER_PER_PERSON
        kind = (person, agent, bodyless)
        with self._mu:
            before = self._requests.get(kind, 0) >= limit
            if before or self._to_answer.get(person, 0) >= to_answer_limit:
                self.refused[REQUESTS_BUSY] += 1
                raise _requests_busy(agent, bodyless, to_answer=not before)
            self._requests[kind] = self._requests.get(kind, 0) + 1
            self._to_answer[person] = self._to_answer.get(person, 0) + 1
            self.most_to_answer_of_one = max(self.most_to_answer_of_one, self._to_answer[person])
        return kind

    def release_request(self, kind):
        """The request counted as ``kind`` is held before its forward no longer: it went on to its serve, or ended."""
        self._uncount_one(self._requests, kind)

    def release_to_answer(self, kind):
        """The request counted as ``kind`` is held until its answer no longer: its answer has gone, or it ended."""
        self._uncount_one(self._to_answer, kind[0])

    def _count_one(self, counts, person, per_person, in_all=None) -> bool:
        with self._mu:
            if counts.get(person, 0) >= per_person or (in_all is not None and sum(counts.values()) >= in_all):
                return False
            counts[person] = counts.get(person, 0) + 1
            return True

    def _uncount_one(self, counts, person):
        with self._mu:
            counts[person] -= 1
            if not counts[person]:
                del counts[person]

    def status(self) -> dict:
        """The root's GET /api/status block front_bodies: what is held now, how many large bodies are being received
        now, the connections lingering now, the requests held now before their forward and until their answer, the
        most held at once, of all bytes, of one person's bytes and of one person's requests until their answer,
        their agent's included, and the refusals counted under each of HELD_BUSY, LARGE_BUSY and REQUESTS_BUSY,
        so a load test can show that no fair page met a cap."""
        parse_max = _people().PARSE_MAX_BYTES
        with self._mu:
            held = list(self._held.values())
            return {"held_bytes": sum(n for _key, n, _coming in held),
                    "held_large": sum(n > parse_max and coming for _key, n, coming in held),
                    "lingering": sum(self._lingering.values()), "held_requests": sum(self._requests.values()),
                    "held_to_answer": sum(self._to_answer.values()),
                    "most_bytes": self.most_bytes, "most_bytes_of_one": self.most_bytes_of_one,
                    "most_to_answer_of_one": self.most_to_answer_of_one, "refused": dict(self.refused)}


def _receive(handler, length, head=b""):
    """The request's body of ``length`` bytes, of which ``head`` was received before, whole within its deadline for the
    rest (RECEIVE_FLOOR_BYTES_S, RECEIVE_GRACE_S). Raises Unavailable (bad_request) when it ends early or late."""
    p = _people()
    floor_s, grace_s = p.RECEIVE_FLOOR_BYTES_S, p.RECEIVE_GRACE_S
    deadline = p.time.monotonic() + (length - len(head)) / floor_s + grace_s
    body, got = getattr(p, "bytearray", bytearray)(length), len(head)
    body[:got] = head
    view = memoryview(body)
    sock = handler.connection
    timeout = sock.gettimeout()
    try:
        while got < length:
            left = deadline - p.time.monotonic()
            if left <= 0:
                raise TimeoutError()
            sock.settimeout(left if timeout is None else min(left, timeout))
            read = handler.rfile.readinto1(view[got:])
            if not read:
                raise Unavailable("bad_request", "the request body ended early")
            got += read
    except TimeoutError as exc:
        raise Unavailable("bad_request", f"the request body did not arrive in time: {length} bytes are taken at "
                          f"{floor_s >> 10} KiB/s at least, after {grace_s:.0f} s") from exc
    finally:
        view.release()
        sock.settimeout(timeout)
    return body


def _at_hand(handler, most):
    """Up to ``most`` bytes of the request's body that have come already, read without waiting for any more."""
    sock = handler.connection
    timeout = sock.gettimeout()
    came = bytearray()
    try:
        sock.settimeout(0.0)
        while len(came) < most:
            chunk = handler.rfile.read1(most - len(came))
            if not chunk:
                break                           # nothing more has come, or the connection ended
            came += chunk
    except OSError:
        pass                                    # a reset: what came before it
    finally:
        sock.settimeout(timeout)
    return bytes(came)


def _call_id(document):
    """The id of the MCP call ``document`` (JSON the front parsed) when it is a tools/call with one, else None: a
    notification has none and is never dispatched (mcp_binding.py), so it builds nothing."""
    return document.get("id") if isinstance(document, dict) and document.get("method") == "tools/call" else None


def send_bodies_busy(handler, refused, head=b"", rpc_id=None):
    """Answer a request whose body the front would not take in yet (HeldBodies): 503 with a Retry-After, which the
    page waits out (webui/kssession.js), and the connection closes, as its body is left unread on it (_linger). An MCP
    call gets it as a JSON-RPC error, with the refusal as its data, and the call's id: ``rpc_id``, the one the front
    read from its parse when it was parsed whole, or from a large call's head (person_budget.called_tool_and_id), so a
    call in the SDKs' order, its id after params, is answered by its id too; or else the one
    the first bytes of its body the front received (``head``) give (person_budget.call_id), whose scan may stop before
    an id that comes late, else none; of a call refused unread for its person's held requests or
    large receives, or of a large one refused unread for held bytes, what of it had come (PersonalFront._call_at_hand). A HEAD gets the answer's headers alone."""
    retry_after = _people().BUSY_RETRY_AFTER_S
    handler.close_connection = True
    handler._extra_headers = {"Retry-After": str(retry_after)}
    mcp = handler._decoded_path(handler.path) == "/mcp"
    # the page sends it again by itself, and an agent must
    again = "Send it again in a few seconds." if mcp else "It is sent again in a few seconds."
    payload = {"ok": False, "stage": "request", "code": refused.code, "error": f"{refused} {again}",
               "retry_after_s": retry_after}
    send_body = handler.command != "HEAD"
    try:
        if mcp:
            from .mcp_binding import _rpc_error
            if rpc_id is None and head:
                rpc_id = person_budget.call_id(head)
            envelope = _rpc_error(rpc_id, -32000, payload["error"])
            envelope["error"]["data"] = payload
            handler._send_json(503, envelope, send_body=send_body)
        else:
            handler._send_json(503, payload, send_body=send_body)
    finally:
        handler._extra_headers = None


def _linger(handler):
    """Close the write side of the connection of a request answered with its body unread, then read and drop what its
    client still sends, for at most LINGER_S and LINGER_BYTES, so the close after it reaches a client that stopped
    sending as a FIN after the answer rather than as a reset."""
    p = _people()
    linger_s, linger_bytes, buf_bytes = p.LINGER_S, p.LINGER_BYTES, p.LINGER_BUFFER_BYTES
    sock = handler.connection
    try:
        handler.wfile.flush()
        sock.shutdown(socket.SHUT_WR)
        deadline, left, scratch = p.time.monotonic() + linger_s, linger_bytes, bytearray(buf_bytes)
        while left > 0:
            wait = deadline - p.time.monotonic()
            if wait <= 0:
                break
            sock.settimeout(wait)
            got = sock.recv_into(scratch, min(left, buf_bytes))
            if not got:
                break                               # the client is done, and closed its side
            left -= got
    except OSError:
        pass                                        # a timeout or a reset ends it as well


def _client_gone(handler):
    """Whether the client of a request that waits at the front has gone: it closed its end (a FIN), or its connection
    was reset or fails, as the serve's own handler._client_gone judges an aborted request. Nothing was sent to a
    client whose request waits, so one that gives up closes with a FIN, not a reset: a browser's aborted fetch, a
    closed tab, a script's timeout. And one that ended its sending side with its body still to come can never send the
    rest. So a FIN ends the wait, with the request's place, its held bytes and its charge, rather
    than waiting on a half-closed client. One still sending its body has bytes to read, and one waiting for
    its answer has none yet, and neither is gone. The look never blocks: a socket with a timeout would first wait for
    bytes up to that timeout, so it is made non-blocking for the look, and a select() would fail on the descriptors
    past 1023 that a busy front holds."""
    sock = handler.connection
    if not isinstance(sock, socket.socket):
        return False                                # no socket: a stand-in's connection, which never leaves
    timeout = sock.gettimeout()
    try:
        sock.settimeout(0)
        return not sock.recv(1, socket.MSG_PEEK)    # an end of its sending side, or bytes still to read
    except BlockingIOError:
        return False                                # nothing to read yet
    except OSError:
        return True                                 # a reset, or another failure of its connection
    finally:
        sock.settimeout(timeout)


def _drain_name(method, path, op):
    """What a release's drain (serve/drain.py) judges a proxied request as: an op of the op table by its name,
    an MCP tool call by the op its tool runs, a cancel as ``cancel`` and the page's own POST routes by their path,
    as the serve's own door and dispatch name them; None for what no drain judges: a GET or HEAD, an MCP message
    that calls no tool, and any other path (the front's own forms, a GPU relay's answer)."""
    if method != "POST":
        return None
    if path == "/mcp":
        if not isinstance(op, str) or not op:
            return None                     # a tool name that is no string: the person's serve refuses it
        from .mcp_binding import tool_op
        return tool_op(op)
    if path == "/api/cancel":
        return "cancel"
    from .handler import LiveHandler
    if path in LiveHandler._POST_BODY_ROUTES:
        return path
    from .op_table import _OPS
    return op if path.startswith("/api/") and op in _OPS else None


def send_refused(handler, refusal, rpc_id=None):
    """Answer a request refused for room (admission.Refused, or a start's box_full): 503, with when to try again, or
    to an agent's MCP tools/call (``rpc_id``) the tool error that its serve answers a refusal with (send_refusal)."""
    handler._extra_headers = {"Retry-After": str(admission.RETRY_AFTER_S)}
    try:
        send_refusal(handler, 503, {"ok": False, "stage": "request", "code": refusal.code, "error": str(refusal),
                                    "retry_after_s": admission.RETRY_AFTER_S}, rpc_id)
    finally:
        handler._extra_headers = None


def send_over_budget(handler, over, rpc_id=None):
    """Answer a request past its person's hourly budget (person_budget.OverBudget) or their request rate
    (person_rate.TooFast): 429, with a Retry-After at the time enough frees (400 and none for one that asks more than
    the hour allows), and never 503, which the page reads as its serve restarting and sends again
    (queued_presses.py). An agent's MCP tools/call (``rpc_id``, its JSON-RPC id, which a call always has) gets the
    tool error its serve answers any refused tool with (mcp_binding.handle_post: 200, isError), so the agent reads the
    sentence as the tool's answer rather than as a broken connection. The connection closes, so a body left unread
    is never read as the next request."""
    handler.close_connection = True
    # one that asks more than a whole hour allows could never go, so it is refused as a bad request, with no Retry-After
    handler._extra_headers = {} if over.retry_after_s is None else {"Retry-After": str(over.retry_after_s)}
    try:
        send_refusal(handler, 400 if over.retry_after_s is None else 429, over.payload(), rpc_id,
                     send_body=handler.command != "HEAD")
    finally:
        handler._extra_headers = None


#: a temporary account's build, action or GPU run refused while the box is busy (people.py BUSY_HEADER), in the code
#: and words of the door's own busy refusal (studio/cloud door_load.py)
BOX_BUSY_CODE = "box_busy"
BOX_BUSY_WORDS = ("The studio is very busy right now, so temporary accounts cannot build or run until it is quieter. "
              "Try again in a few minutes. Your kernels can still be read.")
BOX_BUSY_RETRY_S = 120


def send_box_busy(handler, rpc_id=None):
    """Answer a temporary account's build, action or GPU run while the box is busy: 429 with a Retry-After, as
    send_over_budget answers, never 503, which the page reads as its serve restarting and sends again; an agent's MCP
    tools/call (``rpc_id``) gets it as the tool's error. The connection closes, so a body left unread is never read as
    the next request."""
    handler.close_connection = True
    handler._extra_headers = {"Retry-After": str(BOX_BUSY_RETRY_S)}
    try:
        send_refusal(handler, 429, {"ok": False, "error": BOX_BUSY_WORDS, "code": BOX_BUSY_CODE}, rpc_id,
                     send_body=handler.command != "HEAD")
    finally:
        handler._extra_headers = None


def send_refusal(handler, status, payload, rpc_id=None, *, send_body=True):
    """Answer the refusal ``payload`` with HTTP ``status``, or, to an agent's MCP tools/call (``rpc_id``, its JSON-RPC
    id, which a call always has), as the tool error its serve answers any refused tool with (mcp_binding.handle_post:
    200, isError, and ``status`` in its _meta), so the agent reads the sentence as the tool's answer rather than as a
    broken connection, and lineinfo_split.client raises ``status`` as it raises the plain answer's. The front's
    refusals of a tools/call whose id it read come here, a release's restart's cut of a call its serve had
    (answer_cut) among them, but for the busy ones, which answer it as a JSON-RPC error under that id
    (send_bodies_busy); one with no id it could read keeps its HTTP status, as an id is what an agent matches an
    answer to its call by."""
    if rpc_id is None:
        handler._send_json(status, payload, send_body=send_body)
    else:
        from .mcp_binding import STATUS_META, _rpc_result
        handler._send_json(200, _rpc_result(rpc_id, {"content": [{"type": "text", "text": json.dumps(payload)}],
                                                     "structuredContent": payload, "isError": True,
                                                     "_meta": {STATUS_META: status}}),
                           send_body=send_body)


class RefusedDrains:
    """The refusals of the request rate reading a body now (send_too_fast), each person's and the front's, held to
    REFUSED_DRAINS_PER_PERSON and REFUSED_DRAINS."""

    def __init__(self):
        self._mu = threading.Lock()
        self._by_person = {}                # {person key: their refusals reading now}
        self._total = 0

    @contextlib.contextmanager
    def slot(self, person):
        """-> True while a refusal of ``person``'s may read its body, counted until the block ends, or False past
        either cap, and then nothing is counted."""
        p = _people()
        with self._mu:
            held = self._by_person.get(person, 0)
            free = held < p.REFUSED_DRAINS_PER_PERSON and self._total < p.REFUSED_DRAINS
            if free:
                self._by_person[person], self._total = held + 1, self._total + 1
        try:
            yield free
        finally:
            if free:
                with self._mu:
                    self._total -= 1
                    if self._by_person[person] == 1:
                        del self._by_person[person]
                    else:
                        self._by_person[person] -= 1


class RefusalLog:
    """Each person's refusals by the request rate and the hourly budget, said in the front's log at most once a
    REFUSALS_SAID_EVERY_S for each person and kind: the first at once, and those after it as a count with the next
    one that comes once that time has passed, or the front's minute loop (say_waiting).

    The minute loop says every count that has waited that long, keeping the time it said it as the entry's last, and
    drops every entry with nothing waiting that was said that long ago, so a burst that ends within its minute is said
    whole within two, and the table holds only the people refused within about the last three minutes. A refusal
    itself never sweeps the table: an entry with refusals not yet said outlived every sweep, a burst's rest was said
    only with that person's next refusal, a day later as one line with it, and past 256 entries every new one rebuilt
    the table under its lock. A deleted account is never said again (forget)."""

    def __init__(self, clock=time.monotonic):
        self.clock = clock
        self._mu = threading.Lock()
        self._said = {}                     # {(person key, code): (refusals not yet said, when the last were said)}
        self._forgotten = {}                # the FORGOTTEN_MOST latest deleted accounts, oldest first, as a set

    def note(self, person, code):
        said_every = _people().REFUSALS_SAID_EVERY_S
        now = self.clock()
        with self._mu:
            if person in self._forgotten:
                return                      # a refusal judged before its account's delete, noted after it
            entry = self._said.get((person, code))
            if entry is not None and now - entry[1] < said_every:
                self._said[(person, code)] = (entry[0] + 1, entry[1])
                return
            self._said[(person, code)] = (0, now)
        print(_refusals_line(person, code, 1 + (entry[0] if entry else 0), None if entry is None else now - entry[1]),
              file=sys.stderr, flush=True)

    def say_waiting(self, everything=False):
        """Say every count that has waited REFUSALS_SAID_EVERY_S, or every count at all when ``everything`` (the
        front's close): the front's minute loop (PersonalFront._write_tally). An entry it says keeps now as the time
        it was last said, so that person's next refusal within the minute waits as any other does: dropped, it was
        said at once, a second line within the minute. One with nothing waiting is dropped."""
        said_every = _people().REFUSALS_SAID_EVERY_S
        now = self.clock()
        with self._mu:
            due = [(entry, said) for entry, said in self._said.items()
                   if everything or now - said[1] >= said_every]
            for entry, (unsaid, _at) in due:
                if unsaid and not everything:
                    self._said[entry] = (0, now)
                else:
                    del self._said[entry]
        for (person, code), (unsaid, at) in due:
            if unsaid:
                print(_refusals_line(person, code, unsaid, now - at), file=sys.stderr, flush=True)

    def forget(self, person):
        """Drop a deleted account's entries, and say none of its refusals from now on, even one judged before the
        delete that is noted after it, which takes no lock of the account's. Only the FORGOTTEN_MOST
        latest deletes are kept, the oldest dropped first, as such a late refusal follows its delete within moments;
        kept all, they grew with every account ever deleted."""
        forgotten_most = _people().FORGOTTEN_MOST
        with self._mu:
            self._forgotten.pop(person, None)
            self._forgotten[person] = None
            if len(self._forgotten) > forgotten_most:
                del self._forgotten[next(iter(self._forgotten))]
            self._said = {entry: said for entry, said in self._said.items() if entry[0] != person}


def _refusals_line(person, code, count, since_s):
    """The log's line for ``count`` refusals of ``person``'s, of ``code``, the last said ``since_s`` seconds ago."""
    since = "" if since_s is None else f" in the last {since_s:.0f} s"
    return f"[people] {person}: {count} request{'s' if count > 1 else ''} refused {code}{since}"


def send_too_fast(handler, too_fast, length, person, drains):
    """Answer ``person``'s request past their request rate (person_rate.TooFast) whose ``length``-byte body is
    unread: the refusal, as the tool error an MCP tools/call reads, then the whole body dropped, all within
    REFUSED_LINGER_S, and the connection closes. A body is up to validate._MAX_BODY, and the door in front sends a body
    whole before it reads the answer, so a body closed with some of it unread (an own-GPU answer part, or a 3 MiB SASS
    draft, when only 1 MiB was read) reset the door's send, and it answered 502 for the 429 the page waits out. Past
    ``drains``' caps nothing is read, and a request with no body takes no slot. A client that has gone gets nothing."""
    p = _people()
    if not length:
        # nothing to read, a page's poll among them, so nothing to wait for or count against the caps: one send that
        # never waits, as the design says, and a burst of them leaves the slots to the calls whose ids are
        # read
        p.send_too_fast_unread(handler, too_fast)
        return
    with drains.slot(person) as reading:
        if not reading:
            # past the caps nothing is read, not even an MCP call's start, so an agent's call gets the plain 429,
            # which names no JSON-RPC id, rather than the tool error that would need its id
            p.send_too_fast_unread(handler, too_fast)
            return
        deadline = p.time.monotonic() + p.REFUSED_LINGER_S
        timeout = handler.connection.gettimeout()
        handler.close_connection = True
        try:
            rpc_id = None
            if length and handler.command == "POST" and handler._decoded_path(handler.path) == "/mcp":
                whole = length <= p.REFUSED_WHOLE_BYTES
                start, gone = _receive_refused(handler, length if whole else p.REFUSED_HEAD_BYTES, deadline, keep=True)
                if gone:
                    return                      # its client has gone
                length -= len(start)
                # a call received whole is parsed, so its id is read in any order or spelling of its members, and of
                # a larger one the head is read; either id is a string or a finite number, never
                # true or an object (person_budget.allowed_id)
                if not whole:
                    rpc_id = person_budget.call_id(start)
                elif not length:
                    rpc_id = _whole_call_id(start)
                # else a small call that has not all come has spent its second, so nothing can be sent and no id is
                # read
            if _write_by(handler, deadline, p.send_over_budget, too_fast, rpc_id):
                _receive_refused(handler, length, deadline, keep=False)
        finally:
            handler.connection.settimeout(timeout)


def _whole_call_id(body):
    """The id of the tools/call that ``body`` is, parsed whole, when JSON-RPC allows it (person_budget.allowed_id),
    else None: for a notification, a batch, or anything that is no call."""
    try:
        document = json.loads(body)
    except (ValueError, RecursionError):
        return None
    if not isinstance(document, dict) or document.get("method") != "tools/call":
        return None
    return person_budget.allowed_id(document.get("id"))


def send_too_fast_unread(handler, too_fast):
    """Answer a request past its person's request rate with the plain 429, none of its body read, in one send that
    never waits, and close its connection (_send_at_once): for a request with no body, past RefusedDrains' caps, in
    place of a 100 Continue (PersonalFront.refuses_before_continue), and for a request the front refuses itself
    (_too_fast_for_one)."""
    _send_at_once(handler, _people().send_over_budget, too_fast)


def _send_at_once(handler, send, *args, **kwargs):
    """Answer with ``send(handler, ...)`` in one send that never waits (_write_by with no deadline), and close the
    connection; a client that has gone, or reads nothing, gets nothing. A refusal that reads no body holds its thread
    no longer than that: it had a second to write in, so 32 refusals past the caps held 32 threads for a second each
    while the caps counted 2."""
    timeout = handler.connection.gettimeout()
    handler.close_connection = True
    try:
        _write_by(handler, None, send, *args, **kwargs)
    finally:
        handler.connection.settimeout(timeout)


def _write_by(handler, deadline, send, *args, **kwargs):
    """Answer with ``send(handler, ...)``, its headers and body sent in one write once it has made them all, which
    waits no longer than what is left until ``deadline`` (with no ``deadline``, not at all), and none made once nothing
    is left -> False when it was cut short so (a TimeoutError) or its client went (any other OSError). The answer is
    never sent as headers with no body: a write that fails resets the connection (_WriterBy.flush), so a client that
    got a part of it sees a broken connection, and the connection then closes. Every refusal of the request rate
    goes out here."""
    # A refusal of the rate is not a call, so the call log keeps no row for it (calllog.note), as for the door's own
    # refusals: each one wrote a row under the log's one lock, so one person past their bucket pushed everyone's
    # records out of its 8 MiB within tens of seconds
    handler._noted = True
    wfile = handler.wfile
    handler.wfile = _WriterBy(wfile, handler.connection, deadline)
    try:
        send(handler, *args, **kwargs)
        handler.wfile.flush()
    except OSError:
        return False
    finally:
        handler.wfile = wfile
    return True


class _WriterBy:
    """A connection's writer that holds a refusal's writes, all small, and sends them in one write at its flush, no
    later than ``deadline``, or with no ``deadline`` in one send that never waits (_write_by). A refusal wrote its
    headers and its body apart, so one whose second ran out between them went out as headers with no body.
    So a refusal goes whole or not at all, up to what TCP accepted: one write can still send a part, when
    the send buffer is nearly full, before it fails, and no socket takes that back, so a failed write resets the
    connection, and its client sees a broken connection rather than a part of a refusal. Only that
    client is touched, and nothing is sent after the deadline."""

    def __init__(self, wfile, sock, deadline):
        self.wfile, self.sock, self.deadline, self.held = wfile, sock, deadline, bytearray()
        self.spent = False

    def _left(self):
        """-> how long the one write may wait: not at all with no deadline, else what is left of it. Raises
        TimeoutError once that is spent."""
        if self.deadline is None:
            return 0.0
        left = self.deadline - _people().time.monotonic()
        if self.spent or left <= 0:
            # the second is spent, by a slow MCP call's start or by making the answer: nothing goes out, even when
            # the sender swallowed the error of a write (_send_retry_page) and flushes what it wrote before
            self.spent = True
            raise TimeoutError("a refusal's second is spent")
        return left

    def write(self, data):
        self._left()
        self.held += data
        return len(data)

    def flush(self):
        if self.held:
            self.sock.settimeout(self._left())
            try:
                self.wfile.write(bytes(self.held))
            except OSError:
                # a close with SO_LINGER 0 drops what is still unsent and sends a reset (socketserver's
                # shutdown_request closes the connection after the handler)
                with contextlib.suppress(OSError):
                    self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct_pack_linger())
                raise
            self.held.clear()
        self.wfile.flush()


def struct_pack_linger():
    """Pack SO_LINGER (1, 0) without a top-level struct import if unused elsewhere."""
    import struct
    return struct.pack("ii", 1, 0)


def _receive_refused(handler, size, deadline, keep):
    """Receive up to ``size`` bytes of the request's body until ``deadline``, one receive at a time (readinto1), each
    waiting no longer than what is left, which the socket's own timeout would not bound -> (the bytes when ``keep``,
    which only a small head is, else b"", whether the client went: its end of file or a broken connection)."""
    p = _people()
    pieces, got = [], 0
    piece = memoryview(bytearray(min(size, p.REFUSED_PIECE_BYTES)))
    while got < size:
        left = deadline - p.time.monotonic()
        if left <= 0:
            break
        handler.connection.settimeout(left)
        try:
            n = handler.rfile.readinto1(piece[:min(size - got, len(piece))])
        except TimeoutError:
            break
        except OSError:
            n = 0
        if not n:
            return b"".join(pieces), True
        if keep:
            pieces.append(bytes(piece[:n]))
        got += n
    return b"".join(pieces), False


def send_release_soon(handler, refusal, rpc_id=None):
    """Answer a GPU run held back for a release's restart (release_notice.refusal_for, judged by the front): 503 with
    a Retry-After, which the page reads as the restart's and sends again after it (webui/kssession.js). An agent's
    MCP tools/call (``rpc_id``) gets the tool error its serve answers this refusal with, as send_over_budget gives
    one, so the agent reads "send it again after the restart" rather than a broken connection."""
    handler._extra_headers = {"Retry-After": str(refusal["retry_after_s"])}
    try:
        send_refusal(handler, 503, refusal, rpc_id)
    finally:
        handler._extra_headers = None


def refused_release_soon(status, encoding, body, rpc=False) -> bool:
    """Whether a person's serve answered (``status``, its Content-Encoding, its whole ``body``) with release_notice's
    release_soon, a GPU run it held back for a release's restart, which started nothing: a 503, or for an agent's
    MCP tools/call (``rpc``) the 200 tool error its serve wraps the refusal in (mcp_binding.py)."""
    if status not in ((200, 503) if rpc else (503,)):
        return False
    answer = queued_presses.small_json(encoding, body)
    if rpc and status == 200:
        result = answer.get("result") if isinstance(answer, dict) else None
        answer = result.get("structuredContent") if isinstance(result, dict) and result.get("isError") is True \
            else None
    return isinstance(answer, dict) and answer.get("code") == "release_soon"


def send_waiting(handler, place):
    """Answer a browser's page load that waits for room (_await_load), or that came while as many of its person's
    requests are held as the front holds at once (_proxy), with the waiting page, which asks again by itself,
    so its person sees their place, when it has one, rather than a page that never comes."""
    ahead = None if place is None else place[0] - 1
    sentence = ("Your workspace opens as soon as there is room." if not ahead else
                f"Your workspace opens as soon as there is room. {ahead} "
                f"{'person is' if ahead == 1 else 'people are'} ahead of you.")
    _send_retry_page(handler, 503, _people().WAITING_AGAIN_S, title="Waiting for room",
                     heading="The studio is full right now", sentence=sentence,
                     hint="This page checks again every few seconds and opens your workspace as soon as there is room.")


def send_too_fast_page(handler, too_fast):
    """Answer a browser's page load past its person's request rate (person_rate.TooFast) with a page that asks again
    by itself at its Retry-After, so its person sees a sentence rather than the refusal's JSON. It reads nothing, so
    it is sent in one send that never waits (_send_at_once), and a client that has gone gets nothing."""
    seconds = too_fast.retry_after_s
    _send_at_once(handler, _send_retry_page, 429, seconds, title="Too many requests", heading="One moment",
                  sentence=person_rate.SENTENCE,
                  hint=f"This page tries again by itself in {seconds} second{'' if seconds == 1 else 's'}.")


def _send_retry_page(handler, status, again, **words):
    """Answer with _RETRY_PAGE, filled with ``words``, which asks again after ``again`` seconds, as Retry-After says,
    and close the connection, as its Connection header says, so no client sends another request on it. A browser
    that has gone gets nothing: a closed or reset connection (OSError) ends the answer without a traceback."""
    page = _RETRY_PAGE.format(again=again, **words).encode()
    handler.close_connection = True
    try:
        handler.send_response(status)
        handler.send_header("Content-Type", "text/html; charset=utf-8")
        handler.send_header("Content-Length", str(len(page)))
        handler.send_header("Retry-After", str(again))
        handler.send_header("Cache-Control", "no-store")
        handler.send_header("Connection", "close")
        handler.end_headers()
        if handler.command != "HEAD":
            handler.wfile.write(page)
    except OSError:
        pass


def _stale_page(handler, key):
    """Whether a request comes from a page someone else opened on this browser (PAGE_PERSON_HEADER), for the person
    ``key`` (None for the owner); as the shell was stamped (handler._storage_owner), a person whose id is "owner" is
    not the owner."""
    page_of = handler.headers.get(_people().PAGE_PERSON_HEADER)
    return page_of is not None and page_of != ("owner" if key is None else "?" if key == "owner" else key)


def send_page_refused(handler):
    """Refuse a request from a page that someone else opened on this browser (PAGE_PERSON_HEADER), body unread."""
    body = json.dumps({"ok": False, "stage": "request", "code": "page_of_another_person",
                       "error": "This page was opened by someone else who was signed in on this browser. "
                                "Reload it to see your own workspace."}).encode()
    handler.close_connection = True
    handler.send_response(409)
    handler.send_header("Content-Type", "application/json")
    handler.send_header("Content-Length", str(len(body)))
    handler.send_header(_people().PAGE_REFUSED_HEADER, "1")
    handler.send_header("Cache-Control", "no-store")
    handler.end_headers()
    if handler.command != "HEAD":
        handler.wfile.write(body)


def send_removed(handler, removed, rpc_id=None):
    """Answer a removed person. A browser's navigation gets the page, and only at /, so the page always has the
    app's policy (a report path's forbids forms); any other request gets a 410 refusal, an agent's MCP tools/call
    (``rpc_id``) as its tool error (send_refusal). The page's other files
    never come here, because the root answers them for everyone (PersonalFront.proxy), so a page loading at the
    moment of removal still installs webui/kssession.js, which reloads on REMOVED_HEADER."""
    removed_header = _people().REMOVED_HEADER
    navigation = rpc_id is None and "text/html" in (handler.headers.get("Accept") or "")   # an MCP call is none
    reading = handler.command in ("GET", "HEAD")
    handler.close_connection = True
    if navigation and reading and handler._decoded_path(handler.path) != "/":
        handler.send_response(303)
        handler.send_header("Location", "/")              # the door maps it to its mount
        handler.send_header("Content-Length", "0")
        handler.end_headers()
        return
    if navigation:
        page = _REMOVED_PAGE.format(sentence=removed,
                                    pending=f'<p class="w">{_PENDING}</p>' if removed.pending else "").encode()
        handler.send_response(410)
        handler.send_header("Content-Type", "text/html; charset=utf-8")
        handler.send_header("Content-Length", str(len(page)))
        handler.send_header(removed_header, removed.why)
        handler.end_headers()
        if handler.command != "HEAD":
            handler.wfile.write(page)
        return
    handler._extra_headers = {removed_header: removed.why}
    send_refusal(handler, 410, {"ok": False, "stage": "request", "code": "workspace_removed",
                                "error": str(removed) + (" " + _PENDING if removed.pending else ""),
                                "hint": "Open this studio in a browser and choose Start a new workspace.",
                                "why": removed.why}, rpc_id, send_body=handler.command != "HEAD")


def page_poll(method, raw, headers):
    """Whether a request is a page's own poll (POLL_HEADER's comment) or say (SAYS) -> its path, else None. An
    agent's long poll of the activity feed (``?wait=``, which no page sends) or of the import events (no POLL_HEADER)
    is the agent's activity, as every other request is."""
    p = _people()
    path, _, query = raw.partition("?")
    if method != ("POST" if path == p.POLL_WRITE else "GET"):
        return None
    if path in p.SAYS:
        return path
    if path == "/api/activity" and "wait" not in urllib.parse.parse_qs(query, keep_blank_values=True):
        return path
    if path in p.POLLED and headers.get(p.POLL_HEADER) == "1":
        return path
    return None


def resting_answer(path, release=None):
    """What the front answers a page's poll of ``path`` while its person's serve is stopped. The activity poll gets
    what a new serve's feed answers (activity.Feed.snapshot): nothing running and no news, which the page takes as
    it takes a restarted serve's, with a release's notice (``release``, release_notice.field) as a serve's own
    feed would carry it, and the front's own ``boot``, which its restart changes. The import follow gets no events
    and no cursor, so it keeps its own, and ``retry_ms``, which it waits before it asks again (webui/importview.js
    FOLLOW). The workspace item and the GPU popover get no status (no ``schema``), so they keep what they show and ask
    again later (webui/wsdata.js read, webui/boundary.js liveTick), and the popover says the serve rests. A settings
    keep-alive keeps nothing, and its page sends the table again once the person uses the tab, once its activity poll
    sees the serve came back, or with its next keep-alive (webui/pairloop.js reportSettings). All say ``resting``."""
    p = _people()
    now = round(p.time.time(), 3)
    if path in p.SAYS:
        return {"ok": True, "noted": False, "resting": True}
    if path == "/api/activity":
        return {"ok": True, "now": now, "seq": 0, "running": [], "latest": {}, "resting": True,
                "boot": release_notice.BOOT, **({"release": release} if release else {})}
    if path == "/api/import_events":
        return {"ok": True, "now": now, "events": [], "retry_ms": 25000, "resting": True}
    return {"ok": True, "now": now, "resting": True}
