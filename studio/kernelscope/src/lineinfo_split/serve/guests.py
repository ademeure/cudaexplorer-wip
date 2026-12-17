"""The guest serve: the one serve a people front starts for visitors' compile-only builds.

On a personal install whose preview lets visitors build (``install.sh --preview-builds on``), the door signs each of a
visitor's few guest requests in a header of their own (principal.VISITOR_HEADER), which resolve_actor never reads, and
sends it to the people front. :class:`GuestServe` relays it there to the guest serve and nowhere else, on PATHS only,
with one build of each network running and one waiting, which a newer one replaces, and answers STATUS itself.

The guest serve is an ordinary serve in a guest configuration (personal_backend._bootstrap with ``guest``): forked from
the front's warm parent, which holds no secret (zygote.person_environment), with no store of anyone's, no KernelBox
reach and a home on tmpfs, it answers PATHS only. Its two guest lanes stay warm (LiveServer.guest_lanes_warm): each has
a worker forked ahead of the build it serves, which serves visitors' builds one at a time for up to an hour, so builds
on one worker share its scratch root and the caches it keeps in RAM, while the two workers stay apart
(serve/guest_build.py). Beside the jail every person's serve has (personal_backend.confine_person and the file layers),
it has:

- a cgroup of its own, guests/ beside people/ (person_cgroups.GUEST_LIMITS): the lowest CPU weight, a CPU ceiling, a
  small task count, and memory that comes out of the people's shared cap, where an out-of-memory kill takes one
  process, never every visitor's build;
- SCHED_IDLE at nice 19, which RLIMIT_NICE at 0 keeps every process it starts from leaving (:func:`lower_priority`);
- a filter that refuses every new socket and epoll instance and every change of a file's mode by its path
  (:data:`SERVE_REFUSED`); the channel to its NVRTC compiler is a socket pair it holds already;
- in each guest worker, from its start, a Landlock layer of its own that reads only the public roots, its own scratch
  root and its own /proc entry, writes only that root and signals only its own processes, and a filter under which
  every mode change does nothing and a directory made without its owner's rights is refused (:func:`confine_build`);
- what a build's worker sends it, read as plain JSON, never unpickled (:class:`WorkerEnd`, :class:`ServeEnd`).

The front starts it at the first visitor's request. That start waits, as a person's does, while the front's warm
template still warms after a restart, at most people.WARM_WAIT_S, so the serve forks from it and builds inline SASS
(people.PersonalFront._template); the page asks STATUS meanwhile and says so (:meth:`GuestServe.starting`). The front
keeps the serve, starts it again when it has died, and replaces one forked from the cold template, as one is after the
warm template failed or outwarmed that wait, once a warm one is ready (:meth:`GuestServe._serve`). It starts it
again once the kernel killed one of its processes for memory or its memory passed RECYCLE_MARK of its cap, and runs
once more a request such a kill broke or that a serve started for it died before answering
(:meth:`GuestServe._forward_watched`). It refuses every guest request with one sentence on a box that
cannot give it its own view of the filesystem and a cgroup of its own (:meth:`GuestServe.why_off`, whose reason goes
to the front's log).
"""
from __future__ import annotations

import contextlib
import fcntl
import http.client
import json
import os
import resource
import sys
import tempfile
import threading
import time

#: the requests the front relays from a visitor to the guest serve, a build and its two SASS columns, which answers
#: no other but its front's own STATUS
PATHS = ("/api/guest_build", "/api/sass_pane", "/api/sass_pipes")
#: the page's ask whether the compiler is still starting after an update, or loads the scheduler of the arch its build
#: asked for, and which CUDA releases a guest build may pick, the one other request a visitor's door sends: the front
#: answers it, with what it asks the guest serve on the same path when one runs (GuestServe.loading), which a visitor
#: cannot reach, and its own reading of the releases (guest_build.cuda_releases_now)
STATUS = "/api/guest_status"
#: how long the front waits for the guest serve's answer to STATUS, which reads only its lanes
STATUS_TIMEOUT_S = 2.0
#: the largest body the front takes from a visitor but a build or a SASS pane read: the pipes column, as the door reads
#: one (door_preview.MAX_BUILD_BODY)
MAX_BODY = 96 << 10
#: the largest build or SASS pane read the front takes, as the door unpacks one that came gzipped
#: (door_preview.MAX_UNPACKED_BUILD, PACKED_PATHS): the whole JSON body the serve reads (validate._MAX_BODY, 8 MiB),
#: which holds the source of any share link, as a link holds at most 8 MiB in all (guest_build.MAX_SOURCE_BYTES). A
#: literal, as guest_build imports this module, and the door's number must stay equal to it.
MAX_BUILD_BODY = 8 << 20
BUILD = "/api/guest_build"
#: a big link's listing, which the SASS pane posts for its columns (2026-12-16: the Llama megakernel's, 206,157 bytes)
PANE = "/api/sass_pane"
#: the largest reply the front relays, and the largest message the guest serve reads from a build's worker: the view
#: of a kernel of a few thousand SASS rows is a few MB
MAX_REPLY = 32 << 20
#: the front's wait for a reply: a build's wall clock (guest_build.WALL_S) and its wait for a slot
#: (dispatch.GUEST_WAIT_S), with room for a fork; a network's waiting build waits as long for its turn
HOP_TIMEOUT_S = 60.0
#: the guest serve's one principal, as its front names every visitor to it (personal_backend.Person)
KEY = "visitors"
#: where the guest serve's home is made: a tmpfs on every Linux box, so a visitor's build writes nothing to disk, and
#: what it writes counts against the guests' cgroup
HOME_ROOT = "/dev/shm"
HOME_PREFIX = "kscope-guests-"
#: the guest serve's box level, fixed: its compilers take the very busy level's limits (box_level.COMPILE_LIMITS)
LEVEL = "very busy"
#: the share of the guests' memory cap (person_cgroups.GUEST_LIMITS) past which the guest serve is started again once
#: no request is on its way to it, so what its builds leave in its workers never grows into the cap (a
#: higher cap alone only moves the day a build fails)
RECYCLE_MARK = 0.75
#: how long a request that a kill for memory broke waits for the other requests on their way to the damaged guest serve
#: to end before it runs once more on a new one (_started_again), inside the door's HOP_TIMEOUT_S
RETRY_WAIT_S = 20.0
#: the Retry-After of a refusal because the guest serve could not start this moment, for the people front's refusals a
#: short wait clears (START_RETRY_CODES): the template it forks from is still stopping. The visitor's page sends the
#: build again after it (webui/browserkernel.js GUEST_RETRIES), so the moment reads as a slower build, never as an
#: error. Every other refusal, which waited long already or lasts minutes, carries none, since each try counts among the
#: network's builds at the door
START_RETRY_S = 5
START_RETRY_CODES = ("personal_processes_alive",)

#: what a visitor reads: one plain sentence each, never a server's path, setting or error number (the front's log
#: has the reason)
OFF = "Builds are off in this preview."
DOWN = "The preview's compiler is not answering. Try again in a few seconds."
BUSY = "Your network already has a build running. Try again when it finishes."
REPLACED = "A newer build from your network took this one's turn."


def answer(handler, status: int, payload, headers=()) -> None:
    """Answer ``payload``, a dict or JSON bytes, as JSON that no cache keeps, with ``headers`` besides, and close the
    connection; a client gone meanwhile is no error."""
    data = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
    handler.close_connection = True
    handler.send_response(status)
    handler.send_header("Content-Type", "application/json")
    handler.send_header("Content-Length", str(len(data)))
    handler.send_header("Cache-Control", "no-store")
    for name, value in headers:
        handler.send_header(name, value)
    handler.end_headers()
    with contextlib.suppress(OSError):
        handler.wfile.write(data)


def _refuse(handler, status: int, code: str, error: str, headers=()) -> None:
    answer(handler, status, {"ok": False, "stage": "request", "code": code, "error": error}, headers)


def _says_ok(data: bytes) -> bool:
    """Whether the guest serve's JSON reply ``data`` says its build worked: a failed compile is answered 200 too."""
    try:
        return json.loads(data).get("ok") is True
    except (ValueError, RecursionError, AttributeError):
        return False


def _log(line: str) -> None:
    print(f"[guests] {line}", file=sys.stderr, flush=True)


class GuestServe:
    """The people front's side of the guest serve: its start, the relay of a visitor's request to it, and its stop."""

    def __init__(self, front):
        # the first reading of the CUDA releases a visitor's page asks for (STATUS), begun now, since it judges every
        # install and the page's first ask should find it done
        from .guest_build import cuda_releases_now
        cuda_releases_now()
        self.front = front
        self._mu = threading.Lock()         # held while the serve starts or stops
        self.entry = None                   # its people.Backend while it starts or runs
        self._turns = threading.Condition()
        self._running = set()               # the network tags with a guest build in flight
        self._waiting = {}                  # tag -> the one build of that network that waits for its turn
        self._forwards = 0                  # the requests on their way to the guest serve, under _mu
        self._stale = False                 # why to start it again once no request is on its way (_forward_watched)
        self._idle = threading.Condition(self._mu)  # notified as each request leaves the guest serve
        self._said_off = None               # the reason why_off last gave the front's log
        # the release's guest folder (serve/guest_sched.py), or None, and what the guest serve may read: where the
        # folder is set, the front's public roots with the bundle's own _fastload left out, since other processes write
        # it and it holds the row reader's answers, row text that some process read, and the folder in its place
        from . import guest_sched
        self.sched = guest_sched.folder()
        self.read_roots = None                       # the front's own, where the folder is not set
        if self.sched is not None:
            from rsi_core import paths
            from .personal_backend import public_reads
            srv = front.srv
            self.read_roots = [*public_reads([front.people_dir, srv.data_dir, srv.workdir,
                                              os.path.join(paths.sched_data_dir(), "_fastload")]), self.sched]
        sweep_homes()

    def why_off(self):
        """Why visitors cannot build here, or None. The guest serve runs only where the box gives it its own view of
        the filesystem, which closes the jail's rows on files of the same Unix user, and a cgroup of its own with the
        CPU controller, which keeps visitors' builds below people's.
        The reason names the box's settings, so it goes to the front's log, and a visitor reads :data:`OFF`."""
        if self.front.view_off is not None:
            return f"the box cannot give the guest serve its own view of the filesystem ({self.front.view_off})"
        if self.front.cgroups.guests is None:
            return f"the guest serve has no cgroup of its own ({self.front.cgroups.guests_off})"
        return None

    def relay(self, handler) -> None:
        """Answer one request the door signed as a visitor's: on PATHS only, a POST of at most MAX_BODY bytes (a build or
        a SASS pane read MAX_BUILD_BODY, as the door unpacks one), relayed to the guest serve with none of the client's
        headers but its type, one build of each network at a time; STATUS is answered here. On a front that keeps share
        links, a visitor's read of one link is answered here too, and every build of a network counts among the builds
        of each link that network opened lately (person_links.py)."""
        from . import person_links
        from .principal import visitor_of
        tag = visitor_of(handler.headers)
        if tag is None:
            return _refuse(handler, 401, "visitor_unsigned", "This request is not signed as a visitor's by the door.")
        links = getattr(self.front, "links", None)
        if links is not None and handler.command == "GET" and handler.path == person_links.OPEN:
            return person_links.send_link(handler, links, tag)
        if handler.command != "POST" or handler.path not in (*PATHS, STATUS):
            return _refuse(handler, 404, "visitor_path", "A visitor may only build one file and read its SASS here.")
        lengths = handler.headers.get_all("Content-Length") or []
        raw = lengths[0].strip() if len(lengths) == 1 else ""
        most = MAX_BUILD_BODY if handler.path in (BUILD, PANE) else MAX_BODY
        if handler.headers.get("Transfer-Encoding") is not None or not raw.isdigit() or int(raw) > most:
            return _refuse(handler, 413, "visitor_body", "Too big to build here.")
        body = handler.rfile.read(int(raw))
        why = self.why_off()
        if why is not None:
            if why != self._said_off:
                self._said_off = why
                _log(f"visitors' builds are off: {why}")
            return _refuse(handler, 503, "guest_builds_off", OFF)
        if handler.path == STATUS:
            reply = {"ok": True, "starting": self.starting(), "loading": self.loading()}
            # the CUDA releases a guest build may pick, read in this process, which has the installs and
            # KG_CUDA_ROOTS its guest serves are forked with, so the page has them before any guest serve runs
            from .guest_build import cuda_releases_now
            releases = cuda_releases_now()
            if releases is not None:
                reply["cuda_releases"] = releases
            return answer(handler, 200, reply)
        build = handler.path == "/api/guest_build"
        want_share, share_label, forward_body = False, "kernel", body
        if build:
            try:
                parsed = json.loads(body)
            except (ValueError, RecursionError):
                parsed = None
            if isinstance(parsed, dict) and "share" in parsed:
                if not isinstance(parsed["share"], bool):
                    return _refuse(handler, 400, "guest_bad_request", "'share' must be a boolean.")
                want_share = parsed["share"]
                if want_share:
                    if links is None:
                        return _refuse(handler, 403, "share_links_off", "Share links are off on this studio.")
                    raw_label = parsed.get("label")
                    if raw_label is not None:
                        from .validate import _NAME_RE
                        if (not isinstance(raw_label, str) or not raw_label or len(raw_label) > 64
                                or _NAME_RE.search(raw_label)):
                            return _refuse(handler, 400, "guest_bad_request",
                                           "'label' must be a kernel's or a target's name.")
                        share_label = raw_label
                clean = {k: v for k, v in parsed.items() if k not in ("share", "label")}
                # as UTF-8, so a source of non-ASCII text grows no \u escapes past what the guest serve reads (8 MiB)
                try:
                    forward_body = json.dumps(clean, ensure_ascii=False).encode()
                except UnicodeEncodeError:                  # a lone surrogate, which the guest serve would refuse too
                    return _refuse(handler, 400, "guest_source_not_utf8", "The source is not valid UTF-8 text.")
        # the owner's activity log follows a visitor's build, as nobody's (activity_log.py)
        activity = getattr(self.front, "activity", None) if build else None
        op_id = activity.begin(None, "visitor_compile", time.monotonic()) if activity is not None else None
        refused = self._wait_turn(tag) if build else None
        if refused is not None:
            if op_id is not None:
                activity.replied(op_id, refused[0], pending=False, outcome="refused", last=True)
            return _refuse(handler, *refused)
        if op_id is not None:
            activity.through(op_id, time.monotonic())
        status, outcome = None, "refused"       # until the guest serve was asked
        try:
            if want_share:
                guest_key = "guest:" + tag
                limited = person_links.rate_refusal(guest_key, guest_key)
                if limited is not None:
                    return person_links.send_json(handler, *limited)
            # a network's build counts among the builds of each link it opened lately (person_links.py), once its turn
            # has come, so a build that never ran counts nowhere
            turn = links.build_turn(tag) if links is not None and build else None
            if turn is not None:
                return person_links.send_json(handler, *turn)
            from .people import Unavailable
            try:
                outcome = "failed"
                status, data = self._forward_watched(handler.path, forward_body)
                outcome = "ok" if status == 200 and _says_ok(data) else "failed"
            except (Unavailable, OSError, EOFError, http.client.HTTPException, ValueError) as exc:
                _log(f"the guest serve did not answer {handler.path}: {getattr(exc, 'code', type(exc).__name__)}: "
                     f"{exc}")
                # a serve that could not start this moment may start in a few seconds, so the page asks again after
                # Retry-After; one that broke while it answered may have broken on this very build, so that is never
                # sent again (_forward_watched)
                again = ((("Retry-After", str(START_RETRY_S)),)
                         if getattr(exc, "code", None) in START_RETRY_CODES else ())
                return _refuse(handler, 503, "guest_serve_unavailable", DOWN, again)
            if want_share and status == 200:
                try:
                    reply = json.loads(data)
                except (ValueError, RecursionError):
                    reply = None
                if isinstance(reply, dict) and reply.get("ok") is True and isinstance(reply.get("view"), dict):
                    from .. import share_store as _ss
                    from . import share_ops
                    try:
                        _sid, _raw, gz = _ss.encode({"format": _ss.FORMAT, "name": share_label, "view": reply["view"]})
                    except _ss.ShareRefused as exc:
                        return person_links.send_json(handler, *share_ops.refused_reply(exc))
                    s_code, s_out = links.create_guest(share_label, gz)
                    if s_code != 200:
                        return person_links.send_json(handler, s_code, s_out)
                    guest_key = "guest:" + tag
                    with share_ops._LIMITS.lock:
                        share_ops._LIMITS.count(guest_key, guest_key)
                    return person_links.send_json(handler, 200, {
                        **reply,
                        "share": {"id": s_out["id"], "name": s_out["name"], "expires_at": s_out["expires_at"]},
                    })
        finally:
            if op_id is not None:
                activity.replied(op_id, status, pending=False, outcome=outcome, last=True)
            if build:
                with self._turns:
                    self._running.discard(tag)
                    self._turns.notify_all()
        answer(handler, status, data)

    def _wait_turn(self, tag):
        """None once it is network ``tag``'s turn to build, which it then holds until relay ends it; else why not, as
        (status, code, sentence). A network has one build running and at most one waiting: a newer build takes the
        waiting one's place (design decision 12), and one that waits past HOP_TIMEOUT_S hears the network is busy."""
        me = object()
        deadline = time.monotonic() + HOP_TIMEOUT_S
        with self._turns:
            if tag in self._running:
                self._waiting[tag] = me
                self._turns.notify_all()            # the build this one replaces gives up its place
                while tag in self._running and self._waiting.get(tag) is me and time.monotonic() < deadline:
                    self._turns.wait(deadline - time.monotonic())
                if self._waiting.get(tag) is not me:
                    return 409, "guest_replaced", REPLACED
                del self._waiting[tag]
                if tag in self._running:
                    return 429, "guest_one_at_a_time", BUSY
            self._running.add(tag)
            return None

    def _forward_watched(self, path: str, body: bytes):
        """:meth:`_forward`, watching the guests' cgroup. A guest serve in which the kernel killed a process for memory,
        or whose memory passed RECYCLE_MARK of its cap, is started again before the next request, so it never grows
        into the cap. A request the guest serve never answered runs once more, on a guest serve started again
        (:meth:`_started_again`), when such a kill took it or when that serve was started for this very request (a
        start fault), since nothing of the request's own made it fail. One it answered, a build's failure among them,
        is answered as it is: its serve's dispatch has already run a build whose worker died once more
        (guest_build.retry_after_death), so no build runs more than twice."""
        from .person_cgroups import memory_of
        cgroup = self.front.cgroups.guests
        if cgroup is None:                                  # why_off refuses then, unless a test lets it through
            return self._forward(path, body)
        kills, used = memory_of(cgroup)[2], {}
        try:
            answered = self._forward(path, body, used)
        except (OSError, EOFError, http.client.HTTPException) as exc:
            failure = exc
        else:
            self._mark(cgroup, kills)
            return answered
        why = self._mark(cgroup, kills) or (self._start_fault(used) and "the serve started for it died first")
        if not why or "entry" not in used:
            raise failure
        from .people import Unavailable
        try:
            if not self._started_again(used["entry"]):
                raise ConnectionResetError(f"the guest serve did not answer ({why}), and the requests still on their "
                                           f"way to it did not end in {RETRY_WAIT_S:.0f} s") from failure
            _log(f"{path} was not answered as {why}: it runs once more on the guest serve started again")
            kills = memory_of(cgroup)[2]
            try:
                return self._forward(path, body)
            finally:
                self._mark(cgroup, kills)                   # the run once more is watched too
        except Unavailable as exc:
            # this build broke the serve once, so a serve that cannot start again now refuses it as broken, which the
            # visitor's page never sends again, rather than as a start a moment may clear (relay, START_RETRY_CODES)
            raise ConnectionResetError(f"the guest serve did not answer ({why}), and it did not start again: "
                                       f"{exc.code}: {exc}") from exc

    def _mark(self, cgroup, kills):
        """Mark the guest serve to start again before the next request when the kernel killed a process of the guests'
        cgroup for memory since it read ``kills``, or when its memory is past RECYCLE_MARK of its cap -> the kill, in
        words, or None."""
        from .person_cgroups import memory_of
        held, cap, now = memory_of(cgroup)
        if kills is not None and now is not None and now > kills:      # an unreadable count is no kill
            self._stale = f"the kernel killed {now - kills} of its processes for memory"
            return self._stale
        if cap and held > RECYCLE_MARK * cap:
            self._stale = f"its memory is {held >> 20} MiB, past {RECYCLE_MARK:.0%} of its {cap >> 20} MiB cap"
        return None

    def _started_again(self, damaged):
        """Whether the guest serve is no longer ``damaged``, the one a request that the kernel's kill broke went to:
        another request may have started a new one meanwhile, or this one starts it once no other request is on its way
        to the damaged one, waiting at most RETRY_WAIT_S for them, so that request's one more run never goes to the
        serve the kill damaged."""
        deadline = time.monotonic() + RETRY_WAIT_S
        with self._mu:
            while self.entry is damaged and self._forwards and time.monotonic() < deadline:
                self._idle.wait(deadline - time.monotonic())
            if self.entry is damaged and not self._forwards:
                self._restart()
            return self.entry is not damaged

    def _forward(self, path: str, body: bytes, used=None):
        """``body`` to the guest serve at ``path``, on the socket the front bound for it -> (status, its JSON bytes),
        with the serve's entry kept in the request's record ``used``, when given, as ``entry``. Raises
        people.Unavailable when it cannot start, OSError when it does not answer."""
        from .people import post_to_serve
        with self._mu:
            self._forwards += 1
        try:
            entry = self._serve(used)
            if used is not None:
                used["entry"] = entry
            return post_to_serve(self.front, entry, path, body, "human:guest-" + KEY, MAX_REPLY,
                                 HOP_TIMEOUT_S, {"last_activity": time.time()})
        finally:
            with self._mu:
                self._forwards -= 1
                self._idle.notify_all()

    def starting(self) -> bool:
        """Whether a build would wait now for the people front's warm template (people.PersonalFront._template): no
        guest serve runs, and the warm template still warms, as after every restart. A build that a running serve
        answers waits for nothing, a cold one's included. The page asks it (STATUS)
        to show a waiting line."""
        warm = getattr(self.front, "warm", None)
        return (not self._alive(self.entry) and warm is not None and warm.state == "warming"
                and not warm.wait_ready(0))

    def loading(self) -> list:
        """The arches whose scheduler the running guest serve loads now for a visitor's build (guest_build.loading),
        asked of it on STATUS: none when no serve runs, or when it does not answer in STATUS_TIMEOUT_S. Only arches a
        visitor may name pass, so the page reads nothing else of the serve's."""
        entry = self.entry
        if not self._alive(entry):
            return []
        from .guest_build import GUEST_ARCHES
        from .people import post_to_serve
        try:
            status, data = post_to_serve(self.front, entry, STATUS, b"{}", "human:guest-" + KEY, 4096,
                                         STATUS_TIMEOUT_S, {"last_activity": time.time()})
            got = json.loads(data).get("loading") if status == 200 else None
        except (OSError, EOFError, http.client.HTTPException, ValueError, AttributeError) as exc:
            _log(f"the guest serve did not answer {STATUS}: {type(exc).__name__}: {exc}")
            return []
        return sorted({a for a in got if a in GUEST_ARCHES}) if isinstance(got, list) else []

    @staticmethod
    def _alive(entry) -> bool:
        return entry is not None and entry.proc is not None and entry.proc.is_alive()

    def _start_fault(self, used) -> bool:
        """Whether the guest serve started for the request ``used`` (_serve), and for no other, died before it
        answered: a start fault. A live serve's timeout or a reply it cut is the request's own.
        The request keeps the process itself, so another request that replaced the dead serve meanwhile
        takes no retry from it."""
        proc = used.get("started")
        if proc is None:
            return False
        proc.join(1.0)                                      # a serve that crashed has its exit seen within a moment
        return not proc.is_alive()

    def _serve(self, used=None):
        """The guest serve's entry, started now when it is not running: at the first build, and again once it has
        died. One that _forward_watched marked (_stale) is started again by the first request that finds no other one
        on its way to it. So is one forked from the people front's cold template, which holds no scheduler and so
        answers no inline-SASS build, once the warm one is ready: a start waits for a warm template that still warms
        (people.PersonalFront._template), so a serve forks from the cold one only after the warm one failed or
        outwarmed that wait. A start keeps the serve's process in the record ``used`` of the request it is for, as
        ``started`` (_start_fault)."""
        with self._mu:
            entry = self.entry
            if self._alive(entry):
                cold = entry.from_cold and self.front.warm.wait_ready(0)
                if not ((self._stale or cold) and self._forwards == 1):
                    return entry
            entry = self._restart()
            if used is not None:
                used["started"] = entry.proc
            return entry

    def _restart(self):
        """Stop the guest serve, if one runs, and start a new one -> its entry; the caller holds _mu."""
        entry = self.entry
        if self._alive(entry):
            _log(f"the guest serve is started again, as {self._stale}" if self._stale else
                 "the guest serve was forked from the cold template, and the warm one is ready: it is replaced")
        self._stale = False
        if entry is not None:
            self._stop(entry)
        from .people import Backend
        # set before the fork, so a cold template it forks from does not retire under it (people._retire_cold)
        self.entry = entry = Backend(KEY, os.path.join(tempfile.mkdtemp(prefix=HOME_PREFIX, dir=HOME_ROOT), "home"))
        try:
            self._start(entry)
        except BaseException:
            self._stop(entry)
            raise
        return entry

    def _start(self, entry):
        """Fork the guest serve into guests/ with a new home (PersonalFront._fork_serve), holding the home's lock from
        the moment its directory exists, so no front's sweep (sweep_homes) takes it for a dead serve's."""
        from .. import items
        from .people import _home_lock
        front = self.front
        lifetime = _home_lock(entry.home)
        try:
            os.mkdir(entry.home, 0o700)
            items.ensure_work_layout(entry.workdir)     # a new work root, stamped before the serve's bootstrap
            # from_cold is set at the fork, before role_config: a guest serve forked from the cold template tells a
            # visitor's inline build that inline SASS is not available (guest_build.INLINE_COLD), since _serve
            # replaces it once the warm template is ready. Whether the warm one still warms is not asked, since it can
            # be ready by now although this serve has no scheduler
            front._fork_serve(entry, lifetime, lambda: dict(
                guest=True, from_cold=entry.from_cold,
                settings=front._settings, fresh=False, installs=False, starting=None,
                own_gpu_setup=False, allow_run=True, cgroup=front.cgroups.guests,
                memory_max=None, pool=None, open_kernel=None, box_level=LEVEL, people_kbox=("", ""),
                kbox_client=None, links={}, guest_arches=front.cgroups.guest_arches, guest_sched=self.sched),
                guest=True)
        finally:
            os.close(lifetime)

    def _stop(self, entry):
        """Stop the guest serve's tree, empty its cgroup and remove its home, with what its builds left there."""
        from ..toolbox import remove_tree
        try:
            self.front._stop_backend(entry)
        finally:
            if self.front.cgroups.guests is not None:
                from .person_cgroups import kill_and_wait
                kill_and_wait(self.front.cgroups.guests)
            remove_tree(os.path.dirname(entry.home))
            if self.entry is entry:
                self.entry = None

    def close(self):
        with self._mu:
            if self.entry is not None:
                self._stop(self.entry)


def sweep_homes() -> None:
    """Remove the home of each guest serve that is gone, which a front that stopped uncleanly (a crash, an
    out-of-memory kill) leaves on tmpfs with what its builds held: each kscope-guests-* directory whose home lock no
    live process holds (people._home_lock, which the guest serve keeps for its life). A directory with no lock yet is
    a start in its first moment, and is left alone."""
    from ..toolbox import remove_tree
    from .people import _home_lock_path
    try:
        names = [name for name in os.listdir(HOME_ROOT) if name.startswith(HOME_PREFIX)]
    except OSError:
        return
    for name in names:
        root = os.path.join(HOME_ROOT, name)
        try:
            fd = os.open(_home_lock_path(os.path.join(root, "home")), os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW)
        except OSError:
            continue
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            continue                                # a live guest serve's
        else:
            remove_tree(root)
        finally:
            os.close(fd)


# ---- between the guest serve and a build's worker --------------------------------------------------------------------

class _End:
    def __init__(self, conn):
        self._conn = conn

    def __getattr__(self, name):
        return getattr(self._conn, name)


class WorkerEnd(_End):
    """A guest build's worker's end of its two channels to its serve (op_worker._worker_main), which sends JSON, never
    a pickle. A visitor's source may take the worker over, and the serve holds every other visitor's request, so the
    serve reads only data from it (:class:`ServeEnd`). What the serve sends the worker stays a pickle: the worker trusts
    its serve. A value that is not JSON goes as its text."""

    def dumps(self, value) -> bytes:
        return json.dumps(value, default=str, separators=(",", ":")).encode()

    def send(self, value) -> None:
        self._conn.send_bytes(self.dumps(value))


class ServeEnd(_End):
    """The serve's end of a guest build's worker's two channels (worker_pool's spawn), which reads each message as JSON
    of at most MAX_REPLY bytes (zygote.wire_recv), never unpickling it, as the front reads a person's serve. A message
    the worker sent as a tuple, ("progress", event) or (code, reply), reads back as one. Anything else is EOFError,
    as from a worker that died, and the serve retires the worker; so is any message of three parts, which is a reply
    that names descriptors to hand over ((code, reply, inventory), op_runner), since the serve lends a guest build
    none and would wait for them unbounded or fail on a malformed inventory outside its handlers."""

    def recv(self):
        from .zygote import WireRefused, wire_recv
        try:
            value = wire_recv(self._conn, MAX_REPLY, timeout=HOP_TIMEOUT_S)
        except WireRefused as exc:
            raise EOFError(f"a guest build's worker sent no plain JSON: {exc}") from None
        if isinstance(value, list) and len(value) == 3:
            raise EOFError("a guest build's worker named descriptors for its serve to take")
        return tuple(value) if isinstance(value, list) else value


# ---- in the guest serve ---------------------------------------------------------------------------------------------

#: the public roots the guest serve reads (keep_reads), which every build's worker inherits: None in every other
#: process, where :func:`confine_build` does nothing
_READS = None
#: what no process of the guest serve's tree calls (x86_64's numbers): socket, epoll_create and epoll_create1, and
#: chmod, fchmodat and fchmodat2. A mode change needs only ownership of the file, so Landlock has no say, and a build
#: could take every later build's temp dir away (chmod 0), or another's files
SERVE_REFUSED = (41, 213, 291, 90, 268, 452)
#: and what a guest worker does not call once its layer stands: umask, which the worker set to 077 at its start
#: (guest_build.start_worker), as the tool launcher sets it for its tools
BUILD_REFUSED = (95,)
#: and what does nothing in a guest worker, though it answers 0: chmod, fchmod, fchmodat and fchmodat2, as the tool
#: launcher quiets them for its tools (toolbox.c quiet_access_changes). So no mode changes there, while a copy that
#: keeps modes (shutil.copytree, which the inline-SASS patch chain's dump copies use) still works; the serve's EPERM
#: for the calls by path would fail it. The filter the worker installs last decides a call both filters refuse
BUILD_QUIET = (90, 91, 268, 452)
#: and mkdir and mkdirat, by the argument that holds the mode, of a directory without each of its owner's rights: a
#: compiler that a visitor's source took over could leave one in the scratch root that no removal could list or empty,
#: so that what it held stayed in the guests' memory. The umask is 077 and fixed, and the
#: tools' filter quiets any later mode change (toolbox.py), so the mode a directory is made with is the one it keeps
#: (a umask 0700 made a directory of mode 0700 into one of mode 0)
BUILD_MODES = ((83, 1), (258, 2))


def lower_priority() -> None:
    """SCHED_IDLE at nice 19 for this process and every thread and process it starts, and RLIMIT_NICE at 0, under
    which no process of its tree may lower its nice value or leave SCHED_IDLE again (sched(7)). The guest serve calls it
    first, before it starts any thread or process, since a thread's own scheduling is what a new one inherits, and so
    does every guest worker on every serve (guest_build.start_worker)."""
    os.setpriority(os.PRIO_PROCESS, 0, 19)
    os.sched_setscheduler(0, os.SCHED_IDLE, os.sched_param(0))
    resource.setrlimit(resource.RLIMIT_NICE, (0, 0))


def syscall_filter(numbers=SERVE_REFUSED, modes=(), quiet=()) -> bytes:
    """A filter of the guest serve's own, beside a person's (personal_backend.syscall_filter): EPERM for each call of
    ``numbers``, whatever its arguments, and for each call of ``modes``, (number, argument), whose mode argument lacks
    any of S_IRWXU's bits; and 0, with nothing done, for each call of ``quiet``. The serve answers on the socket its front bound and reaches its NVRTC compiler over a socket
    pair it already holds, so nothing in it needs a new socket, and a compiler or a parser that a visitor's source took
    over can open none, nor an epoll watch, of which the Unix user has a box-wide count."""
    from .personal_backend import _AUDIT_ARCH_X86_64, _assemble
    allow, eperm = 0x7FFF0000, 0x00050000 | 1
    code = [("ld", 4), ("jeq", _AUDIT_ARCH_X86_64, None, "eperm"), ("ld", 0),
            *(("jeq", nr, "eperm", None) for nr in numbers), *(("jeq", nr, "quiet", None) for nr in quiet),
            *(("jeq", nr, f"mode{arg}", None) for nr, arg in modes), ("ret", allow)]
    for arg in sorted({arg for _nr, arg in modes}):
        code += [f"mode{arg}", ("ld", 16 + 8 * arg), *(("jset", bit, None, "eperm") for bit in (0o400, 0o200, 0o100)),
                 ("ret", allow)]
    return _assemble(code + ["eperm", ("ret", eperm), "quiet", ("ret", 0x00050000)])


def confine_serve() -> None:
    """In the guest serve, after confine_person and before it forks anything: its own filter
    (:func:`syscall_filter`)."""
    from .personal_backend import confine_syscalls
    confine_syscalls(syscall_filter())


def keep_reads(roots) -> None:
    """In the guest serve, once its read layer stands: ``roots``, the public roots of that layer (its home left out),
    which each build's worker may read (:func:`confine_build`) and inherits from here."""
    global _READS
    _READS = tuple(roots)


def confine_build(scratch: str) -> None:
    """In a guest worker, at its start and before any thread (guest_build.start_worker), since a layer binds only the
    thread that makes it and those it starts after: a Landlock layer of its own, under which this process and
    everything it starts may read only the public roots, its own ``scratch`` root and its own /proc entry, and write
    only ``scratch`` and /dev/null, so neither worker can read or change the other's builds, which lie in the same home
    under the same Unix user; may signal, or reach by an abstract socket, only the processes it starts, so not the
    other worker, the NVRTC server or the guest serve (a worker stops only its own children, and the NVRTC server's
    take of a descriptor from it is ptrace's scope, not a signal's); and a filter that refuses umask (BUILD_REFUSED)
    and a directory made without its owner's rights (BUILD_MODES), and under which a mode change does nothing
    (BUILD_QUIET). Nothing outside the guest serve (_READS unset)."""
    if _READS is None:
        return
    if len(os.listdir("/proc/self/task")) != 1:
        raise RuntimeError("a guest worker's layer must come before any of its threads")
    from .. import landlock, toolbox
    from .personal_backend import confine_syscalls
    reads = landlock.EXECUTE | landlock.READ_FILE | landlock.READ_DIR
    grants = [(path, reads) for path in (*_READS, "/proc/self", "/proc/thread-self")]
    # the devices a read of which ends, as a build's compilers get (toolbox.DEV_FINITE): a computed include that a
    # parser in this process follows to /dev/zero would read until memory ran out
    grants += [(path, landlock.EVERY) for path in toolbox.DEV_FINITE] + [(scratch, landlock.EVERY)]
    try:
        # the list of process ids, as the read layer grants it (personal_backend.confine_reads): a worker's end reads
        # it for its session's members (worker_pool.finish_personal_session), and it grants no process's files
        granted = landlock.restrict(landlock.EVERY, [*grants, ("/proc", landlock.READ_DIR)], landlock.SCOPED)
    except OSError as exc:
        raise toolbox.ToolboxUnavailable("a guest build's confinement failed: " + exc.strerror) from None
    toolbox.note_read_layer([path for path in granted if path != "/proc"])
    confine_syscalls(syscall_filter(BUILD_REFUSED, BUILD_MODES, BUILD_QUIET))
