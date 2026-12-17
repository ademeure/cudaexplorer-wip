"""Backend process lifecycle, templates, control channel, load-turn admission, and shared-cap relief."""
from __future__ import annotations

import contextlib
import http.client
import json
import math
import os
import re
import secrets
import socket
import stat
import sys
import threading
from dataclasses import dataclass, field
from rsi_core import forksafe

from .. import box_level
from . import admission, drain, personal_upkeep


#: how many warm templates with no interpreter copy, each replaced by a new one, may wait for their last serves to end
#: (PeopleBackendsMixin._renew_copyless_warm): on a box where every copy fails, people's serves run on from them, and
#: a new one each WARM_RETRY_S would pile up templates of about 90 MB each outside the people's memory cap
REPLACED_WARMS_MAX = 2
# how long a serve is waited for when it is asked what the front can do without (_ask_sparing): a ready one answers in
# a few milliseconds, and an answer that comes later is read by the next ask
SPARING_WAIT_S = 0.05


def _people():
    from . import people
    return people


def isolation_refusal(cgroups, view_off, guest):
    """Why a serve may not start on a front that requires person isolation (KSCOPE_REQUIRE_PERSON_ISOLATION=1), or
    None. A person's serve needs its own view of the filesystem, the people's cgroup with the CPU controller, a memory
    cap of its own and the people's cap together; the guest serve needs its view and its own cgroup (guests/, which has
    the CPU controller and caps of its own, GUEST_LIMITS). ``cgroups`` is the front's person_cgroups.PersonCgroups and
    ``view_off`` why the serve gets no view, or None. The reason names the box's settings, so it goes to the front's log
    and the person reads a plain refusal (PeopleBackendsMixin._namespace_view_for)."""
    if view_off is not None:
        return f"the serve cannot have its own view of the filesystem ({view_off})"
    if cgroups.root is None:
        return f"the people have no cgroup ({cgroups.why})"
    if not cgroups.cpu:
        return "the people's cgroup is not given the cpu controller"
    if guest:
        return None if cgroups.guests else f"the guest serve has no cgroup of its own ({cgroups.guests_off})"
    if not cgroups.person_max:
        return "a person's serve has no memory cap of its own (KSCOPE_PERSON_MEM_MAX is 0)"
    if not cgroups.shared:
        return ("the people have no memory cap together (KSCOPE_PEOPLE_MEM_MAX is 0, or the box's memory could not "
                "be read)")
    return None


def _starting_untold(entry, bake):
    """Whether ``entry``'s serve waits for the starting kernels' bake (starting_bake.py) and the bake now stands or
    has failed, or the start kernel's own bake stands and the serve was not given it, so the serve is to be told
    (_tell_level's "starting" note)."""
    return entry.starting_owed and (bake.done.is_set() or bake.ahead() not in (None, entry.starting_ahead))


def start_reply(conn, timeout=150.0):
    """A person's serve's first message, which names its port or why it did not start, read as
    data (zygote.wire_recv), whole within ``timeout`` seconds, and refused by name in any other
    shape: the front runs outside every jail, so it never unpickles what a person's process
    sends."""
    from .zygote import WireRefused, wire_recv
    reply = wire_recv(conn, timeout=timeout)
    if isinstance(reply, dict) and "error" in reply:
        if isinstance(reply["error"], str):
            return reply
    elif isinstance(reply, dict) and _is_int(reply.get("port")) and 0 < reply["port"] < 65536:
        return reply
    raise WireRefused(f"wire_message_malformed: a person's serve started with {str(reply)[:200]!r}")


def _is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def send_pickled(conn, value, timeout=None):
    """Send the front's own ``value`` to a person's serve, which unpickles what its front sends,
    whole within ``timeout`` seconds (zygote.send_frame), so a serve that stops reading never
    blocks the front. Nothing a serve sends back is unpickled (start_reply, PersonalFront._ask)."""
    from multiprocessing.reduction import ForkingPickler
    from .zygote import send_frame
    send_frame(conn, ForkingPickler.dumps(value), timeout)


def start_refusal_code(error):
    """The code a failed serve start goes out under: the named reason the serve gave
    (``"ToolboxUnavailable: personal_landlock_unavailable: ..."``), else personal_backend_start."""
    found = re.match(r"(?:\w+: )?(personal_[a-z_]+):", str(error))
    return found.group(1) if found else "personal_backend_start"


def listening_port(sock):
    """The port ``sock`` listens on at 127.0.0.1, the address the front relays to, or None once it
    is closed, no longer listening, or listening elsewhere. Only a listening socket's name is its
    port: one that was shut down still names the port it gave up, which anything may take. The
    address counts too, because a serve can bind its socket again on another loopback address and
    let listen() pick it a port that something else listens on at 127.0.0.1. So does a device
    binding, which the front never sets: a socket bound to one device shares no port with a
    listener bound to lo, so listen() could pick that listener's port at 127.0.0.1."""
    try:
        if sock is not None and sock.getsockopt(socket.SOL_SOCKET, socket.SO_ACCEPTCONN):
            host, port = sock.getsockname()[:2]
            device = sock.getsockopt(socket.SOL_SOCKET, socket.SO_BINDTODEVICE, 16).rstrip(b"\0")
            return port if host == "127.0.0.1" and not device else None
    except OSError:
        pass
    return None


def post_to_serve(front, entry, path, body, actor, cap, timeout, activity, front_word=None, served=None):
    """POST JSON ``body`` to ``entry``'s serve at ``path`` as ``actor``, only on the socket the front bound for it and
    seen listening on that port after the connect, never a port the serve names -> (status, its reply's bytes,
    at most ``cap``). Raises OSError when it does not answer and ValueError past ``cap``. ``served`` is the (listener,
    boot key) of the serve the caller was admitted to, or None for the entry's own now. The guest relay's hop
    (guests.py) and a share link's ask of its person's serve (person_links.py)."""
    p = _people()
    listener, boot_key = (entry.listener, entry.boot_key) if served is None else served
    port = p.listening_port(listener)
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        if port is not None:
            connection.connect()
        if port is None or p.listening_port(listener) != port:
            raise ConnectionRefusedError("the serve no longer listens on its front's socket")
        connection.putrequest("POST", path, skip_host=True, skip_accept_encoding=True)
        for name, value in (("Host", f"127.0.0.1:{port}"), ("Connection", "close"),
                            ("Content-Type", "application/json"), ("Content-Length", str(len(body))),
                            (p.BOOT_HEADER, boot_key), (p.PERSON_ACTOR_HEADER, json.dumps(actor)),
                            (p.POLICY_HEADER, json.dumps(front.srv.personal_settings(), separators=(",", ":"))),
                            (p.ACTIVITY_HEADER, json.dumps(activity)),
                            *([(p.FRONT_HEADER, front_word)] if front_word else [])):
            connection.putheader(name, value)
        connection.endheaders(body)
        response = connection.getresponse()
        return response.status, bytes(p._read_capped(response, cap))
    except http.client.HTTPException as exc:
        raise OSError(f"the serve's answer was not HTTP: {exc}") from exc
    finally:
        connection.close()


@dataclass
class Backend:
    key: str
    home: str
    mu: threading.RLock = field(default_factory=threading.RLock)
    proc: object = None
    listener: socket.socket | None = None   # the serve's listening socket, which the front bound
    boot_key: str | None = None
    control: object = None
    control_mu: threading.Lock = field(default_factory=threading.Lock)
    last: float | None = None
    busy: float = 0                 # when their last request ended, or the serve last said a run outlived one
                                    # (not the expiry clock)
    # when the front last gave up on an ask to this serve while its upkeep ask was open, which closed the channel
    # (monotonic, _ask): the pass may run on, and the serve exit after it, until UPKEEP_WAIT_S later (_upkeep_left_s)
    upkeep_gave_up: float = float("-inf")
    # an upkeep ask was sent to this serve and no finished answer came back (a "running" answer or none), so its
    # pass may be under way, which a hold or a restart waits for (_upkeep_stop_wait_s); its stop clears it
    upkeep_open: bool = False
    started_at: float = 0           # when the serve last became ready (monotonic), for admission's warm
    # its serve was forked from the cold template (_template), which holds no scheduler, so the guest serve's
    # inline-SASS builds refuse until GuestServe replaces it with a fork of the warm one
    from_cold: bool = False
    kernel: str | None = None
    connections: set = field(default_factory=set)
    # of those, the run_status and run_result reads that wait (wait_s): an open request that works on nothing,
    # so its person's idle warm workers may still be given up (_shed_warm)
    reads_waiting: set = field(default_factory=set)
    # of those, a page's own polls (people.py page_poll), which never hold the serve off its idle stop: an imported
    # kernel's follow sends its next 25 s long poll as soon as one ends, so one is nearly always open
    polls: set = field(default_factory=set)
    failure: dict | None = None
    retry_at: float = 0
    settings_generation: int = -1
    starting: bool = False          # a page shell's start of this serve is queued (PersonalFront._start_soon)
    installs: bool = False          # its serve's last start runs the person's starting install (the bake's import)
    starting_owed: bool = False     # that serve waits for the starting kernels' bake, to be told (_starting_untold)
    starting_ahead: str | None = None   # the key of the start kernel's own bake that serve was given, if any
    clock_unwritten: bool = False   # its clock's last write failed, so the lifetime loop writes it again (_keep_clock)
    # that failure is on the box's clock floor, as its own could not be made, so the box's floor waits for its write
    on_box_floor: bool = False
    # its own clock floor's time, the latest use of theirs whose clock write failed and is not on disk, or 0 for none
    # (_clock_failed)
    own_floor: float = 0
    # its clock as the activity record held it when this front loaded the person, else None: the only clock a write
    # that failed before a restart can have left older than the person's last use (_expires_at)
    clock_on_load: float | None = None
    seen: dict = field(default_factory=dict)    # the door's tags and their last sightings (likely.py)
    group: tuple | None = None      # the likely person this person belongs to, by its people
    usage: int | None = None        # the last usage a plan or receipt reported
    # the answer its serve still owes to an ask it was spared for (_ask_sparing): (its channel, what takes it)
    owed: tuple | None = None
    plan: dict | None = None        # the last plan; it stands while the serve is stopped
    pool_hold: float = 0            # a pool pass started this serve: no idle stop before then (monotonic)
    pool_sent: tuple | None = None  # the group whose mode this serve was last told (likely.py)
    level_sent: str | None = None   # how busy the box is, as this serve was last told (box_level.py)
    pressed_sent: bool = False      # whether the people's memory is pressed, as this serve was last told
    draining_sent: bool = False     # whether a release drains this front, as this serve was last told
    drain_held: int | None = None   # what its serve held at the last ask of this drain, None before (_ask_held)
    shed_at: float = 0              # when this serve was last asked to give up an idle warm worker (monotonic)
    agent_at: float = 0             # when an agent of this person's last made a request (time.time)
    load: object = None             # their serve's start or page load in admission (_await_load), or None
    load_seen: float = 0.0          # when a request last asked for it (monotonic)
    load_waiters: int = 0           # the requests that wait for it now
    # the requests let through on it (_LoadTurn) that are still beginning: it is theirs until none is (_turn_ended)
    load_turns: set = field(default_factory=set)
    acted: float = 0                # their rest clock: their last request but a page's own poll (time.time)
    requested: float = 0            # their last request but a page's own poll, never the front's own preparation
                                    # of their workspace: the release window's count (acted_lately; time.time)
    waiting: int = 0                # their actions waiting at the front now: their serve is not stopped meanwhile
    # (proc, when): the serve's process when it last answered that it runs nothing, and when (monotonic)
    idle_checked: tuple = (None, float("-inf"))
    cgroup: str | None = None       # the serve's cgroup (person_cgroups.py), None when they are off
    capped: tuple | None = None     # (code, sentence) of the cap that stopped the serve, for the next request
    # the Unix time its serve's KernelBox credential lasts until (private_remote.person_kbox), or 0 for a serve
    # with none; the front stops the serve before then (people.py, FORCED_STOP_MARGIN_S), and a stop for that which
    # failed is not tried again before renewal_retry_at (monotonic; people.py:_stop_for_renewal)
    kbox_until: int = 0
    renewal_retry_at: float = 0.0
    deleted: bool = False           # the person deleted their account (remove(deleted=True)): never admitted again
    held: bool = False              # the owner holds them (PersonalFront.hold): no serve starts, nothing expires

    def forget(self, connection):
        """Take an ended request's ``connection`` out of every set of open requests."""
        self.connections.discard(connection)
        self.reads_waiting.discard(connection)
        self.polls.discard(connection)

    def owes(self) -> bool:
        """Whether the next answer on the serve's channel is one an earlier ``_ask_sparing`` gave up on."""
        return self.owed is not None and self.owed[0] is self.control

    def take_owed(self, wait_s):
        """Read that answer and give it to what asked for it. The caller holds ``control_mu``."""
        from .zygote import wire_recv
        (_channel, take), self.owed = self.owed, None
        take(wire_recv(self.control, timeout=wait_s))

    def close_control(self):
        """Close the serve's channel, which ends the serve. The caller holds ``control_mu``."""
        if self.upkeep_open:
            # a pass that may be under way runs on, and the serve exits after it (_upkeep_left_s). Written
            # before the channel reads None, as the drain reads the channel and then this clock without
            # entry.mu (people.py:work_after_replies), so it never sees a closed channel without the clock
            self.upkeep_gave_up = _people().time.monotonic()
        self.control.close()
        self.control = None

    @property
    def data_dir(self):
        return os.path.join(self.home, "data")

    @property
    def workdir(self):
        return os.path.join(self.home, "work")


class PeopleBackendsMixin:
    """Mixin for :class:`PersonalFront` managing serve spawn/stop, templates, prepare queue, and shared-cap relief."""

    def _spawn(self, entry, asked=True):
        """Start ``entry``'s serve (the caller holds entry.mu) under a start's reservation (_reserve_start), whose
        room counts from now with the new serve's memory (_started); ``asked`` when a person's request waits for it.
        Every start comes here, so this is where a held person's serve is refused, whoever asks."""
        p = _people()
        if entry.held:
            raise p.Unavailable("workspace_held", p.HELD_SENTENCE)
        self._reserve_start(entry, asked)
        lifetime = p._home_lock(entry.home)
        try:
            self._spawn_held(entry, lifetime)
        finally:
            os.close(lifetime)
        # a running serve has no due time: its idle stop asks the upkeep, and its person may make data meanwhile
        # that the time kept at the last stop does not count (_upkeep_due)
        self._set_due(entry.key, None)
        self._started(entry)

    def _will_install(self, entry, fresh):
        """Whether ``entry``'s serve, starting now, runs the person's starting install: what its bootstrap asks
        (personal_backend.py, a new store or an unfinished install, where it may run)."""
        record = _people()._install_record(entry.data_dir)
        return bool(self.srv.allow_run and (fresh or (record is not None and record.get("finished") is not True)))

    def _reserve_start(self, entry, asked=True):
        """Under entry.mu, before a serve starts: its start's room. A start its person's request waited for
        has it already (entry.load, let through); any other, a prepare's, the likely pool's, or one whose person's
        page load was let through as a page load while their serve stopped, takes it now only if it fits, and is
        refused box_full otherwise, so no start ever begins past the mark. The tally counts only a start ``asked``
        for by a person's request, not a prepare's or the likely pool's, which no person waits for."""
        action = entry.load
        if action is not None and action.label == "start" and self.admission.counts(action):
            return
        if action is not None and action.granted:
            # a page load's room, or a start's whose room no longer counts (a start queued past HOLD_MAX_S): freed
            # before the start takes its own, so the start needs room for itself alone
            self.admission.drop(action)
            entry.load = action = None
        fresh = self.admission.enter(entry.key, None, None, warm=False, reserve=admission.START, label="start",
                                     tally=asked)
        if fresh is None:
            return                                  # the cgroups are off
        if not fresh.granted:
            self.admission.drop(fresh)
            if asked:
                self.admission.tally.refuse("start")
            raise _people().Unavailable("box_full", admission.BOX_FULL)
        if action is not None:
            self.admission.drop(action)             # a start still waiting: this one stands for it
        entry.load = fresh

    def _spawn_held(self, entry, lifetime):
        from . import own_gpu, private_remote, zygote
        from .import_ops import import_memory_max
        from .. import items, saved_endpoint
        p = _people()
        # A previous front may have died while its private forks were unwinding.
        # Their native leases exclude both new admission and erasure until exit.
        # Initialize before the child's trusted bootstrap creates its cache and scratch
        # directories. Existing unstamped user work still needs an explicit carry-over.
        # The person's code may have put a link or a file where their work folder was: nothing is laid out through
        # it, and no serve starts to write its caches through it before its jail refuses it.
        try:
            if not stat.S_ISDIR(os.lstat(entry.workdir).st_mode):
                raise p.Unavailable("store_layout", "this workspace's work folder is not a folder")
        except FileNotFoundError:
            pass                                    # a new home: the layout step makes it
        try:
            items.ensure_work_layout(entry.workdir)
        except items.ItemError as exc:
            raise p.Unavailable(exc.code, str(exc)) from exc
        generation = None

        def person_config():
            nonlocal generation
            try:
                # the serve joins it itself before it starts anything (person_cgroups.join)
                entry.cgroup = self.cgroups.prepare()
            except OSError as exc:
                raise p.Unavailable("personal_cgroup_failed",
                                    f"the person's serve could not be given its cgroup ({exc.strerror})") from exc
            with self._mu:
                settings, generation = self._settings, self._settings_generation
            group = entry.group                     # read once: the mode sent and the one recorded agree
            fresh = getattr(self.srv, "offer_tutorials", True) and not os.path.exists(os.path.join(entry.data_dir, "format.json"))
            entry.installs = self._will_install(entry, fresh)
            # the starting kernels' bake for this new store, its pack copied into the home; None while the bake
            # runs, and the serve then waits for the note that names it (_tell_level)
            if entry.installs and self.bake.wants_begin(self.srv.arch):
                self.bake_soon()
            starting = self.bake.offer(entry.home) if entry.installs else None
            # a partial offer (the start kernel's own bake) leaves the serve waiting for the whole set's note
            partial = starting is not None and starting.get("partial") is True
            entry.starting_owed = entry.installs and (starting is None or partial)
            entry.starting_ahead = starting["key"] if partial else None
            entry.pool_sent, entry.level_sent, entry.pressed_sent = group, self.level.level, False
            entry.draining_sent, entry.drain_held = False, None     # a new serve: told and asked afresh
            client = self._kbox_client(entry.key)
            # its credential lasts a day from now, and the front stops the serve before then (people.py,
            # FORCED_STOP_MARGIN_S)
            until = int(p.time.time()) + private_remote.CREDENTIAL_LIFE_S
            people_kbox = private_remote.person_kbox(zygote.people_kbox(), client, until)
            entry.kbox_until = until if people_kbox[1] else 0
            return dict(settings=settings, fresh=fresh, installs=entry.installs, starting=starting,
                        own_gpu_setup=own_gpu.setup_offered(),
                        agents=p.person_agents(entry.key), allow_run=self.srv.allow_run,
                        cgroup=self.cgroups.path(entry.cgroup),
                        memory_max=self.cgroups.person_max if entry.cgroup else None,
                        # Resolve before the backend filters its environment and sizes RAM by its cgroup.
                        import_memory_max=self.cgroups.person_max if entry.cgroup else import_memory_max(),
                        pool=self._pool_directive(group), open_kernel=entry.kernel, box_level=entry.level_sent,
                        # the people's KernelBox as this person may use it: its URL and a credential that
                        # names only them until its date, never the persons' token (private_remote.person_kbox)
                        people_kbox=people_kbox, kbox_client=client,
                        # the person's own endpoint key, an HMAC of their id under the install's
                        # key, which only this config carries (saved_endpoint.person_key)
                        endpoint_key=saved_endpoint.person_key(str(entry.key)),
                        links=p.public_links(), share_links=getattr(self.srv, "share_links", False))
        self._fork_serve(entry, lifetime, person_config)
        entry.settings_generation = generation

    def _copyless(self, template) -> bool:
        """Whether ``template`` runs from no interpreter copy of its own on a box that gives views, as one does after
        its copy could not be made or started (zygote._ExecParent.from_copy), so a serve forked from it gets none."""
        return self.view_off is None and not getattr(template._proc, "from_copy", False)

    def _template_now(self):
        """The template a serve started now forks from, as _template picks it: the warm one once ready, else a ready
        cold one, else the warm one, which the start waits for."""
        warm, cold = self.warm, self.cold
        return cold if cold is not None and not warm.wait_ready(0) and cold.wait_ready(0) else warm

    def view_now(self):
        """Why a person's serve started now gets no view of its own, or None: the box gives none (view_off), or the
        template it would fork from runs from no copy of its own, until a replacement has one (_renew_copyless_warm).
        The owner's status reads it (server.py), so it never says "on" while new serves start without their view."""
        if self.view_off is not None:
            return self.view_off
        if self._copyless(self._template_now()):
            return ("the template people's serves start from runs from no interpreter copy of its own, since one "
                    "could not be made or started, so a serve started now gets no view; a new template tries a copy "
                    "again")
        return None

    def _forked_from(self, template) -> bool:
        """Whether a running person's serve, or the guest serve, is a fork of ``template``, which stopping it would end
        too (their parent-death signal). Front cleanup clears an entry's proc only after its exit and handle close, so
        this reads no handle, which would race that close without its entry lock."""
        with self._mu:
            entries = list(self._backends.values())
        guests = getattr(self, "guests", None)
        if guests is not None and guests.entry is not None:
            entries.append(guests.entry)            # the guest serve, which may have forked from it too
        return any((proc := entry.proc) is not None and proc.parent == template.pid for entry in entries)

    def _renew_copyless_warm(self) -> bool:
        """Start a new warm template in place of one that runs from no copy of its own (_copyless), at most once each
        WARM_RETRY_S, so the next serves fork from one that tried a copy again -> whether it did. The old one forks no
        new serve, and stops once no serve forked from it is left (_stop_replaced_warms), since stopping it would end
        them; while REPLACED_WARMS_MAX of them still wait so, as on a box where every copy fails and people's serves
        run on without a view, none is replaced. A new one that cannot start leaves the old one in place. Caller holds
        _warm_mu."""
        p = _people()
        warm = self.warm
        if (warm.state == "failed" or not self._copyless(warm) or p.time.monotonic() < self._copy_retry_at
                or len(self._replaced_warms) >= REPLACED_WARMS_MAX):
            return False
        from . import zygote
        self._copy_retry_at = p.time.monotonic() + p.WARM_RETRY_S
        print("[people] the warm template runs from no interpreter copy of its own, so the serves forked from it get "
              "no view: a new one starts, which tries a copy again", file=sys.stderr, flush=True)
        try:
            new = zygote.Zygote(self.srv.arch, None, personal=True)
        except OSError as exc:
            print(f"[people] the new warm template did not start ({exc}), so the old one stays",
                  file=sys.stderr, flush=True)
            return False
        self._replaced_warms.append(warm)
        self.warm, self._warm_born = new, p.time.monotonic()
        return True

    def _stop_replaced_warms(self):
        """Stop each warm template _renew_copyless_warm replaced once no serve forked from it is left. Caller holds
        _warm_mu."""
        for old in list(self._replaced_warms):
            if not self._forked_from(old):
                old.stop("it was replaced by a template that tried a copy again, and no serve forked from it is left")
                self._replaced_warms.remove(old)

    def _namespace_view_for(self, warm, guest):
        """Whether the serve forked from ``warm``, the selected template or its cold fallback, enters a view of its
        own. A serve that may not start is refused here, before the fork, with the reason said once in the front's
        log. On a front that requires person isolation that is any serve without its view or its cgroup's controls
        (isolation_refusal). On any front it is the guest serve where its own check refuses it now
        (GuestServe.why_off), or where the box gives views but ``warm`` runs from no copy of its own, which that
        check cannot see. A warm template with no copy is replaced before the selection (_renew_copyless_warm), so
        this refuses only while its replacement fails too, or a cold one has no copy."""
        p = _people()
        view_off = self.view_off
        if self._copyless(warm):
            view_off = "the template it forks from runs from no interpreter copy of its own"
        if self.require_person_isolation:
            why = isolation_refusal(self.cgroups, view_off, guest)
        elif guest:
            why = self.guests.why_off()
            if why is None and view_off is not None and self.view_off is None:
                why = f"the guest serve cannot have its own view of the filesystem ({view_off})"
        else:
            why = None
        if why is None:
            return view_off is None
        if why not in self.isolation_said:
            self.isolation_said.add(why)
            what = "the guest serve does not start" if guest else "no person's serve starts"
            head = "person isolation is required, so " if self.require_person_isolation else ""
            print(f"[people] {head}{what}: {why}", file=sys.stderr, flush=True)
        raise p.Unavailable("personal_isolation_unavailable",
                            "This studio requires each workspace to be isolated, and the box cannot "
                            "isolate it now. The studio's owner can see why in its log.")

    def _fork_serve(self, entry, lifetime, role_config, guest=False):
        """Fork ``entry``'s serve from the public warm parent, send it its start config and wait until it is ready:
        a person's serve (_spawn_held) or, with ``guest``, the guest serve (serve/guests.py). ``role_config()``, called
        once the fork has happened, gives the role's own part of the config. Sets the entry's proc, boot key, listener,
        control and start time; any failure stops what started and raises Unavailable."""
        import multiprocessing
        from . import zygote
        from .personal_backend import bootstrap
        p = _people()
        parent, child = multiprocessing.get_context("spawn").Pipe()
        listener = None
        try:
            # The serve answers on a socket the front binds and hands it at the fork, and the front
            # relays only there, never to a port the serve names, which could be any loopback port:
            # another person's serve, the front's own or the owner's.
            listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            listener.bind(("127.0.0.1", 0))
            listener.listen(self.srv.request_queue_size)
            # Selection and registration share the template lock, so an idle
            # template cannot retire between its fork and its child's admission.
            with self._warm_mu:
                self._renew_copyless_warm()
                if self._copyless(self.warm) and self.warm.state != "failed" and self._template_now() is self.warm:
                    # a template known to have no copy: a serve that may not start without its view is refused now,
                    # not after that template's warm-up
                    self._namespace_view_for(self.warm, guest)
                warm = self._template()
                namespace_view = self._namespace_view_for(warm, guest)
                proc = warm.fork(bootstrap, (zygote.FdSlot(0), zygote.FdSlot(1), zygote.FdSlot(2)), {},
                                      (child.fileno(), lifetime, listener.fileno()))
                if proc is None:
                    raise p.Unavailable("personal_warm_fork_failed", "the public warm parent could not fork a serve")
                entry.proc, entry.from_cold = proc, warm is self.cold
            # the serve holds its own end now, so a serve that dies before it answers shows as EOF at once,
            # rather than after the whole wait for its reply
            child.close()
            child = None
            entry.boot_key = secrets.token_urlsafe(32)
            srv = self.srv
            # the guest serve reads the release's guest folder in place of the bundle's own _fastload where the release
            # has one (guests.GuestServe.read_roots), and otherwise what every person's serve reads
            roots = (self.guests.read_roots if guest else None) or self.read_roots
            config = dict(home=entry.home, read_roots=[*roots, *warm.public_files],
                          personal_policy=srv.personal_settings(), boot_key=entry.boot_key,
                          webui_dir=srv.webui_dir, data_dir=entry.data_dir, workdir=entry.workdir,
                          personal_backend=entry.key, arch=srv.arch,
                          namespace_view=namespace_view, require_person_isolation=self.require_person_isolation,
                          lock_wait=srv.lock_wait, op_timeout=srv.op_timeout, gpu_type=srv.gpu_type,
                          nvcc_flags_policy=srv.nvcc_flags_policy, **role_config())
            p.send_pickled(parent, config, timeout=150)   # only the confined child sees person configuration
            ready_by = p.time.monotonic() + 150
            if not parent.poll(150):
                raise p.Unavailable("personal_backend_timeout", "the serve did not become ready")
            reply = p.start_reply(parent, timeout=max(0.0, ready_by - p.time.monotonic()))
            if "error" in reply:
                raise p.Unavailable(p.start_refusal_code(reply["error"]), reply["error"])
            entry.listener, listener = listener, None
            entry.started_at = p.time.monotonic()
            entry.control, parent = parent, None
        except p.Unavailable:
            self._stop_backend(entry)
            raise
        except zygote.WireRefused as exc:
            self._stop_backend(entry)
            raise p.Unavailable("personal_backend_message", str(exc)) from exc
        except (OSError, EOFError, RuntimeError) as exc:
            self._stop_backend(entry)
            raise p.Unavailable("personal_warm_fork_failed",
                                "the public warm parent could not start this backend") from exc
        except BaseException:
            self._stop_backend(entry)
            raise
        finally:
            for held in (parent, child, listener):
                if held is not None:
                    held.close()

    def _kbox_client(self, key):
        """This person's KernelBox client id for the storeless form (private_remote.person_client_id),
        or None when the front's secret cannot be read or made, which leaves their serve without a
        KernelBox credential and so GPU-off (private_remote.person_kbox), with the reason in the front's
        log. Only the front holds the secret, and each person's serve gets only its own id."""
        from . import private_remote
        secret = getattr(self, "_kbox_secret", None)
        if secret is None:
            try:
                secret = self._kbox_secret = private_remote.front_secret(self.people_dir)
            except (OSError, ValueError) as exc:
                print(f"[people] the people's KernelBox client key is unavailable ({type(exc).__name__})",
                      file=sys.stderr, flush=True)
                return None
        return private_remote.person_client_id(secret, key)

    def _template(self):
        """Choose a ready public template; the caller holds _warm_mu. A start that finds the warm one still
        warming waits for it, at most WARM_WAIT_S: a serve forked from the cold template has none of the
        scheduler tables, so its workers each load their own copy (about 2.4 GiB each on sm_120a).
        After that wait, or when the warm one failed, the cold template serves, so the wait itself refuses
        nobody; the cold template's own start-up shares TEMPLATE_WAIT_S with it. A cold template that is already
        ready serves at once, so of the starts that queue on _warm_mu only the first of a slow warm-up waits here."""
        from . import zygote
        p = _people()
        asked_at = p.time.monotonic()
        warm = self.warm
        cold_ready = self.cold is not None and self.cold.wait_ready(0)
        if warm.wait_ready(0) or (warm.state == 'warming' and not cold_ready
                                  and warm.wait_ready(p.WARM_WAIT_S, cancelled=self._stop.is_set)):
            self._retire_cold()
            return warm
        if self._stop.is_set():
            raise p.Unavailable("personal_front_stopping", "the personal front is stopping")
        if not self._replace_failed_warm():
            raise p.Unavailable('personal_processes_alive', 'the previous public parent is still stopping')
        cold = self.cold
        if cold is not None and cold.wait_ready(0):
            return cold
        if cold is not None and cold.state == 'failed':
            if cold._proc.is_alive():
                raise p.Unavailable('personal_processes_alive', 'the previous public parent is still stopping')
            cold = self.cold = None
        if cold is None:
            cold = self.cold = zygote.Zygote(self.srv.arch, None, personal=True, optional_warm=False)
        if not cold.wait_ready(p.TEMPLATE_WAIT_S - (p.time.monotonic() - asked_at), cancelled=self._stop.is_set):
            raise p.Unavailable("personal_warm_parent_unavailable", "the public cold template is unavailable")
        return cold

    def _replace_failed_warm(self) -> bool:
        """Start a new warm template in place of one whose warm-up failed, once its process has ended -> False while
        that process still stops. Caller holds _warm_mu."""
        if self.warm.state != 'failed':
            return True
        if self.warm._proc.is_alive():
            return False
        from . import zygote
        self.warm = zygote.Zygote(self.srv.arch, None, personal=True)
        self._warm_born = _people().time.monotonic()
        return True

    def _retire_cold(self):
        """Retire an unused cold template only after its private children exit; caller holds _warm_mu."""
        cold = self.cold
        if cold is None or self._forked_from(cold):
            return
        cold.stop()
        self.cold = None

    def prepare(self, key) -> int:
        """Build a new person's starting kernels before their first visit: the door asks when it makes the
        person (frontdoor.py:Door._new_person), so a link opened later finds them built. Their serve starts
        and installs as at a first open (personal_backend.py), then stops once the install ends if they
        have not come. One person at a time, so a batch of invites never holds several serves of 2-3 GB
        at once. A person whose workspace exists is left alone. Returns their place in the queue."""
        self.backend(key)                    # refuses an invalid id here, not in the queue
        with self._mu:
            if key not in self._prepare_queue:
                self._prepare_queue.append(key)
            place = self._prepare_queue.index(key)
            if self._prepare_thread is None or not self._prepare_thread.is_alive():
                self._prepare_thread = threading.Thread(target=self._prepare_loop, daemon=True,
                                                        name="people-prepare")
                self._prepare_thread.start()
        return place

    def _prepare_loop(self):
        p = _people()
        while not self._stop.is_set():
            with self._mu:
                if not self._prepare_queue:
                    self._prepare_thread = None
                    return
                key = self._prepare_queue[0]
            if box_level.holds_optional(self.level.level) or p.pressed(self):
                # a busy box, or one whose people's memory is pressed, builds nobody's kernels before they come: the
                # queue waits, and a person who comes meanwhile gets theirs built by their own serve's start
                # (_prepare_one finds their home). A start that finds no room even so is refused (_reserve_start),
                # and its person's kernels build at their first visit.
                self._stop.wait(1.0)
                continue
            try:
                self._prepare_one(key)
            except Exception as exc:            # noqa: BLE001 - one person's start never stops the queue
                print(f"[people] {key}'s starting kernels were not built ahead: {type(exc).__name__}: {exc}",
                      file=sys.stderr, flush=True)
            finally:
                with self._mu:
                    if self._prepare_queue and self._prepare_queue[0] == key:
                        self._prepare_queue.pop(0)

    def _prepare_one(self, key, wait_s=None, poll_s=1.0):
        from .. import starting_kernels
        p = _people()
        if wait_s is None:
            wait_s = p.PREPARE_WAIT_S
        entry = self.backend(key)
        if os.path.isdir(entry.home):
            return                           # opened or prepared already: its serve installs at its own start
        # Until they open their link, an expiry of this home removes it without the removed page: an
        # invite outlives ttl_hours, and they never had anything to lose (admit's prepared).
        entry = self.admit(key, prepared=True)
        stamp = entry.prepared_stamp
        if stamp is None:
            return                           # their own first request made the home: theirs to run
        data_dir = os.path.join(entry.home, "data")
        deadline = p.time.monotonic() + wait_s
        while not self._stop.is_set() and p.time.monotonic() < deadline:
            if entry.last != stamp or entry.connections:
                return                       # they came: their serve stays, as any open one does
            if entry.proc is None or not entry.proc.is_alive():
                return                       # stopped: its next start finishes the install (unfinished)
            if starting_kernels.read_record(data_dir) is not None and not starting_kernels.unfinished(data_dir):
                break
            self._stop.wait(poll_s)
        with entry.mu:
            if entry.last == stamp and not entry.connections and entry.proc is not None and not self._running(entry):
                # asks no upkeep here, off the upkeep's own worker: their quiet upkeep asks it (_quiet_upkeep)
                self._stop_idle(entry, ask_upkeep=False)

    def _stop_idle(self, entry, ask_upkeep=True):
        """Stop the serve of a person who does nothing, once the caller, holding entry.mu, has made sure it runs
        nothing: its workspace upkeep first (_ask_upkeep), unless ``ask_upkeep`` is false (a lifetime job on the
        shared pool, _lifetime_jobs), then, for a member of a likely group, its last usage
        (likely.py:_final_usage), kept with the clock so the stopped workspace counts with it. A serve whose
        upkeep is still under way, or that did not answer in time, may still be deleting, so it is not stopped
        now: its idle window starts again (Backend.busy), so its next idle stop, which asks again, comes
        IDLE_STOP_S later. One that answered "running" keeps its control channel, so a request of its person's
        reuses it and waits at the serve's op lock for the upkeep to end, and its "running" count holds the idle
        stops and the memory relief off until then (personal_backend.py:stop_would_lose), each look at it making
        its idle window start again. So its next idle stop comes IDLE_STOP_S after the pass ends and asks again,
        which starts a new pass, and the serve stops once a pass answers within the serve's answer window
        (server.py:_UPKEEP_ANSWER_S). A serve whose every pass outlasts that window is never stopped by an idle stop:
        an owner's hold, the front's close or the workspace's expiry ends it. One that did not answer lost its
        channel (_ask), and stops itself when its pass ends or _UPKEEP_STOP_S after the channel closed, whichever
        comes first (personal_backend.py:stopper); until then _running counts its pass (_upkeep_left_s). After
        either answer the ask stays open (Backend.upkeep_open), so an owner's hold or a returning person's start
        waits UPKEEP_WAIT_S for the pass before it kills the serve (_upkeep_stop_wait_s). A stop that fails after an
        ask is tried again UPKEEP_RETRY_S later (Backend.retry_at), so it never takes the upkeep's worker every turn,
        and its person does not count as acting (acted_lately)."""
        if ask_upkeep and not self._ask_upkeep(entry):
            entry.busy = _people().time.time()
            return
        self._final_usage(entry)
        if entry.group is not None and entry.usage is not None:
            _people()._keep_clock(entry, entry.last, entry.kernel)
        try:
            self._stop_backend(entry)
        except Exception:                   # re-raised: this only times the next try
            if ask_upkeep:
                entry.retry_at = _people().time.monotonic() + _people().UPKEEP_RETRY_S
            raise

    def _ask_upkeep(self, entry):
        """Ask a person's serve, which serves nobody now, for its workspace upkeep (personal_upkeep.py) by the
        front's retention.personal now, over the control channel, which no page or MCP client reaches and which
        moves no clock, and keep when the next one is due (_set_due): when its oldest result left comes of age,
        an hour on at the soonest, never when none is left, and an hour on when the serve gave no time. An upkeep
        still under way, or one that ran by an older policy (the ask joined one already running), is due again
        UPKEEP_RETRY_S later, which a stopped serve's quiet upkeep keeps; a running serve's next idle stop asks
        (_stop_idle). A time is kept only while the front's policy is still the one it was asked by, so an answer
        that crosses a change of the policy never undoes _forget_dues. The policy is the upkeep's part of the
        settings alone (personal_upkeep.py:policy_of). With the upkeep off, or once the front stops (close), nothing
        is asked. The caller holds entry.mu. -> False when the serve's upkeep may still be under way: it said
        "running", or it took the ask and gave no answer in time."""
        p = _people()
        policy = personal_upkeep.policy_of(self.srv.personal_settings())
        if not personal_upkeep.on(policy) or self._stop.is_set():
            return True
        if entry.control is None:
            self._set_due(entry.key, p.time.time() + p.UPKEEP_EVERY_S, policy)
            return True
        entry.upkeep_open = True
        # no answer in time closes the channel, which starts the pass's clock (_ask), and a cut-off stops the serve
        reply = self._ask(entry, ("upkeep", policy), p.UPKEEP_WAIT_S)
        running = isinstance(reply, dict) and bool(reply.get("running"))
        if isinstance(reply, dict) and not running:
            entry.upkeep_open = False           # the pass finished
        now = p.time.time()
        if running or (isinstance(reply, dict) and reply.get("policy", policy) != policy):
            due = now + p.UPKEEP_RETRY_S
        else:
            due = reply.get("next_due", False) if isinstance(reply, dict) else False
            if due is None:
                due = math.inf
            elif isinstance(due, (int, float)) and not isinstance(due, bool) and math.isfinite(due):
                due = max(float(due), now + p.UPKEEP_EVERY_S)
            else:
                due = now + p.UPKEEP_EVERY_S
        self._set_due(entry.key, due, policy)
        return reply is not None and not running

    def _upkeep_due(self, entry, now):
        """Whether a stopped person's workspace upkeep is due at ``now``: their due time came, or, when this front
        does not know it (its policy changed, their serve ran since, or a stop for its credential's renewal forgot
        it), when an idle stop would have asked:
        IDLE_STOP_S after their last request, where a page's own polls count only for POLL_KEEPS_S (_idle_since).
        Never a held, deleted or failed workspace. A running serve's is asked at its idle stop, never by this."""
        if entry.held or entry.deleted or entry.failure or entry.last is None:
            return False
        due = self._due(entry.key)
        if due is None:
            p = _people()
            due = p._idle_since(entry, self.counted_since) + p.IDLE_STOP_S
        return due <= now

    def _upkeep_worker_free(self):
        """Whether the upkeep's own worker (_upkeep_pool) has no job, so the lifetime loop may give it one: it gets
        one at a time, so none waits in its queue behind a pass, and a close has none to cancel but that one."""
        job = getattr(self, "_upkeep_job", None)
        return job is None or job.done()

    def _may_start_quietly(self):
        """Whether a quiet upkeep may start a stopped serve now: the upkeep's worker is free, so they go one person
        at a time, and, as the prepare queue waits (_prepare_loop), the box is not busy, the people's memory is not
        pressed and no release drains the front."""
        return self._upkeep_worker_free() and not box_level.holds_optional(self.level.level) \
            and not _people().pressed(self) and not drain.draining(self.srv.workdir)

    def _quiet_upkeep(self, entry, chosen_last):
        """Start a stopped person's serve without admitting them, so neither their clock (entry.last) nor their
        workspace's lifetime moves, ask its upkeep and stop it again (_stop_idle) once it runs nothing, as the
        lifetime loop's idle stop checks (_running). ``chosen_last`` is their clock when the lifetime loop chose
        this: a person who came since, or whose start is on its way, is left to their own start. It starts as a
        likely group's pass does (likely.py:_pool_live), which never starts a workspace past its lifetime, being
        removed or failed; a start the box has no room for is tried again UPKEEP_RETRY_S later, and one that cannot
        be made an hour later. Once the front stops (close) it starts nobody. It runs on the upkeep's one worker,
        which never waits for a person's lock (a start, a hold): a person whose lock is taken comes due again
        UPKEEP_RETRY_S later (Backend.retry_at). The root never opens the person's files: only their own serve
        deletes."""
        p = _people()
        if not entry.mu.acquire(blocking=False):
            entry.retry_at = p.time.monotonic() + p.UPKEEP_RETRY_S
            return
        try:
            now = p.time.time()
            if self._stop.is_set() or entry.last != chosen_last or entry.starting or entry.load is not None \
                    or entry.waiting or p._busy_requests(entry) or self._running_now(entry) \
                    or not self._upkeep_due(entry, now):
                return
            state, _usage = self._pool_live(entry, [1])
            if state == "live":
                if self._running(entry):
                    entry.busy = now            # its next idle stop asks, once it runs nothing (_lifetime_jobs)
                else:
                    self._stop_idle(entry)
            else:
                self._set_due(entry.key, now + (p.UPKEEP_RETRY_S if state == "later" else p.UPKEEP_EVERY_S))
        finally:
            entry.mu.release()

    # The due times of stopped people's upkeeps, {person: unix time, math.inf for none}, kept in UPKEEP_FILE in the
    # root's data directory, which no person's serve can reach, so a front that restarts starts nobody whose upkeep
    # has nothing left to do. A serve's start forgets its person's (_spawn), and so does a stop for its credential's
    # renewal before it is tried (people.py:_stop_for_renewal), and its idle stop keeps a new one. They
    # are kept with the upkeep's policy they were reckoned by (results_hours alone, personal_upkeep.py:policy_of,
    # so a change of ttl_hours or max_mib starts nobody), and once the front's policy differs (a change of the
    # settings, or a restart with new ones) it forgets them all (_forget_dues), so every stopped person gets one
    # upkeep by the new policy, and a running serve's comes at its idle stop. A person's removal forgets theirs
    # (people_store.py:_remove). A front with no data directory (a test's) keeps them in memory alone. A write
    # that fails leaves the file behind the book (_dues_dirty) until the next _set_due or the lifetime loop's next
    # turn writes it again (_flush_dues), so a restart after the disk recovered reads no time the front forgot.
    _dues_mu = forksafe.fresh(threading.Lock())
    _dues = None                        # loaded at the first use (_due_book)
    _dues_policy = None
    _dues_dirty = False                 # the last write of UPKEEP_FILE failed (_write_dues)

    def _dues_path(self):
        data_dir = getattr(self.srv, "data_dir", None)
        return None if data_dir is None else os.path.join(data_dir, _people().UPKEEP_FILE)

    def _due_book(self):
        """The due times, read from UPKEEP_FILE at the first use. The caller holds _dues_mu."""
        if self._dues is None:
            self._dues = {}
            try:
                # with no file, nothing was reckoned by another policy, so a time kept before the lifetime loop's
                # first _forget_dues stands
                self._dues_policy = personal_upkeep.policy_of(self.srv.personal_settings())
            except Exception:           # noqa: BLE001 - no policy to compare yet: the next _forget_dues sets it
                self._dues_policy = None
            try:
                with open(self._dues_path()) as f:
                    doc = json.load(f)
                self._dues_policy = doc.get("policy")
                for key, due in (doc.get("due") or {}).items():
                    if due == "none":
                        self._dues[key] = math.inf
                    elif isinstance(due, (int, float)) and not isinstance(due, bool) and math.isfinite(due):
                        self._dues[key] = float(due)
            except (OSError, TypeError, ValueError, AttributeError):
                pass                    # none yet, or unreadable: every stopped person gets one upkeep
        return self._dues

    def _due(self, key):
        """Person ``key``'s next upkeep's due time, math.inf for none, or None when this front does not know it."""
        with self._dues_mu:
            return self._due_book().get(key)

    def _set_due(self, key, due, policy=None):
        """Keep person ``key``'s next upkeep's due time (None: unknown), in memory and in UPKEEP_FILE, unless it
        was reckoned by ``policy`` and the book's is another by now (_forget_dues ran since the ask). A file
        that cannot be written keeps its older time, which a restart before the next write that goes reads back. So
        while the last write failed (_dues_dirty) a time the book has already is written again, as the lifetime loop
        writes at each turn (_flush_dues), and the file catches up once the disk does."""
        with self._dues_mu:
            book = self._due_book()
            if (policy is not None and policy != self._dues_policy) or (book.get(key) == due and not self._dues_dirty):
                return
            if due is None:
                book.pop(key, None)
            else:
                book[key] = due
            self._write_dues()

    def _flush_dues(self):
        """Write the due times again when the last write failed (_dues_dirty): at each turn of the lifetime loop, so a
        time the front changed only in memory reaches the file before a restart would read the old one."""
        with self._dues_mu:
            if self._dues_dirty:
                self._write_dues()

    def _forget_dues(self):
        """Forget every due time once the upkeep's part of the people's retention.personal (its results_hours) is
        no longer the one they were reckoned by: asked at each turn of the lifetime loop and after a change of the
        settings (policy_changed), but not for a change of ttl_hours or max_mib alone."""
        policy = personal_upkeep.policy_of(self.srv.personal_settings())
        with self._dues_mu:
            book = self._due_book()
            if self._dues_policy != policy:
                book.clear()
                self._dues_policy = policy
                self._write_dues()

    def _write_dues(self):
        """Write the due times to UPKEEP_FILE, and mark whether the file now holds them (_dues_dirty). The caller
        holds _dues_mu."""
        from rsi_core.io import atomic_write_json
        path = self._dues_path()
        if path is None:
            return
        doc = {"policy": self._dues_policy,
               "due": {key: ("none" if due == math.inf else due) for key, due in sorted(self._dues.items())}}
        try:
            atomic_write_json(path, doc, mode=0o600)
        except OSError as exc:
            # said once until a write goes again, as the lifetime loop tries at each turn, and without raising, so a
            # full disk never fails the stop or the request that kept the time
            if not self._dues_dirty:
                _people()._say(f"[people] the upkeep due times were not written: {exc}")
            self._dues_dirty = True
        else:
            self._dues_dirty = False

    def _start_soon(self, entry):
        """A page shell's start of its person's serve, which admission puts on the front's pool before the shell is
        answered (admit's ``soon``), so it may begin before that answer goes. Its refusal is not lost, because the
        page's next workspace request admits again and gives it."""
        try:
            self.admit(entry.key)
        except Exception:
            pass
        finally:
            with entry.mu:
                entry.starting = False

    def _unqueue(self, key):
        """Take ``key`` out of the prepare queue, unless their prepare is the one under way (_prepare_one), whose
        start admit() refuses or whose serve the caller stops."""
        queue = getattr(self, "_prepare_queue", None)   # absent on a front a test assembles by hand
        with self._mu:
            if queue and key in queue[1:]:
                queue.remove(key)

    def _await_load(self, entry, shell, handler, agent=False):
        """Let ``key``'s serve start, or their page load, through admission before it begins, so neither can push
        the people's memory past their cap, where the kernel would kill a person's process. -> this request's
        turn on it (_LoadTurn), None when there is nothing to reserve (a running serve's request that is no page
        load, a workspace admit() refuses or removes, or the cgroups are off), or _ANSWERED when this answered the
        request: a browser's page load that finds no room in LOAD_PAGE_WAIT_S gets the waiting page, and keeps its
        place for as long as that page asks again. Any other request waits as an action waits, and is refused
        box_full after the admission's wait, or own_work_full when its person's own work held their cap. A person's
        requests share one start or page load (Backend.load), which the front's loop drops once nobody has asked for
        it in LOAD_STALE_S. While it waits, and after it returns until unpin(), its person counts
        as having an action waiting (Backend.waiting), so the relief does not stop their serve between this look and
        admit()'s."""
        p = _people()
        key = entry.key
        browser = shell and "text/html" in (handler.headers.get("Accept") or "")
        with entry.mu:
            entry.waiting += 1
            entry.load_waiters += 1
            running = entry.control is not None and entry.proc is not None and entry.proc.is_alive()
        try:
            if running and not shell:
                return None                         # the common case: nothing to reserve, and admit() checks the rest
            ttl_s = self.srv.personal_settings()["ttl_hours"] * 3600
            with entry.mu:
                if entry.deleted or entry.held or entry.failure \
                        or p._expired(entry, ttl_s, p.time.time(), self.clock_floor) \
                        or (entry.last is None and self._removed_why(key) is not None):
                    return None                     # admit() refuses or removes it; a new person's start waits here
                running = entry.control is not None and entry.proc is not None and entry.proc.is_alive()
                if running and not shell:
                    return None
                action = entry.load
                if action is not None and action.granted and not self.admission.counts(action):
                    # its room no longer counts (HOLD_MAX_S, or its hold has ended): reloads that kept overlapping
                    # shared it with no reservation, so this request takes a turn of its own
                    entry.load = action = None
                if action is not None and not running and action.label != "start":
                    # a page load's, whose serve stopped since (an idle stop): a start waits its turn in its place, as
                    # a page load cannot start a serve
                    self.admission.drop(action)
                    entry.load = action = None
                if action is not None and action.agent and not agent:
                    self.admission.promote(action)  # the person waits on their agent's start too: theirs from now
                if action is None:
                    # an agent's request (``agent``) starts its person's serve as an agent's action does
                    action = self.admission.enter(key, None, entry.cgroup if running else None, warm=running,
                                                  reserve=admission.PAGE if running else admission.START,
                                                  label="page" if running else "start", brief=running, agent=agent)
                    if action is None:
                        return None
                    entry.load = action
                entry.load_seen = p.time.monotonic()
            try:
                granted = self.admission.wait(action, p.time.monotonic() + (p.LOAD_PAGE_WAIT_S if browser
                                                                            else self.admission.wait_s),
                                              drain_refuses=not browser)
            except admission.Refused:
                # the wait took it out of the queue (a release's drain, the front's stop): no later request waits on
                # it, or it would wait for good
                with entry.mu:
                    if entry.load is action:
                        entry.load = None
                raise
            if granted:
                with entry.mu:
                    turn = p._LoadTurn(action)
                    entry.load_turns.add(turn)
                return turn
            if browser:
                self.admission.tally.show()
                p.send_waiting(handler, self.admission.place(action))
            elif action.blocker == "own":
                # its person's own work held their whole cap, which says nothing of how full the box is
                raise admission.Refused("own_work_full", admission.OWN_FULL)
            else:
                # refused as an action that finds no room is; the start keeps its place for whoever asks again, and
                # the loop drops it once nobody does
                self.admission.tally.refuse(action.tally_kind)
                raise admission.Refused("box_full", admission.BOX_FULL)
        except BaseException:
            self.unpin(entry)                       # the proxy unpins after admit() on every other path
            raise
        self.unpin(entry)
        return p._ANSWERED

    def unpin(self, entry):
        """The end of _await_load's hold on ``entry``'s person: their request is admit()'s now, or was answered."""
        with entry.mu:
            entry.waiting -= 1
            entry.load_waiters -= 1

    def _page_loaded(self, entry, turn):
        """Under entry.mu, after admit(): a request that _await_load let through on ``turn`` is done beginning. On a
        running serve its end holds its page load's room LOAD_HOLD_S from now, with what its person grows by
        (Admission.loaded), whichever of the load's requests it is and in whatever order they end. Only the latest
        to come marked the load loaded, so when it ended first, an older one's later end held
        no room."""
        if entry.load is turn.action and entry.proc is not None:
            self.admission.loaded(turn.action, entry.cgroup)
        self._turn_ended(entry, turn)

    def _turn_ended(self, entry, turn):
        """Under entry.mu: a request let through on ``turn`` is no longer beginning, whether it ended or failed. Once
        none of its load's requests is, and one of them ended (Admission.loaded), the load is done, and its person's
        next request takes a turn of its own, but for a page load while this one's room still counts, which takes its
        place (Admission._page_again). When the latest failed after an older one ended, the load stayed with no
        request to end it, so its room no longer counted while every reload shared it. A load none of
        whose requests ended keeps its place for whoever asks again, until the loop drops it (_drop_stale_loads)."""
        entry.load_turns.discard(turn)
        if entry.load is turn.action and turn.action.replied \
                and not any(other.action is turn.action for other in entry.load_turns):
            entry.load = None

    def _started(self, entry):
        """Under entry.mu: the person's start, which was let through, has started their serve, so its room counts
        LOAD_HOLD_S more with the new serve's cgroup and what it grows by (Admission.loaded), and their next start or
        page load takes a turn of its own."""
        action, entry.load = entry.load, None
        if action is not None:
            self.admission.loaded(action, entry.cgroup, started=True)

    def _drop_stale_loads(self):
        """Drop each start or page load that nobody has asked for in LOAD_STALE_S, as when a browser left the
        waiting page, so it holds no place and no room."""
        p = _people()
        now = p.time.monotonic()
        with self._mu:
            entries = list(self._backends.values())
        for entry in entries:
            action = entry.load
            if action is None or entry.load_waiters or entry.starting or now - entry.load_seen <= p.LOAD_STALE_S:
                continue                            # asked for lately, waited on, or its start is queued
            if not entry.mu.acquire(blocking=False):
                continue                            # a request holds it: next second
            try:
                if entry.load is action and not entry.load_waiters:
                    entry.load = None
                    self.admission.drop(action)
            finally:
                entry.mu.release()

    def _stop_backend(self, entry, wait_s=10):
        """Stop a person's serve: SIGTERM, then its whole process tree killed once ``wait_s`` passed. An owner's
        hold and a returning person's start wait longer while an upkeep may be under way (_upkeep_stop_wait_s).
        The caller holds entry.mu."""
        p = _people()
        for connection in list(entry.connections):
            with contextlib.suppress(OSError):
                connection.shutdown(socket.SHUT_RDWR)
        entry.connections.clear()
        entry.reads_waiting.clear()
        entry.polls.clear()
        proc = entry.proc
        if proc is not None:
            if proc.is_alive():
                proc.terminate()
                proc.join(wait_s)
            if proc.is_alive():
                from .worker_pool import _kill_process_tree
                # the folders a person's serve holds open are its own, wherever they lie, and never the front's compile
                # scratch, so its kill claims none of them
                _killed, problems = _kill_process_tree(proc, claim_scratch=False)
                if proc.is_alive() or problems:
                    raise p.Unavailable("personal_processes_alive", "the person's process tree has not stopped")
            proc.close()
            entry.proc = None
            # its pass ended with it, and the next serve was never asked
            entry.upkeep_open, entry.upkeep_gave_up = False, float("-inf")
        if entry.listener is not None:
            entry.listener.close()
            entry.listener = None
        if entry.cgroup is not None:
            entry.capped = self.cgroups.release(entry.cgroup) or entry.capped
            entry.cgroup = None
        if entry.control is not None:
            entry.control.close()
            entry.control = None
        # This unconfined supervisor can finish a failed native guard's proven
        # descendants before taking the home exclusively for removal or reuse.
        from .worker_pool import _sweep_ptx_groups
        _killed, problems = _sweep_ptx_groups(p._own_work(entry.workdir), capped=True)
        if problems:
            # Missing or recycled markers cannot override the actual lifetime gate.
            # A live private owner, including a lost guard's anchor, still holds it.
            with p._home_exclusive(entry.home):
                pass

    def _tell_level(self):
        """Read how busy the box is (box_level.py: the people's memory against their shared cap and their CPU
        pressure; the front's queue joins them when it has one), and whether the people's memory is pressed, as
        the shared-cap relief reads it (over their mark, or an action waits short of memory), and tell each running
        serve whose last word differs. A serve reads its compiles' limits from the level, and gives up its idle
        warm workers sooner only while memory is pressed. A note that did not go is sent again the next second,
        because ``level_sent`` and ``pressed_sent`` move only when it went whole."""
        p = _people()
        was = self.level.level
        level = self.level.read(box_level.decide(self.cgroups.memory_share(), self.cgroups.cpu_pressure(),
                                                 *self.admission.queue()))
        if level != was:
            print(f"[people] the box is {level} (it was {was})", file=sys.stderr, flush=True)
        # it ends only once it has been gone box_level.FALL_AFTER_S, as the level falls, so memory that hovers at
        # the mark (the shed pushes it under, and it climbs back) does not send a note and a sweep each second
        if self.cgroups.over_mark() or self.admission.short():
            self._pressed_at = p.time.monotonic()
        is_pressed = p.pressed(self)
        # a release's drain of this front, which a person's own serve cannot see: it is told when the drain began,
        # and drains too (drain.front_note), and asked once a second what it holds while the drain lasts
        since = drain.since(self.srv.workdir)
        is_draining = since is not None
        began = None if since is None else p.time.time() - since
        self.admission.set_draining(is_draining)
        if is_draining and "drain-held" not in self._jobs:
            self._jobs["drain-held"] = self._pool.submit(self._ask_held)
        elif not is_draining:
            with self._mu:
                for entry in self._backends.values():
                    entry.drain_held = None
        with self._mu:
            entries = [e for e in self._backends.values()
                       if (e.level_sent != level or e.pressed_sent != is_pressed or _starting_untold(e, self.bake)
                           or e.draining_sent != is_draining)
                       and e.control is not None]
        # the bake each new store that waits for it takes, its pack copied into the home before any of the locks below
        # (a copy is a few MB, and this loop waits on no one); None while a begin() came since the check above, and
        # the next second's note names its bake. Each copy is sent only to the serve it was
        # made for, and only while its bake still stands, so a serve that replaced it, or one started after a
        # begin(), is told the bake of its own start.
        from .starting_bake import HOME_NOTE_PACK
        offers = {}
        for e in entries:
            if _starting_untold(e, self.bake):
                held = self._note_offers.get(e.key)
                if held is None or held[0] is not e.control or held[1] is None or not self.bake.still(held[1]) \
                        or not os.path.isfile(held[1].get("pack") or ""):
                    held = self._note_offers[e.key] = (e.control, self.bake.offer(e.home, HOME_NOTE_PACK))
                offers[e.key] = held
        for entry in entries:
            went = broken = channel = None
            # This loop runs everyone's expiry, so it waits on no serve: one whose locks a request, a stop or
            # a question holds is told the next second. entry.mu first, as everywhere, because a stop closes
            # the pipe under it.
            with self._notes_mu:
                if not entry.mu.acquire(blocking=False):
                    continue
                try:
                    if not entry.control_mu.acquire(blocking=False):
                        continue
                    try:
                        channel = entry.control         # the serve's pipe these notes go down
                        if entry.level_sent != level:
                            went, broken = self._send_note(entry, ("level", level))
                            if went:
                                entry.level_sent = level
                        if went is not False and entry.pressed_sent != is_pressed:
                            went, broken = self._send_note(entry, ("pressed", is_pressed))
                            if went:
                                entry.pressed_sent = is_pressed
                        control, offer = offers.get(entry.key, (None, None))
                        if went is not False and entry.starting_owed and offer is not None and \
                                control is entry.control and self.bake.still(offer):
                            went, broken = self._send_note(entry, ("starting", offer))
                            if went:
                                if offer.get("partial") is True:
                                    entry.starting_ahead = offer["key"]     # the whole set's note is still owed
                                else:
                                    # the whole set of the bake that stands now: one whose settings or arch changed
                                    # since its serve took a start kernel keeps that kernel as it was, as a person
                                    # who signed up before the change keeps all of theirs
                                    entry.starting_owed = False
                                self._note_offers.pop(entry.key, None)
                        if went is not False and entry.draining_sent != is_draining:
                            went, broken = self._send_note(entry, ("draining", began))
                            if went:
                                entry.draining_sent = is_draining
                    finally:
                        entry.control_mu.release()
                finally:
                    entry.mu.release()
            if not went and broken is not None and ("cut", entry.key) not in self._jobs:
                # Half a note went, so that serve's stream is spoiled and it is stopped: by a job of the pool,
                # as every stop of this loop is, since a stop waits for the serve to end, and under entry.mu
                # then entry.control_mu, the order of every place that may cut a serve off. Only that serve: one
                # that a stop and a start replaced before the job ran has a pipe of its own.
                def cut(entry=entry, broken=broken, channel=channel):
                    with entry.mu, entry.control_mu:
                        if entry.control is channel:
                            self._cut_off(entry, broken)
                self._jobs[("cut", entry.key)] = self._pool.submit(cut)

    def _shed_warm(self):
        """While the people hold more than SHED_MARK of their shared cap, ask one serve a
        second to give up its least recently used idle warm worker: the least recently active person's first,
        among those with no open request and not asked in the last SHED_AGAIN_S. A worker is the warm memory a
        person loses least by (its next op forks another from the zygote; design section 3), so this comes
        before any serve is stopped (_relieve_shared_cap), and a worker still doing work for its person after
        its reply is never taken (worker_pool._owes_background_work). The serve answers at once with how many
        idle workers it has and retires one in a thread of its own; one that has none sends the ask to the
        next person."""
        p = _people()
        shed_mark = p.SHED_MARK
        share = self.cgroups.memory_share()
        # while the relief stops a serve it has the person it picked, whom this job must not hold
        if "shed-warm" in self._jobs or "shared-cap" in self._jobs or "check-idle" in self._jobs or share is None \
                or (share <= shed_mark and not self.admission.short()):     # a waiting build needs room too
            return
        now = p.time.monotonic()
        with self._mu:
            entries = list(self._backends.values())
        # each entry's fields are read once, because a removal clears them without self._mu
        # least recently acted first: a page's own polls are no activity here either
        shed_again = p.SHED_AGAIN_S
        shed_answer = p.SHED_ANSWER_S
        candidates = sorted(((e.acted, e) for e in entries
                             if e.proc is not None and not (p._busy_requests(e) - e.reads_waiting) and e.last is not None
                             and e.shed_at + shed_again <= now), key=lambda pair: pair[0])

        def work():
            for _last, entry in candidates:
                if not entry.mu.acquire(blocking=False):
                    continue                    # a request or another job holds it
                try:
                    if entry.proc is None or p._busy_requests(entry) - entry.reads_waiting:
                        continue
                    entry.shed_at = p.time.monotonic()
                    idle = self._ask(entry, ("shed", 1), shed_answer)
                finally:
                    entry.mu.release()
                if isinstance(idle, int) and idle > 0:
                    print(f"[people] {entry.key}'s serve is asked for an idle warm worker ({idle} may go): the people "
                          f"are above {shed_mark:.0%} of their shared memory cap", file=sys.stderr, flush=True)
                    return
                if self.cgroups.over_mark() or self.admission.short():
                    # the relief's turn, which waits for this job, so it waits one answer at most; above the mark
                    # one serve a tick is still asked, for when the relief has nobody to stop
                    return
        if candidates:
            self._jobs["shed-warm"] = self._pool.submit(work)

    def _take_back_room(self):
        """The loop's steps that make room for the people's actions, each in its own try, so none can stop everyone's
        expiry, and only one of whose pool jobs runs at a time. The idle check goes first: below the mark it lets
        admission count idle serves as free, so a waiting action goes now and the relief then stops those serves,
        and the relief, which takes the job slot every second while the ledger is short, would otherwise keep it
        from ever asking (one run's idle credit stayed at 0 GiB with about 30 idle serves alive). Above the
        mark it asks nothing, and the relief comes first. They take turns: the idle check goes first unless the last
        job was its own, so neither it nor the relief and the shed hold the slot for good (60 slow
        serves kept the idle check asking and nobody was stopped)."""
        steps = [("the idle check", self._check_idle), ("the shared-cap relief", self._relieve_shared_cap),
                 ("the warm shed", self._shed_warm)]
        before = set(self._jobs)
        for what, step in (steps if self._idle_first else steps[1:] + steps[:1]):
            try:
                step()
            except Exception as exc:                # noqa: BLE001 - it must never stop everyone's expiry
                print(f"[people] {what} failed: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        made = set(self._jobs) - before
        if "check-idle" in made:
            self._idle_first = False
        elif made & {"shared-cap", "shed-warm"}:
            self._idle_first = True

    def _relieve_shared_cap(self):
        """While the people together are above their shared cap's mark (person_cgroups.py:PersonCgroups.over_mark),
        stop one idle person's serve a second, the least recently used, through the idle stop's own steps. Each
        person's warm workers fit their own cap, but at the shared cap the kernel kills whichever person holds the
        largest task, busy or not, with their whole serve. An idle person here has no open request, no run or
        phase-B build still working and no reply uncollected (the serve's "running" reply), and did nothing for their
        idle time (_stoppable_since), and their next request starts the serve again, as after any idle stop."""
        p = _people()
        # while a shed job asks a serve it holds that person, whom this job would then skip; the
        # job asks no further serve once the people are over the mark, so this waits one answer at most
        if "shared-cap" in self._jobs or "shed-warm" in self._jobs or "check-idle" in self._jobs \
                or not (self.cgroups.over_mark() or self.admission.short()):  # or a build waits for room
            return
        if self._relief_found_none:
            # its last job stopped nobody, say for a candidate whose lock a long action held: the shed's turn now,
            # which would otherwise never come while such a candidate stays
            self._relief_found_none = False
            return
        now = p.time.time()
        with self._mu:
            entries = list(self._backends.values())
        candidates = [(last, e) for e in entries if (last := p._stoppable_since(e, now)) is not None]
        idle = [e for _last, e in sorted(candidates, key=lambda pair: pair[0])]

        def work():
            from .person_cgroups import SHARED_MARK
            # set until a serve is stopped, so a job that raises on a candidate, say one whose processes will not
            # die or whose clock cannot be written, gives the shed its turn too
            self._relief_found_none = True
            for entry in idle:
                # A level note holds the lock only for a moment and says nothing of the person, so the relief
                # waits that note out rather than skip the least recently used person and stop a newer one.
                with self._notes_mu:
                    held = entry.mu.acquire(blocking=False)
                if not held:
                    continue                    # a request or another job holds it: not idle
                try:
                    if p._stoppable_since(entry, p.time.time()) is None:
                        continue
                    if self._running(entry):
                        entry.busy = p.time.time()
                        continue
                    self._final_usage(entry)
                    if entry.group is not None and entry.usage is not None:
                        p._keep_clock(entry, entry.last, entry.kernel)
                    print(f"[people] {entry.key}'s idle serve stopped: the people are above "
                          f"{SHARED_MARK:.0%} of their shared memory cap", file=sys.stderr, flush=True)
                    self._stop_backend(entry)
                    self._relief_found_none = False
                    return
                finally:
                    entry.mu.release()
        if idle:
            self._jobs["shared-cap"] = self._pool.submit(work)

    def _idle_held(self):
        """What each idle person holds now, by person, which admission counts as free, but for the person who acts,
        because the front takes it back as soon as an action needs it (admission.py, design section 3): the
        anonymous memory of each person
        whose serve the relief may stop at once (_stoppable_since) and answered, within IDLE_CHECK_S and since it
        last started, that it runs nothing (_check_idle), so the relief would really stop it. Read when asked, so a
        person who comes back stops counting at once (their clock moved, and IDLE_CHECK_S is no more than
        RESTING_S). It takes no lock: the ledger calls it under its own, and each entry's fields are read
        once."""
        p = _people()
        now, at = p.time.time(), p.time.monotonic()
        idle_check_s = p.IDLE_CHECK_S
        held = {}
        for e in list(self._backends.values()):
            (checked_proc, checked_at), proc, cgroup = e.idle_checked, e.proc, e.cgroup
            if cgroup is not None and proc is not None and checked_proc is proc \
                    and checked_at + idle_check_s > at and p._stoppable_since(e, now) is not None:
                held[e.key] = self.cgroups.anon(cgroup) or 0
        return held

    def _check_idle(self):
        """While the people hold more than the busy mark of their shared cap, or a person's action waits for room
        that idle memory would give (Admission.idle_would_help: the ledger counts what the running actions may still
        add on top of the memory in use, so it reaches the mark well before the memory does; one run sat at
        72% of the cap with the ledger at the mark and every action waiting; where idle memory would let nothing
        through, the relief's turn is worth more), ask each serve that is idle by its clocks, and whose
        last answer lapses within IDLE_CHECK_LEAD_S, whether it still runs anything, the relief's own question
        (_running), in one pool job at a time: an answer of nothing lets admission count that person's memory as
        free (_idle_held), and any run or uncollected phase B keeps the serve's clock busy as the relief does.
        It runs only while neither the relief nor the shed has a job, and they wait for its: each passes over a person
        whose lock another holds, which would stop or shed them out of their turn. So it asks IDLE_CHECK_EACH serves
        at most, and none above the mark, where the relief stops idle serves itself. It tells admission whether it
        still has an answer to get (idle_asking) or has nothing left to ask (idle_answered), as agents wait behind a
        person's action for the room it may give until then, for admission.IDLE_HOLD_S at most."""
        from .person_cgroups import SHARED_MARK          # over_mark() is this share above it, read once here
        p = _people()
        if "check-idle" in self._jobs:
            return                              # it still asks, as admission knows (idle_asking)
        at = p.time.monotonic()                   # before it looks: an action that comes meanwhile is not answered for
        share = self.cgroups.memory_share()
        if share is None or share > SHARED_MARK or (share <= p.BUSY_MARK and not self.admission.idle_would_help()):
            self.admission.idle_answered(at)    # it asks nothing now: above the mark the relief stops the serves
            return
        now = p.time.time()
        lapse = p.time.monotonic() + p.IDLE_CHECK_LEAD_S - p.IDLE_CHECK_S
        with self._mu:
            entries = list(self._backends.values())
        due = [e for e in entries if p._stoppable_since(e, now) is not None
               and e.idle_checked[1] <= lapse][:p.IDLE_CHECK_EACH]
        if not due:
            self.admission.idle_answered(at)    # every idle serve's answer stands through the next round
            return
        self.admission.idle_asking()            # an answer is due: agents wait until it comes
        if "shared-cap" in self._jobs or "shed-warm" in self._jobs:
            return                              # its turn at the slot comes once that job ends

        def work():
            for entry in due:
                if self.cgroups.over_mark():
                    return                      # the relief stops idle serves now: its turn
                if not entry.mu.acquire(blocking=False):
                    continue                    # a request or another job holds it: not idle
                try:
                    proc = entry.proc
                    if p._stoppable_since(entry, p.time.time()) is None:
                        continue
                    if self._running(entry):
                        entry.busy = p.time.time()
                    else:
                        entry.idle_checked = (proc, p.time.monotonic())
                finally:
                    entry.mu.release()
        self._jobs["check-idle"] = self._pool.submit(work)

    def _stop_heavy(self):
        """While the people hold more than STOP_HEAVY_MARK of their shared cap, kill the youngest heavy compiler, at
        most one each STOP_HEAVY_AGAIN_S (design section 5, step 3). At the cap the kernel kills whoever holds the
        largest task with their whole serve, which is the person mid-build; this stops only that build's compiler.

        A heavy compiler is a compiler process (person_cgroups.COMPILERS) in a person's cgroup holding more than
        STOP_HEAVY_RSS, so no light compile is ever picked, and the youngest has the least work to lose. Its build
        reads a compiler killed so as stopped for room, waits for room and starts again once (box_level.py,
        recompile.build). The serve itself is never stopped here, and nor is its pid, whatever it calls itself.
        It runs on this loop's own thread: it reads /proc for the people's processes and takes no lock but
        self._mu, so it costs milliseconds and never waits behind the pool's jobs."""
        p = _people()
        heavy_mark = p.STOP_HEAVY_MARK
        heavy_rss = p.STOP_HEAVY_RSS
        share = self.cgroups.memory_share()
        if share is None or share <= heavy_mark or p.time.monotonic() < self._heavy_stopped_at + p.STOP_HEAVY_AGAIN_S:
            return
        with self._mu:
            people = {e.cgroup: e for e in self._backends.values() if e.cgroup is not None and e.proc is not None}
        for started, resident, name, cgroup, pid in self.cgroups.heavy_compilers(list(people), heavy_rss):
            entry = people[cgroup]
            if pid == getattr(entry.proc, "pid", None):
                continue
            if not self.cgroups.stop_compiler(cgroup, pid, started, heavy_rss):
                continue                            # it ended, shrank, or is no longer that compiler there
            self._heavy_stopped_at = p.time.monotonic()
            print(f"[people] {entry.key}'s heavy compile ({name}, {resident / (1 << 30):.1f} GiB resident) was "
                  f"stopped: the people are above {heavy_mark:.0%} of their shared memory cap",
                  file=sys.stderr, flush=True)
            return

    def _end_lingering(self):
        """End the reservation of each action whose reply has gone once its person's serve no longer works on it
        (admission.lingering): a phased build's phase B goes on after the reply (_parked), and so does a run its
        serve answered pending (_working). The serve says how many runs it works on, not which, so all but that
        many of the person's runs answered pending end theirs, and the largest stay. A run waiting for a place in
        the GPU line for all people is no work (run_pending.Registry.working), so its room ends however many of
        its siblings run. One job per person, so each serve is asked at most once a second, and a person whose
        lock a request or another job holds is asked next time."""
        people = {}
        for action in self.admission.lingering():
            people.setdefault(action.person, []).append(action)
        for person, actions in people.items():
            job = ("linger", person)
            if job in self._jobs:
                continue
            with self._mu:
                entry = self._backends.get(person)

            def check(actions=actions, entry=entry):
                if entry is None:
                    for action in actions:
                        self.admission.end(action)
                    return
                if not entry.mu.acquire(blocking=False):
                    return
                try:
                    runs = sorted((a for a in actions if a.pending), key=lambda a: a.reserve)
                    working = self._working(entry) if runs else 0
                    kept = {id(a) for a in runs[max(0, len(runs) - working):]} if working else set()
                    # a build, until no phased build is left to collect
                    parked = any(a.teaches for a in actions) and self._parked(entry)
                    for action in actions:
                        if not (id(action) in kept or (action.teaches and parked)):
                            self.admission.end(action)
                finally:
                    entry.mu.release()
            self._jobs[job] = self._pool.submit(check)

    def _shut_dead_listeners(self):
        """Shut down the front's copy of the socket of each serve that has died, say in an OOM kill
        of its cgroup. A request relayed into that socket's backlog would otherwise wait for
        HOP_TIMEOUT_S, since nobody accepts it; shut down, the socket resets it, so it gets the
        ordinary refusal within a second. The next admission stops and restarts the serve as before.
        The serve's handle is probed only under entry.mu, and an entry another thread holds is left
        to that thread, whose own stop closes the socket."""
        with self._mu:
            entries = list(self._backends.values())
        for entry in entries:
            with self._notes_mu:                # a moment the shared-cap relief waits out
                if entry.listener is None or not entry.mu.acquire(blocking=False):
                    continue
                try:
                    if entry.listener is not None and entry.proc is not None and not entry.proc.is_alive():
                        with contextlib.suppress(OSError):
                            entry.listener.shutdown(socket.SHUT_RDWR)
                finally:
                    entry.mu.release()

    def _running(self, entry):
        """What a stop of the serve would lose: its runs still going, each finished run's reply until it is
        collected or UNCOLLECTED_KEEP_S passed, and its phased builds whose page has not collected them."""
        running = self._ask(entry, "running", 10)
        if _is_int(running):
            return running
        return int(self._upkeep_runs_on(entry))

    def _upkeep_runs_on(self, entry):
        """Whether a serve whose channel closed while its upkeep ask was open (an ask that got no answer: the upkeep
        ask, or any after a "running" answer) may still be in its pass: it has no channel left, and ends its pass
        before it exits, so a stop or restart now could cut the pass partway (_upkeep_left_s). The drain asks
        without entry.mu, so a handle a stop has just closed counts as a serve that has ended."""
        proc = entry.proc
        if proc is None or self._upkeep_left_s(entry) <= 0:
            return False
        try:
            # the serve's handle, a zygote.ForkedWorker, says a closed one has ended; this catch keeps any other
            # handle's refusal (a multiprocessing.Process raises ValueError) from failing the drain
            return proc.is_alive()
        except (ValueError, OSError):       # closed by a stop under way (_stop_backend)
            return False

    def _upkeep_left_s(self, entry):
        """How long a pass of the serve's whose channel closed while its upkeep ask was open (_ask) may still run,
        and the serve then exit, which its own stop waits for (personal_backend.py:stopper, _UPKEEP_STOP_S, shorter
        than UPKEEP_WAIT_S): a stop sooner would cut the pass partway. 0 or less for none."""
        p = _people()
        return entry.upkeep_gave_up + p.UPKEEP_WAIT_S - p.time.monotonic()

    def _upkeep_stop_wait_s(self, entry):
        """How long an owner's hold, or a returning person's start, waits for the serve to exit after its SIGTERM
        before it kills the serve's processes (_stop_backend's ``wait_s``): UPKEEP_WAIT_S while an upkeep ask is open
        (Backend.upkeep_open: it answered "running" or not at all), so a pass that may be under way ends first, as
        the serve's own stop waits for it (personal_backend.py:stopper), and otherwise main's 10 s. It reads no
        settings, so a switch of the upkeep cuts no pass, and an unreadable policy never stops a hold."""
        return _people().UPKEEP_WAIT_S if entry.upkeep_open else 10

    def _working(self, entry):
        """How many runs the serve still works on after their requests answered pending."""
        working = self._ask(entry, "working", 10)
        return working if _is_int(working) else 0

    def _parked(self, entry):
        """How many phased builds the serve has whose page has not collected them (worker_pool.parked_builds)."""
        parked = self._ask(entry, "parked", 10)
        return parked if _is_int(parked) else 0

    def _note_usage(self, entry):
        """Tell the serve to measure its usage (:meth:`_send_note`), and cut it off when only part
        of the note went. The caller holds entry.mu."""
        with entry.control_mu:
            broken = self._send_note(entry, "usage")[1]
            if broken is not None:
                self._cut_off(entry, broken)

    def _send_note(self, entry, note):
        """Send ``note``, which needs no answer (the usage note, or likely.py's pool directive),
        without waiting: dropped when the serve's pipe is full. -> ``(went, broken)``: whether it
        went whole, and the WireBlocked of a note only part of which went, which leaves the stream
        mid-message, so the caller cuts that serve off (:meth:`_cut_off`). The caller holds
        entry.control_mu."""
        from .zygote import WireBlocked
        if entry.control is None:
            return False, None
        try:
            _people().send_pickled(entry.control, note, timeout=0)
            return True, None
        except WireBlocked as exc:
            return False, (exc if exc.started else None)
        except OSError:
            return False, None

    def _cut_off(self, entry, why):
        """Close a person's control channel after a message that could not go or come whole in
        time, and stop that serve, by name. The caller holds entry.control_mu."""
        print(f"[people] {entry.key}'s serve was cut off: {why}", file=sys.stderr, flush=True)
        if entry.control is not None:
            entry.control.close()
            entry.control = None
        try:
            self._stop_backend(entry)
        except _people().Unavailable as exc:
            print(f"[people] {entry.key}'s serve did not stop: {exc}", file=sys.stderr, flush=True)

    def _ask_sparing(self, entry, command, take):
        """Ask the serve what the front can do without, and give ``take`` the answer. One that does not come within
        SPARING_WAIT_S costs the serve nothing, unlike :meth:`_ask`'s: its channel stays, and the next ask of either
        kind reads that answer first, as the serve answers in order, and gives it to the same ``take``. While one is
        still to come, nothing more is asked. An answer once begun comes whole within ASK_FRAME_S, as in _ask's
        abortable asks, or the serve is cut off. The caller holds entry.mu."""
        from .zygote import WireBlocked, WireRefused
        with entry.control_mu:
            if entry.control is None:
                return
            wait_s = 0
            try:
                if not entry.owes():
                    _people().send_pickled(entry.control, command, timeout=0)
                    entry.owed, wait_s = (entry.control, take), SPARING_WAIT_S
                if entry.control.poll(wait_s):
                    entry.take_owed(_people().ASK_FRAME_S)
            except WireBlocked as exc:
                if exc.started:                 # else the pipe is full, and it is asked next time
                    self._cut_off(entry, exc)
            except WireRefused as exc:
                self._cut_off(entry, exc)
            except (EOFError, OSError):
                entry.close_control()

    def _ask(self, entry, command, wait_s, abort=None):
        """The serve's answer to one control command, or None when none comes in time, or before ``abort`` (an
        Event: the front's stop) is set. The pipe then closes, even if a stop that follows fails, so a late reply
        never answers another command and the next admission starts a new serve. Closed while the upkeep ask is
        open (Backend.upkeep_open), it starts the clock of a pass that may run on (Backend.upkeep_gave_up)."""
        p = _people()
        with entry.control_mu:
            if entry.control is None:
                return None
            from .zygote import WireRefused, wire_recv
            ask_frame_s = p.ASK_FRAME_S
            ask_slice_s = p.ASK_ABORT_SLICE_S
            answer_by = p.time.monotonic() + wait_s
            try:
                # an abortable ask's command is small, so it goes within ASK_FRAME_S or the serve is cut off: a
                # serve whose pipe is full would otherwise hold the front's close for all of wait_s
                p.send_pickled(entry.control, command, timeout=wait_s if abort is None else min(wait_s, ask_frame_s))
                while True:
                    # An ask without ``abort`` polls once, for the whole wait: one whose poll found nothing has
                    # given up, and a reply after that would answer no command of its. An abortable one polls in
                    # slices, to see the front's stop between them, until the wait is over by the clock (had
                    # it poll again after a poll that found nothing, so a late reply was taken and the serve kept).
                    left = answer_by - p.time.monotonic()
                    if entry.control.poll(max(0.0, left if abort is None else min(left, ask_slice_s))):
                        # an abortable ask's answer is small: once begun it comes whole within ASK_FRAME_S, or a
                        # serve that sends part of one and stalls would hold the front's close
                        left = max(0.0, answer_by - p.time.monotonic())
                        if entry.owes():
                            entry.take_owed(left if abort is None else min(left, ask_frame_s))
                            continue            # an earlier ask's answer, and this one's comes after it
                        return wire_recv(entry.control, timeout=left if abort is None else min(left, ask_frame_s))
                    if abort is None or abort.is_set() or p.time.monotonic() >= answer_by:
                        break
            except WireRefused as exc:
                self._cut_off(entry, exc)
                return None
            except (EOFError, OSError):
                pass
            if entry.control is not None:
                entry.close_control()
            return None
