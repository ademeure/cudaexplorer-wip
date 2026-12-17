"""Server factory, preview configuration, standalone CLI, and check command for frontdoor."""
from __future__ import annotations

import http.client
import json
import os
import re
import secrets
import stat
import sys
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path

import door_challenge
import door_erase
import door_film
import door_invites
import door_logins
import door_people
import door_preview
import door_room
import door_seen
import door_temporary
from _frontdoor_consts import (
    CODE_MAX_S,
    COOKIE,
    DOOR_KEYS,
    DOOR_MAX_CONNECTIONS,
    DOOR_NEEDS,
    DOOR_SCHEMA,
    FORGET_CONFIRM,
    INVITE_OPENS,
    INVITE_USES_MAX,
    JOIN,
    KSCOPE_BASE,
    LINE_QUIET,
    LINE_WELCOME,
    OPEN_COMMAND,
    OWNER_SUBJECT,
    PREVIEW_MODES,
    REGISTRATIONS,
    SIGN_IN,
    STANDALONE_HINT,
    _KINDS,
    _OWNER_ACTOR,
    _PRINTABLE,
    _fd,
)
from _frontdoor_http import Hooks
from _frontdoor_pages import login_page
from _frontdoor_proxy import BodyRoom
from _frontdoor_tokens import (
    ClaimTable,
    Tokens,
    _spent_and_listed,
    audit,
    load_public_invite,
    load_signed_out,
    signin_page,
)


class _Server(ThreadingHTTPServer):
    daemon_threads = True
    request_queue_size = 256

    def __init__(self, *args, **kwargs):
        # The connections the door holds now, those closed at accept since the last log line about them, the
        # monotonic time before which no other such line is written, the timer that writes the next one, None
        # while none is due, and whether server_close has run, after which no timer starts. All guarded by
        # _connections_lock.
        self._connections_lock = threading.Lock()
        self._connections = 0
        self._closed = 0
        self._closed_quiet_until = 0.0
        self._closed_log = None
        self._closing = False
        super().__init__(*args, **kwargs)

    def process_request_thread(self, request, client_address):
        # A connection past DOOR_MAX_CONNECTIONS is closed at once, before any answer, as the gateway closes one past
        # its own cap. This runs on the connection's own thread, so it never blocks the accept loop.
        with self._connections_lock:
            admitted = self._connections < _fd().DOOR_MAX_CONNECTIONS
            if admitted:
                self._connections += 1
        if not admitted:
            self._closed_at_accept()           # before the close, so a line written at once is out before it
            self.shutdown_request(request)
            return
        try:
            super().process_request_thread(request, client_address)
        finally:
            with self._connections_lock:
                self._connections -= 1

    def _closed_at_accept(self) -> None:
        """Count a connection closed at accept, and see that a log line says so, at most one a minute, as the
        gateway's GatewayServer._closed_at_accept does: the first close after a quiet minute is written at once, the
        closes after it wait for a timer that writes them together a minute after that line, and server_close writes
        any that are still waiting."""
        line = timer = None
        with self._connections_lock:
            self._closed += 1
            if self._closed_log is not None:
                return                         # a line is due already
            wait = self._closed_quiet_until - _fd().time.monotonic()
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
        with self._connections_lock:
            self._closed_log = None
            line = self._closed_line()
        if line:
            print(line, file=sys.stderr, flush=True)

    def _closed_line(self) -> "str | None":
        """Called under _connections_lock: the log line for the closes counted since the last one, or None when there
        were none. The count starts again, and no other line may follow for a minute."""
        closed, self._closed = self._closed, 0
        if not closed:
            return None
        self._closed_quiet_until = _fd().time.monotonic() + 60.0
        return (f"front door: new connections closed at accept since the last such line: {closed} at the cap of "
                f"{_fd().DOOR_MAX_CONNECTIONS} in all (DOOR_MAX_CONNECTIONS)")

    def server_close(self) -> None:
        erasing = getattr(self.RequestHandlerClass, "erasing", None)
        temporary = getattr(self.RequestHandlerClass, "temporary", None)
        if temporary is not None:
            temporary.stop()               # its sweep belongs to this door, and asks the erase loop below
        if erasing is not None:
            erasing.stop()                 # its loop belongs to this door
        film_check = getattr(self.RequestHandlerClass, "film_check", None)
        if film_check is not None:
            film_check.stop()              # and so does the check of its film's folder
        room = getattr(self.RequestHandlerClass, "room", None)
        if room is not None:
            room.flush()                   # the last change of the line, for the next door to read back
        super().server_close()
        # The closes at accept not logged yet go to the log now, and no timer is left running. A refusing thread
        # still running (daemon threads are not waited for) finds _closing set and writes its line at once.
        with self._connections_lock:
            self._closing = True
            timer, self._closed_log = self._closed_log, None
            line = self._closed_line()
        if timer is not None:
            timer.cancel()
        if line:
            print(line, file=sys.stderr, flush=True)


def reread_signed_out(srv: ThreadingHTTPServer) -> None:
    """Adds the sessions in the SIGNED_OUT file of a door's signed_out_dir to the ones the door refuses, so a door that
    only reads the file (make_server's signed_out_read_only) also refuses a session another door signed out after this
    one started, and forgets the ones whose time has come. A file that cannot be read now keeps the sign-outs the door
    already holds."""
    door = srv.RequestHandlerClass
    if door.signed_out_dir is None:
        return
    try:
        got = load_signed_out(None, door.signed_out_dir)
    except SystemExit as exc:                  # load_signed_out refuses a start this way; a running door keeps going
        _fd().audit(f"the sign-outs were not reread: {exc}")
        return
    now = _fd().time.time()
    with door.signed_out_lock:
        for digest, forget in list(door.signed_out.items()):
            if forget < now:
                del door.signed_out[digest]
        for digest, forget in got.items():
            door.signed_out[digest] = max(forget, door.signed_out.get(digest, 0))


def make_server(host: str, port: int, tokens: Tokens, actor_key: bytes,
                hooks: "Hooks | None" = None, *, login_html: "bytes | None" = None,
                signin_html: "bytes | None" = None,
                forwarded_proto: str = "https", guest_codes: bool = False,
                bundle_token: "str | None" = None,
                people: "door_people.People | None" = None,
                forwarded_for: bool = False, owner_actor: str = OWNER_SUBJECT,
                signup_limits: "dict | None" = None, signup_free_gib: int = 0,
                max_people: int = 0, max_people_per_day: int = 0, seats: int = 0,
                seat_times: "dict | None" = None, person_invites: int = 0,
                sheds_load: bool = False, temporary_accounts: bool = False,
                registration: str = "open", film_folder: "Path | None" = None,
                film_copies: "Path | None" = None, film_named: bool = True,
                signed_out_dir: "Path | None" = None, signed_out_read_only: bool = False,
                open_command: str = OPEN_COMMAND) -> ThreadingHTTPServer:
    """``forwarded_proto`` is the scheme the browser used: https behind Modal's proxy, http on a
    self-hosted door that listens on plain HTTP. With ``guest_codes`` a sign-in code makes a guest
    session (Door._guest): its own principal at the serve, never the owner, so it cannot open the
    console or mint codes; the owner token still signs in as the owner. ``bundle_token`` is the
    serve's KernelBox bundle path secret (PUBLIC_BUNDLE); None passes no path unsigned. ``people``
    is a guest door's person registry (door_people.People): each code then names a person, and
    the door signs that person as ``guest-<id>``; without one each sign-in is a new guest. With
    ``forwarded_for`` a proxy on this box appends the client's address to X-Forwarded-For, and the
    door tags a person's network from it (door_seen.py); without it a loopback peer has none.
    ``open_command`` is what prints a new owner sign-in link where the studio was installed, which the door's
    refusals and account page name: the hosted studio's by default, a self-hosted installation's own when it passes one.
    ``owner_actor`` is the user the door signs the owner as, ``owner`` unless a serve already knows
    its owner by another name (the host's, whose bookmarks and admin entry name the gateway's user).
    ``signup_limits`` may hold the install's settings of door_logins.SIGNUP_LIMITS' names; the rest keep their defaults.
    Under ``signup_free_gib`` GiB of free disk where the registry lives the door makes no new account (0: no floor).
    ``max_people`` and ``max_people_per_day`` cap the accounts it makes, in all and within 24 hours (0: no cap).
    With a writable registry, each person may make ``person_invites`` sign-up invites of their own (0: none), and the
    door counts them beside the registry (door_invites.py).
    With a writable registry, at most ``seats`` people work at once and the rest wait in line (door_room.py; 0: no
    room); the line is kept beside the registry. ``seat_times`` may hold the install's settings of the room,
    door_room.ROOM_SETTINGS' names (the line's times and one network's share); the rest keep their defaults. The
    keyword is older than the share, and keeps its name because the self-host supervisor passes it, and a hot
    patch's applier runs that supervisor beside an older release's door (selfhost/hotupdate.py APPLIER_FILES).
    With ``sheds_load`` the door refuses new accounts and visitors' builds while the box it runs on is busy
    (door_load.py). Only a door whose /proc describes the box its work runs on sheds load: a self-host door does, and a
    Modal container's, whose /proc says nothing of that box, and a test's do not.
    A door with a writable registry keeps logins beside it (door_logins.py) and serves ``signin_html``, the page
    with a username and a password, in place of ``login_html``, the page that takes the owner token.
    A door whose hooks erase people deletes each temporary account 1 hour after its last action, or 2 hours while a
    tab of it stays open (door_temporary.py), and with ``temporary_accounts`` its public preview offers visitors one
    (Door._temporary).
    ``registration`` is who may register, one of REGISTRATIONS (install.json's), from the start whether or not a
    preview is shown; show_preview sets it again. Under "invite" the door makes no temporary account and keeps none
    (the maintainer, 2026-12-05: where accounts are by invite, a visitor with none only compiles).
    With ``film_folder`` and ``film_copies`` the door serves the Welcome's film to every reader (door_film.py): a
    thread of its own checks ``film_folder`` at the door's start and then door_film.CHECK_EVERY_S after each check ends,
    until server_close, and copies a passing film into ``film_copies``, a folder of the door's own, made with its parent
    where they are missing, leaving at least ``signup_free_gib`` GiB free on its disk where that is the registry's disk
    too. ``film_named`` says whether the operator named ``film_folder`` (install.json's welcome_film): an install that
    did not, and has no such folder, has no film and logs nothing about it.
    A door without a registry keeps its sign-outs (SIGNED_OUT) in ``signed_out_dir``, an existing directory that
    outlives the process, so a signed-out cookie stays signed out after a restart; without one they last until it
    restarts. With ``signed_out_read_only`` the door reads that file but never writes it, so another door can be its one
    writer: reread_signed_out brings in what that door wrote since, and this door's own sign-outs last until it restarts."""
    if people is not None and not guest_codes:
        raise ValueError("a person registry is for a door that hands codes to guests (guest_codes)")
    if registration not in REGISTRATIONS:
        raise ValueError(f"registration is one of {', '.join(REGISTRATIONS)}, not {registration!r}")
    why = owner_actor_problem(owner_actor)
    if why:
        raise ValueError(why)
    # the code key starts with the table of used codes, so no code outlives the table that
    # remembers its use (a restored snapshot carries the Tokens object it was taken with)
    tokens.code_key = secrets.token_bytes(32)
    # Sessions are signed with a key that needs this door's own key, beside its registry, as well as the owner token,
    # so whoever holds the owner token cannot make a session for a person (Tokens.use_door_key). A door with no registry
    # has no people and keeps the owner token's key. No person's session from before the door's move to that key counts
    # (door_people.door_moved_at). A smoke's read-only door reads the live key and makes none: with no key yet, it
    # signs with one of its own start.
    if people is not None:
        home = people.path.parent
        key = door_people.door_session_key(home, create=not people.read_only)
        tokens.use_door_key(key or secrets.token_bytes(32), door_people.door_moved_at(home))
    signed_out_dir = Path(signed_out_dir) if signed_out_dir else None
    handler = type("BoundDoor", (_fd().Door,), {"tokens": tokens, "hooks": hooks or Hooks(),
                                          "actor_key": actor_key, "used_codes": {},
                                          "used_lock": threading.Lock(),
                                          **_spent_and_listed(people),
                                          "public_invite": load_public_invite(people),
                                          "public_lock": threading.Lock(),
                                          "signed_out_dir": signed_out_dir,
                                          "signed_out_read_only": bool(signed_out_read_only),
                                          "signed_out": load_signed_out(people, signed_out_dir),
                                          "signed_out_lock": threading.Lock(), "sign_outs": {},
                                          "claim_table": ClaimTable(),
                                          "body_room": BodyRoom(), "answer_room": BodyRoom(),
                                          "login_html": login_html or login_page(),
                                          "signin_html": signin_html or signin_page(),
                                          "forwarded_proto": forwarded_proto,
                                          "open_command": open_command,
                                          "guest_codes": guest_codes,
                                          "bundle_token": bundle_token, "people": people,
                                          "forwarded_for": forwarded_for, "owner_actor": owner_actor,
                                          "sheds_load": bool(sheds_load), "registration": registration,
                                          "seen_key": door_seen.load_key(people.path.parent)
                                          if people is not None and not people.read_only else None,
                                          "logins": _logins_of(people),
                                          "fails": door_logins.Fails(),
                                          # wrong owner tokens by network, apart from wrong passwords (Door._token_try)
                                          "token_fails": door_logins.Fails(),
                                          "name_fails": door_logins.Fails(max_keys=None),
                                          "name_tries": door_logins.NameTries(),
                                          "challenges": door_challenge.Challenges(),
                                          "signups": door_logins.Signups(signup_limits),
                                          "signup_free_gib": free_gib(signup_free_gib, 0),
                                          # free_gib reads any whole number that is not negative
                                          "max_people": free_gib(max_people, 0),
                                          "max_people_per_day": free_gib(max_people_per_day, 0),
                                          "suspended": door_people.Suspended(people.path.parent, people.read_only)
                                          if people is not None else None,
                                          "person_invites": min(free_gib(person_invites, 0), door_invites.MOST),
                                          "ledger": door_invites.Ledger(people.path.parent,
                                                                        lambda pid: people.get(pid) is not None)
                                          if people is not None and not people.read_only else None,
                                          "invite_tries": door_logins.Fails(window_s=3600.0),
                                          "film": None, "film_turns": door_film.Turns(), "film_check": None,
                                          "marking": threading.Lock(), "shown_with": None})
    seats_given = free_gib(seats, 0)                 # free_gib reads any whole number that is not negative
    if seats != seats_given:
        _fd().audit("NO SEATS from seats: it is not a whole number of 0 or more, so everyone who signs in works at once")
    if seats_given and people is not None and not people.read_only:
        suspended = handler.suspended
        given, wrong = door_room.settings(seat_times or {})
        for name in wrong:
            _fd().audit(f"DEFAULT {name}: it must be a whole number of at least {door_room.ROOM_SETTINGS[name][1]}, written "
                  "without a decimal point, so the room keeps its default")
        # whoever the door no longer lets in, deleted, forgotten or suspended, leaves the room at its next look
        handler.room = door_room.Room(seats_given, people.path.parent, present=lambda pid: people.get(pid) is not None
                                      and (suspended is None or suspended.since(pid) is None), **given)
    for name, given in (("max_people", max_people), ("max_people_per_day", max_people_per_day)):
        if given != free_gib(given, 0):
            _fd().audit(f"NO CAP ON ACCOUNTS from {name}: it is not a whole number of 0 or more, so the door started "
                  "without it")
    if handler.suspended is not None and handler.suspended.unread:
        _fd().audit(f"NOBODY IS SUSPENDED: {handler.suspended.unread}, so the door started without it; suspend again "
              "with the administrator's command")
    if handler.logins is not None and handler.hooks.erases_people:
        handler.erasing = door_erase.Erasing(
            people, handler.logins, handler.hooks, handler.tokens,
            # a deleted person is named nowhere, the list of suspensions and room.json included (PERSON_DATA.md)
            lambda pid: (handler._forget_in_invites(pid), handler.suspended.set(pid, None),
                         handler.room.leave(pid, flush=True) if handler.room is not None else None),
            lambda username: (handler.name_fails.forget(door_logins.fold(username)[:64]),
                              handler.name_tries.forget(door_logins.fold(username)[:64])), handler._prepare_person)
        handler.erasing.start()
        # The sweep runs whether or not new temporary accounts are offered, so turning them off never keeps one.
        handler.temporary = door_temporary.Temporary(people.path.parent)
        handler.temporary_offered = bool(temporary_accounts)
        handler.keeping = threading.Lock()
        handler.temporary.start(handler._expire_temporary, _fd().audit)
    srv = _Server((host, port), handler)
    handler._keep_public_open()        # once the port is this door's, so a second start on it changes no file
    if film_folder is not None and film_copies is not None:
        # a copy keeps the door's own sign-up floor too where that is higher and on the copies' disk (Door._disk_low)
        handler.film_check = door_film.Check(
            film_folder, film_copies, lambda film: show_film(srv, film), _fd().audit, named=film_named,
            door_floor=(people.path.parent, handler.signup_free_gib << 30) if people is not None else None)
        handler.film_check.start()
    return srv


def show_preview(srv: ThreadingHTTPServer, snapshot: "door_preview.Snapshot | None", mode: "str | None" = None,
                 registration: str = "open", contact: str = "", invite_opens: str = "preview") -> None:
    """Let a visitor with no sign-in read ``snapshot`` at this door, and nothing else (Door._preview); None shows
    no preview, which is how a door starts, and leaves the mode alone. ``mode`` is who the visitors are: "public"
    for anyone, "link" for a browser that opened a valid invite link (Door._join_preview). A snapshot needs its
    mode named: there is no default, because "public" also opens sign-up without an invite, unless ``registration``
    is "invite" (REGISTRATIONS, install.json's), which asks every sign-up for one. The snapshot must be one
    Snapshot.for_box made, which checked its page and marked it for this box: a door never serves a page as it
    loaded (a loaded snapshot shown here served an unstamped page).

    Its pages also say what a visitor can do about registering (door_preview.Snapshot.at_door): "invite" on a
    public preview whose sign-up needs one, with the owner's ``contact`` line on how to ask for one (plain text that
    installer.py registration_contact_problem allows), "closed" where the door keeps no passwords, else "open". A
    second copy says "closed", which a visitor gets while the owner pauses sign-ups (Door._preview). A public
    preview's pages are marked for the ISA viewer too (door_preview.ISA_MARK), which its visitors may read.

    ``invite_opens`` (INVITE_OPENS, install.json's) is what a sign-up invite's link opens while a preview is shown:
    the preview, whose Welcome holds the sign-up form, or the sign-up form alone.

    Both copies of the pages also name the door's film, while it has one (door_preview.FILM_MARK), and show_film marks
    them again from these arguments whenever its check swaps another film in, or none."""
    if (snapshot is not None or mode is not None) and mode not in PREVIEW_MODES:
        raise ValueError(f"a preview is for one of {', '.join(PREVIEW_MODES)}, not {mode!r}")
    if registration not in REGISTRATIONS or not isinstance(contact, str):
        raise ValueError(f"registration is one of {', '.join(REGISTRATIONS)}, with a line of text, not "
                         f"{registration!r}")
    if invite_opens not in INVITE_OPENS:
        raise ValueError(f"an invite opens one of {', '.join(INVITE_OPENS)}, not {invite_opens!r}")
    if snapshot is not None and snapshot.box is None:
        raise ValueError("a door shows a snapshot marked for its box (Snapshot.for_box), never one as it loaded")
    # A request in between sees no preview, never a snapshot with a mode it was not given: a "link" door is never
    # public for a moment, and a door whose sign-up needs an invite never takes one without it. Taking the preview
    # away leaves the mode and the registration as they were, for the same reason.
    door = srv.RequestHandlerClass
    with door.marking:                              # never beside show_film's marking, which would undo this one
        if snapshot is not None:                    # every copy made first, so the swap below is quick
            said = ("closed" if door.logins is None else
                    "invite" if mode == "public" and registration == "invite" else "open")
            # a public preview's visitor may read the ISA viewer (Door._visitor_isa), and the page offers it
            isa = mode == "public"
            # and may make a temporary account where the door makes them (Door._offers_temporary), which is never where
            # sign-up needs an invite; paused public previews keep the capability mark (_at_door) so Welcome still
            # renders the three-option entry with Temporary account disabled and its live reason from
            # api/visitor_state
            temporary = (isa and registration != "invite" and door.temporary_offered and door.temporary is not None
                         and door.erasing is not None)
            shown_with = (snapshot, said, contact, isa, temporary)
            shown, closed = _at_door(shown_with, door.film)
            in_line = snapshot.in_line(LINE_QUIET, LINE_WELCOME) if door.room is not None else None
        door.preview = door.line_preview = door.preview_closed = door.shown_with = None
        if snapshot is not None:
            door.preview_mode, door.registration, door.registration_contact = mode, registration, contact
            door.invite_opens = invite_opens
            door.line_preview = in_line             # the same demo, its page marked for a person waiting for a seat
            door.shown_with = shown_with
            door.preview_closed = closed
            door.preview = shown
    if snapshot is not None:
        snapshot.compress()                         # zstd for the browsers that take it, made once in the background


def show_film(srv: ThreadingHTTPServer, film: "door_film.Film | None") -> None:
    """Let every reader get ``film`` at this door (Door._film), or no film with None, as a check of its folder says
    (door_film.Check), and mark the preview's two copies of its pages with its names (door_preview.FILM_MARK) from
    show_preview's last arguments. No film is set before anything else, so nothing that follows can leave a film on. A
    new film's pages are marked first, and then the film and the pages are swapped in, each by one assignment. As a
    film comes on, the door's log says how its turns count readers, which matters only while there is a film."""
    door = srv.RequestHandlerClass
    with door.marking:
        if film is None:
            door.film = None
        elif door.film is None:
            # the film's turns count readers by network only where the door can tell them apart (Door._film_file)
            _fd().audit("the film counts its readers by network (forwarded_for)" if door.forwarded_for else
                        "the film cannot tell its readers apart (no forwarded_for), so they all share one network's "
                        f"{door_film.PER_NETWORK} turns")
        pages = _at_door(door.shown_with, film) if door.shown_with is not None else None
        door.film = film
        if pages is not None:
            door.preview, door.preview_closed = pages


def _at_door(shown_with: tuple, film: "door_film.Film | None") -> tuple:
    """The preview's page copies a door keeps, as show_preview's arguments ``shown_with`` mark them, with ``film``'s
    names: the one a visitor gets, and the one that says "closed" while the owner pauses sign-ups (Door._preview),
    which keeps the temporary-account mark so the page still draws that option, disabled with the live reason."""
    snapshot, said, contact, isa, temporary = shown_with
    names = "" if film is None else film.line()
    return (snapshot.at_door(said, contact, isa, temporary, film=names),
            snapshot.at_door("closed", isa=isa, temporary=temporary, film=names))


def free_gib(value, default: int) -> int:
    """A free-disk floor in GiB from a setting: a whole number of 0 (no floor) or more, else ``default``, so a
    mistyped setting never takes a floor away."""
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else default


def _logins_of(people: "door_people.People | None") -> "door_logins.Logins | None":
    """The logins beside a writable registry, less the rows of people it no longer holds (forgotten by an
    older door, or while a write failed), whose usernames would otherwise stay taken for good."""
    if people is None or people.read_only:
        return None
    logins = door_logins.Logins(people.path.parent)
    logins.keep({door_logins.OWNER, *(p.id for p in people.listing())})
    return logins


def serve_in_thread(srv: ThreadingHTTPServer) -> threading.Thread:
    t = threading.Thread(target=srv.serve_forever, name="frontdoor", daemon=True)
    t.start()
    return t


# --- the door alone ---------------------------------------------------------------
# `python3 frontdoor.py serve --config FILE` runs this door by itself on 127.0.0.1, with its person registry, in front of
# a serve and an ISA viewer that something else supervises (the host's systemd units, behind its public gateway in
# GW_LINEINFO_DOOR mode). FILE is one private JSON object (mode 600) of DOOR_KEYS: the ports, the registry's
# directory, and the door's two secrets, the owner token and the key the serve checks signatures with
# (KSCOPE_ACTOR_KEY). `invite` and `owner-link` ask the running door for a link with the owner token, and `check` asks
# whom the serve takes the door's requests for.

def owner_actor_problem(name) -> "str | None":
    """Why ``name`` cannot be the user the owner is signed as, or None: a plain name, never a person's (guest-...),
    which a code could then sign in as, nor ``local``, which the serve reads as someone else (principal.resolve_actor)."""
    if not isinstance(name, str) or not _OWNER_ACTOR.fullmatch(name):
        return "the owner's user is 1 to 64 letters, digits, '.', '_' or '-', starting with a letter or digit"
    if name.lower().startswith("guest-") or name.lower() in ("local", "public", "session"):
        return (f"the owner's user cannot be {name!r}: guest-... names a person, and the serve reads local, public "
                "and session as someone other than the owner (principal.resolve_actor, person_of)")
    return None


def _private_text(path: Path, what: str) -> str:
    """``path``'s text when it is a regular file of this user's that nobody else may read; else SystemExit, which
    names ``what`` and the path and never anything the file holds."""
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    except OSError as exc:
        raise SystemExit(f"front door: {what} {path} cannot be read ({exc.strerror})")
    with os.fdopen(fd, "rb") as f:
        st = os.fstat(f.fileno())
        if not stat.S_ISREG(st.st_mode) or st.st_uid != os.getuid() or st.st_mode & 0o077:
            raise SystemExit(f"front door: {what} {path} must be a regular file only this user may read (mode 600)")
        return f.read(1 << 20).decode("utf-8", "replace")


class _UidCheckedHooks:
    """``inner`` with one more condition on backend_is_ours: the other end of the door's connection to a backend
    belongs to ``backend_uid`` (peer_uid). A door alone fronts services that run apart from it on fixed
    loopback ports, so while one is down another user's program can take its port, and would be sent the owner's
    signed request. Everything else is ``inner``'s."""

    def __init__(self, inner: Hooks, backend_uid: int):
        self._inner = inner
        self.backend_uid = backend_uid

    def backend_is_ours(self, sock) -> bool:
        return _fd().peer_uid(sock) == self.backend_uid and self._inner.backend_is_ours(sock)

    def __getattr__(self, name: str):
        return getattr(self._inner, name)


def _valid_backend_uid(val) -> bool:
    return type(val) is int and val >= 0


def load_config(path) -> dict:
    """The door's settings from the private file ``path``, or SystemExit naming what is wrong: every key known and of
    its type, three distinct ports, an owner token of 24 characters or more, an actor key of 16 or more, and an owner
    user that owner_actor_problem accepts. Defaults fill what is left out."""
    path = Path(path).expanduser()
    try:
        cfg = json.loads(_private_text(path, "the config"))
    except ValueError as exc:
        raise SystemExit(f"front door: {path} is not JSON ({exc})")
    if not isinstance(cfg, dict) or cfg.get("schema") != DOOR_SCHEMA:
        raise SystemExit(f"front door: {path} is not a {DOOR_SCHEMA} object")
    why = ([f"unknown keys {sorted(set(cfg) - set(DOOR_KEYS))}"] if set(cfg) - set(DOOR_KEYS) else []) \
        + [f"no {k}" for k in DOOR_NEEDS if k not in cfg] \
        + [f"{k} is not {_KINDS[t]}" for k, t in DOOR_KEYS.items() if k in cfg and type(cfg[k]) is not t]
    if not why:
        ports = [cfg[k] for k in ("port", "serve_port", "viewer_port")]
        if len(set(ports)) != 3 or not all(1 <= p <= 65535 for p in ports):
            why.append("port, serve_port and viewer_port are three different ports from 1 to 65535")
        if len(cfg["owner"]) < 24:
            why.append("the owner token has fewer than 24 characters")
        if len(cfg["actor_key"]) < 16:
            why.append("the actor key has fewer than 16 characters")
        # a token copied with its line break would pass, then end up whole in http.client's refusal of the header
        why += [f"the {what} holds a space, a line break or a character that is not printable ASCII"
                for what, k in (("owner token", "owner"), ("actor key", "actor_key"))
                if not _PRINTABLE.fullmatch(cfg[k])]
        if cfg.get("forwarded_proto", "https") not in ("http", "https"):
            why.append("forwarded_proto is http or https")
        if "backend_uid" in cfg and not _valid_backend_uid(cfg["backend_uid"]):
            why.append("backend_uid is not a whole number of 0 or more")
        why += [w for w in [owner_actor_problem(cfg.get("owner_actor", OWNER_SUBJECT))] if w]
    if why:
        raise SystemExit(f"front door: {path}: " + "; ".join(why))
    return dict({"owner_actor": OWNER_SUBJECT, "forwarded_proto": "https", "forwarded_for": False}, **cfg)


def standalone_server(cfg: dict, hooks: "Hooks | None" = None) -> ThreadingHTTPServer:
    """The door ``cfg`` (load_config) describes, bound on 127.0.0.1 and not yet serving. It signs guests by its person
    registry in ``state_dir`` (made private, or refused), as a shared self-host studio's door does."""
    fd = _fd()
    fd.KSCOPE, fd.VIEWER = ("127.0.0.1", cfg["serve_port"]), ("127.0.0.1", cfg["viewer_port"])
    bundle = None
    if cfg.get("bundle_token_file"):
        bundle = _private_text(Path(cfg["bundle_token_file"]).expanduser(), "the bundle token file").strip()
        if not re.fullmatch(r"[0-9a-f]{64}", bundle):
            raise SystemExit("front door: the bundle token file must hold 64 lowercase hex digits")
    backend_uid = cfg.get("backend_uid")
    if backend_uid is None:
        backend_uid = os.getuid()
    elif not _valid_backend_uid(backend_uid):
        raise SystemExit("front door: backend_uid is not a whole number of 0 or more")
    hooks = _UidCheckedHooks(hooks or Hooks(), backend_uid)
    state = Path(cfg["state_dir"]).expanduser()
    try:
        door_people.secure_people_dir(state, create=True)
        people = door_people.People(state)
        return _fd().make_server("127.0.0.1", cfg["port"], Tokens(json.dumps({"owner": cfg["owner"]})),
                           cfg["actor_key"].encode(), hooks, login_html=login_page("CUDA Explorer", STANDALONE_HINT),
                           forwarded_proto=cfg["forwarded_proto"], guest_codes=True, bundle_token=bundle,
                           people=people, forwarded_for=cfg["forwarded_for"], owner_actor=cfg["owner_actor"],
                           signup_limits=cfg, signup_free_gib=cfg.get("signup_free_gib", 0),
                           max_people=cfg.get("max_people", 0), max_people_per_day=cfg.get("max_people_per_day", 0),
                           seats=cfg.get("seats", 0),       # a door alone seats everyone unless its config says
                           seat_times=cfg)
    except door_people.PeopleRefusal as exc:
        raise SystemExit(f"front door: the person registry in {state} is refused ({exc.code}: {exc})")


class PortNotOurs(ConnectionError):
    """A command of the door's own sent nothing, because the program on the door's port is not this user's, or the
    socket tables do not say whose it is. Its words hold no secret, so the commands print them."""


def _call(cfg: dict, method: str, path: str, body: "dict | None" = None, cookie: str = "",
          anonymous: bool = False, limit: int = 1 << 16) -> "tuple[int, dict, list]":
    """One request to the running door with the owner token, or with ``cookie`` instead when one is given, or as a
    browser with neither that posts from the door's own page (``anonymous``, an invite's join): (HTTP status, its JSON
    object or {}, its Set-Cookie values).

    Each of them carries a credential (the token, a person's cookie, or the one-time code an invite's join posts), so
    the request is sent only once the other end of the connection is this user's (peer_uid). The config is this
    user's alone (_private_text), so the door that reads it runs as this user too, and a program of another user's
    that took the port while the door was stopped or restarting gets nothing; PortNotOurs says so."""
    port = cfg["port"]
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
    headers = ({"Origin": f"http://127.0.0.1:{port}"} if anonymous else {"Cookie": cookie} if cookie
               else {"Authorization": "Bearer " + cfg["owner"]})
    try:
        c.connect()
        uid = _fd().peer_uid(c.sock)
        if uid != os.getuid():
            raise PortNotOurs(
                f"the program on the door's port 127.0.0.1:{port} is not this user's, so nothing was sent to it; stop "
                "that program, then start the door again" if uid is not None else
                f"this box's socket tables do not show who holds the door's port 127.0.0.1:{port}, so nothing was "
                "sent to it")
        c.request(method, path, body=None if body is None else json.dumps(body),
                  headers=dict(headers, **({"Content-Type": "application/json"} if body is not None else {})))
        r = c.getresponse()
        status, data, cookies = r.status, r.read(limit), r.headers.get_all("Set-Cookie") or []
    finally:
        c.close()
    try:
        out = json.loads(data)
    except ValueError:
        out = None
    return status, out if isinstance(out, dict) else {}, cookies


def _no_answer(cfg: dict, exc: BaseException, how: str = "does not answer") -> str:
    """Why a command got no answer from the door: PortNotOurs's own words, else the exception's type only, because
    an exception about a request may quote the request's headers, the owner token among them."""
    if isinstance(exc, PortNotOurs):
        return str(exc)
    return f"the door {how} on 127.0.0.1:{cfg.get('port')} ({type(exc).__name__})"


#: a word from a door's or a serve's answer that a command may print as it is: a code such as not_found
_CODE = re.compile(r"[a-z0-9_]{1,40}")


def _code(value) -> str:
    """``value``, a word from a door's or a serve's answer (a code, a kernel's name, a state's id), as a command may
    print it: as it is when it is a code (_CODE), else ``malformed``, so no answer puts its own text, a terminal escape
    or someone's name above all, into a command's JSON line or words."""
    return value if isinstance(value, str) and _CODE.fullmatch(value) else "malformed"


def _said(res: dict, status: int) -> str:
    """What a refused request's answer said, as a command may print it: its code (_code), or its HTTP status when it
    names no code. Never its ``error``, which is the answer's own text."""
    return _code(res.get("code")) if res.get("code") is not None else f"HTTP {status}"


class _CheckFailed(Exception):
    """A read or write of the check's that did not answer 200, in words that hold no secret."""


def _listing(cfg: dict, cookie: str = "", whose: str = "the serve's") -> list:
    """The kernels a serve lists in its data/index.json, by name and in its order: the owner's, or with a person's
    ``cookie`` that person's, which on a serve with personal retention is their own workspace's."""
    status, res, _ = _fd()._call(cfg, "GET", KSCOPE_BASE + "/data/index.json", cookie=cookie, limit=64 << 20)
    if status != 200:
        raise _CheckFailed(f"{whose} kernel listing answered HTTP {status}")
    rows = res.get("kernels")
    if not isinstance(rows, list):        # a 200 cut short or malformed reads as {} (_call), which lists nothing
        raise _CheckFailed(f"{whose} kernel listing answered 200 without its list of kernels")
    files = [row.get("file") if isinstance(row, dict) else None for row in rows]
    return [f[:-5] for f in files if isinstance(f, str) and f.endswith(".json") and "/" not in f]


def _a_kernel(cfg: dict, leave_out=()) -> "str | None":
    """The first of the first 20 kernels the serve lists (as the owner reads it), apart from those in ``leave_out``,
    that has a state."""
    for name in [k for k in _listing(cfg) if k not in leave_out][:20]:
        status, r, _ = _fd()._call(cfg, "POST", KSCOPE_BASE + "/api/state", {"name": name, "limit": 1})
        if status != 200:
            raise _CheckFailed(f"the serve's read of {_code(name)!r} answered {_said(r, status)}")
        if r.get("states"):
            return name
    return None


#: how long check --personal waits for a starting kernel with a state that both of its people list, on which a star
#: shows the two kept apart: a new person's starting kernels come from the front's bake, which may still run just after
#: the serve starts
PERSONAL_WAIT_S = 120
#: the start of the label of each person a check makes, ``door check <nonce> <n>``: forget_made forgets only the people
#: its --made file names whose label carries the nonce of a check that wrote that file
CHECK_LABEL = "door check"


def check(cfg: dict, kernel: "str | None" = None, personal: bool = False, made_file: "str | None" = None,
          wait_s: float = PERSONAL_WAIT_S) -> dict:
    """Whether the serve takes the door's signatures, and whether it keeps two people apart.

    Two people are made and sign in with their one-time codes. Each check draws a nonce of its own, and labels its
    people ``door check <nonce> <n>`` (CHECK_LABEL). With ``made_file`` (--made), the nonce is written to that file and
    flushed before the first person is asked for, and each person's id once the door has made them, before anything
    else is done with them. A person counts as made only when the door's answer names them as new under the very
    label the check asked for (made_person); any other answer fails the check, and its id is neither written nor
    forgotten, because it may be a tester's. So whoever runs the check can forget its people (forget_made) when it is
    stopped before its own cleanup, each by the id the file names and the label it was made under; one the door made
    but did not answer for is not in the file, so forget_made names them and leaves them to the owner. The owner, by
    the owner token, and each person, by their cookie, read the serve's activity feed, which answers ``for_you:
    false`` to nobody (serve/activity.py), so a wrong actor key shows. Then the identity part, on the newest state of
    ``kernel`` (by default the first kernel the serve lists with a state). The ``state`` op shows the reader's own star
    only (marks.py:position), and on a shared serve every person sees every kernel, so a star is what the serve keeps
    per person.

    1. Each person reads the kernel first. People invited a moment ago have no star on it, on any state, so a star
       there is someone else's, which means the door signs them as someone who has one: the check stops, having
       starred nothing. Any star counts, not only one on the state, because a person at the cap of stars on a kernel
       (serve/bookmarks.py, MAX_MARKS) loses the oldest to a new one. A shared mark, which every person sees and only
       code writes (a tutorial's protected original, marks.py:shared), is nobody's own, so the check leaves it out
       throughout.
    2. Each person stars it with a label of their own, and reads it back. Each must see their own label and not the
       other's, and the owner, reading last, must see neither.
    3. Whatever happened, each star the check made is removed, but only while it still carries one of the check's
       labels, and the people it made are forgotten, each only while the door's answer names them as forgotten
       (_forgotten). A cleanup that fails fails the check and names what it left.

    Any read or write that does not answer 200 fails the check. No read of the serve names its caller, so the owner's
    name is not checked. The JSON line and its words carry a word of a door's or a serve's answer only as a code
    (_code), so a kernel's name or a refusal's own text never reaches a terminal or a log as it was sent.

    With ``personal``, for a serve with personal retention, where a person sees only their own workspace and so cannot
    read the owner's kernels at all, _personal's steps take the place of steps 1 and 2, and the JSON line's
    ``personal`` holds their result and the evidence for it. There the serve's own status must name each person as
    themselves, a star must show the two apart on a starting kernel both list, for which it waits up to ``wait_s``
    seconds, and the owner's kernel must be kept from both, before the star and again after it."""
    def someone(status, res):
        return status == 200 and res.get("ok") is True and res.get("for_you") is not False

    def api(op, body, cookie="", what=""):
        status, res = _fd()._call(cfg, "POST", f"{KSCOPE_BASE}/api/{op}", body, cookie=cookie)[:2]
        if what and (status != 200 or res.get("ok") is False):
            raise _CheckFailed(f"{what} answered {_said(res, status)}")
        return status, res

    def star_seen(jar, what):
        return _own_star(api("state", {"name": kernel, "limit": 50}, jar, what)[1], state)

    def stars_of(jar, what):
        return _own_marks(api("state", {"name": kernel, "limit": 50}, jar, what)[1])

    # the owner's name stays out: it is the gateway's Basic user on the host, which its scripts blank as a secret
    nonce = secrets.token_hex(6)
    out = {"ok": False, "nonce": nonce, "owner": None, "people": []}
    made, jars, labels, starred, state = [], [], [], [], None
    try:
        if made_file:
            _note_made(made_file, f"nonce {nonce}")       # every label this check gives is known from here on
        status, res, _ = _fd()._call(cfg, "GET", KSCOPE_BASE + "/api/activity")
        out["owner"] = {"http": status, "someone": someone(status, res)}
        for n in (1, 2):
            # a code with a label makes the person, and signs them in once, as the console's link for a new person
            # does (no link names a person who exists, Door._new_person)
            label = f"{CHECK_LABEL} {nonce} {n}"
            status, res, _ = _fd()._call(cfg, "POST", "/_kg/api/login-code", {"label": label, "ttl_s": 60})
            pid = made_person(status, res, label)
            if pid is None:
                # nobody is recorded or forgotten: whoever the door made under the label, forget --made finds by it
                out["error"] = ("the door's answer did not name a new person made under the label the check asked "
                                "for" if status == 200 else
                                f"the door made no person to check with: {_said(res, status)}")
                return out
            made.append(pid)
            if made_file:
                _note_made(made_file, f"person {pid}")
            status, res, cookies = _fd()._call(cfg, "POST", SIGN_IN, {"code": res.get("code")}, anonymous=True)
            if status != 200:
                raise _CheckFailed(f"guest-{pid}'s sign-in answered {_said(res, status)}")
            jar = next((c.split(";", 1)[0] for c in cookies if c.startswith(COOKIE + "=")), "")
            jars.append(jar)
            status, res, _ = _fd()._call(cfg, "GET", KSCOPE_BASE + "/api/activity", cookie=jar)
            out["people"].append({"user": f"guest-{pid}", "http": status, "someone": bool(jar) and someone(status, res)})
        if not (out["owner"]["someone"] and all(p["someone"] for p in out["people"])
                and len({p["user"] for p in out["people"]}) == 2):
            return out
        if personal:
            out["personal"] = {"kernel": kernel, "ok": False}
            _personal(cfg, api, out["personal"], made, jars, starred, labels, wait_s)
            out["ok"] = out["personal"]["ok"]
            return out
        kernel = kernel or _a_kernel(cfg)
        ident = out["identity"] = {"kernel": None if kernel is None else _code(kernel), "ok": False}
        if kernel is None:
            ident["error"] = "the serve lists no kernel with a state among its first 20, so --kernel names one"
            return out
        _status, res = api("state", {"name": kernel, "limit": 1}, what=f"the owner's read of {_code(kernel)!r}")
        rows = res.get("states") if isinstance(res.get("states"), list) else []
        state = rows[0].get("state") if rows and isinstance(rows[0], dict) else None
        if not isinstance(state, str):
            ident["error"] = f"the serve lists no state of {_code(kernel)!r}"
            return out
        labels[:] = [f"door check {pid}" for pid in made]
        for jar, pid in zip(jars, made):
            have = stars_of(jar, f"guest-{pid}'s first read")
            if have:
                ident["error"] = (f"guest-{pid}, invited a moment ago, already has {len(have)} star(s) on "
                                  f"{_code(kernel)!r}, so the door signs them as someone who has; the check starred "
                                  "nothing")
                return out
        for jar, pid, label in zip(jars, made, labels):
            api("bookmark", {"name": kernel, "state": state, "label": label}, jar, f"guest-{pid}'s star")
            starred.append((jar, kernel, state, label))
        seen = [star_seen(jar, f"guest-{pid}'s read back") for jar, pid in zip(jars, made)]
        owner_sees = star_seen("", "the owner's read back")
        ident.update(own=seen == labels, others=any(s in labels and s != mine for s, mine in zip(seen, labels)),
                     owner_sees_theirs=owner_sees in labels)
        ident["ok"] = out["ok"] = ident["own"] and not ident["others"] and not ident["owner_sees_theirs"]
    except _CheckFailed as exc:
        out["ok"] = False
        out["error"] = str(exc)
    except (OSError, http.client.HTTPException) as exc:
        out["ok"] = False
        out["error"] = _no_answer(cfg, exc, "stopped answering")
    finally:
        left = _clean_up(cfg, api, starred, labels, made, nonce)
        if left["stars"] or left["people"]:
            out["ok"] = False
            out["left"] = left
    return out


def _own_marks(res: dict) -> list:
    """The reader's own stars on the kernel in a ``state`` op's answer, as {state, label}. Its ``bookmarks`` list
    holds them all and flags each shared mark ``shared: true`` (serve/bookmarks.py:read), and a shared mark is
    nobody's own. A row's ``bookmark`` field shows a label alone, so it is read only from a serve that sends no list."""
    marks = res.get("bookmarks")
    if isinstance(marks, list):
        return [{"state": m.get("state"), "label": m.get("label")} for m in marks
                if isinstance(m, dict) and not m.get("shared")]
    rows = res.get("states") if isinstance(res.get("states"), list) else []
    return [{"state": r.get("state"), "label": r["bookmark"]} for r in rows if isinstance(r, dict) and "bookmark" in r]


def _own_star(res: dict, state: "str | None") -> "str | None":
    """The label of the reader's own star on ``state``, or None."""
    return next((m["label"] for m in _own_marks(res) if m["state"] == state), None)


# What a person's serve answers a read of a kernel their workspace does not hold: the state op's refusal of a name
# with no states (studio/kernelscope/src/lineinfo_split/serve/history_ops.py:_op_state), as (HTTP status, code)
NOT_HELD = (404, "not_found")


def _personal(cfg, api, mine, made, jars, starred, labels, wait_s) -> None:
    """``check --personal``'s identity part, on a serve with personal retention,
    where the owner works in the root workspace and each person in one of their own that starts with the starting
    kernels every person gets. It fills ``mine``, the JSON line's ``personal``, with each part's result and the
    evidence for it, and adds the star it makes to ``starred`` and its label to ``labels`` for the cleanup. Nothing is
    skipped: each part must pass, and every read it relies on must be a well-formed answer (_marks_read), because a
    malformed or cut 200 reads as {} and would show no star and list no kernel.

    1. Named (``named``): the serve's own status (GET /api/status, serve/server.py:workspace_report) says whom it
       serves. The owner's must be the root of personal workspaces (``personal_workspaces``, and no ``person``), and
       each person's must name that person's own workspace (``person``), which is the id the door made them with. So a
       door that signs both people as one, or a person as the owner, fails here, by the serve's word. Each person's row
       also says whether their serve runs in a cgroup of its own (``cgroup``, person_cgroups.joined).
    2. The starting kernels: the first kernel both people list with a state, once both list the same kernels
       (``same_listings``), as two new people do. Until then the check lists again every 5 s for up to ``wait_s``
       seconds; with listings that still differ by then it fails, because one person lists a kernel the other does
       not, which may be the owner's even when K is another, and with no kernel both list it fails too (``apart``),
       because the front's bake of the starting kernels may not have finished, and nothing else shows the two apart.
    3. The kernel K, chosen only now that both people list their starting kernels: ``mine["kernel"]`` (--kernel) or
       else the first the owner lists with a state that neither person lists, a kernel of the root workspace's own. The
       owner must read K with a state, or a person's refusal of it would prove nothing.
    4. Kept out (``kept_out``, with each person's record under ``people``): neither person lists K, and each person's
       read of K answers NOT_HELD. Anything else, a 200 above all, fails the check, and nothing is starred.
    5. Kept apart (``apart``): the first person, who has no star on the starting kernel, stars its newest state and
       reads it back (``first_sees``), and the second person's read of it must not show that star (``second_sees``).
       Each of the two reads must list that state, or it shows nothing about the star.
    6. Kept out at the end (``kept_out_end``, records under ``people_end``): step 4 again, so K stayed the owner's
       alone while the check ran, and the two people's listings must still be the same (``same_listings``).
    7. Every read (``same_listings["every_read"]``): each kernel either person listed at any read, the waiting ones of
       step 2 included, is in both people's listings at the end. So a kernel that reached one person for a while and
       went again fails the check, though a later read showed the two the same. A difference while the starting
       kernels are installed, one person at a time (people_backends.PeopleBackends.prepare), ends with both listing
       them, so it does not."""
    users = [f"guest-{pid}" for pid in made]
    named = mine["named"] = _named(cfg, made, jars)
    if not named["ok"]:
        mine["error"] = ("the serve's own status does not name the owner as the root of personal workspaces and each "
                         "person as their own workspace, so the door does not sign each person as themselves")
        return
    seen = set()                    # every kernel either person listed at any read
    deadline = _fd().time.monotonic() + wait_s
    while True:
        theirs = [_listing(cfg, jar, f"{user}'s") for jar, user in zip(jars, users)]
        seen.update(theirs[0], theirs[1])
        same = set(theirs[0]) == set(theirs[1])
        found = _both_hold(api, jars[0], users[0], [k for k in theirs[0] if k in theirs[1]][:20]) if same else None
        if found is not None or _fd().time.monotonic() >= deadline:
            break
        _fd().time.sleep(min(5.0, max(0.0, deadline - _fd().time.monotonic())))
    mine["same_listings"] = {"start": same}
    if not same:
        mine["error"] = (f"the two people's listings still differ after {wait_s:.0f} s ({len(theirs[0])} and "
                         f"{len(theirs[1])} kernels), so one of them lists a kernel the other does not, which two new "
                         "people never do")
        return
    if found is None:
        mine["apart"] = {"ok": False, "error": f"no kernel with a state was in both people's listings within "
                                               f"{wait_s:.0f} s, so no star could show the two apart; a person's "
                                               "starting kernels may still be baking, so run the check again later"}
        return
    kernel = mine["kernel"] or _a_kernel(cfg, leave_out=set(theirs[0]) | set(theirs[1]))
    mine["kernel"] = None if kernel is None else _code(kernel)
    if kernel is None:
        mine["error"] = ("among the first 20 kernels the owner lists that neither person lists, none has a state: "
                         "either every kernel of the owner's is a starting kernel each person has too, so --kernel "
                         "must name one of the owner's own, or the door signs the people as the owner")
        return
    _status, res = api("state", {"name": kernel, "limit": 1}, what=f"the owner's read of {_code(kernel)!r}")
    _marks_read(res, f"the owner's read of {_code(kernel)!r}")
    if not _state_ids(res):
        mine["error"] = (f"the owner reads no state of {_code(kernel)!r}, so a person's refusal of it would prove "
                         "nothing")
        return
    mine["people"] = _refusals(api, kernel, jars, users, theirs)
    mine["kept_out"] = _kept_out(mine["people"])
    if not mine["kept_out"]:
        return
    name, state, res = found
    apart = mine["apart"] = {"kernel": _code(name), "state": _code(state), "ok": False}
    have = _marks_read(res, f"{users[0]}'s read of {_code(name)!r}")
    if have:
        apart["error"] = (f"{users[0]}, invited a moment ago, already has {len(have)} star(s) on {_code(name)!r}, so "
                          "the door signs them as someone who has; the check starred nothing")
        return
    label = apart["label"] = f"door check {made[0]}"
    labels[:] = [label]
    api("bookmark", {"name": name, "state": state, "label": label}, jars[0], f"{users[0]}'s star")
    starred.append((jars[0], name, state, label))
    _status, res = api("state", {"name": name, "limit": 50}, jars[0], f"{users[0]}'s read back")
    first = next((m["label"] for m in _marks_read(res, f"{users[0]}'s read back", state) if m["state"] == state), None)
    _status, res = api("state", {"name": name, "limit": 50}, jars[1], f"{users[1]}'s read of {_code(name)!r}")
    second = [m["label"] for m in _marks_read(res, f"{users[1]}'s read of {_code(name)!r}", state)]
    # the serve's labels as the JSON line may carry them: the check's own, else malformed, never someone's own words
    apart["first_sees"] = None if first is None else first if first == label else "malformed"
    apart["second_sees"] = [s if s == label else "malformed" for s in second]
    apart["own"] = first == label
    apart["others"] = label in second
    apart["ok"] = apart["own"] and not apart["others"]
    theirs = [_listing(cfg, jar, f"{user}'s") for jar, user in zip(jars, users)]
    seen.update(theirs[0], theirs[1])
    both = set(theirs[0]) & set(theirs[1])
    listings = mine["same_listings"]
    listings.update(end=set(theirs[0]) == set(theirs[1]), every_read=seen <= both)
    mine["people_end"] = _refusals(api, kernel, jars, users, theirs)
    mine["kept_out_end"] = _kept_out(mine["people_end"])
    mine["ok"] = apart["ok"] and mine["kept_out_end"] and listings["end"] and listings["every_read"]
    if not listings["end"]:
        mine["error"] = (f"by the check's end the two people's listings differ ({len(theirs[0])} and "
                         f"{len(theirs[1])} kernels), so one of them lists a kernel the other does not")
    elif not listings["every_read"]:
        mine["error"] = (f"{len(seen - both)} kernel(s) that one of the two people listed while the check ran are not "
                         "in both people's listings by its end, so they reached one person for a while, which a "
                         "starting kernel never does")


def _marks_read(res: dict, what: str, state: "str | None" = None) -> list:
    """The reader's own stars (_own_marks) in a state read the check relies on, which must be a well-formed answer, as
    the serve's state op always sends one (serve/history_ops.py:_op_state): ok, a list of states and a list of marks,
    and with ``state``, a list that holds that state, the one the check starred. A 200 cut short or malformed reads as
    {} (_call), which would show no star, so it fails the check."""
    if not (res.get("ok") is True and isinstance(res.get("states"), list) and isinstance(res.get("bookmarks"), list)):
        raise _CheckFailed(f"{what} answered 200 without its states and marks")
    if state is not None and state not in _state_ids(res):
        raise _CheckFailed(f"{what} answered 200 without the state {_code(state)!r} the check starred")
    return _own_marks(res)


def _state_ids(res: dict) -> list:
    """The ids of the states a state read lists."""
    rows = res.get("states") if isinstance(res.get("states"), list) else []
    return [r["state"] for r in rows if isinstance(r, dict) and isinstance(r.get("state"), str) and r["state"]]


def _refusals(api, kernel: str, jars: list, users: list, theirs: list) -> list:
    """Each person's record of the owner's kernel ``kernel``: whether their listing ``theirs`` holds it, and how the
    serve answered their read of it, its status and its code."""
    rows = []
    for jar, user, names in zip(jars, users, theirs):
        status, res = api("state", {"name": kernel, "limit": 1}, jar)
        code = res.get("code")
        rows.append({"user": user, "lists": kernel in names, "http": status,
                     "code": None if code is None else _code(code)})
    return rows


def _kept_out(rows: list) -> bool:
    """Whether each record (_refusals) shows the kernel kept out: not listed, and the read refused as NOT_HELD, whose
    code a malformed answer lacks."""
    return len(rows) == 2 and all(not p["lists"] and (p["http"], p["code"]) == NOT_HELD for p in rows)


def _status_workspace(cfg: dict, cookie: str = "") -> "tuple[int, dict]":
    """The serve's GET /api/status as the owner, or as the person whose ``cookie`` it is: (HTTP status, its
    ``workspace`` block, or {})."""
    status, res, _ = _fd()._call(cfg, "GET", KSCOPE_BASE + "/api/status", cookie=cookie, limit=4 << 20)
    ws = res.get("workspace")
    return status, ws if isinstance(ws, dict) else {}


#: how long check --personal waits before it asks a person's status once more when the first answer was not a 200: a
#: person's own serve starts at their first request, and the front answers for it until it has
NAMED_RETRY_S = 3.0


def _named(cfg: dict, made: list, jars: list) -> dict:
    """check --personal's first part (_personal, step 1): whom the serve's own status says it serves, the owner and
    each person. A person's status that does not answer 200 is asked once more after NAMED_RETRY_S, because their own
    serve may still be starting; a 200 that names someone else is the answer. The owner's name is never read."""
    status, ws = _status_workspace(cfg)
    owner_root = status == 200 and ws.get("personal_workspaces") is True and "person" not in ws
    people = []
    for pid, jar in zip(made, jars):
        status, ws = _status_workspace(cfg, jar)
        if status != 200:
            _fd().time.sleep(NAMED_RETRY_S)
            status, ws = _status_workspace(cfg, jar)
        said, cgroup = ws.get("person"), ws.get("person_cgroup")
        on = cgroup.get("on") if isinstance(cgroup, dict) else None
        people.append({"user": f"guest-{pid}", "http": status,
                       "served_as": (None if said is None else f"guest-{said}"
                                     if isinstance(said, str) and _PERSON_ID.fullmatch(said) else "malformed"),
                       "cgroup": on if isinstance(on, bool) else None})     # a boolean, or nothing
    ok = (owner_root and len(people) == 2 and all(p["http"] == 200 and p["served_as"] == p["user"] for p in people)
          and people[0]["served_as"] != people[1]["served_as"])
    return {"owner_root": owner_root, "people": people, "ok": ok}


def _both_hold(api, jar: str, user: str, names: list) -> "tuple | None":
    """The first of ``names``, kernels both people list, that ``user`` reads with a state: (its name, its newest state,
    the read), or None."""
    for name in names:
        _status, res = api("state", {"name": name, "limit": 50}, jar, f"{user}'s read of {_code(name)!r}")
        rows = res.get("states") if isinstance(res.get("states"), list) else []
        state = rows[0].get("state") if rows and isinstance(rows[0], dict) else None
        if isinstance(state, str):
            return name, state, res
    return None


def _note_made(path: str, line: str) -> None:
    """Append ``line`` to ``path`` (check --made) and flush it to disk, every byte of it, since a write may take only
    some; _CheckFailed when it cannot be written."""
    try:
        fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0), 0o600)
        try:
            data = f"{line}\n".encode()
            while data:
                data = data[os.write(fd, data):]
            os.fsync(fd)
        finally:
            os.close(fd)
    except OSError as exc:
        raise _CheckFailed(f"the --made file could not be written ({exc.strerror})") from None


_PERSON_ID = re.compile(r"[A-Za-z0-9_-]{1,64}")


def made_nonces(path) -> list:
    """The nonces a check's --made file names, ``nonce <hex>`` lines, each once and in its order: one for each check
    that wrote to it, since a cut's gate A appends one for each try. [] for no file, or for checks that all stopped
    before they asked the door for anyone."""
    try:
        text = Path(path).read_text()
    except FileNotFoundError:
        return []
    nonces = []
    for line in text.splitlines():
        words = line.split()
        if len(words) == 2 and words[0] == "nonce" and re.fullmatch(r"[0-9a-f]{12}", words[1]) \
                and words[1] not in nonces:
            nonces.append(words[1])
    return nonces


def made_ids(path) -> list:
    """The ids of the people a check's --made file names, ``person <id>`` lines, each once and in its order; [] when
    there is no such file."""
    try:
        text = Path(path).read_text()
    except FileNotFoundError:
        return []
    ids = []
    for line in text.splitlines():
        words = line.split()
        if len(words) == 2 and words[0] == "person" and _PERSON_ID.fullmatch(words[1]) and words[1] not in ids:
            ids.append(words[1])
    return ids


def forget_made(cfg: dict, path) -> dict:
    """``forget --made FILE``: forget each person the checks that wrote FILE made, for a check that was stopped before
    its own cleanup. A check's person is one the file names by id (``person <id>``) whom the door holds under the exact
    label a check gave (``door check <nonce> <n>``, for a nonce the file names): both must match before anyone is
    forgotten, so an old file replayed never forgets a newer person who took a check's label since. Each id the file
    names that the door no longer holds is gone, and never counted as a check's, because its absence proves nothing
    about whose it was. One it names that the door holds under another label is left alone and named under ``kept``,
    which fails the command. One the door holds under a check's exact label whom the file does not name, the person of
    a check stopped between the door's answer and its note, is left alone and named under ``unnamed``, for the owner's
    console, which fails nothing. ``mine`` holds the ids forgotten now, which alone may have their workspaces removed;
    a forget the door answers 404 counts only with its ``unknown_person`` code. Each forget names the label it was found
    under, so the door forgets nobody it holds under another (409 label_mismatch), and a list of people that names an
    id twice fails the command before anyone is forgotten. Names elsewhere in its JSON line are as the door signs them
    (guest-<id>)."""
    nonces = made_nonces(path)
    out = {"ok": False, "nonces": nonces, "mine": [], "forgot": [], "gone": [], "kept": [], "left": [], "unnamed": []}
    if not nonces:
        out["ok"] = True              # the checks asked the door for nobody
        return out
    status, res, _ = _fd()._call(cfg, "GET", "/_kg/api/people", limit=16 << 20)
    rows = res.get("people") if status == 200 and isinstance(res.get("people"), list) else None
    if rows is None:
        out["error"] = f"the door's list of people answered {_said(res, status)}"
        return out
    ids = [row.get("id") for row in rows if isinstance(row, dict)]
    if len(ids) != len(set(map(str, ids))):
        out["error"] = "the door's list of people names an id more than once, so nobody was forgotten"
        return out
    labels = {row.get("id"): str(row.get("label") or "") for row in rows if isinstance(row, dict)}
    exact = {f"{CHECK_LABEL} {nonce} {n}" for nonce in nonces for n in (1, 2)}
    named = made_ids(path)
    for pid in named:
        if pid not in labels:
            out["gone"].append(f"guest-{pid}")
        elif labels[pid] not in exact:
            out["kept"].append(f"guest-{pid}")
    for pid, label in labels.items():
        if not (isinstance(pid, str) and _PERSON_ID.fullmatch(pid) and label in exact):
            continue
        if pid not in named:          # a check's label alone is not proof enough to forget someone
            out["unnamed"].append(f"guest-{pid}")
            continue
        status, res, _ = _fd()._call(cfg, "POST", "/_kg/api/person-forget",
                                     {"person": pid, "confirm": FORGET_CONFIRM, "label": label})
        done = _forgotten(status, res, pid)
        out["forgot" if done else "left"].append(f"guest-{pid}")
        if done:
            out["mine"].append(pid)
    out["ok"] = not out["left"] and not out["kept"]
    return out


def made_person(status: int, res: dict, label: str) -> "str | None":
    """The id of the person the door's answer to a login code (status ``status``, JSON ``res``) says it made now under
    ``label``: Door._new_person's answer names the person with that very label and says ``new_person``. None for any
    other answer, which check takes for no person of its own, so a malformed answer that names someone else, a tester
    above all, is never written to the --made file, signed in or forgotten."""
    person = res.get("person") if status == 200 and res.get("new_person") is True else None
    if not isinstance(person, dict) or person.get("label") != label:
        return None
    pid = person.get("id")
    return pid if isinstance(pid, str) and _PERSON_ID.fullmatch(pid) else None


def _forgotten(status: int, res: dict, pid: str) -> bool:
    """Whether the door's answer to a person-forget of ``pid`` says that person is gone: a 200 that names them as the
    person forgotten (Door._forget's ``forgot``), or a 404 with the door's own ``unknown_person`` code. An empty or
    malformed 200 is not."""
    forgot = res.get("forgot") if status == 200 else None
    return ((isinstance(forgot, dict) and forgot.get("id") == pid)
            or (status == 404 and res.get("code") == "unknown_person"))


def _label_kind(label: str) -> dict:
    """What ``people`` prints of a person's label: a check's own label (``door check <nonce> <n>``, exactly) as
    {"label": "check", "nonce": <its nonce>}, and any other as {"label": "other"}. An ordinary label is the owner's note
    of whom someone is, often their login name, so it never reaches the terminal or a log."""
    m = re.fullmatch(rf"{re.escape(CHECK_LABEL)} ([0-9a-f]{{12}}) [12]", label)
    return {"label": "check", "nonce": m.group(1)} if m else {"label": "other"}


def people_listing(cfg: dict) -> dict:
    """``people``: the ids of the people the door's registry holds, each with whether a check made them and under which
    nonce (_label_kind), and no other label. Read from the registry's file in ``state_dir`` and not from the running
    door, so it answers while the door is stopped."""
    state = Path(cfg["state_dir"]).expanduser()
    rows = door_people.People(state, read_only=True).listing()
    return {"ok": True, "people": [{"id": p.id, **_label_kind(p.label)} for p in rows]}


def _clean_up(cfg, api, starred, labels, made, nonce) -> dict:
    """Remove each star ``check`` made, as (cookie, kernel, state, label), while it still carries one of its labels,
    and forget its people, each by the label the check made them under (``door check <nonce> <n>``), so the door
    forgets nobody it holds under another: what it could not remove or forget, by label and by name, and under ``why``
    the words of a refusal to send that stopped a removal (PortNotOurs), which hold no secret."""
    left = {"stars": [], "people": []}

    def refused(exc: BaseException) -> None:
        if isinstance(exc, PortNotOurs):
            left.setdefault("why", str(exc))

    for jar, kernel, state, label in starred:
        try:
            status, res = api("state", {"name": kernel, "limit": 50}, jar)
            if status != 200:                  # unread, it may no longer be the check's to remove
                left["stars"].append(label)
                continue
            if _own_star(res, state) in labels:     # relabeled since, it is someone's: it stays
                status, res = api("bookmark", {"name": kernel, "state": state, "remove": True}, jar)
                if status != 200 or res.get("ok") is not True:
                    left["stars"].append(label)
        except (OSError, http.client.HTTPException) as exc:
            refused(exc)
            left["stars"].append(label)
    for n, pid in enumerate(made, 1):
        forget = {"person": pid, "confirm": FORGET_CONFIRM, "label": f"{CHECK_LABEL} {nonce} {n}"}
        try:
            status, res, _ = _fd()._call(cfg, "POST", "/_kg/api/person-forget", forget)
        except (OSError, http.client.HTTPException) as exc:
            refused(exc)
            status, res = 0, {}
        if not _forgotten(status, res, pid):
            left["people"].append(f"guest-{pid}")
    return left


def _invite_uses(text: str) -> int:
    """``invite --uses``: a whole number of people from 1 to INVITE_USES_MAX, as `kernelgod invite --uses` takes it.
    A type, not argparse's choices, whose refusal would list them all."""
    if not (text.isascii() and text.isdigit() and 1 <= int(text) <= INVITE_USES_MAX):
        import argparse
        raise argparse.ArgumentTypeError(f"{text!r} is not a whole number of people from 1 to {INVITE_USES_MAX}")
    return int(text)


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(prog="frontdoor.py", description="The front door alone, on 127.0.0.1, in front of a "
                                 "serve and a viewer on this box.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, said in (("serve", "run the door"),
                       ("invite", "print an invite link: a sign-up for one new person"),
                       ("owner-link", f"print a sign-in link for the owner, good once within {CODE_MAX_S // 60} minutes"),
                       ("check", "check that the serve takes the door's signatures for the owner and for two people it "
                                 "invites, and that it keeps the two apart; prints one JSON line"),
                       ("forget", "forget the people the checks that wrote --made made, each by the id the file names "
                                  "and its check's label, after a check that was stopped before its own cleanup; "
                                  "prints one JSON line"),
                       ("people", "list the people the door's registry holds, by id, with whether a check made each "
                                  "and under which nonce but no other label, read from its file, so it answers while "
                                  "the door is stopped; prints one JSON line")):
        p = sub.add_parser(name, help=said)
        p.add_argument("--config", required=True, help="the door's private config file (mode 600)")
        if name in ("check", "forget"):
            p.add_argument("--made", required=name == "forget",
                           help="the file in which check writes its nonce before it asks the door for anyone, then "
                           "each person's id as the door makes them, and from which forget reads them")
        if name == "check":
            p.add_argument("--kernel", help="the kernel whose newest state each person stars, sees their own star on "
                           "and not the other's, and unstars again (default: the first the serve lists with a state); "
                           "with --personal, the owner's kernel that neither person may list or read (default: the "
                           "first the owner lists with a state that neither person lists)")
            p.add_argument("--personal", action="store_true",
                           help="for a serve with personal retention: check that the serve's own status names each "
                           "person as themselves and the owner as the root, that neither person lists or reads the "
                           "owner's kernel, and that the second person does not see the first one's star on a "
                           f"starting kernel both have, waiting up to {PERSONAL_WAIT_S} s for one")
        if name in ("invite", "owner-link"):
            p.add_argument("--base", default="", help="the door's address as a browser opens it, such as "
                           "https://HOST:PORT/PREFIX/lineinfo; without it the link starts at its path")
        if name == "invite":
            p.add_argument("--label", help="your note of whom the link is for")
            p.add_argument("--uses", type=_invite_uses, metavar=f"1..{INVITE_USES_MAX}",
                           help="how many people may sign up with the link, each with a login of their own (default 1)")
            p.add_argument("--days", type=int, default=7, choices=range(1, 8), metavar="1..7",
                           help="how long the link waits to be used (default 7)")
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    if a.cmd == "serve":
        srv = standalone_server(cfg)
        print(f"front door on 127.0.0.1:{cfg['port']}, in front of the serve on 127.0.0.1:{cfg['serve_port']} and "
              f"the viewer on 127.0.0.1:{cfg['viewer_port']}", flush=True)
        try:
            srv.serve_forever()
        except KeyboardInterrupt:
            pass
        return 0
    if a.cmd in ("check", "forget", "people"):
        try:
            out = (check(cfg, a.kernel, a.personal, a.made) if a.cmd == "check" else
                   forget_made(cfg, a.made) if a.cmd == "forget" else people_listing(cfg))
        except door_people.PeopleRefusal as exc:
            out = {"ok": False, "error": f"the person registry is refused ({exc.code})"}
        except (OSError, http.client.HTTPException) as exc:
            out = {"ok": False, "error": _no_answer(cfg, exc)}
        print(json.dumps(out, sort_keys=True), flush=True)
        return 0 if out["ok"] else 1
    base = a.base.strip().rstrip("/")
    if base and not re.fullmatch(r"https?://[^\s#?]+", base):
        print("front door: --base is the door's address as a browser opens it, such as https://HOST:PORT/PREFIX/lineinfo",
              file=sys.stderr)
        return 2
    if a.cmd == "invite":
        req = {"invite": True, "ttl_s": a.days * 86400, **({"label": a.label} if a.label is not None else {}),
               **({"uses": a.uses} if a.uses is not None else {})}
    else:
        req = {"owner": True, "ttl_s": CODE_MAX_S}
    try:
        status, res, _ = _fd()._call(cfg, "POST", "/_kg/api/login-code", req)
    except (OSError, http.client.HTTPException) as exc:
        print(f"front door: {_no_answer(cfg, exc)}", file=sys.stderr)
        return 1
    code = res.get("code")
    if status != 200 or not isinstance(code, str):
        print(f"front door: the door refused: {res.get('error') or f'HTTP {status}'}", file=sys.stderr)
        return 1
    if a.cmd == "invite":
        n = res.get("uses") if isinstance(res.get("uses"), int) else 1
        print(f"front door: an invite with which {'one person signs' if n == 1 else f'{n} people each sign'} up with "
              f"a username and a password of their own, within {a.days} days", file=sys.stderr)
        share = res.get("share_code")       # its short code (Tokens.short_signup), the same invite as the long one
        print(f"{base}{JOIN}#{share if isinstance(share, str) else code}")
    else:
        print(f"front door: a sign-in link for the owner, good once within {CODE_MAX_S // 60} minutes", file=sys.stderr)
        print(f"{base}/_kg/login#code={code}")
    return 0

