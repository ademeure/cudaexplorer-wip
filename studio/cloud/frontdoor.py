"""Authenticated HTTP routing for KernelScope and the ISA viewer.
Owner cookies require same-origin and CSRF checks for mutations; Bearer calls
retain token identity. Cookie signatures survive restarts but not token rotation.
Only Bearer API calls receive CORS headers; never forward client actor signatures.
Run alone (``python3 frontdoor.py serve --config FILE``, main), it fronts a serve and a viewer that
something else supervises, such as the host's behind its gateway.

This file is the module's face: the code lives in the _frontdoor_* modules beside it, and every name they
define is imported here, so `frontdoor.NAME` is what callers and tests use, as before the split."""
from __future__ import annotations

import json  # noqa: F401
import os  # noqa: F401
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler
from pathlib import Path  # noqa: F401

# The _frontdoor_* modules read this module's state as sys.modules["frontdoor"] (_frontdoor_consts._fd), whenever one
# of their functions runs. Run as a script this module is __main__, so it takes that name too, and a later
# `import frontdoor` (door_erase._say) gives this module, not a second one with its own KSCOPE, VIEWER and AUDIT_FILE.
# It takes the name at its last line, so a load that fails leaves no half-made module under it. A process holds one
# copy of those modules and so one door's state: a second copy of this file, loaded under another name, would have
# its functions read the first copy's state, so it is refused.
if sys.modules.get("frontdoor", sys.modules[__name__]) is not sys.modules[__name__]:
    raise ImportError(f"frontdoor is loaded already, and {__name__} would be a second copy that shares its state")

import door_challenge
import door_erase  # noqa: F401
import door_film
import door_invites  # noqa: F401
import door_load  # noqa: F401
import door_logins  # noqa: F401
from door_peer import peer_uid  # noqa: F401
import door_people  # noqa: F401
import door_preview  # noqa: F401
import door_room  # noqa: F401
import door_seen  # noqa: F401
import door_temporary  # noqa: F401
from lineinfo_split import first_words  # noqa: F401
import _frontdoor_consts  # noqa: F401
import _frontdoor_pages  # noqa: F401
from _frontdoor_admin import _DoorAdminMixin
from _frontdoor_auth import _DoorAuthMixin
from _frontdoor_consts import (
    ACCOUNT,
    ANSWERS_BUSY,
    ANSWERS_BUSY_CODE,
    BACKEND_START_WAIT_S,
    BACKEND_TIMEOUT_S,
    BODIES_BUSY,
    BODIES_BUSY_CODE,
    BODY_GRACE_S,
    BODY_MIN_RATE,
    BODY_PIECE,
    BODY_ROOM,
    BODY_ROOM_FREE,
    BODY_ROOM_PER_PERSON,
    BODY_ROOM_PER_SENDER,
    BODY_TOO_SLOW,
    BODY_TOO_SLOW_CODE,
    BUSY_HEADER,
    CLAIM_ARMS,
    CLAIM_ARMS_PER_NETWORK,
    CLAIM_BEGIN_S,
    CLAIM_COOKIE,
    CLAIM_GONE,
    CLAIM_KEEP_S,
    CLAIM_LOST,
    CLAIM_MADE,
    CLAIM_PAIR_HEADER,
    CLAIM_PENDING,
    CLAIM_REDEEMING,
    CLAIM_REVOKED_MAX,
    CLAIM_S,
    CLAIM_SPENT,
    CLAIMS_MAX,
    CLEAR_SITE,
    CLOSE_HEADER,
    CODE_MAX_S,
    CODE_S,
    CONSOLE,
    COOKIE,
    CSRF_HEADER,
    DISK_LOW,
    DOOR_KEYS,
    DOOR_MAX_CONNECTIONS,
    DOOR_NEEDS,
    DOOR_SCHEMA,
    FILM,
    FIRST_WORDS,
    FOREIGN_ASK,
    FORGET_CONFIRM,
    GATE,
    HERE,
    INVITE,
    INVITE_MAX_S,
    INVITE_OPENS,
    INVITE_REFUSED,
    INVITE_USES_MAX,
    INVITES,
    INVITES_USED,
    JOIN,
    KNOWN_COOKIE,
    KNOWN_S,
    KSCOPE,
    KSCOPE_BASE,
    LINE,
    LINE_ACTION,
    LINE_BUTTON,
    LINE_DEMO,
    LINE_HEADER,
    LINE_QUIET,
    LINE_REFUSED,
    LINE_REFUSED_FULL,
    LINE_REFUSED_OTHER,
    LINE_TAB,
    LINE_TEXT,
    LINE_TITLE,
    LINE_TOO_MANY,
    LINE_WELCOME,
    LOGOUT,
    LOGOUT_NONCE,
    MAX_BODY,
    NOT_HERE,
    OLD_VIEWER_BASE,
    OPEN_COMMAND,
    ORPHANS_CONFIRM,
    OTHER_SIGN_IN,
    OWNER_SUBJECT,
    PAGE_PERSON_HEADER,
    PAUSED_FILE,
    PERSON_INVITE_TRIES,
    PERSON_INVITES_LIMITED,
    PERSON_MAX_S,
    PRESENCE,
    PREVIEW_COOKIE,
    PREVIEW_MODES,
    PUBLIC_BUNDLE,
    PUBLIC_INVITE,
    PUBLIC_INVITE_PATH,
    PUBLIC_INVITE_S,
    PUBLIC_INVITE_SCHEMA,
    PUBLIC_LABEL,
    PUBLIC_PAGE,
    REGISTRATIONS,
    REMOVE_CONFIRM,
    SEAT_ENDS_HEADER,
    SEAT_LAST,
    SEAT_SOON,
    SEAT_TITLE,
    SEATS,
    SEATS_FULL,
    SESSION_S,
    SIGN_IN,
    SIGN_IN_LIMITED,
    SIGN_IN_WRONG,
    SIGN_OUTS_PER_HOUR,
    SIGN_UP_AGAIN,
    SIGN_UP_LIMITED,
    SIGN_UP_TRIES,
    SIGN_UPS_FULL,
    SIGN_UPS_PAUSED,
    SIGNED_OUT,
    SIGNED_OUT_MARGIN_S,
    SIGNED_OUT_MEANWHILE,
    STANDALONE_HINT,
    SUSPENDED,
    TEMPORARY,
    TEMPORARY_HEADER,
    UNREAD_DRAIN_S,
    UNREAD_IDLE_S,
    UNRECORDED_USE,
    VIEWER,
    VIEWER_BASE,
    VISITOR_ISA_AT_ONCE,
    VISITOR_ISA_BUSY,
    VISITOR_ISA_BUSY_CODE,
    VISITOR_ISA_FILES_AT_ONCE,
    VISITOR_ISA_FILES_PER_ADDRESS,
    VISITOR_ISA_LOOK_S,
    VISITOR_ISA_PER_ADDRESS,
    VISITOR_ISA_QUEUE,
    VISITOR_ISA_QUEUE_PER_ADDRESS,
    VISITOR_ISA_RELOADS,
    VISITOR_ISA_RELOAD_WINDOW_S,
    VISITOR_ISA_RETRIES,
    VISITOR_ISA_RETRY_S,
    VISITOR_ISA_WAIT_S,
    VISITOR_STATE_PATH,
    _DOT_SEGMENT,
    _DROP,
    _DROP_RESPONSE,
    _GZIP_WHOLE_MAX,
    _KINDS,
    _OWNER_ACTOR,
    _PRINTABLE,
    _SINGLE_SECURITY_HEADERS,
    _duplicate_security_header,
)
from _frontdoor_film import _DoorFilmMixin
from _frontdoor_http import (
    Hooks,
    _BackendConnection,
    _BackendSocket,
    _ClientGone,
    _digits,
    _page_poll,
)
from _frontdoor_pages import (
    ACCOUNT_HTML,
    CLAIM_NO_PAIR,
    CONSOLE_CSP_SERVED,
    CONSOLE_CSP_STATIC,
    CONSOLE_HEADERS,
    JOIN_HTML,
    LINE_HTML,
    LINE_LOST,
    LOGIN_HINT,
    LOGIN_HTML,
    LOGIN_TITLE,
    MADE_ELSEWHERE,
    NOT_FINISHED,
    NOT_PUBLIC,
    PAGE_HEADERS,
    _NAME_FORM,
    _NAME_SUBMIT,
    _TOKEN_FORM,
    _TOKEN_SUBMIT,
    _q,
    console_page,
    login_page,
)
from _frontdoor_preview import _DoorPreviewMixin, _span  # noqa: F401
from _frontdoor_proxy import BodyRoom, _DoorProxyMixin
from _frontdoor_server import (
    CHECK_LABEL,
    PERSONAL_WAIT_S,
    PortNotOurs,
    _CheckFailed,
    _Server,
    _UidCheckedHooks,
    _a_kernel,
    _call,
    _clean_up,
    _logins_of,
    _own_marks,
    _own_star,
    _private_text,
    check,
    forget_made,
    free_gib,
    load_config,
    made_ids,
    made_nonces,
    made_person,
    main,
    make_server,
    owner_actor_problem,
    people_listing,
    reread_signed_out,
    serve_in_thread,
    show_film,
    show_preview,
    standalone_server,
)
from _frontdoor_signup import _DoorSignupMixin
from _frontdoor_tokens import (
    ClaimTable,
    Tokens,
    _object,
    _session_digest,
    _shim,
    _spent_and_listed,
    _utc,
    _visitor_isa_give,
    _visitor_isa_take,
    _visitor_retry,
    _write_private_json,
    audit,
    load_invite_counts,
    load_invites,
    load_invites_used,
    load_public_invite,
    load_signed_out,
    short_id,
    signin_page,
)

# Mutable/monkeypatchable runtime state kept directly on the facade module.
_VISITOR_ISA = threading.BoundedSemaphore(VISITOR_ISA_AT_ONCE)
_VISITOR_ISA_HELD: dict = {}            # address -> the turns it holds, under _VISITOR_ISA_MU
_VISITOR_ISA_FILES = threading.BoundedSemaphore(VISITOR_ISA_FILES_AT_ONCE)   # turns of the viewer's scripts and styles
_VISITOR_ISA_FILES_HELD: dict = {}      # address -> the turns of those it holds, under _VISITOR_ISA_MU
# address ('' on a door that cannot tell clients apart) -> its reads that wait for a turn, the address's or the
# door's, under _VISITOR_ISA_MU
_VISITOR_ISA_WAITING: dict = {}
_VISITOR_ISA_MU = threading.Condition()  # notified as an address gives a turn back, and as a read stops waiting
AUDIT_FILE: "Path | None" = None


class Door(
    _DoorProxyMixin,
    _DoorPreviewMixin,
    _DoorFilmMixin,
    _DoorAuthMixin,
    _DoorSignupMixin,
    _DoorAdminMixin,
    BaseHTTPRequestHandler,
):
    """HTTP request handler for KernelScope and the ISA viewer.

    Routes public preview, sign-up/invites (Tokens.mint_signup), sessions (_slide_owner_session),
    temporary accounts (_temporary), owner actions (_more_invites, _erase_own), and streaming proxy.
    """

    guest_codes = False
    people: "door_people.People | None" = None      # the person registry, on a guest door that keeps one
    logins: "door_logins.Logins | None" = None      # usernames and password hashes, beside a writable registry
    fails: "door_logins.Fails | None" = None        # failed sign-ins and taken names, by address
    token_fails: "door_logins.Fails | None" = None  # wrong owner tokens, by network (_token_try)
    name_tries: "door_logins.NameTries | None" = None    # wrong passwords by username and where they come from
    challenges: door_challenge.Challenges
    signups: "door_logins.Signups | None" = None    # the limits on successful sign-ups (make_server)
    signup_free_gib = 0                              # the free disk, in GiB, under which no account is made (0: no floor)
    suspended: "door_people.Suspended | None" = None    # the people the owner suspended, beside a registry
    suspend_lock = threading.Lock()                  # held through a suspension or a resume (_suspend)
    max_people = 0                                   # the accounts the studio takes in all (0: no cap)
    max_people_per_day = 0                           # and within any 24 hours (0: no cap)
    person_invites = 0                               # the invites each person may make (0: none; door_invites.py)
    ledger: "door_invites.Ledger | None" = None      # their count, beside a writable registry (PERSON_INVITES)
    invite_tries: "door_logins.Fails | None" = None  # each person's makes and withdrawals, by the hour
    seen_key: "bytes | None" = None                  # door_seen's tag key, beside a writable registry
    erasing: "door_erase.Erasing | None" = None      # the pending erases, on a door whose hooks erase people
    temporary: "door_temporary.Temporary | None" = None  # the temporary people, on a door that erases people
    temporary_offered = False                        # whether visitors may make one (make_server's temporary_accounts)
    # held while a keep writes its login and while the sweep looks and deletes, so the sweep never deletes an account
    # whose login is being written (Door._account, Door._expire_temporary)
    keeping: "threading.Lock | None" = None
    forwarded_for = False                            # a proxy on this box writes X-Forwarded-For (make_server)
    sheds_load = False                               # it refuses new accounts and visitors' builds while busy (_busy)
    preview: "door_preview.Snapshot | None" = None  # what a visitor with no sign-in may read (show_preview)
    preview_mode = "public"                          # which visitors may read it, one of PREVIEW_MODES
    preview_closed: "door_preview.Snapshot | None" = None  # the preview saying "closed", while sign-ups are paused
    registration = "open"                            # who may register, one of REGISTRATIONS (show_preview)
    invite_opens = "preview"                         # what an invite's link opens, one of INVITE_OPENS (show_preview)
    registration_contact = ""                        # with "invite", the owner's line on how to ask for an invite
    room: "door_room.Room | None" = None             # the seats, on a door that keeps people (make_server's seats)
    line_preview: "door_preview.Snapshot | None" = None   # the preview as a person waiting for a seat sees it
    shown_with: "tuple | None" = None                # show_preview's last arguments, which show_film marks pages from
    marking = threading.Lock()                       # held while the preview's pages are marked (show_preview, show_film)
    film: "door_film.Film | None" = None             # the Welcome's film every reader may get (show_film, Door._film)
    film_turns = door_film.Turns()                   # the film's answers' turns; make_server gives each door its own
    film_check: "door_film.Check | None" = None      # the check of the film's folder, on a door given one (make_server)
    _fresh_cookie: "tuple[str, str] | None" = None  # (Set-Cookie value, whose session) re-issued with this reply
    _cache_control = ""                             # the Cache-Control this reply sent so far
    _said_connection = False                        # this reply sent its own Connection header
    _said_referrer = False                          # this reply sent its own Referrer-Policy header
    _continue_owed = False                          # this request's client waits for 100 Continue (handle_expect_100)
    _body_taken = 0                                 # the bytes of this request's body read so far (_read)
    _unread = 0                                     # the declared bytes of a body a reply left unread (_unread_closes)
    _rfile_spent = False                            # a read of rfile timed out, so rfile reads no more (finish)
    _seat_ends: "int | None" = None                 # this reply's SEAT_ENDS_HEADER, for a warned seat (_unseated)
    bundle_token = None
    protocol_version = "HTTP/1.1"
    # Every reply leaves as two sends, its headers and then its body. With Nagle on, the body waits
    # for the browser's ACK of the headers, which a browser in its delayed-ACK state holds for 40 ms,
    # so a proxied POST from a Chromium page finished 40 to 46 ms after the serve had answered it.
    disable_nagle_algorithm = True
    timeout = 300                  # a stalled client frees its thread
    server_version = "kg-frontdoor"
    sys_version = ""
    tokens: Tokens = None          # set by make_server
    hooks: Hooks = None
    actor_key: bytes = b""
    used_codes: dict = {}
    used_lock = threading.Lock()
    invites_used: dict = {}              # sha256 of a spent invite code -> its expiry, as INVITES_USED holds them
    invites: dict = {}                   # the invites this door minted, as INVITES holds them (load_invites)
    invite_counts: dict = {}             # sha256 of a sign-up invite with uses left -> [uses so far, its expiry]
    public_invite: dict = {}             # the public invite, as PUBLIC_INVITE holds it; {} where the owner set none
    public_lock = threading.Lock()       # one change of the public invite at a time (_public_set)
    signed_out: dict = {}                # sha256 of an ended session's subject -> when to forget it (SIGNED_OUT)
    signed_out_dir = None                # where a door without a registry keeps SIGNED_OUT (make_server)
    signed_out_read_only = False         # whether this door only reads that file (make_server)
    signed_out_lock = threading.Lock()
    sign_outs: dict = {}                 # person id -> (sign-outs this hour, when the hour began)
    claim_table = ClaimTable()           # the sign-up claims (CLAIM_COOKIE); make_server gives each door its own
    login_html = b""                   # make_server's page; empty means login_page()
    signin_html = b""                    # make_server's page for a door that keeps logins (signin_page)
    forwarded_proto = "https"
    owner_actor = OWNER_SUBJECT          # the user the owner is signed as at the serve (make_server)
    open_command = OPEN_COMMAND          # what prints a new owner sign-in link where the studio runs (make_server)

    do_HEAD = do_POST = do_PUT = do_PATCH = do_DELETE = _DoorAuthMixin.do_GET


if sys.modules.setdefault("frontdoor", sys.modules[__name__]) is not sys.modules[__name__]:    # see the top
    raise ImportError("a module that frontdoor imports imported it by name while it loaded, and so made a second copy")
if __name__ == "__main__":
    sys.exit(main())
