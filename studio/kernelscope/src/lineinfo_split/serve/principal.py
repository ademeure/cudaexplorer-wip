"""Who a request is, from its transport: the actor and the GPU queue line its runs join."""
from __future__ import annotations

import hashlib
import hmac
import ipaddress
import json
import os
import re
import sys
import time
from typing import Optional

ACTOR_HEADER = "X-KScope-Actor"
ACTOR_SIG_HEADER = "X-KScope-Actor-Sig"
ACTOR_TS_HEADER = "X-KScope-Actor-Ts"
# One proxy hop plus clock skew; short enough that a leaked header pair expires.
_ACTOR_SIG_WINDOW_S = 300
# A visitor with no account, as the door signs one of their few guest requests (studio/cloud/frontdoor.py
# Door._visitor_build): the tag of their network, its timestamp, and an HMAC-SHA256 of "visitor\n<ts>\n<tag>" under
# KSCOPE_ACTOR_KEY. A people front's guest relay reads them (serve/guests.py), and so does vouched, which leaves a
# request that carries them unchecked by name; resolve_actor never reads them, so they make nobody a person.
VISITOR_HEADER = "X-KScope-Visitor"
VISITOR_SIG_HEADER = "X-KScope-Visitor-Sig"
VISITOR_TS_HEADER = "X-KScope-Visitor-Ts"
VISITOR_HEADERS = (VISITOR_HEADER, VISITOR_SIG_HEADER, VISITOR_TS_HEADER)
_VISITOR_TAG = re.compile(r"n[0-9a-f]{16}")
_LOOPBACK_IPS = ("127.0.0.1", "::1", "::ffff:127.0.0.1")
# Where Linux lists the TCP sockets of the reader's network namespace, each with the uid of the account that made it
# (proc(5); /proc/net is a link to it, which a /proc mounted with subset=pid hides): the serve takes a loopback caller
# for its local person only when the caller's own socket there carries the serve's uid (loopback_peer_is_ours),
# because every account on the computer can reach a loopback port. The serve reads socket owners only there, so only
# on a Linux kernel (READS_SOCKET_OWNERS); elsewhere, as on macOS, every loopback caller counts as its own account.
# Module constants, so a test can point the table at one of its own and play another system.
PROC_NET = "/proc/self/net"


def reads_socket_owners() -> bool:
    """Whether the serve reads which account owns a socket on this system: on Linux, and on Android, whose Linux
    kernel gives every app its own uid (sys.platform is "android" there from Python 3.13)."""
    return sys.platform.startswith("linux") or sys.platform == "android"


READS_SOCKET_OWNERS = reads_socket_owners()
# The uid the table prints for every account the reader's user namespace does not map (user_namespaces(7)): a serve
# that runs as it cannot tell its own sockets from those (_carries_our_uid). A module constant, as the two above.
OVERFLOW_UID_FILE = "/proc/sys/kernel/overflowuid"
LOCAL_ACTOR_PRIORITY_ENV = "KSCOPE_LOCAL_ACTOR_PRIORITY"
# A serve behind a door (the self-host install) answers only
# what the door sends: another user on the same box can reach the loopback port too.
REQUIRE_PRINCIPAL_ENV = "KSCOPE_REQUIRE_PRINCIPAL"
# A serve with no door or gateway in front (no KSCOPE_ACTOR_KEY) takes a loopback caller of its own Unix account for its
# one local person, and its account's browser is such a caller for every page it has open. So that serve answers only
# a request made for this computer by name (LOOPBACK_HOSTS, on any port, so a forwarded port works), or for a name its
# operator listed here: a comma list such as "box.lan,100.64.0.7" for whoever reaches the serve by another name
# (foreign_request).
# A serve with the key checks a request this way when no door signature and no listed token vouches for it (vouched),
# unless it requires a principal and so refuses such a request anyway. What its door or gateway signs keeps the public
# Host or passes the page's Origin on, so it is not checked, and nor is the gateway's unsigned KernelBox bundle GET,
# whose path's secret is the capability (handler.py _named_or_refused). The ISA viewer reads the same list with copies of
# host_of and name_answered (sass-isa/viewer/server/config.py), which it may not import, so a change to how a name is
# read or matched changes both.
ALLOWED_HOSTS_ENV = "KSCOPE_ALLOWED_HOSTS"
LOOPBACK_HOSTS = ("127.0.0.1", "localhost", "[::1]")
# The mark of a request an agent asked for through the person's own page (Pair with an Agent: webui/kssession.js
# stamps every API request sent while the pair loop acts). It comes from the page, so a script can leave it off: it
# only lets an honest agent's work go behind people's own, at the GPU's queue, the capacity slots kept for people and
# the personal front's admission. It never raises a request's standing.
AGENT_HEADER = "X-KScope-Agent"


def principal_required() -> bool:
    """KSCOPE_REQUIRE_PRINCIPAL: "1" on, unset, "" or "0" off. Any other value is read as on, so
    a typo never opens the port."""
    raw = os.environ.get("KSCOPE_REQUIRE_PRINCIPAL", "").strip()
    return raw not in ("", "0")


def host_of(value) -> Optional[str]:
    """The name in a Host header's value, lower case and without its port ("[::1]" keeps its brackets): "" for an
    empty value, and None for a value of another shape."""
    m = re.fullmatch(r"(\[[^\]]*\]|[^:]*)(?::\d*)?", (value or "").strip().lower())
    return m.group(1) if m else None


def allowed_hosts() -> frozenset:
    """The names a serve answers its local person's requests for: LOOPBACK_HOSTS and each name KSCOPE_ALLOWED_HOSTS
    lists, read as a Host is, so an entry may carry a port and an IPv6 address goes in brackets, and kept without
    one trailing dot (name_answered)."""
    listed = ((host_of(name) or "").removesuffix(".") for name in os.environ.get(ALLOWED_HOSTS_ENV, "").split(","))
    return frozenset(LOOPBACK_HOSTS) | {name for name in listed if name}


def name_answered(name, allowed) -> bool:
    """Whether a Host's or an Origin's name (as host_of gives it) is one of `allowed` (allowed_hosts): a loopback
    name only as LOOPBACK_HOSTS spells it, and a listed name with or without one trailing dot ("box.lan." is the
    absolute spelling of "box.lan"). "localhost." and "127.0.0.1." are not loopback, because a browser may ask DNS
    for such a name, which could answer this computer's address for a page of another site. The ISA viewer matches
    the same setting by the same rule (sass-isa/viewer/server/config.py, name_answered)."""
    if not name:
        return False
    if name in LOOPBACK_HOSTS:
        return True
    bare = name.removesuffix(".")
    return bare in allowed and bare not in LOOPBACK_HOSTS


def foreign_request(method: str, headers, path: str = "") -> Optional[tuple]:
    """Why a serve refuses a request it takes for its local person, as (HTTP status, reply), or None for one it answers.

    421 for a Host that is not one of allowed_hosts, or more than one Host: a page of another site, made to resolve
    to this computer, asks with its own name. 403, on every method but GET and HEAD, for an Origin that is not a
    page at one of those names ("null" among them): a page of another site that posts here says where it is from.
    A browser sends no Origin with a GET or a HEAD it makes for another site's page, but it does say that the
    request is another site's (Sec-Fetch-Site: cross-site), so a GET or HEAD of the API (``path`` under /api/) that
    says so is refused with a 403 too: such a page could not read the reply, but it could still make the serve
    work, as /api/store_export packs the whole workspace. Another GET or HEAD is judged by its Host alone, so a link
    from another site still opens the page. A request with no Host, no Origin or no Sec-Fetch-Site is answered,
    because a browser sends them where they matter and a script sends what it likes. Each reply names what was
    refused, and its hint names KSCOPE_ALLOWED_HOSTS where listing a name there would allow the request."""
    allowed = allowed_hosts()
    own = "127.0.0.1, localhost or [::1]"
    way = (f"add the name to {ALLOWED_HOSTS_ENV}, a comma list, in the environment the serve is started with, and "
           "start it again")
    hosts = headers.get_all("Host") or []
    if len(hosts) > 1 or (hosts and not name_answered(host_of(hosts[0]), allowed)):
        named = "more than one Host" if len(hosts) > 1 else repr(hosts[0].strip()[:80])
        return 421, {"ok": False, "stage": "request", "code": "host_not_allowed",
                     "error": f"this serve answers a request like this one only when it was made for {own}, and this "
                              f"one was made for {named}",
                     "hint": ("send one Host" if len(hosts) > 1 else f"to reach the serve by another name, {way}")}
    if method in ("GET", "HEAD"):
        if (headers.get("Sec-Fetch-Site") or "").strip().lower() != "cross-site" or not _api_path(path):
            return None
        return 403, {"ok": False, "stage": "request", "code": "cross_site_api",
                     "error": "this serve answers its API only to its own pages and to programs, and a page of "
                              "another site sent this request",
                     "hint": "open the studio's own page, or call the API from a program, which sends no "
                             "Sec-Fetch-Site"}
    origins = headers.get_all("Origin") or []
    if not origins:
        return None
    page = re.fullmatch(r"https?://([^/?#]*)", origins[0].strip().lower()) if len(origins) == 1 else None
    if page is not None and name_answered(host_of(page.group(1)), allowed):
        return None
    named = "more than one Origin" if len(origins) > 1 else repr(origins[0].strip()[:80])
    return 403, {"ok": False, "stage": "request", "code": "origin_not_allowed",
                 "error": f"this serve takes a request like this one, other than a GET or a HEAD, only from a page at "
                          f"{own}, and this one came from a page at {named}",
                 "hint": (f"to use the serve from a page at another name, {way}" if page is not None else
                          "no setting allows a request that names more than one page, or a page that is not an "
                          "http or https site")}


def _api_path(path: str) -> bool:
    """Whether a request's path names the API, as it came or decoded once."""
    from urllib.parse import unquote
    raw = (path or "").split("?", 1)[0].split("#", 1)[0]
    return raw.startswith("/api/") or unquote(raw).startswith("/api/")


def one_person(srv) -> bool:
    """Whether ``srv`` serves one person only: a person's own serve (``srv.person``), or a serve that
    is not public and has no gateway key (KSCOPE_ACTOR_KEY), so its only human is the loopback one.
    Such a serve needs none of the rules that keep one person's work from another's: the cancel's
    owner (cancel.py:cancel_owner) and the cap of pending runs per person
    (run_pending.Registry.admit). A serve behind a gateway or door may sign several people, so it
    counts as shared even when it names its loopback caller (KSCOPE_LOCAL_ACTOR); its owner gets
    the same powers as an admin (KSCOPE_ADMINS), as studio/gateway/start.sh lists its one login."""
    return getattr(srv, "person", None) is not None or (
        not getattr(srv, "public", False) and not os.environ.get("KSCOPE_ACTOR_KEY"))


def unsigned(headers) -> bool:
    """True when the request carries neither a valid door signature nor a listed agent token.
    The address is not consulted, because the door and another local user share loopback."""
    return resolve_actor(headers, "") == "unknown"


def anonymous_bearer(headers, actor) -> Optional[str]:
    """Why a request that sent a bearer token is still nobody (``actor`` is ``unknown``): "empty" when
    the token is empty, "unlisted" when KSCOPE_ACTOR_TOKENS_JSON lists no such agent token; else None.
    The repo's .mcp.json sends ``Bearer ${KERNELSCOPE_MCP_TOKEN:-}`` (its headersHelper puts the owner's
    agent token in its place only at the box's own serve), which a Node client such as
    Claude Code (fetch normalizes header values) trims to ``Bearer`` when the variable is unset, so
    both spellings count as empty. resolve_actor reads that trimmed one as no header at all,
    so over loopback it is whoever the serve takes a loopback caller for (KSCOPE_LOCAL_ACTOR, else
    the local human with no gateway key, or human:public on a public serve without one), and
    anonymous where that is nobody (a gateway key). A request with a door header
    is judged by its signature alone, so it never counts."""
    if actor != "unknown" or headers.get(ACTOR_HEADER) is not None:
        return None
    auth = (headers.get("Authorization") or "").strip(" \t")
    if auth != "Bearer" and not auth.startswith("Bearer "):
        return None
    return "unlisted" if _bearer_token(auth) else "empty"


def _is_browser(headers) -> bool:
    """Every browser's User-Agent starts with ``Mozilla/``; scripts name themselves."""
    try:
        ua = headers.get("User-Agent") or ""
    except Exception:                          # noqa: BLE001 — odd mapping
        ua = ""
    return str(ua).startswith("Mozilla/")


def agent_tagged(headers) -> bool:
    """Whether the request carries AGENT_HEADER: the person's page sent it for their pairing agent."""
    try:
        return bool((headers.get(AGENT_HEADER) or "").strip())
    except Exception:                          # noqa: BLE001 — odd mapping
        return False


def gpu_priority_for_request(actor, headers, path: str = "") -> Optional[str]:
    """The KernelBox GPU queue line for this request's runs: None (interactive) for the
    person at the keyboard (a gateway-signed human, a loopback browser, a loopback script
    unless KSCOPE_LOCAL_ACTOR_PRIORITY=background), "background" for agents, unknown
    callers, every /mcp request and every request the person's page sent for their pairing agent
    (AGENT_HEADER), so agents never ride ahead of the human."""
    if path == "/mcp" or agent_tagged(headers):
        return "background"
    a = str(actor or "unknown")
    if a == "human:local":
        if _is_browser(headers):
            return None
        want = os.environ.get(LOCAL_ACTOR_PRIORITY_ENV, "").strip().lower()
        return "background" if want == "background" else None
    if a.startswith("human:"):
        return None
    return "background"


def placement_person(actor, *, signed_person: bool, browser: bool, from_loopback: bool,
                     agent_token: bool, via_mcp: bool, agent_tag: bool = False) -> bool:
    """Whether a request's GPU jobs wait for a Modal placement as long as a call may ask
    when it names no placement_wait_s: only a signed person (a ``human:<person>`` whose signature
    verified, ``takes_person_slots``) and the page at its own serve. The page is decided on the
    request's facts, never on the name the serve gives it (KSCOPE_LOCAL_ACTOR may call it
    ``human:the maintainer``): genuine loopback (``from_loopback``, never a public serve's), a browser's
    User-Agent, no Bearer token, not /mcp, and a principal the resolver named (behind a gateway,
    loopback is the proxy and the caller ``unknown``). A browser an agent automates on loopback is
    the page too, as it already takes the person's GPU line. A loopback script or curl,
    ``human:public``, ``human:gateway:*``, every /mcp request, every agent and every request the page
    sent for its pairing agent (``agent_tag``, AGENT_HEADER) get KernelBox's own allowance."""
    a = str(actor or "")
    if via_mcp or agent_token or agent_tag or a == "human:public" or a.startswith("human:gateway:"):
        return False
    if signed_person and a.startswith("human:"):
        return True
    return bool(from_loopback and browser and a not in ("", "unknown"))


def takes_person_slots(actor, headers, gpu_priority: Optional[str], via_mcp: bool = False,
                       front_named: bool = False) -> bool:
    """Whether this request may take a capacity slot kept for people (KSCOPE_PERSON_OPS) and go
    before every agent's waiter (rsi_core.fairq.FairGate): a person whose gateway or door signature
    verified (resolve_actor's ``X-KScope-Actor`` path, whatever their name), or, in a person's own
    serve, whom its front named under the serve's boot key (``front_named``, people.person_actor),
    at their page or a script under the same signature (the browser is not checked). Never an agent, an MCP request, a caller who is nobody, or a principal the serve
    names itself (the loopback ``human:local``, a public serve's ``human:public``, KSCOPE_LOCAL_ACTOR)."""
    try:
        signed = front_named or headers.get(ACTOR_HEADER) is not None
    except Exception:                          # noqa: BLE001 — odd mapping
        signed = False
    return (signed and gpu_priority is None and not via_mcp
            and str(actor or "").startswith("human:"))


# People with the admin role in fair turns (rsi_core.fairq): a comma list of user names (the door's or
# gateway's signed name, read as human:<name>) or principals such as agent:<id>. The launcher or the
# gateway writes it from its own user list; nothing a request sends can name an admin.
ADMINS_ENV = "KSCOPE_ADMINS"


def _actor_tokens() -> dict:
    try:
        agents = json.loads(os.environ.get("KSCOPE_ACTOR_TOKENS_JSON") or "{}").get("agents") or {}
    except (ValueError, AttributeError):
        return {}
    return agents if isinstance(agents, dict) else {}


def _signed_human(name: str) -> str:
    """The principal a user signed as ``name`` resolves to (resolve_actor): ``human:<name>``, except
    that a signed "local" is ``human:gateway:local``, never the loopback human, and on a serve with
    no gateway key the one local human is the loopback one."""
    n = name.strip()
    if n.lower() == "local":
        return "human:gateway:local" if os.environ.get("KSCOPE_ACTOR_KEY") else "human:local"
    return "human:" + n


def person_of(actor) -> Optional[str]:
    """The person a principal's work counts for in fair turns (rsi_core.fairq), as a principal: a
    human is themselves, an agent is its owner (``"owner": "<user>"`` in its KSCOPE_ACTOR_TOKENS_JSON
    entry, so its work counts against that person's share) or itself when none is listed, and an
    unknown caller, or the anonymous session principal of the removed no-retention serve, is nobody
    (None)."""
    a = str(actor or "")
    if not a or a in ("unknown", "human:session"):
        return None
    if a.startswith("agent:"):
        owner = agent_owner(_actor_tokens().get(a[len("agent:"):]))
        if owner is not None:
            return owner
    return a


def person_owned(rec) -> bool:
    """Whether an agent's KSCOPE_ACTOR_TOKENS_JSON entry names a person the front door signs in as its owner
    (``"owner": "guest-<id>"``). resolve_actor takes such a token for nobody, so whoever holds it, the studio's owner
    included, never works in that person's workspace; the self-host supervisor leaves one out of every start, and the door
    signs nothing in with it (studio/cloud/door_people.py:person_owned, the same rule)."""
    owner = rec.get("owner") if isinstance(rec, dict) else None
    return isinstance(owner, str) and owner.strip().startswith("guest-")


def _wire_bytes(sent: str) -> Optional[bytes]:
    """The bytes a header's value came in as, which http.client decoded as Latin-1, one character per byte, or None
    for a value with a character past U+00FF, which no header decodes to."""
    try:
        return sent.encode("latin-1")
    except UnicodeEncodeError:
        return None


def _header_is(expected: str, sent: str) -> bool:
    """Whether a signature header's value ``sent`` is ``expected``, the hex digest it must be, compared in constant
    time on the bytes that came on the wire (_wire_bytes). Any other value is no match, never an error
    (hmac.compare_digest raises on a str outside ASCII)."""
    wire = _wire_bytes(sent)
    return wire is not None and hmac.compare_digest(expected.encode("utf-8", "surrogatepass"), wire)


def _utf8_form(token: str) -> bytes:
    """A listed token's bytes as curl sends it."""
    return token.encode("utf-8", "surrogatepass")


def _latin1_form(token: str) -> Optional[bytes]:
    """A listed token's bytes as urllib and http.client send it (lineinfo_split/client.py among them), or None for a
    token with no Latin-1 form, which no such client can send."""
    try:
        return token.encode("latin-1")
    except UnicodeEncodeError:
        return None


def _token_entry(token: str) -> Optional[tuple]:
    """The (id, entry) of the agent whose KSCOPE_ACTOR_TOKENS_JSON entry lists ``token``, a Bearer token as its header
    sent it, or None. The header's bytes (_wire_bytes) are matched against every listed token's UTF-8 form first, and
    only then against each one's Latin-1 form, so where one listed token's Latin-1 bytes are another's UTF-8 bytes (a
    token "café" and its garbled copy "cafÃ©") they are the token they spell in UTF-8. Each compare is constant time
    (hmac.compare_digest), and no value raises."""
    wire = _wire_bytes(token)
    if wire is None:
        return None
    listed = [(aid, rec, rec["token"]) for aid, rec in _actor_tokens().items()
              if isinstance(rec, dict) and isinstance(rec.get("token"), str) and rec["token"]]
    for form in (_utf8_form, _latin1_form):
        for aid, rec, tok in listed:
            mine = form(tok)
            if mine is not None and hmac.compare_digest(mine, wire):
                return aid, rec
    return None


def listed_token(headers) -> bool:
    """Whether the request's Bearer token is one KSCOPE_ACTOR_TOKENS_JSON lists (_token_entry), whoever resolve_actor
    takes it for (a person_owned entry makes it nobody). Every listed token passes the account check (handler.py
    _own_account_or_refused)."""
    auth = headers.get("Authorization") or ""
    return auth.startswith("Bearer ") and _token_entry(_bearer_token(auth)) is not None


def _bearer_token(auth: str) -> str:
    """The token of an ``Authorization: Bearer <token>`` header, without the spaces and tabs around it, the only
    whitespace HTTP puts there. Not str.strip, which also takes the Latin-1 characters A0 and 85 that a token's last
    UTF-8 byte decodes to (the A0 that ends "città", say)."""
    return auth[len("Bearer "):].strip(" \t")


def agent_owner(rec) -> Optional[str]:
    """The person an agent's KSCOPE_ACTOR_TOKENS_JSON entry names as its owner, as a principal
    (``"owner": "<user>"``), or None when it names none."""
    owner = rec.get("owner") if isinstance(rec, dict) else None
    if isinstance(owner, str) and owner.strip():
        return _signed_human(owner)
    return None


def resolve_role(actor) -> Optional[str]:
    """"admin" when the principal's person is listed in KSCOPE_ADMINS, or is an agent whose own
    token entry says ``"role": "admin"``; an owned agent takes its owner's role. Else None."""
    person = person_of(actor)
    if person is None:
        return None
    names = [n.strip() for n in os.environ.get(ADMINS_ENV, "").split(",") if n.strip()]
    admins = {n if n.startswith(("human:", "agent:")) else _signed_human(n) for n in names}
    if person in admins:
        return "admin"
    if person.startswith("agent:"):
        rec = _actor_tokens().get(person[len("agent:"):])
        if isinstance(rec, dict) and rec.get("role") == "admin":
            return "admin"
    return None


def admins_named() -> bool:
    """Whether this serve names any admin: a user in KSCOPE_ADMINS, or an agent token whose entry says
    ``"role": "admin"``."""
    if any(n.strip() for n in os.environ.get(ADMINS_ENV, "").split(",")):
        return True
    return any(isinstance(rec, dict) and rec.get("role") == "admin" for rec in _actor_tokens().values())


def owns_gpu_pool(srv, actor) -> bool:
    """Whether ``actor`` may change the keep-warm window, whose idle time the serve's KernelBox bills
    its owner's Modal account for every run on that pool. That is:

    - an admin (resolve_role), anywhere but a person's own serve, which shares the owner's KernelBox;
    - on a serve with one person (one_person), that person, the loopback human; an agent there needs
      the admin role, as it needs it to stop the human's work (cancel.cancel_owner);
    - on a shared serve that names no admin at all (admins_named), any signed human, as before this
      rule, because such a serve cannot tell its owner from anyone else.

    A public serve's owner is always an admin, and the actor ``unknown`` never owns the pool."""
    a = str(actor or "unknown")
    if getattr(srv, "person", None) is not None:
        return False
    if resolve_role(a) == "admin":
        return True
    if not a.startswith("human:") or getattr(srv, "public", False):
        return False
    return one_person(srv) or not admins_named()


def fair_key_of(actor, addr: Optional[str] = None) -> "tuple[str, int]":
    """(key, weight) of this principal's turn at the serve's queues (rsi_core.fairq.fair_key); a
    caller who is nobody takes turns by its client address ``addr``, so two of them are not one."""
    from rsi_core import fairq
    return fairq.fair_key(person_of(actor), resolve_role(actor), addr)


def kbox_client_id(actor) -> Optional[str]:
    """The KernelBox client id (X-Kbox-Client) this principal's GPU calls carry, so KernelBox keeps
    each person apart: their own rate bucket and their own turn, on a token with sub-clients (the
    self-host install's, studio/cloud/selfhost/installer.py). A hash of the person (person_of), so
    an owned agent shares its owner's; stable across restarts and carrying nothing secret. None
    for nobody, whose calls keep the serve's own id."""
    person = person_of(actor)
    if person is None:
        return None
    # the salt of the principal's id before an agent counted as its owner, so a human's id is unchanged
    return "p-" + hashlib.sha256(b"kscope-principal\0" + person.encode("utf-8", "replace")).hexdigest()[:16]


def visitor_of(headers) -> Optional[str]:
    """The network tag of the visitor the door signed this request for (VISITOR_HEADER), or None for a request it
    did not sign as one: no visitor header, a tag not of the door's shape (door_seen.tags), a stale timestamp, or a
    signature that does not check under KSCOPE_ACTOR_KEY (_header_is, so one outside ASCII is no signature)."""
    tag = (headers.get(VISITOR_HEADER) or "").strip()
    ts = (headers.get(VISITOR_TS_HEADER) or "").strip()
    sig = (headers.get(VISITOR_SIG_HEADER) or "").strip()
    key = os.environ.get("KSCOPE_ACTOR_KEY") or ""
    if not (key and _VISITOR_TAG.fullmatch(tag) and _fresh(ts)):
        return None
    want = hmac.new(key.encode(), f"visitor\n{ts}\n{tag}".encode(), "sha256").hexdigest()
    return tag if _header_is(want, sig) else None


def _fresh(ts: str) -> bool:
    """Whether a signed request's timestamp header is a time in whole seconds within _ACTOR_SIG_WINDOW_S of now. ASCII
    digits only: str.isdigit takes a superscript two, which int() refuses, and a header decoded as Latin-1 can hold
    it (byte B2)."""
    return ts.isascii() and ts.isdigit() and abs(time.time() - int(ts)) <= _ACTOR_SIG_WINDOW_S


def resolve_actor(headers, client_ip: str) -> str:
    """The request's principal, from transport, never from the body.

    A gateway-signed ``X-KScope-Actor`` (HMAC-SHA256 of ``"<ts>\\n<user>"`` with
    KSCOPE_ACTOR_KEY, ts within _ACTOR_SIG_WINDOW_S; the format is shared with
    gateway/proxy.py) is ``human:<user>``; a Bearer token listed in KSCOPE_ACTOR_TOKENS_JSON
    is ``agent:<id>``, unless its entry names a person as its owner (person_owned), which makes
    it ``unknown``; a bare loopback caller is KSCOPE_LOCAL_ACTOR, else ``human:local``
    when no gateway key is set; anything else is ``unknown``.  Security-relevant: host
    python, plan trust grants, trust.local_python changes and the GPU line key on it.

    The loopback rule is for the serve's own Unix account only, because every account on the computer can
    reach a loopback port. So the handler passes ``client_ip`` as it is only for a program of that account
    (loopback_peer_is_ours), and no address for one of another account, which is then ``unknown`` here;
    a serve with no gateway key refuses that one with a 401 first (handler.py _own_account_or_refused)."""
    user = headers.get(ACTOR_HEADER)
    if user is not None:
        key = os.environ.get("KSCOPE_ACTOR_KEY") or ""
        sig = (headers.get(ACTOR_SIG_HEADER) or "").strip()
        ts = (headers.get(ACTOR_TS_HEADER) or "").strip()
        # a signature outside ASCII, or a timestamp of other digits, is no signature (_header_is, _fresh)
        if key and sig and _fresh(ts) and _header_is(
                hmac.new(key.encode(), f"{ts}\n{user}".encode(), "sha256").hexdigest(), sig):
            # human:local means genuine loopback only: a signed gateway user named
            # "local" from any address must not run plan python under trust=always.
            if user.strip().lower() == "local":
                return "human:gateway:local"
            return "human:" + user
        return "unknown"
    auth = headers.get("Authorization") or ""
    if auth.startswith("Bearer "):
        entry = _token_entry(_bearer_token(auth))
        if entry is None:
            return "unknown"
        aid, rec = entry
        return "unknown" if person_owned(rec) else "agent:" + str(aid)
    if client_ip in _LOOPBACK_IPS:
        named = local_actor()
        if named:
            return named
        if os.environ.get("KSCOPE_ACTOR_KEY"):
            # A gateway fronts this serve, so loopback means the proxy, not the local
            # human.
            return "unknown"
        return "human:local"
    return "unknown"


def local_actor() -> Optional[str]:
    """KSCOPE_LOCAL_ACTOR: who a loopback caller with no credential is on this serve, or None where it is unset."""
    return os.environ.get("KSCOPE_LOCAL_ACTOR") or None


def vouched(headers) -> bool:
    """Whether a door, a gateway or a listed token vouches for this request by its headers alone: an actor signature
    that checks or a listed agent token (resolve_actor names someone without the loopback rule), or a visitor
    signature that checks (visitor_of). A serve with KSCOPE_ACTOR_KEY that does not require a principal checks the
    names of every other request (handler.py _named_or_refused), because it takes such a request for
    KSCOPE_LOCAL_ACTOR or for ``unknown``, and either still reaches the compiler."""
    return resolve_actor(headers, "") != "unknown" or visitor_of(headers) is not None


def loopback_rule_decides(headers, client_ip: str) -> bool:
    """Whether resolve_actor takes this request's principal from its address alone: a loopback caller that sends no
    door header and no Bearer token."""
    return (client_ip in _LOOPBACK_IPS and headers.get(ACTOR_HEADER) is None
            and not (headers.get("Authorization") or "").startswith("Bearer "))


def loopback_names_someone() -> bool:
    """Whether the loopback rule takes a caller with no credential for someone on this serve: for KSCOPE_LOCAL_ACTOR,
    or, with no KSCOPE_ACTOR_KEY, for the local human. Not on a serve that requires a principal, which refuses such a
    caller first (handler.py _signed_or_refused). Elsewhere the rule names nobody, so the caller's account changes
    nothing and is not looked up."""
    return not principal_required() and (local_actor() is not None or not os.environ.get("KSCOPE_ACTOR_KEY"))


def is_loopback(host) -> bool:
    """Whether ``host`` is a loopback address: any of 127.0.0.0/8, ::1, or either of those IPv4-mapped. Any account
    may bind any of them, so the account check covers them all, while resolve_actor names the local person only for
    _LOOPBACK_IPS."""
    try:
        ip = ipaddress.ip_address(host)
    except (TypeError, ValueError):
        return False
    return ip.is_loopback or bool(ip.version == 6 and ip.ipv4_mapped and ip.ipv4_mapped.is_loopback)


def socket_table_readable(name: str = "tcp") -> bool:
    """Whether the serve can read PROC_NET/``name`` (tcp or tcp6). On Linux a table it cannot read (a chroot without
    /proc, a sandbox that hides it) makes every caller whose socket it lists another account's, which the serve says
    at its start (startup.account_check_warning)."""
    try:
        with open(os.path.join(PROC_NET, name), "rb") as table:
            table.readline()
        return True
    except OSError:
        return False


def _table_addresses(host: str, port: int) -> dict:
    """``host``:``port`` as each of PROC_NET's tables prints it, {"tcp": ..., "tcp6": ...}: each 32-bit word of the
    address in hex in this machine's byte order, then the port in hex (studio/cloud/door_peer.py:proc_address reads
    them the same way, in a unit this one may not import). An IPv4 address is in tcp6 too, as IPv4-mapped, and an
    IPv4-mapped one in tcp too, because a dual-stack listener's caller may hold a socket of either family."""
    ip = ipaddress.ip_address(host)
    v4 = ip if ip.version == 4 else ip.ipv4_mapped
    spelled = {"tcp6": ipaddress.IPv6Address(f"::ffff:{v4}") if ip.version == 4 else ip}
    if v4 is not None:
        spelled["tcp"] = v4

    def words(address) -> str:
        raw = address.packed
        return "".join(f"{int.from_bytes(raw[i:i + 4], sys.byteorder):08X}" for i in range(0, len(raw), 4))
    return {name: f"{words(a)}:{port:04X}" for name, a in spelled.items()}


def _table_row(name: str, local: str, remote: str) -> Optional[list]:
    """The fields of the first row of PROC_NET/``name`` whose local end is ``local`` and remote end ``remote``, and
    which has a file (its inode is not 0), read no further than that row. None when there is no such row or the
    table cannot be read.

    Each read() of the table gets about one page (4 KiB, some 27 rows), whatever it asks for, and the next read
    resumes a count of rows into a hash bucket, so a socket that closed in between makes the kernel skip a row
    (fs/seq_file.c, tcp_seek_last_pos). The 1 MiB buffer only keeps Python from asking for the 1 KiB a procfs file
    names as its block size. Under heavy churn a row can still be skipped, which fails closed, and _first_row looks
    a missing row up once more."""
    needle = f" {local} {remote} ".encode()
    try:
        with open(os.path.join(PROC_NET, name), "rb", buffering=1 << 20) as table:
            for line in table:
                if needle in line:
                    # sl, local, remote, state, queues, timer, retransmits, uid, timeout, inode
                    fields = line.split()
                    if len(fields) > 9 and fields[9] != b"0":
                        return fields
    except OSError:
        pass
    return None


def _first_row(ends: dict) -> Optional[list]:
    """The first row _table_row finds for the (local, remote) ends that each table spells ({name: ends}), read table
    by table, and then all once more, because a read can skip a row."""
    for _ in range(2):
        for name, (local, remote) in ends.items():
            row = _table_row(name, local, remote)
            if row is not None:
                return row
    return None


def overflow_uid() -> int:
    """The uid the kernel prints for an account that the reader's user namespace does not map
    (OVERFLOW_UID_FILE), or 65534, its default, when that cannot be read."""
    try:
        with open(OVERFLOW_UID_FILE) as uid:
            return int(uid.read().strip())
    except (OSError, ValueError):
        return 65534


# The TCP states (a table row's fourth field) of a socket that has not finished a handshake or only listens: SYN_SENT,
# SYN_RECV and LISTEN. No peer of a connection the serve accepted is in one, so such a row at a caller's ends is not
# its socket. One case it closes: a caller that closed normally and whose orphan timed out while the serve held its
# socket in CLOSE_WAIT, where a program of the serve's account connecting from the same port sits in SYN_SENT.
NEVER_A_PEER = (b"02", b"03", b"0A")


def _carries_our_uid(row) -> bool:
    """Whether a table row carries the serve's own uid. Never for a serve whose uid is the overflow uid, under which
    the table also lists every account its user namespace does not map, so that uid tells nobody apart."""
    ours = os.geteuid()
    return ours != overflow_uid() and row[7].isdigit() and int(row[7]) == ours


def loopback_peer_is_ours(client, server, inode) -> Optional[bool]:
    """Whether the program at the other end of a connection on this computer is one of the serve's own Unix account:
    True when it is, False when the caller's row carries another uid (or this account's, when that is the overflow
    uid), and None when the lookup found no answer, which a later lookup on the same connection may find (the
    handler keeps only True and False for the connection, _from_another_account). ``client`` is that end's (host,
    port), as the serve's connection names it, ``server`` the serve's own end (getsockname), and ``inode`` the inode
    of the serve's own socket (os.fstat). The caller's socket is the row of PROC_NET/tcp or tcp6 whose local end is
    ``client`` and remote end ``server``, looked for in tcp first, where an IPv4 socket's row is, then in tcp6; and
    it is ours when it carries os.geteuid() (_carries_our_uid) and the serve's own row, with the same two ends the
    other way round, read after it, carries ``inode``. The serve's row is looked for only in its own socket's table:
    tcp6 for an IPv6 socket, a dual-stack listener's included, which names an IPv4 caller by its IPv4-mapped address,
    and tcp for an IPv4 one. That binds the answer to this connection. A caller that resets its socket frees its
    port, and a program of the serve's account that a later connect gives the same port must not answer for it; but
    the reset takes the serve's socket out of the table for good, and the later connection's serve row has another
    inode. Read after the caller's row, the serve's row shows that this connection still held those ends when the
    caller's row was read. Each row is looked for once more when the first read misses it (_first_row). This fails
    closed: a table that cannot be read, an address it cannot spell, no inode, a missing row, a row with no file (a
    socket its program already let go of, which an older kernel prints as root's), a caller row in a state no peer
    of an accepted connection is in (NEVER_A_PEER) or a serve row with another inode is no answer. Off Linux
    (READS_SOCKET_OWNERS), where the serve reads no socket's owner, every caller is ours."""
    if not READS_SOCKET_OWNERS:
        return True
    try:
        theirs, ours, own = _table_addresses(*client[:2]), _table_addresses(*server[:2]), b"%d" % inode
        own_table = "tcp" if ipaddress.ip_address(server[0]).version == 4 else "tcp6"
    except (TypeError, ValueError):
        return None
    tables = [name for name in ("tcp", "tcp6") if name in theirs and name in ours]
    peer = _first_row({name: (theirs[name], ours[name]) for name in tables})
    if peer is None or peer[3] in NEVER_A_PEER:
        return None
    if not _carries_our_uid(peer):
        return False
    serving = _first_row({own_table: (ours[own_table], theirs[own_table])}) if own_table in tables else None
    return True if serving is not None and serving[9] == own else None


def own_listener_listed(host: str, port: int) -> bool:
    """Whether PROC_NET lists the serve's own listening socket at ``host``:``port`` under the serve's uid, the start-up
    check that loopback_peer_is_ours can find this account's sockets at all. Where it fails, callers on this computer
    may be taken for another account's, and the serve says so at its start (startup.account_check_warning). A row
    not found is looked for once more, as there."""
    try:
        version = ipaddress.ip_address(host).version
        name = "tcp" if version == 4 else "tcp6"
        local = _table_addresses(host, port)[name]
        anyone = _table_addresses("0.0.0.0" if version == 4 else "::", 0)[name]
    except (TypeError, ValueError):
        return False
    row = _first_row({name: (local, anyone)})
    return row is not None and _carries_our_uid(row)
