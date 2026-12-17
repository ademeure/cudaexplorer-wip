"""Process-tree management, Child lifecycle, loopback HTTP, and port readiness checks for the cudaexplorer command (kernelgod.py)."""
from __future__ import annotations

import hmac
import json
import os
import re
import signal
import subprocess
import sys
from pathlib import Path

import door_backup
import door_people

import installer
from _kg_common import (
    _kg, SERVE_SCHEMA, VIEWER_MARKS, DOOR_MARK, CREDENTIAL_HEADERS, GUEST_PREFIX, LOOPBACK_LISTEN, PROBE_CLIENT,
)


def become_subreaper() -> bool:
    """Orphans of our children (the serve's op workers call setsid, so they leave its group)
    are reparented to this process instead of init, so the final stop can find them. Linux only;
    a failure leaves things as they were."""
    try:
        import ctypes
        _kg()._SUBREAPER = ctypes.CDLL(None, use_errno=True).prctl(36, 1, 0, 0, 0) == 0   # PR_SET_CHILD_SUBREAPER
    except (OSError, AttributeError):
        _kg()._SUBREAPER = False
    return _kg()._SUBREAPER


def _proc_table() -> dict:
    """pid -> (ppid, state) for every process /proc shows."""
    out = {}
    for name in os.listdir("/proc"):
        if not name.isdigit():
            continue
        try:
            s = Path(f"/proc/{name}/stat").read_text()
        except OSError:
            continue
        rest = s[s.rfind(")") + 2:].split()
        out[int(name)] = (int(rest[1]), rest[0])
    return out


def descendants(root: int) -> list:
    """The live (not zombie) processes whose parent chain reaches ``root``."""
    table = _kg()._proc_table()
    kids: dict = {}
    for pid, (ppid, _st) in table.items():
        kids.setdefault(ppid, []).append(pid)
    out, todo = [], [root]
    while todo:
        for k in kids.get(todo.pop(), ()):
            out.append(k)
            todo.append(k)
    return [p for p in out if table.get(p, (0, "Z"))[1] != "Z"]


def reap_orphans() -> None:
    """Reap the zombies reparented to us (as subreaper); never a pid a Popen of ours reaps."""
    if not _kg()._SUBREAPER:
        return
    me = os.getpid()
    for pid, (ppid, st) in _kg()._proc_table().items():
        if ppid == me and st == "Z" and pid not in _kg()._OWN:
            try:
                os.waitpid(pid, os.WNOHANG)
            except ChildProcessError:
                pass


def _kill(pid: int, sig: int) -> None:
    try:
        os.kill(pid, sig)
    except (ProcessLookupError, PermissionError):
        pass


def kill_descendants(term_s: "float | None" = None) -> list:
    """SIGTERM every process still under this one, then SIGKILL what is left after ``term_s``
    (DESCENDANT_WAIT_S): exact PIDs from /proc, re-read on each pass. Returns the pids it
    signalled."""
    term_s = _kg().DESCENDANT_WAIT_S if term_s is None else term_s
    me = os.getpid()
    hit: set = set()
    end = _kg().time.monotonic() + term_s
    while True:
        _kg().reap_orphans()
        left = _kg().descendants(me)
        if not left:
            return sorted(hit)
        late = _kg().time.monotonic() >= end
        for p in left:
            if late or p not in hit:
                _kg()._kill(p, signal.SIGKILL if late else signal.SIGTERM)
                hit.add(p)
        if late and _kg().time.monotonic() >= end + 5:
            return sorted(hit)
        _kg().time.sleep(0.05)


class Child:
    def __init__(self, name: str, argv: list, cwd: Path, env: dict, log: Path):
        self.name, self.argv, self.cwd, self.env, self.log = name, argv, cwd, env, log
        self.proc: "subprocess.Popen | None" = None
        self.starts = 0
        self.started_at = 0.0         # time.monotonic() at the last start
        self.next_start_at = 0.0      # when the monitor loop starts it; None while it runs
        self.backoff = 0.0            # the delay before the last restart, in seconds
        self.gone = True              # its group is known empty, so its id is never signalled

    def start(self) -> None:
        self.log.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(self.log, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
        with os.fdopen(fd, "ab") as out:
            out.write(f"--- {_kg().time.strftime('%Y-%m-%dT%H:%M:%SZ', _kg().time.gmtime())} start {self.starts + 1}\n".encode())
            out.flush()
            self.proc = subprocess.Popen(self.argv, cwd=self.cwd, env=self.env, stdout=out,
                                         stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                         start_new_session=True)
        _kg()._OWN.add(self.proc.pid)
        self.gone = False
        self.starts += 1
        self.started_at = _kg().time.monotonic()
        self.next_start_at = None

    def alive(self) -> bool:
        if self.proc is None:
            return False
        if self.proc.poll() is None:
            return True
        _kg()._OWN.discard(self.proc.pid)
        return False

    def group_alive(self) -> bool:
        """Any process is left in the child's group (its leader may have exited already)."""
        if self.proc is None or self.gone:
            return False
        self.alive()                  # reaps the leader, whose zombie would count
        _kg().reap_orphans()
        try:
            os.killpg(self.proc.pid, 0)
            return True
        except ProcessLookupError:
            # empty, so the id may be reused by an unrelated group from now on
            self.gone = True
            return False
        except PermissionError:
            return True

    def signal(self, sig: int) -> None:
        if self.proc is None or self.gone:
            return
        try:
            os.killpg(self.proc.pid, sig)   # start_new_session: the group is the child's own pid
        except (ProcessLookupError, PermissionError):
            pass

    def wait_gone(self, deadline: float) -> bool:
        while self.group_alive():
            if _kg().time.monotonic() >= deadline:
                return False
            _kg().time.sleep(0.05)
        return True

    def stop(self) -> None:
        """SIGTERM the child's process group, even when its leader has exited, wait until the
        group is empty, then SIGKILL what is left."""
        if not self.group_alive():
            return
        self.signal(signal.SIGTERM)
        if not self.wait_gone(_kg().time.monotonic() + _kg().STOP_WAIT_S):
            self.signal(signal.SIGKILL)
            self.wait_gone(_kg().time.monotonic() + 5)


# --- readiness -------------------------------------------------------------------------------

class PortNotOurs(ConnectionError):
    """A request that carries a credential was not sent: it named a host other than 127.0.0.1, a redirect sent it
    to another port, or the socket that took its connection is not this user's (loopback_open)."""


def carries_credential(req) -> bool:
    return any(name.lower() in CREDENTIAL_HEADERS for name, _ in req.header_items())


def _loopback_opener():
    """urllib's opener for loopback_open, made once: no proxy, a connection that checks its other end before it
    sends a request that carries a credential, and a redirect that keeps such a request on its own port."""
    if _kg()._LOOPBACK_OPENER is not None:
        return _kg()._LOOPBACK_OPENER
    import http.client
    import urllib.parse
    import urllib.request

    class Connection(http.client.HTTPConnection):
        def __init__(self, *a, credential=False, **k):
            super().__init__(*a, **k)
            self.credential = credential

        def connect(self):
            super().connect()
            uid = _kg().peer_uid(self.sock) if self.credential else os.getuid()
            if uid != os.getuid():
                self.sock.close()
                self.sock = None
                raise _kg().PortNotOurs(
                    f"the program that took the connection to port {self.port} is not this user's, so its credential "
                    "is not sent; stop that program, or start the studio on another port" if uid is not None else
                    f"this box's socket tables do not show who took the connection to port {self.port} (or it was "
                    "closed at once), so its credential is not sent")

    class Handler(urllib.request.HTTPHandler):
        def http_open(self, req):
            return self.do_open(Connection, req, credential=_kg().carries_credential(req))

    def origin(req):
        url = urllib.parse.urlsplit(req.full_url)
        try:
            return url.scheme, url.hostname, url.port
        except ValueError:                    # a port that does not parse names no port of ours
            return None

    class Redirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, req, fp, code, msg, headers, newurl):
            new = super().redirect_request(req, fp, code, msg, headers, newurl)
            # urllib copies every header to the new URL, the owner token too, so such a request follows a redirect
            # only on its own port (the door's /viewer to /isa/, or to /viewer/ on an older door), where the connection
            # checks its other end again
            if new is not None and _kg().carries_credential(new) and (origin(new) or ()) != origin(req):
                fp.close()
                raise _kg().PortNotOurs(f"port {origin(req)[2]} redirected a request that carries a credential to another "
                                  "address, so it is not sent there")
            return new

        def http_error_302(self, req, fp, code, msg, headers):
            try:
                return super().http_error_302(req, fp, code, msg, headers)
            except ValueError as exc:         # a Location urllib cannot parse, such as http://[::1/
                fp.close()
                raise _kg().PortNotOurs(f"port {origin(req)[2]} redirected to a Location that cannot be read ({exc}), so "
                                  "the request is not sent there") from None
        http_error_301 = http_error_303 = http_error_307 = http_error_308 = http_error_302
    _kg()._LOOPBACK_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}), Handler, Redirect)
    return _kg()._LOOPBACK_OPENER


def loopback_open(req, timeout: float):
    """urlopen for ``req``, a request to one of our loopback ports. It never uses a proxy: urllib's default
    opener takes http_proxy, https_proxy and all_proxy from the environment and, unless no_proxy names the host,
    sends even a request for 127.0.0.1 there, with whatever token it carries. A request that carries a credential
    goes only to 127.0.0.1, and only once its connection's other end is this user's (peer_uid), so a program of
    another user's that took the port while the studio was stopped or restarting gets nothing; nor does one that
    a redirect points to. When nothing listens it fails as a refused connection, as any request does."""
    import urllib.parse
    if _kg().carries_credential(req):
        url = urllib.parse.urlsplit(req.full_url)
        if url.scheme != "http" or url.hostname != "127.0.0.1":
            raise _kg().PortNotOurs(f"{url.scheme}://{url.hostname} is not 127.0.0.1, so its credential is not sent")
    return _kg()._loopback_opener().open(req, timeout=timeout)


def no_answer(port: int, exc: BaseException) -> str:
    """Why a command that sends the owner token got no answer from the studio on ``port``."""
    why = getattr(exc, "reason", exc)           # urllib wraps what the connection raised in a URLError
    if isinstance(why, _kg().PortNotOurs):
        return f"the request did not go to the studio: {why}"
    return f"the studio does not answer on port {port} ({exc}); `cudaexplorer start` first"


def say_no_answer(port: int, exc: BaseException) -> None:
    print(f"cudaexplorer: {_kg().no_answer(port, exc)}", file=sys.stderr)


def http(url: str, headers=None, data: "bytes | None" = None, timeout: float = 10):
    """(status, body) for a request to one of our loopback ports; an HTTP error is a status."""
    import urllib.error
    import urllib.request
    req = urllib.request.Request(url, data=data, headers=headers or {})
    try:
        with _kg().loopback_open(req, timeout) as r:
            return r.status, r.read(8 << 20)
    except urllib.error.HTTPError as e:
        return e.code, e.read(1 << 16)


def signed_owner(actor_key: str, user: str = "owner") -> dict:
    """The headers frontdoor.py:Door._proxy signs an owner request to the serve with: the serve
    (KSCOPE_REQUIRE_PRINCIPAL=1) refuses a request without them, whatever its address. ``user``
    names another actor, as the owner console's own calls do (Supervisor.console_actor)."""
    ts = str(int(_kg().time.time()))
    return {"X-KScope-Actor": user, "X-KScope-Actor-Ts": ts,
            "X-KScope-Actor-Sig": hmac.new(actor_key.encode(), f"{ts}\n{user}".encode(), "sha256").hexdigest()}



def guest_owned_agents(agents: dict) -> "dict[str, str]":
    """agent id -> person id, for each agent token whose ``owner`` is ``guest-<id>``."""
    out = {}
    for aid, rec in (agents or {}).items():
        owner = rec.get("owner") if isinstance(rec, dict) else None
        if isinstance(owner, str) and owner.strip().startswith(GUEST_PREFIX):
            out[str(aid)] = owner.strip()[len(GUEST_PREFIX):]
    return out


def load_people(door_dir: Path, shared: bool, read_only: bool = False) -> "door_people.People | None":
    """The front door's person registry in ``door_dir``, made private (mode 700, people.json 600),
    or None when there is none. A shared studio makes the directory; any studio reads a registry
    that is there (an install that turns --page-only off keeps its people). A registry that cannot
    be read or made private refuses the start: starting empty would give every person a new id, and
    their workspaces would be orphaned."""
    try:
        if not door_people.secure_people_dir(door_dir, create=shared and not read_only):
            return door_people.People(door_dir, read_only=True) if shared and read_only else None
        return door_people.People(door_dir, read_only=read_only)
    except door_people.PeopleRefusal as exc:
        # a person's agent token never blocks moving it aside, because no start gives one to a child
        # (without_person_agents)
        print(f"cudaexplorer: the front door's person registry is refused ({exc.code}: {exc}), so nothing "
              "was started: put back a good copy, or move it aside to start with no people (each person "
              "then needs a new link, and their old workspaces are orphaned)", file=sys.stderr, flush=True)
        raise SystemExit(_kg().EX_CONFIG)


def without_person_agents(agents: dict) -> "tuple[dict, str | None]":
    """The agent tokens the studio's children are given, and a warning naming those left out, or None. An agent whose
    ``owner`` names a person (``guest-<id>``, door_people.person_owned) would let whoever holds its token, the owner
    included, work in that person's workspace, so no agent token may be a person's: such a token is left out (the
    door and the serve refuse one too), and the studio still starts, because an install may keep one from before
    2026-12-07, when they were allowed. Every other owner (``owner``, none) is as before
    (serve/principal.py:person_of)."""
    owned = dict(sorted(_kg().guest_owned_agents(agents).items()))
    if not owned:
        return dict(agents or {}), None
    kept = {aid: rec for aid, rec in agents.items() if str(aid) not in owned}
    named = ", ".join(f"{aid!r} (owned by 'guest-{pid}')" for aid, pid in owned.items())
    return kept, (f"agent {named} in {_kg().config_dir() / 'studio.json'} is left out: no agent token may be a "
                  "person's, because whoever holds it, you included, would work in that person's workspace. Set its "
                  "owner to \"owner\", or remove it")


# the listening addresses a request to 127.0.0.1 can reach, as /proc/net/tcp{,6} spell them:

_V6_ANY = "00000000000000000000000000000000"


def listener_uids(port: int) -> "set | None":
    """The uids of the sockets that listen on ``port`` where a request to 127.0.0.1 lands, from
    /proc/net/tcp and tcp6. None when neither table can be read."""
    seen, v4_uids, v6_uids, v6_any_uids = False, set(), set(), set()
    for name in ("/proc/net/tcp", "/proc/net/tcp6"):
        try:
            rows = Path(name).read_text().splitlines()[1:]
        except OSError:
            continue
        seen = True
        for row in rows:
            f = row.split()            # sl, local, remote, state (0A: listening), queues, timer, retrans, uid
            if len(f) <= 7 or f[3] != "0A":
                continue
            addr, _, hexport = f[1].rpartition(":")
            addr_u = addr.upper()
            if int(hexport, 16) != port or addr_u not in LOOPBACK_LISTEN:
                continue
            uid = int(f[7])
            if name == "/proc/net/tcp":
                v4_uids.add(uid)
            elif addr_u == _V6_ANY:
                # Linux refuses a dual-stack [::] listener a port that has an IPv4 listener (and the other way
                # round, at bind and again at listen), so a [::] listener beside one on 127.0.0.1 or 0.0.0.0 is
                # IPv6-only, and no request to 127.0.0.1 reaches it. It counts only with no IPv4 listener.
                v6_any_uids.add(uid)
            else:
                v6_uids.add(uid)
    if not seen:
        return None
    uids = v4_uids | v6_uids
    return uids if v4_uids else (uids | v6_any_uids)


def port_is_ours(port: int) -> bool:
    """Every socket a request to 127.0.0.1:``port`` can reach runs as this user. A signed
    request is sent only then: another user who took the port while the serve restarted would
    get a replayable owner signature. A box that hides its socket tables gets none either."""
    uids = _kg().listener_uids(port)
    return bool(uids) and uids == {os.getuid()}


def _probe(fn) -> bool:
    try:
        return bool(fn())
    except Exception:                 # noqa: BLE001 - not answering, or answering wrong, is "not ready"
        return False


def serve_ready(base: str, headers: dict) -> bool:
    """The serve's own status reply, with the keys it always sends; another program answers
    with something else."""
    def check():
        code, body = _kg().http(base + "/api/status", headers)
        st = json.loads(body) if code == 200 else None
        return isinstance(st, dict) and st.get("schema") == SERVE_SCHEMA and "serve_mode" in st
    return _kg()._probe(check)


def viewer_ready(base: str, headers=None) -> bool:
    def check():
        code, body = _kg().http(base + "/", headers)
        return code == 200 and any(mark in body for mark in VIEWER_MARKS)
    return _kg()._probe(check)


def door_ready(port: int, door_id: str) -> bool:
    """This supervisor's door: its sign-in page carries the id the supervisor made at start."""
    def check():
        code, body = _kg().http(f"http://127.0.0.1:{port}/_kg/login")
        return code == 200 and DOOR_MARK.format(door_id).encode() in body
    return _kg()._probe(check)


def kbox_ready(port: int, token: str) -> bool:
    """KernelBox answers an MCP initialize with its serverInfo, for our own token. The token goes
    only to a port this user listens on (port_is_ours), so another user who took the port while
    KernelBox restarted gets nothing."""
    if not _kg().port_is_ours(port):
        return False

    def check():
        import urllib.request
        body = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {
            "protocolVersion": "2025-03-26", "capabilities": {},
            "clientInfo": {"name": "kernelgod-ready", "version": "1"}}}).encode()
        url = f"http://127.0.0.1:{port}/mcp"
        hdr = {"Authorization": f"Bearer {token}", "Content-Type": "application/json",
               "Accept": "application/json, text/event-stream"}
        ok, sid = False, None
        with _kg().loopback_open(urllib.request.Request(url, data=body, headers=hdr), 10) as r:
            sid = r.headers.get("mcp-session-id")
            for line in r:                         # JSON, or one SSE event
                if b'"serverInfo"' in line:
                    ok = True
                    break
        if sid:                                    # end the session this probe opened
            try:
                _kg().loopback_open(urllib.request.Request(
                    url, method="DELETE", headers={"Authorization": hdr["Authorization"],
                                                   "mcp-session-id": sid}), 5).close()
            except OSError:
                pass
        return ok
    return _kg()._probe(check)



def kbox_status(port: int, token: str, client: "str | None" = None) -> dict:
    """KernelBox's server_status on ``port``, asked with ``token`` (as sub-client ``client`` when
    given), or {} when it does not answer with one. It answers a call with no MCP session, because a
    storeless KernelBox serves stateless JSON. The token goes only to a port this user listens on
    (port_is_ours), as in kbox_ready."""
    if not _kg().port_is_ours(port):
        return {}

    def check():
        body = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                           "params": {"name": "server_status", "arguments": {}}}).encode()
        code, raw = _kg().http(f"http://127.0.0.1:{port}/mcp", {
            "Authorization": f"Bearer {token}", "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream", **({"X-Kbox-Client": client} if client else {})},
            body)
        result = json.loads(raw)["result"] if code == 200 else {}
        status = result.get("structuredContent") or json.loads(result["content"][0]["text"])
        return status if isinstance(status, dict) else {}
    try:
        return check()
    except Exception:                                  # noqa: BLE001  (any failure is "no answer")
        return {}


def persons_kbox_up(port: int, tokens: "Path | None" = None) -> bool:
    """The install's KernelBox on ``port`` answers the persons' token (of the install's persons' token
    file, or ``tokens``) as PROBE_CLIENT, and says it is storeless, as a person's serve needs it to be
    (serve/zygote.py:person_kernelbox)."""
    try:
        token = installer.person_token(tokens or _kg().config_dir() / installer.PERSON_TOKENS,
                                       _kg().config_dir() / installer.KBOX_TOKENS)
    except installer.Refused:
        return False
    return _kg().kbox_status(port, token, PROBE_CLIENT).get("storeless") is True


def not_ready(ports: dict, cfg: dict, sec: dict, door_id: str, persons_up: "bool | None" = None) -> list:
    """What does not answer as ours yet: this supervisor's door, then each backend straight on
    its port (which answers at once while it starts), then through the door as a person reaches
    it. Asking the door first would wait out its backend wait and hang up on it. ``persons_up`` is
    whether KernelBox answers the persons' token, when the caller asked it already (cmd_status)."""
    if not _kg().door_ready(ports["door"], door_id):
        return ["the front door"]
    owner = {"Authorization": f"Bearer {sec['owner']}"}
    door = f"http://127.0.0.1:{ports['door']}"
    out = []
    if not (_kg().port_is_ours(ports["serve"])
            and _kg().serve_ready(f"http://127.0.0.1:{ports['serve']}", _kg().signed_owner(sec["actor_key"]))
            and _kg().serve_ready(door + "/lineinfo", owner)):
        out.append("CUDA Explorer")
    # The door's old /viewer, which an older door serves and a newer one answers with a 308 to /isa/, so
    # an update that puts either door back finds it ready (the running process may hold the other version's code)
    if not (_kg().port_is_ours(ports["viewer"])
            and _kg().viewer_ready(f"http://127.0.0.1:{ports['viewer']}")
            and _kg().viewer_ready(door + "/viewer", owner)):
        out.append("the SASS ISA Viewer")
    if not cfg.get("cpu_only") and not _kg().kbox_ready(ports["kbox"], _kg().kbox_token()):
        out.append("KernelBox")
    elif installer.shared_personal_kbox(cfg) and not (
            _kg().persons_kbox_up(ports["kbox"]) if persons_up is None else persons_up):
        # KernelBox answers, but not the persons' token as a storeless KernelBox: the installer's rerun
        # repairs the token, and installer.service_up still counts the service as ours
        out.append(f"{installer.PERSONS_KBOX} (KernelBox does not answer the persons' token as a storeless "
                   f"KernelBox; its log: {_kg().home() / 'logs/kbox.log'})")
    return out


def check_ports(ports: dict, cfg: dict) -> None:
    """Refuse to start when a port is taken: whatever holds it would answer in our place."""
    names = {"door": "the front door", "serve": "CUDA Explorer", "viewer": "the SASS ISA Viewer",
             "kbox": "KernelBox"}
    for key, port in ports.items():
        if key == "kbox" and cfg.get("cpu_only"):
            continue
        if not isinstance(port, int):
            print(f"cudaexplorer: install.json names no port for {names[key]}, so nothing was started: "
                  "rerun the installer, which picks one", file=sys.stderr, flush=True)
            raise SystemExit(_kg().EX_CONFIG)
        if installer.port_taken(port):
            how = ("rerun the installer with --port N for a free one" if key == "door" else
                   "rerun the installer, which picks a free one in its place")
            print(f"cudaexplorer: port {port} ({names[key]}) is taken on 127.0.0.1 by another "
                  f"program, so nothing was started: free it, or {how}", file=sys.stderr, flush=True)
            raise SystemExit(_kg().EX_CONFIG)

