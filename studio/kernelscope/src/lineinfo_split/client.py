"""Drive a KernelScope serve from Python: a test suite's many runs and sweeps (docs/HEADLESS.md, "Drive
KernelScope from Python").

    from lineinfo_split.client import KernelScope
    ks = KernelScope("http://127.0.0.1:8321")             # a serve of your own, on loopback
    ks = KernelScope.through_door(door_url,                 # a studio behind its front door
                                  token_file="~/.config/kernelgod/agent-token")
    ks.build("topk", source=open("topk.cu").read(), gpu_type="B200")
    ks.plan("topk", "topk_rows", source=open("topk.toml").read())
    r = ks.run("topk", "topk_rows", shape="case7", repeat=2, gpu_type="B200")
    assert r["outcome"]["state"] == "pass", r["outcome"]
    s = ks.sweep("topk", "topk_rows", repeat=2, gpu_type="B200")
    assert s["aggregate"]["state"] == "pass", s["aggregate"]

Every method posts one op to ``/api/<op>`` and returns the serve's reply as it is, a run that failed
on the GPU included: the reply's ``outcome`` is the verdict, as the page and the MCP tools read it.
A call naming ``detail``, ``max_bytes`` or ``timings``, or a name only MCP has (``propose_version``,
``get_page``), goes to the MCP tool through ``/mcp`` instead (:meth:`KernelScope.tool`). A reply the
serve sends with an HTTP error status (a refusal, a cancelled run's 409, a serve failure's 500)
raises :class:`KernelScopeError` carrying that reply, either way. ``run`` follows a run that
outlives its wait (``{pending: true, id}``) through ``run_result`` until it is done, polling no
faster than once a second (or the serve's ``retry_after_s``) and riding out a serve that is briefly
unreachable, or answering 502/503/504, for up to three minutes, as across a release's restart.
Standard library only, so a suite's own venv needs nothing else.

A studio behind its front door (a self-hosted ``kernelgod`` install, or the hosted one) answers only
what the door signed, so a suite goes through the door's URL with the token an agent uses there:
:meth:`KernelScope.through_door`. The serve's own port answers 401 "this server answers only
requests signed by its front door", and :class:`KernelScopeError` then says to use the door.
"""
from __future__ import annotations

import http.client
import json
import os
import re
import stat
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Optional

# what one HTTP call may wait past the serve's own wait_s: the serve answers within wait_s plus
# its reply time, and a pending run's next poll asks again
_SLACK_S = 60.0
# what a call with no wait_s may take (a sweep answers when its last dispatch is judged)
_DEFAULT_CALL_TIMEOUT_S = 1800.0
# the least time between two polls of a pending run, whatever the serve answers how fast
_MIN_POLL_S = 1.0
# how long run rides out a serve it cannot reach, or a gateway's 502/503/504 or the serve's own
# 503, without a single answer: a release's restart takes about a minute
_OUTAGE_S = 180.0
# the HTTP statuses a poll treats as a moment of unavailability, not as the run's answer
_TRANSIENT = (502, 503, 504)
# where a front door (studio/cloud/frontdoor.py KSCOPE_BASE) serves KernelScope's /api/<op>
DOOR_PREFIX = "/lineinfo"
# the variable a self-hosted install has an agent export its token in (`kernelgod mcp codex` prints the line;
# studio/cloud/selfhost/installer.py TOKEN_ENV["kscope"])
DOOR_TOKEN_ENV = "KERNELGOD_AGENT_TOKEN"
# the owner's agent token on a box whose serve keeps personal workspaces, which a
# client sends the box's own serve when it is given no token, because such a serve answers no unnamed loopback caller
AGENT_TOKEN_FILE = "~/.config/kscope-agents/agent.token"
# the box's own serve, the only one that is sent AGENT_TOKEN_FILE (local_agent_token). Any other serve on this
# computer (a worktree's, a --port 0 smoke, a tunnel) lists no such token, and an unlisted token makes its caller
# unknown there where no token at all leaves it human:local (serve/principal.py resolve_actor).
_OWN_SERVE = frozenset({("127.0.0.1", 8321), ("localhost", 8321)})
# what a token file's first line must be (ops/release/offer_tutorials.py and the release's kscope_curl check the same)
_TOKEN_SHAPE = re.compile(r"[A-Za-z0-9._~+/=-]{16,512}")
# the most of a token file's first line that is read; a longer line is refused, never cut
_LINE_MAX = 1024
# the hosts a request goes to straight, never through a proxy named in the environment
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
# what the serve says when a request did not come through its front door (serve/handler.py _signed_or_refused)
_UNSIGNED = "unauthenticated"
# the keys only an MCP tool call takes (serve/mcp_binding.py: _take_detail, _take_max_bytes,
# TIMINGS_KEY)
_DETAIL, _MAX_BYTES, _TIMINGS = "detail", "max_bytes", "timings"
# the JSON-RPC error code /mcp answers an unknown tool with, and the code its log gives that
# answer (serve/mcp_binding.py handle_post)
_RPC_INVALID_PARAMS, _UNKNOWN_TOOL = -32602, "unknown_tool"
# the ops whose MCP tool has another name; MCP retired the op's own (serve/mcp_binding.py tool_op)
_TOOL_OF_OP = {"recompile": "propose_version", "sassrun": "run"}
_OP_OF_TOOL = {tool: op for op, tool in _TOOL_OF_OP.items()}
# the ops that over HTTP wait for the whole job when no wait_s is named, where their MCP tools answer
# pending after 45 s (serve/mcp_binding.py MCP_DEFAULTS; tests/test_client_serve.py keeps them in step)
_WAIT_WHOLE_JOB = frozenset({"sassrun", "profile", "ktime", "bench_pair", "climb"})
# where a tools/call result carries the HTTP status of its reply (serve/mcp_binding.py STATUS_META)
_STATUS_META = "kernelscope/status"


class KernelScopeError(RuntimeError):
    """A request the serve refused (an HTTP error status) or could not be reached for. ``reply``
    is the serve's JSON answer ({ok: false, code, error, hint}) when it gave one."""

    def __init__(self, message: str, *, status: Optional[int] = None, reply: Optional[dict] = None,
                 unreachable: bool = False):
        super().__init__(message)
        self.status, self.reply, self.unreachable = status, reply or {}, unreachable

    @property
    def code(self) -> Optional[str]:
        return self.reply.get("code")


class _NoRedirects(urllib.request.HTTPRedirectHandler):
    """Follows no redirect. urllib would send a request's Authorization on to wherever one points, so a 3xx comes
    back as an HTTPError, which _post raises as the serve's refusal."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def loopback_opener() -> urllib.request.OpenerDirector:
    """An opener for a serve on this computer: straight, past any proxy the environment names, and following no
    redirect, so a request that carries the agent token never leaves the box. The unit's tools that call the serve
    themselves with local_agent_token open their requests with it."""
    return urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirects())


def _is_own_serve(url: str) -> bool:
    try:
        parts = urllib.parse.urlsplit(url)
        return parts.scheme == "http" and (parts.hostname, parts.port) in _OWN_SERVE
    except ValueError:                                     # a port that is no port
        return False


def local_agent_token(url: str) -> Optional[str]:
    """The token in AGENT_TOKEN_FILE for the box's own serve (``http://127.0.0.1:8321`` or
    ``http://localhost:8321``, any path), or None for any other URL, for no file there, or for an empty one.
    KernelScope sends it when it is given no token, and so do the unit's own tools that call the serve themselves
    (scripts/serve_watch.py, scripts/install_tutorial.py). The file must be a regular file of this user's that nobody
    else may read, as the front door reads its secrets, and its first line must be the token (16 to 512 of the
    characters ``A-Za-z0-9._~+/=-``). Any other file there raises KernelScopeError naming its path and the fix,
    never what it holds. It is opened without following a link and without waiting, and checked before it is read,
    so a FIFO or a directory there is refused rather than read; a first line longer than the read limit is refused
    too, so a cut cannot make a bad line look good. A system without those open flags or user ids (Windows) has no
    such file, and neither does one whose ``~/.config/kscope-agents`` is a file: both mean no token."""
    if not _is_own_serve(url):
        return None
    if not all(hasattr(os, name) for name in ("O_NOFOLLOW", "O_NONBLOCK", "getuid")):
        return None
    path = os.path.expanduser(AGENT_TOKEN_FILE)
    private = f"make it a regular file of yours that nobody else may read, holding the token on its first line " \
              f"(chmod 600 {path})"
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except (FileNotFoundError, NotADirectoryError):
        return None
    except OSError as exc:
        raise KernelScopeError(f"{path} cannot be read ({exc.strerror}): {private}") from None
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or st.st_uid != os.getuid() or st.st_mode & 0o077:
            raise KernelScopeError(f"{path} is not a private regular file: {private}")
        with os.fdopen(fd, "rb", closefd=False) as fh:
            line = fh.readline(_LINE_MAX)
        token = line.rstrip(b" \t\r\n\v\f").decode("ascii")    # the whitespace the release's readers cut too
    except (OSError, UnicodeDecodeError):
        raise KernelScopeError(f"{path} cannot be read as a token: {private}") from None
    finally:
        os.close(fd)
    if len(line) == _LINE_MAX and not line.endswith(b"\n"):
        raise KernelScopeError(f"{path} holds no token on its first line, which is too long: {private}")
    if not token:
        return None
    if not _TOKEN_SHAPE.fullmatch(token):
        raise KernelScopeError(f"{path} holds no token on its first line: {private}")
    return token


def _one_line(token: Optional[str], where: str) -> Optional[str]:
    """``token`` as it is, unless it holds a line break, which no HTTP header may carry: then KernelScopeError,
    naming ``where`` the token came from and never the token, because http.client's own error would quote it."""
    if token and ("\r" in token or "\n" in token):
        raise KernelScopeError(f"the token {where} holds a line break, so it cannot be sent as a header")
    return token


class KernelScope:
    """One serve. ``url`` is where its ``/api/<op>`` lives (``http://127.0.0.1:8321`` for a serve
    of your own; :meth:`through_door` for a studio behind its front door); ``token`` or
    ``token_file`` sends ``Authorization: Bearer``, which a door or a gateway asks for and which
    puts a script on the background line like an agent (docs/SETTINGS.md). With neither, the box's
    own serve (``http://127.0.0.1:8321`` or ``http://localhost:8321``, never another port) is sent
    the owner's agent token in ``~/.config/kscope-agents/agent.token`` when that file is there, which
    a serve with personal retention needs; a file there that anyone else may read, or whose first
    line is no token, raises :class:`KernelScopeError`, and ``token=""`` sends no token at all.
    A request that carries a token never goes through a proxy to this computer and follows no
    redirect, which would carry the token on to wherever it points; one with no token goes as
    urllib sends it. A token given with a line break raises :class:`KernelScopeError` naming where
    it came from. ``wait_s`` is how long one call lets a run go on before it answers pending
    (0..900)."""

    def __init__(self, url: str = "http://127.0.0.1:8321", *, token: Optional[str] = None,
                 token_file: Optional[str] = None, wait_s: float = 45.0):
        self.url = url.rstrip("/")
        if token is not None:
            _one_line(token, "given as token=")
        elif token_file is not None:
            with open(os.path.expanduser(token_file), encoding="utf-8") as fh:
                token = _one_line(fh.read().strip(), f"in {token_file}")
        else:
            token = local_agent_token(self.url)
        self.token = token
        self.wait_s = float(wait_s)
        # the MCP endpoint, at the root a front door's /lineinfo prefix leaves (studio/cloud/frontdoor.py)
        root = self.url[:-len(DOOR_PREFIX)] if self.url.endswith(DOOR_PREFIX) else self.url
        self.mcp_url = root + "/mcp"
        # a request that carries a token goes to a serve on this computer straight, whatever proxy the environment
        # names, and a redirect is answered as the error it is, never followed with the Authorization header; a
        # request with no token goes through urllib's own urlopen, as it always did
        try:
            loopback = urllib.parse.urlsplit(self.url).hostname in _LOOPBACK_HOSTS
        except ValueError:                  # a malformed URL fails at its first request, as it did before
            loopback = False
        self._opener = loopback_opener() if loopback else urllib.request.build_opener(_NoRedirects())

    @classmethod
    def through_door(cls, door_url: str, *, token: Optional[str] = None,
                     token_file: Optional[str] = None, wait_s: float = 45.0) -> "KernelScope":
        """A studio behind its front door. ``door_url`` is the door's own URL: on a self-hosted
        install the ``kscope`` MCP server's URL without its ``/mcp`` (``http://127.0.0.1:<port>``,
        ``~/.config/kernelgod/mcp/claude-code.json``), or a hosted studio's address; the driver adds
        the door's ``/lineinfo`` prefix. The token is the one the door gives an agent, the
        ``Authorization: Bearer`` that ``kernelgod mcp-headers kscope`` prints: ``token``, else
        ``token_file`` (an install's ``$XDG_CONFIG_HOME/kernelgod/agent-token``, by default
        ``~/.config/kernelgod/agent-token``), else the
        ``KERNELGOD_AGENT_TOKEN`` variable an install has agents export. With none, nothing is
        sent and :class:`KernelScopeError` says where to find one."""
        if token is None and token_file is None:
            token = _one_line((os.environ.get(DOOR_TOKEN_ENV) or "").strip(), f"in {DOOR_TOKEN_ENV}") or None
        if token is None and token_file is None:
            raise KernelScopeError(
                f"a front door answers only a signed-in person or an agent's token: pass token= or "
                f"token_file= (a self-hosted install keeps it in ~/.config/kernelgod/agent-token, the "
                f"token `kernelgod mcp-headers kscope` sends), or export {DOOR_TOKEN_ENV}")
        base = door_url.rstrip("/")
        if not base.endswith(DOOR_PREFIX):
            base += DOOR_PREFIX
        return cls(base, token=token, token_file=token_file, wait_s=wait_s)

    def call(self, op: str, /, *, timeout_s: Optional[float] = None, **body) -> dict:
        """POST ``body`` to ``/api/<op>`` -> the reply, whole. Any op of ``GET /api/ops``. A name the
        HTTP API does not have (an MCP tool's own name, such as ``propose_version`` or
        ``get_page``) and a call that names ``detail``, ``max_bytes`` or ``timings`` (keys of an
        MCP reply) go
        through :meth:`tool` instead, so the driver takes every name and key an MCP client does. A
        GPU verb's call there (``sassrun``, ``profile``, ``ktime``, ``bench_pair``, ``climb``) that
        names no ``wait_s`` waits for the whole job, as over HTTP, where the MCP tool answers
        pending after 45 s: the driver collects it through ``run_result`` at the same level. A name
        neither has raises status 404: code ``unknown_endpoint`` with MCP's words appended, or
        ``unknown_tool`` when only MCP was asked (a call naming one of those keys).
        ``timeout_s`` bounds the call: by default the body's ``wait_s`` and a minute, or half an
        hour for an op that takes no ``wait_s``. The socket's timeout is per read, so a serve that
        stalls inside its answer can hold a call up to one more ``timeout_s``; an answer that
        trickles in is cut at the deadline."""
        if _mcp_keys(body):
            return self._as_tool(_TOOL_OF_OP.get(op, op), timeout_s, body)
        try:
            return self._post(f"{self.url}/api/{op}", body, self._timeout(body, timeout_s), op)
        except KernelScopeError as e:
            if not (e.status == 404 and e.code == "unknown_endpoint"):
                raise
            missing = e
        try:
            return self._as_tool(op, timeout_s, body)
        except KernelScopeError as e:
            if not (e.status == 404 and e.code == _UNKNOWN_TOOL):
                raise       # a tool's own refusal, such as help naming a tool that does not exist (400)
            # no such op and no such tool: the HTTP API's own 404, with what MCP says of the name
            raise KernelScopeError(f"{missing}; over MCP: {e.reply.get('error')}", status=404,
                                   reply=missing.reply) from None

    def _as_tool(self, name: str, timeout_s: Optional[float], body: dict) -> dict:
        """The MCP tool ``name`` answering as ``/api/<op>`` does: a GPU verb's call naming no
        ``wait_s`` is followed through the MCP ``run_result`` while it is pending, up to the HTTP
        call's own bound, so every answer has the same shape. A read such as ``run_result``
        answers at once, as over HTTP."""
        budget = self._timeout(body, timeout_s)
        end = time.monotonic() + budget
        reply = self.tool(name, timeout_s=timeout_s, **body)
        if "wait_s" in body or _OP_OF_TOOL.get(name, name) not in _WAIT_WHOLE_JOB \
                or reply.get("pending") is not True:
            return reply
        return self._finish(reply, self.wait_s, end, budget, name, **{_MAX_BYTES: 0, **_mcp_keys(body)})

    def tool(self, name: str, /, *, timeout_s: Optional[float] = None, **args) -> dict:
        """The MCP tool ``name`` with ``args``, as an MCP client calls it (``POST /mcp``, tools/call)
        -> its reply: every tool the MCP catalog lists, ``detail`` ("brief", "standard", "full")
        included. ``max_bytes`` defaults to 0: the largest reply the serve sends whole (4 MiB, an
        outline and a page handle past it), where an MCP client's default cuts a long one sooner,
        and the level ``detail`` then defaults to is "full". The reply is what an MCP client reads,
        not the HTTP API's: the binding's defaults fill keys left out (``wait_s`` 45 on the GPU
        verbs, a run's ``capture`` "outputs", text formats), and even "full" cuts timings to their
        total (unless ``timings=True``) and repeated blocks to ``$same_as``. A reply the HTTP API
        would send with an error
        status (a refusal, a cancelled run, a serve failure; the result's ``_meta`` names it) raises
        :class:`KernelScopeError` with that status, as :meth:`call` does, so a run that failed on
        the GPU is a reply and a 503 is ridden out by :meth:`run`. So does a JSON-RPC error (an
        unknown or retired tool, arguments of the wrong shape) and a reply the serve flags as an
        error though it says ok (one cut past the cap whose page could not be kept). A serve older
        than the ``_meta`` status sends its refusals as replies with ``ok: false``."""
        args.setdefault(_MAX_BYTES, 0)
        envelope = self._post(self.mcp_url, {"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                                             "params": {"name": name, "arguments": args}},
                              self._timeout(args, timeout_s), name)
        err = envelope.get("error")
        if isinstance(err, dict):
            words = err.get("message") or json.dumps(err)
            if err.get("code") == _RPC_INVALID_PARAMS and str(words).startswith("unknown tool"):
                # the serve logs this answer as a 404 unknown_tool
                raise KernelScopeError(f"{name}: {words}", status=404,
                                       reply={"ok": False, "code": _UNKNOWN_TOOL, "error": words})
            raise KernelScopeError(f"{name}: {words}", reply=envelope)
        result = envelope.get("result")
        if not isinstance(result, dict):
            raise KernelScopeError(f"{name}: {self.mcp_url} answered no JSON-RPC result",
                                   reply=envelope)
        payload = result.get("structuredContent")
        if payload is None:
            text = next((c.get("text") for c in result.get("content") or ()
                         if isinstance(c, dict) and c.get("type") == "text"), None)
            payload = _json_object(text.encode() if isinstance(text, str) else b"")
            if "_not_json" in payload:
                raise KernelScopeError(f"{name}: the tool's reply is not JSON: {payload['_not_json']}",
                                       reply=envelope)
        status = (result.get("_meta") or {}).get(_STATUS_META) if isinstance(result.get("_meta"), dict) \
            else None
        if isinstance(status, int) and not isinstance(status, bool) and not 200 <= status < 300:
            words = payload.get("error") if isinstance(payload, dict) else None
            raise KernelScopeError(f"{name}: {status}: {words or 'refused'}", status=status,
                                   reply=payload if isinstance(payload, dict) else {})
        if result.get("isError") is True and isinstance(payload, dict) and payload.get("ok") is not False:
            raise KernelScopeError(f"{name}: the serve flags its reply as an error though it says ok "
                                   "(a reply cut past max_bytes whose page could not be kept)", reply=payload)
        return payload

    @staticmethod
    def _timeout(body: dict, timeout_s: Optional[float]) -> float:
        return timeout_s if timeout_s is not None else (
            float(body["wait_s"]) + _SLACK_S if body.get("wait_s") is not None
            else _DEFAULT_CALL_TIMEOUT_S)

    def _post(self, url: str, body: dict, timeout: float, op: str) -> dict:
        """POST ``body`` as JSON to ``url`` -> the JSON object it answers, or :class:`KernelScopeError`."""
        data = json.dumps(body).encode()
        headers = {"Content-Type": "application/json"}
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        req = urllib.request.Request(url, data=data, headers=headers, method="POST")
        deadline = time.monotonic() + timeout
        try:
            with (self._opener.open if self.token else urllib.request.urlopen)(req, timeout=timeout) as resp:
                # read as the bytes come, so an answer that trickles in cannot outlast the deadline
                # (the socket's timeout is per read)
                chunks = []
                while chunk := resp.read1(1 << 16):
                    chunks.append(chunk)
                    if time.monotonic() > deadline:
                        raise KernelScopeError(f"{op}: the answer from {url} took longer than "
                                               f"{timeout:g} s", unreachable=True)
                if time.monotonic() > deadline:
                    # a chunked answer's last read (its framing and trailers) returns no bytes
                    raise KernelScopeError(f"{op}: the answer from {url} took longer than "
                                           f"{timeout:g} s", unreachable=True)
                if resp.length:
                    # read1 ends quietly where the connection closed short of its Content-Length
                    raise KernelScopeError(f"{op}: the answer from {url} stopped "
                                           f"{resp.length} bytes short", unreachable=True)
                raw = b"".join(chunks)
        except urllib.error.HTTPError as e:
            try:
                got = e.read()
            except (http.client.HTTPException, OSError):
                got = b""          # an error body cut short still carries its status
            reply = _json_object(got)
            words = reply.get("error") or e.reason
            if isinstance(words, dict):
                # a JSON-RPC error that came with an HTTP error status (a malformed /mcp call)
                words = words.get("message") or json.dumps(words)
            if e.code == 401 and reply.get("code") == _UNSIGNED and not self.url.endswith(DOOR_PREFIX):
                # the serve's own port behind a front door: the door's URL is the way in
                words += (f" ({self.url} is a serve behind a front door: drive it through the door, "
                          "KernelScope.through_door(<the door's URL>, token_file=<the agent's token "
                          "file>))")
            raise KernelScopeError(f"{op}: HTTP {e.code}: {words}", status=e.code,
                                   reply=reply) from None
        except (urllib.error.URLError, http.client.HTTPException, OSError) as e:
            raise KernelScopeError(f"{op}: {url} did not answer: {e}",
                                   unreachable=True) from None
        reply = _json_object(raw)
        if "_not_json" in reply:
            # a gateway's sign-in page, or a proxy's: not the serve's answer
            raise KernelScopeError(f"{op}: the answer from {url} is not the serve's JSON: "
                                   f"{reply['_not_json']}", reply=reply)
        return reply

    # the ops a suite uses most, each a thin call with its keys named in the serve's own words

    def build(self, name: str, source: str, **keys) -> dict:
        """Compile ``source`` as the artifact ``name`` (op ``recompile``, the MCP tool
        ``propose_version``; ``gpu_type`` picks the arch)."""
        return self.call("recompile", name=name, source=source, **keys)

    def plan(self, name: str, function: str, source: Optional[str] = None, **keys) -> dict:
        """Read the kernel's launch plan, or save ``source`` (TOML, or ``format: "python"``) as it."""
        if source is not None:
            keys["source"] = source
        return self.call("plan", name=name, function=function, **keys)

    def run(self, name: str, function: str, *, timeout_s: float = 3600.0, **keys) -> dict:
        """Run the kernel (op ``sassrun``: ``shape``, ``compare``, ``bench``, ``repeat``, ...) and
        return its reply, following it through ``run_result`` while it is pending, for at most
        ``timeout_s`` seconds in all (then :class:`KernelScopeError` with the last answer)."""
        # the first answer comes by the deadline too
        keys["wait_s"] = min(float(keys.get("wait_s", self.wait_s)), max(timeout_s - 1.0, 0.0))
        end = time.monotonic() + timeout_s
        reply = self.call("sassrun", name=name, function=function,
                          timeout_s=max(1.0, min(float(keys["wait_s"]) + _SLACK_S, timeout_s)), **keys)
        # a run asked through the MCP tool (a detail level, a max_bytes) is collected through it too
        return self._finish(reply, keys["wait_s"], end, timeout_s, **_mcp_keys(keys))

    def sweep(self, name: str, function: Optional[str] = None, **keys) -> dict:
        """Every point of the plan's sweep (every shape when it has no [sweep]) in as few
        dispatches as fit: one verdict per row and an aggregate (``compare``, ``repeat``, ...).
        The serve answers when the whole sweep is judged, so the call waits up to half an hour
        (``timeout_s`` changes it; the sweep's own ``timeout`` is per launch); its rows past
        ``limit`` page with ``call("sweep_get", name=..., sweep_id=..., offset=...)``."""
        if function is not None:
            keys["function"] = function
        return self.call("sweep", name=name, **keys)

    def run_result(self, run_id: str, wait_s: Optional[float] = None) -> dict:
        """A pending run's reply once it is done, or ``{pending: true, ...}`` after ``wait_s``."""
        return self.call("run_result", id=run_id, wait_s=self.wait_s if wait_s is None else wait_s)

    def _finish(self, reply: dict, wait_s: float, end: float, timeout_s: float, op: str = "sassrun",
                **polled) -> dict:
        answered = time.monotonic()  # when the last answer came, which a retry_after_s counts from
        lost = None                 # when the serve stopped answering, while it has not answered since
        while reply.get("pending") is True:
            run_id = reply.get("id")
            if not isinstance(run_id, str) or not run_id:
                raise KernelScopeError(f"{op}: a pending reply named no id", reply=reply)
            # a serve that answers pending at once (a drain, a full wait queue, wait_s 0) is asked
            # again no sooner than it says, and never faster than once a second
            after = reply.get("retry_after_s")
            pause = max(_MIN_POLL_S, float(after) if isinstance(after, (int, float)) else 0.0)
            time.sleep(max(0.0, min(pause - (time.monotonic() - answered), end - time.monotonic())))
            left = end - time.monotonic()
            if left <= 0:
                raise KernelScopeError(f"{op}: run {run_id} still pending after {timeout_s:g} s "
                                       f"(state {reply.get('state')!r}); run_result {{id}} collects "
                                       "it later", reply=reply)
            # the HTTP call ends by the deadline too, and inside an outage by the outage's limit
            budget = left if lost is None else min(
                left, max(1.0, _OUTAGE_S - (time.monotonic() - lost)))
            try:
                reply = self.call("run_result", id=run_id, wait_s=min(wait_s, max(budget - 1.0, 0.0)),
                                  timeout_s=budget, **polled)
            except KernelScopeError as e:
                if not (e.unreachable or e.status in _TRANSIENT):
                    raise
                # unavailable for a moment (a release's restart hands the run over under its id),
                # but not for longer than a restart takes
                now = time.monotonic()
                lost = lost if lost is not None else now
                if now - lost > _OUTAGE_S:
                    raise KernelScopeError(f"{op}: run {run_id}: no answer for {_OUTAGE_S:g} s; "
                                           f"the last was: {e}", status=e.status, reply=e.reply,
                                           unreachable=e.unreachable) from None
                reply = {"pending": True, "id": run_id, "state": "unreachable", "error": str(e)}
            else:
                lost = None
            answered = time.monotonic()
        return reply


def _mcp_keys(body: dict) -> dict:
    """The keys of ``body`` only an MCP tool takes: a call naming one goes to the tool, and so do its
    polls while it is pending."""
    return {k: body[k] for k in (_DETAIL, _MAX_BYTES, _TIMINGS) if k in body}


def _json_object(raw: bytes) -> dict:
    """The serve's JSON object, or ``{"_not_json": a head of the text}`` for anything else, an empty
    body included."""
    try:
        reply = json.loads(raw) if raw else None
    except ValueError:
        reply = None
    if isinstance(reply, dict):
        return reply
    return {"_not_json": raw.decode("utf-8", "replace")[:300], "error": "not the serve's JSON"}
