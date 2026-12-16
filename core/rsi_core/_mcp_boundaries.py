"""Boundary configuration: which KernelBox MCP servers this process may call and with which
credentials. It holds the offline and cpu-only settings, discovery of the standard config folder,
the endpoint and token files, the named-boundary registry and its selection (load_boundaries,
using, selected_boundary, posture), URL redaction for display, and resolve_agent,
resolve_boundary and resolve_config. rsi_core.mcp re-exports every public name here, and callers
use them there.

Tests in every unit patch these names on rsi_core.mcp, so the code here calls each function mcp
re-exports through rsi_core.mcp when it runs (mcp.load_boundaries(), not load_boundaries()), and
reads the os module there too, as the relay and the journal do. A patch on rsi_core.mcp then
reaches every caller, this module's own calls included. A private name such as _active_spec or
_selected has this one binding: the journal calls it here, and a core test patches it here."""
from __future__ import annotations

import hashlib
import json
import re
import threading
import urllib.parse
from contextlib import contextmanager
from typing import Optional, Tuple

from . import _mcp_error as _err  # its hints, read there so each has one binding
from ._mcp_error import KboxMcpError
from .secrets import SecretFileError, read_secret_file


# Only missing/pending addresses may replace operator wording; other refusals retain it.
REASON_NO_ADDRESS = "no-address"
REASON_PENDING = "pending-address"
SETUP_REASONS = (REASON_NO_ADDRESS, REASON_PENDING)

# Audience hook: fn(reason) -> (message, hint), or None for operator wording.
_setup_words: list = [None]


def set_setup_words(fn):
    """Install ``fn`` (see ``_setup_words``) for this process and return the one it replaces; None
    restores rsi_core's own words."""
    prev = _setup_words[0]
    _setup_words[0] = fn
    return prev


def _own_words(reason: str):
    """Words never break a refusal: a raising or malformed fn yields None."""
    fn = _setup_words[0]
    if fn is None:
        return None
    try:
        got = fn(reason)
    except Exception:                    # noqa: BLE001 - keep rsi_core's
        return None
    if (isinstance(got, tuple) and len(got) == 2
            and all(isinstance(w, str) and w for w in got)):
        return got
    return None


def _setup_error(reason: str, message: str, hint: str) -> "KboxMcpError":
    own = _own_words(reason)
    if own is None:
        return KboxMcpError("mcp-config", message, hint=hint, reason=reason)
    e = KboxMcpError("mcp-config", own[0], hint=own[1], reason=reason)
    e.operator_words = {"error": message, "hint": hint}
    return e


# Resolve offline > explicit environment > standard config; readiness never performs implicit network discovery.
CONFIG_DIR_ENV = "KBOX_MCP_CONFIG_DIR"
DEFAULT_CONFIG_DIR = "~/.config/kernelbox-mcp"
DISCOVER_ENV = "KBOX_MCP_DISCOVER"
OFFLINE_ENV = "KBOX_MCP_OFFLINE"
_TOKENS_NAME = "tokens.json"
_CONFIG_NAME = "config.json"
_URL_KEYS = ("url", "mcp_url", "KBOX_MCP_URL")
_FALSEY = {"", "0", "false", "no", "off"}

_OFFLINE_HINT = (
    f"this is the deliberate offline opt-out, not a broken setup: unset "
    f"{OFFLINE_ENV} to let this process reach the KernelBox MCP boundary "
    f"again. It exists so a laptop or CI run of the suite dispatches no "
    f"remote GPU work and is billed nothing.")


def _flag(name: str, default: bool) -> bool:
    v = mcp.os.environ.get(name)
    if v is None:
        return default
    return v.strip().lower() not in _FALSEY


# Runtime offline state uses the same fail-closed policy as the environment opt-out.
_process_offline: list = [None]


def set_offline(reason: Optional[str], hint: Optional[str] = None) -> None:
    """Force the boundary absent for every call, as KBOX_MCP_OFFLINE=1 does, with reason and hint
    as the refusal's words; None lifts it. Unlike the env var it leaves the registry readable."""
    _process_offline[0] = (str(reason), hint) if reason else None


def offline_setting() -> Optional[Tuple[str, Optional[str]]]:
    """``(reason, hint)`` as set_offline() last set them for this process, or None."""
    return _process_offline[0]


def offline_reason() -> Optional[str]:
    """Why the boundary is FORCED absent for this process, or None. A relayed worker's one boundary
    is its relay, which no offline or cpu-only setting of its serve turns off, and a process it
    started has none."""
    if _relay.relay_env():
        return _relay.relay_refusal()
    cpu = _cpu_only_reason()
    if cpu is not None:
        return cpu
    if _process_offline[0] is not None:
        return _process_offline[0][0]
    return _env_offline_reason()


def _cpu_only_reason() -> Optional[str]:
    """Why a cpu-only server (rsi_core.serve_mode, KG_CPU_ONLY=1) never reaches KernelBox, or
    None. A bad value reads as cpu-only, so a typo never opens a connection."""
    from . import serve_mode
    if _relay.relayed():
        return None               # the person's own GPU, through the page
    try:
        if not serve_mode.cpu_only():
            return None
    except ValueError as e:
        return f"{e}; until it is fixed, this process contacts no KernelBox server"
    return (f"{serve_mode.CPU_ONLY_ENV}=1: this server runs nothing on a GPU, so it "
            "contacts no KernelBox server")


def _env_offline_reason() -> Optional[str]:
    if _relay.relay_env():
        return _relay.relay_refusal()
    cpu = _cpu_only_reason()
    if cpu is not None:
        return cpu
    if not _flag(OFFLINE_ENV, False):
        return None
    return (f"{OFFLINE_ENV}={mcp.os.environ.get(OFFLINE_ENV)!r}: the KernelBox "
            "MCP boundary is disabled for this process (offline mode — no "
            "remote GPU work is dispatched and nothing is billed)")


_CPU_ONLY_HINT = ("the server's operator chose cpu-only mode: compile, split and edit work here, "
                  "and GPU work needs a server with a GPU backend")


def _offline_hint() -> str:
    if _cpu_only_reason() is not None:
        return _CPU_ONLY_HINT
    own = _process_offline[0]
    return (own[1] if own is not None and own[1] else _OFFLINE_HINT)


def refuse_cpu_only() -> None:
    """A cpu-only process opens no KernelBox connection, even one whose URL and token the caller
    passed in itself (``config=``), which skips the boundary's resolution."""
    cpu = _cpu_only_reason()
    if cpu is not None:
        raise KboxMcpError("mcp-config", cpu, hint=_CPU_ONLY_HINT)


def discovery_enabled() -> bool:
    """Is standard-location discovery live? Off under KBOX_MCP_OFFLINE or a falsy KBOX_MCP_DISCOVER
    (tests/conftest.py sets it)."""
    return (_env_offline_reason() is None and _flag(DISCOVER_ENV, True)
            and not _relay.relay_env())


def config_dir() -> str:
    """Where discovery looks for tokens.json / config.json."""
    return mcp.os.path.expanduser(
        mcp.os.environ.get(CONFIG_DIR_ENV, "").strip() or DEFAULT_CONFIG_DIR)


def _read_json(path: str) -> Optional[dict]:
    try:
        with open(path) as f:
            obj = json.load(f)
    except (OSError, ValueError):
        return None
    return obj if isinstance(obj, dict) else None


def discover() -> dict:
    """What the standard config location offers ({dir, url, url_source, token_file}); no env
    precedence, no network."""
    d = mcp.config_dir()
    out: dict = {"dir": d, "url": None, "url_source": None,
                 "token_file": None}
    tokens = mcp.os.path.join(d, _TOKENS_NAME)
    if mcp.os.path.isfile(tokens):
        out["token_file"] = tokens
    for name in (_CONFIG_NAME, _TOKENS_NAME):
        cfg = _read_json(mcp.os.path.join(d, name))
        for k in (_URL_KEYS if cfg else ()):
            v = cfg.get(k)
            if isinstance(v, str) and v.strip():
                out["url"] = v.strip()
                out["url_source"] = mcp.os.path.join(d, name)
                return out
    plain = mcp.os.path.join(d, "url")
    try:
        text = open(plain).read().strip()
    except OSError:
        text = ""
    if text.startswith("http"):
        out["url"], out["url_source"] = text, plain
        return out
    return out


# Only the installer placeholder host is pending; other .invalid hosts are not.
PENDING_HOST = "kernelbox-not-deployed-yet.invalid"


def url_pending(url: Optional[str]) -> bool:
    """Is ``url`` the installer's placeholder (``PENDING_HOST``), not an address?"""
    if not url:
        return False
    try:
        host = (urllib.parse.urlsplit(url.strip()).hostname or "").rstrip(".")
    except ValueError:
        return False
    return host == PENDING_HOST


def _env_url() -> str:
    url = mcp.os.environ.get("KBOX_MCP_URL", "").strip()
    return "" if mcp.url_pending(url) else url


def _pending_error(url: str) -> KboxMcpError:
    return _setup_error(
        REASON_PENDING,
        f"KernelBox's URL is not known yet: KBOX_MCP_URL is the placeholder {url} "
        "(KernelBox's deploy had not finished when this process started), and "
        f"no real address was written to {mcp.os.path.join(mcp.config_dir(), 'url')} yet",
        ("wait a few seconds and run again: the address is read again on "
         "every call. If it lasts, run the installer again (an update), "
         "which sets KernelBox's URL in the studio's Secret"))


def _legacy_url() -> Optional[str]:
    url = _env_url()
    if url:
        return url
    url = mcp.discover()["url"] if mcp.discovery_enabled() else None
    return None if mcp.url_pending(url) else url


def endpoint_url() -> Optional[str]:
    """The URL a call would actually use (a discovered or named boundary included), or None."""
    if mcp.offline_reason() is not None:
        return None
    try:
        named = _active_spec()
    except KboxMcpError:
        return None
    if named is not None:
        return named[1]["url"]
    return _legacy_url()


def _legacy_token_file() -> str:
    path = mcp.os.environ.get("KBOX_MCP_TOKEN_FILE", "").strip()
    if path:
        return mcp.os.path.expanduser(path)
    if mcp.discovery_enabled():
        return mcp.discover()["token_file"] or ""
    return ""


def token_file_path() -> str:
    """The token file a call would read, or ''."""
    try:
        named = _active_spec()
    except KboxMcpError:
        named = None
    if named is not None and named[1].get("token_file"):
        return mcp.os.path.expanduser(named[1]["token_file"])
    return _legacy_token_file()


# Named selection: thread > process > env; selected names refuse rather than fall back. Unselected: env URL > registry default > config.
BOUNDARIES_ENV = "KBOX_MCP_BOUNDARIES"       # path override for the file
# The explicit registry override is proved; only the literal none disables it.
NO_REGISTRY = "none"
BOUNDARY_ENV = "KBOX_MCP_BOUNDARY"           # select a name for this process
_BOUNDARIES_NAME = "boundaries.json"
BOUNDARIES_SCHEMA = "kernelbox-mcp/boundaries@1"
# \Z, not $, which also matches before a final newline: "modal\n" passed as a name.
_BOUNDARY_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,31}\Z")
_POSTURES = ("trusted", "untrusted")

_selected = threading.local()               # per-thread override
_process_default: list = [None]             # process-wide default


def boundaries_path() -> Optional[str]:
    """Where the named-boundary registry is read from, or None when neither KBOX_MCP_BOUNDARIES nor
    discovery names a place."""
    p = mcp.os.environ.get(BOUNDARIES_ENV, "").strip()
    if p.lower() == NO_REGISTRY:
        return None
    if p:
        return mcp.os.path.expanduser(p)
    if mcp.discovery_enabled():
        return mcp.os.path.join(mcp.config_dir(), _BOUNDARIES_NAME)
    return None


def load_boundaries() -> Tuple[dict, Optional[str]]:
    """({name: spec}, default) from the registry. A malformed file, or a KBOX_MCP_BOUNDARIES path
    naming no file, raises mcp-config rather than read as no boundaries."""
    path = mcp.boundaries_path()
    if not path:
        return {}, None
    if not mcp.os.path.isfile(path):
        if mcp.os.environ.get(BOUNDARIES_ENV, "").strip():
            raise KboxMcpError(
                "mcp-config",
                f"{BOUNDARIES_ENV}={path} names no file",
                hint=(f"point {BOUNDARIES_ENV} at a boundaries.json "
                      f"({BOUNDARIES_SCHEMA}), or set {BOUNDARIES_ENV}="
                      f"{NO_REGISTRY} for no registry"))
        return {}, None
    try:
        with open(path) as f:
            doc = json.load(f)
    except (OSError, ValueError, RecursionError) as e:   # RecursionError: JSON nested too deep
        raise KboxMcpError("mcp-config",
                           f"boundaries file {path} is unreadable: {e}")
    if not isinstance(doc, dict) or not isinstance(doc.get("boundaries"),
                                                   dict):
        raise KboxMcpError(
            "mcp-config", f"boundaries file {path}: expected an object with "
            "a \"boundaries\" object of {name: {url, ...}}")
    out: dict = {}
    for name, spec in doc["boundaries"].items():
        if not isinstance(name, str) or not _BOUNDARY_NAME_RE.match(name):
            raise KboxMcpError(
                "mcp-config", f"boundaries file {path}: bad boundary name "
                f"{name!r} (letters, digits, . _ -; at most 32 chars)")
        url = spec.get("url") if isinstance(spec, dict) else None
        if not isinstance(url, str) or not url.strip().startswith("http"):
            raise KboxMcpError(
                "mcp-config", f"boundaries file {path}: boundary {name!r} "
                "needs a \"url\" starting with http")
        posture = spec.get("posture")
        if posture is not None and posture not in _POSTURES:
            raise KboxMcpError(
                "mcp-config", f"boundaries file {path}: boundary {name!r} "
                f"posture {posture!r} must be one of {_POSTURES}")
        for k in ("token_file", "token", "agent", "label", "note", "public_note"):
            if spec.get(k) is not None and not isinstance(spec[k], str):
                raise KboxMcpError(
                    "mcp-config", f"boundaries file {path}: boundary "
                    f"{name!r} field {k!r} must be a string")
        clean = {k: v for k, v in spec.items()
                 if k in ("token_file", "token", "agent", "label", "note",
                          "public_note", "posture") and v is not None}
        clean["url"] = url.strip()
        out[name] = clean
    default = doc.get("default")
    # A list or object default is unhashable, so it must be refused before the lookup.
    if default is not None and (not isinstance(default, str) or default not in out):
        raise KboxMcpError(
            "mcp-config", f"boundaries file {path}: default {default!r} is "
            f"not a defined boundary {sorted(out)}")
    return out, default


def set_default_boundary(name: Optional[str]) -> None:
    """Select ``name`` for every call in this process that has no thread override."""
    _process_default[0] = name or None


def default_boundary() -> Optional[str]:
    return _process_default[0]


# UNNAMED bypasses thread/process named selection while retaining single-boundary precedence.
UNNAMED = ""


@contextmanager
def using(name: Optional[str]):
    """Select name for this thread's calls inside the block; None defers to the process default,
    UNNAMED forces the single-boundary path."""
    had = hasattr(_selected, "name")
    prev = getattr(_selected, "name", None)
    if name is None:
        if had:
            del _selected.name
    else:
        _selected.name = name
    try:
        yield
    finally:
        if had:
            _selected.name = prev
        elif hasattr(_selected, "name"):
            del _selected.name


def selected_boundary() -> Optional[str]:
    """The EXPLICITLY selected boundary name, or None for the single-boundary path: thread override
    (``UNNAMED`` = the single-boundary path, full stop), then process default, then
    KBOX_MCP_BOUNDARY."""
    if hasattr(_selected, "name"):
        return _selected.name or None
    if _process_default[0]:
        return _process_default[0]
    return mcp.os.environ.get(BOUNDARY_ENV, "").strip() or None


def _active_spec() -> Optional[Tuple[str, dict]]:
    """(name, spec) of the named boundary the next call goes to, or None. The one place URL and
    credential resolution meet, so they cannot disagree."""
    name = mcp.selected_boundary()
    specs, default = mcp.load_boundaries()
    if name is not None:
        spec = specs.get(name)
        if spec is None:
            path = mcp.boundaries_path()
            raise KboxMcpError(
                "mcp-config",
                f"boundary {name!r} is not defined"
                + (f" in {path} (defined: {sorted(specs)})" if specs
                   else " — no boundaries file"
                   + (f" at {path}" if path else
                      f" ({BOUNDARIES_ENV}={NO_REGISTRY})"
                      if mcp.os.environ.get(BOUNDARIES_ENV, "").strip()
                      else " (discovery off)")),
                hint=("pick a defined boundary name, or add this one to "
                      f"boundaries.json ({BOUNDARIES_SCHEMA}: "
                      "{\"boundaries\": {name: {\"url\": ...}}}); a selected "
                      "name never falls back to another server"))
        return name, spec
    if _env_url():
        return None                     # an explicit export beats the file
    if default:
        return default, specs[default]
    return None


def is_named_boundary() -> bool:
    """Would the next call go to a boundary from the registry (a selected name, or the file's
    default)?"""
    try:
        return _active_spec() is not None
    except KboxMcpError:
        return False


def current_boundary_name() -> Optional[str]:
    """The name of the boundary the next call goes to, for display and provenance: the
    selected/default name, else the registry entry whose URL equals the single-boundary URL,
    else None."""
    try:
        named = _active_spec()
        if named is not None:
            return named[0]
        url = _legacy_url()
        if not url:
            return None
        specs, _default = mcp.load_boundaries()
    except KboxMcpError:
        return None
    for n, s in specs.items():
        if s["url"] == url:
            return n
    return None


def posture() -> Optional[str]:
    """The execution posture to ask the server for, or None (send nothing)."""
    try:
        named = _active_spec()
    except KboxMcpError:
        return None
    if named is not None:
        p = named[1].get("posture")
        return p if p in _POSTURES else None
    v = mcp.os.environ.get("KBOX_MCP_POSTURE", "").strip().lower()
    return v if v in _POSTURES else None


def boundaries() -> dict:
    """What the registry offers, for /api/status and the UI."""
    path = mcp.boundaries_path()
    try:
        specs, default = mcp.load_boundaries()
    except KboxMcpError as e:
        return {"path": path, "default": None, "current": None,
                "boundaries": [], "error": str(e)}
    return {"path": path, "default": default,
            "current": mcp.current_boundary_name(),
            "boundaries": [
                {"name": n, "label": s.get("label") or n, "url": s["url"],
                 **({"posture": s["posture"]} if s.get("posture") else {}),
                 **({"agent": s["agent"]} if s.get("agent") else {}),
                 **({"note": s["note"]} if s.get("note") else {}),
                 # what every agent reads about it (KernelScope's help deployment), never a secret
                 **({"public_note": s["public_note"]} if s.get("public_note") else {})}
                for n, s in specs.items()]}


_URL_IN_TEXT = re.compile(r"(?:[A-Za-z][A-Za-z0-9+.-]*)?://\S*")


def _redact_one_url(url: str) -> str:
    """Userinfo is everything up to the last '@' (a hand-written password may hold '/', '?', '#',
    ':' or '@'); an '@' in a path is over-redacted."""
    scheme, _, rest = url.partition("://")
    userinfo = "@" in rest
    if userinfo:
        rest = rest.rpartition("@")[2]
    cut = min([i for i in (rest.find("?"), rest.find("#")) if i >= 0] or [len(rest)])
    head, tail = rest[:cut], rest[cut:]
    return (scheme + "://" + ("<redacted>@" if userinfo else "") + head
            + ("?<redacted>" if tail.startswith("?") else "")
            + ("#<redacted>" if "#" in tail else ""))


def redact_urls(obj):
    """obj for display: every URL's userinfo, query and fragment replaced. Never connect with the
    result."""
    if isinstance(obj, str):
        if "://" not in obj:
            return obj
        return _URL_IN_TEXT.sub(lambda m: _redact_one_url(m.group(0)), obj)
    if isinstance(obj, dict):
        return {mcp.redact_urls(k): mcp.redact_urls(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [mcp.redact_urls(x) for x in obj]
    return obj


def boundary_names() -> list:
    try:
        return sorted(mcp.load_boundaries()[0])
    except KboxMcpError:
        return []


_UNSELECTED = object()


def resolve_agent(prefer_admin: bool = False,
                   named=_UNSELECTED) -> Tuple[str, str]:
    """(token, agent label) from one read of the credential source: two reads race a tokens.json
    swap. A named boundary's credential fields win; KBOX_MCP_TOKEN and KBOX_MCP_AGENT apply only
    on the single-boundary path."""
    if named is _UNSELECTED:
        named = _active_spec()
    if named is not None:
        bname, spec = named
        token = str(spec.get("token") or "").strip()
        if token:
            return token, mcp.token_fingerprint(token)
        path = mcp.os.path.expanduser(spec["token_file"]) \
            if spec.get("token_file") else _legacy_token_file()
        if not path:
            raise KboxMcpError(
                "mcp-config",
                f"boundary {bname!r} has no token: give it a \"token_file\" "
                f"or a \"token\" in boundaries.json, or put {_TOKENS_NAME} "
                f"in {mcp.config_dir()}")
        want = str(spec.get("agent") or "").strip()
        want_src = f"boundary {bname!r} agent"
    else:
        token = mcp.os.environ.get("KBOX_MCP_TOKEN", "").strip()
        if token:
            return token, mcp.token_fingerprint(token)
        path = _legacy_token_file()
        if not path:
            raise KboxMcpError(
                "mcp-config",
                "neither KBOX_MCP_TOKEN nor KBOX_MCP_TOKEN_FILE is set"
                + (f", and no {_TOKENS_NAME} was found in {mcp.config_dir()}"
                   if mcp.discovery_enabled()
                   else f" (config-file discovery is off: {DISCOVER_ENV}=0)"))
        want = mcp.os.environ.get("KBOX_MCP_AGENT", "").strip()
        want_src = "KBOX_MCP_AGENT"
    try:
        text = read_secret_file(path, label="token file").strip()
    except (SecretFileError, OSError) as e:
        raise KboxMcpError(
            "mcp-config", f"token file {path} unreadable: {e}")
    if not text:
        raise KboxMcpError("mcp-config", f"token file {path} is empty")
    if not text.lstrip().startswith("{"):
        return text, mcp.token_fingerprint(text)
    try:
        doc = json.loads(text)
    except json.JSONDecodeError as e:
        raise KboxMcpError(
            "mcp-config", f"token file {path} is neither a raw token nor "
            f"valid tokens.json: {e}")
    agents = (doc.get("agents") if isinstance(doc, dict) else None) or {}
    if not isinstance(agents, dict):
        raise KboxMcpError(
            "mcp-config", f"token file {path}: \"agents\" must be an object "
            "of {name: {token, tier}}")
    token, label = _pick_agent(agents, path, want, want_src, prefer_admin)
    if not token:
        raise KboxMcpError(
            "mcp-config", f"token file {path}: the token picked for "
            f"{label} is blank")
    return token, label


def _pick_agent(agents: dict, path: str, want: str, want_src: str,
                prefer_admin: bool) -> Tuple[str, str]:
    if want:
        info = agents.get(want)
        if not isinstance(info, dict) or not info.get("token"):
            raise KboxMcpError(
                "mcp-config", f"{want_src}={want!r} not found in "
                f"{path} (agents: {sorted(agents)})")
        return str(info["token"]).strip(), _agent_named(want, info)
    if prefer_admin:
        # Admin-gated calls may choose a sole admin agent; all other calls remain least-privilege.
        admin = [a for a, i in agents.items()
                 if isinstance(i, dict) and i.get("tier") == "admin"
                 and i.get("token")]
        if len(admin) == 1:
            return (str(agents[admin[0]]["token"]).strip(),
                    _agent_named(admin[0], agents[admin[0]]))
    standard = [a for a, i in agents.items()
                if isinstance(i, dict) and i.get("tier") == "standard"
                and i.get("token")]
    if len(standard) == 1:
        return (str(agents[standard[0]]["token"]).strip(),
                _agent_named(standard[0], agents[standard[0]]))
    if len(agents) == 1:
        ((name, info),) = agents.items()
        if isinstance(info, dict) and info.get("token"):
            return str(info["token"]).strip(), _agent_named(name, info)
    raise KboxMcpError(
        "mcp-config", f"token file {path} has several agents "
        f"({sorted(agents)}) — set KBOX_MCP_AGENT to pick one")


def resolve_boundary(prefer_admin: bool = False) -> Tuple[str, str, str]:
    """(url, token, agent label), or KboxMcpError('mcp-config'): env, then the standard config
    location, nothing under KBOX_MCP_OFFLINE."""
    off = mcp.offline_reason()
    if off is not None:
        raise KboxMcpError("mcp-config", off, hint=_offline_hint())
    if _relay.relay_fd() is not None:        # the serve hands every call to the page
        return _relay.RELAY_URL, "", "relay"
    named = _active_spec()                   # a selected name, or the file's
    if named is not None:                    # default — never a fallback
        token, label = mcp.resolve_agent(prefer_admin=prefer_admin, named=named)
        return named[1]["url"], token, label
    raw = mcp.os.environ.get("KBOX_MCP_URL", "").strip()
    url = _env_url()
    if not url and mcp.discovery_enabled():
        url = mcp.discover()["url"] or ""
        if mcp.url_pending(url):
            raw, url = raw or url, ""
    if not url and mcp.url_pending(raw):
        raise _pending_error(raw)
    if not url:
        raise _setup_error(
            REASON_NO_ADDRESS,
            "KBOX_MCP_URL is not set"
            + (f", and no boundary URL was discovered in {mcp.config_dir()} "
               f"({_CONFIG_NAME} 'url' / a 'url' file / {_TOKENS_NAME} 'url'). "
               f"For an existing deployment: {_err._ENDPOINT_COMMAND}" if mcp.discovery_enabled()
               else f" (config-file discovery is off: {DISCOVER_ENV}=0)"),
            _err._HINT)
    token, label = mcp.resolve_agent(prefer_admin=prefer_admin, named=None)
    return url, token, label


def resolve_config(prefer_admin: bool = False) -> Tuple[str, str]:
    """(url, token)."""
    url, token, _label = mcp.resolve_boundary(prefer_admin=prefer_admin)
    return url, token


def configured() -> Tuple[bool, Optional[str]]:
    """(True, None) when config resolves, else (False, why)."""
    try:
        mcp.resolve_config()
        return True, None
    except KboxMcpError as e:
        return False, str(e)


# Fingerprint domain separation prevents exposing the raw token's ordinary digest.
_FINGERPRINT_INFO = b"kernelscope/gpu-catalog-cache/agent-label\0"


def token_fingerprint(token: str) -> str:
    """A domain-separated SHA-256 (128 bits) label for a nameless credential. It still verifies a
    guessed token, hence the 0600 cache file."""
    return "token:" + hashlib.sha256(
        _FINGERPRINT_INFO + token.encode("utf-8", "replace")).hexdigest()[:32]


def _agent_named(name: str, info) -> str:
    """The tier rides along because it decided selectable; re-tiering an agent retires its cached
    catalog."""
    tier = info.get("tier") if isinstance(info, dict) else None
    return f"{name}#{tier or '?'}"


def _token_file_tokens(path: str) -> list:
    """Every token the token file at ``path`` holds (a raw token, or each agent of a tokens.json),
    or none when it cannot be read."""
    try:
        text = read_secret_file(path, label="token file").strip()
    except (SecretFileError, OSError):
        return []
    if not text:
        return []
    if not text.startswith("{"):
        return [text]
    try:
        doc = json.loads(text)
    except ValueError:
        return []
    agents = doc.get("agents") if isinstance(doc, dict) else None
    if not isinstance(agents, dict):
        return []
    return [str(i["token"]).strip() for i in agents.values()
            if isinstance(i, dict) and i.get("token")]


def _configured_credentials() -> list:
    """Every ``(url, token)`` this process's configuration pairs: each named boundary's URL with
    its token or token file's agents, and the single-boundary URL (KBOX_MCP_URL, or the discovered
    one) with KBOX_MCP_TOKEN and the token file's agents. Read whatever the offline setting says,
    because being offline stops new GPU work, never the cancel of a run already submitted."""
    found = mcp.discover() if _flag(DISCOVER_ENV, True) else {"url": None, "token_file": None}
    legacy = mcp.os.environ.get("KBOX_MCP_TOKEN_FILE", "").strip()
    legacy = mcp.os.path.expanduser(legacy) if legacy else (found["token_file"] or "")
    pairs: list = []
    try:
        specs = mcp.load_boundaries()[0]
    except KboxMcpError:
        specs = {}
    for spec in specs.values():
        tokens = [spec["token"].strip()] if spec.get("token") else []
        path = mcp.os.path.expanduser(spec["token_file"]) if spec.get("token_file") else legacy
        tokens += _token_file_tokens(path) if path else []
        pairs += [(spec["url"], t) for t in tokens]
    urls = [u for u in (_env_url(), found["url"]) if u and not mcp.url_pending(u)]
    tokens = [mcp.os.environ.get("KBOX_MCP_TOKEN", "").strip()]
    tokens += _token_file_tokens(legacy) if legacy else []
    pairs += [(u, t) for u in urls for t in tokens if t]
    return pairs


def configured_urls() -> list:
    """Every KernelBox URL this process's configuration names, once each and without a token: each
    named boundary's, KBOX_MCP_URL and the discovered one, the URLs :func:`_configured_credentials`
    pairs with tokens. Read whatever the offline setting says, as that is."""
    found = mcp.discover() if _flag(DISCOVER_ENV, True) else {"url": None}
    try:
        specs = mcp.load_boundaries()[0]
    except KboxMcpError:
        specs = {}
    urls = [spec["url"] for spec in specs.values()]
    urls += [u for u in (_env_url(), found["url"]) if u and not mcp.url_pending(u)]
    return list(dict.fromkeys(urls))


def recorded_config(url_digest: str, agent: str):
    """Resolve a recorded boundary using the configured credentials, without copying its token."""
    for url, token in _configured_credentials():
        if hashlib.sha256(url.encode()).hexdigest() == url_digest and mcp.token_fingerprint(token) == agent:
            return url, token
    return None


def boundary_chosen_by() -> Optional[str]:
    """How the next call's boundary was chosen, or None when nothing chose it (the registry's
    default, or a URL discovered in the config dir). The installer's placeholder in KBOX_MCP_URL
    chooses only while no registry entry wins over it: a hosted studio's serve starts with it and
    learns its address into KBOX_MCP_CONFIG_DIR, but beside a registry default it names nothing."""
    if _relay.relayed():
        return "relay"                       # the serve's page relay chose for this worker
    if mcp.selected_boundary() is not None:
        if getattr(_selected, "name", None):
            return "using"
        return "set_default_boundary" if _process_default[0] else BOUNDARY_ENV
    if _env_url():
        return "KBOX_MCP_URL"
    if mcp.os.environ.get("KBOX_MCP_URL", "").strip():
        try:
            return "KBOX_MCP_URL" if _active_spec() is None else None
        except KboxMcpError:
            return None                      # an unreadable registry chooses nothing
    return None


def refuse_offline() -> None:
    """One-shot calls get their URL from the caller, so they check KBOX_MCP_OFFLINE themselves,
    as does ``kbox compileiq``, which keeps an MCP session of its own."""
    off = mcp.offline_reason()
    if off is not None:
        raise KboxMcpError("mcp-config", off, hint=_offline_hint())


# Last, because rsi_core.mcp imports this module at its top: bound here, mcp is in sys.modules
# with every name above already defined, whichever module a process imports first.
from . import mcp  # noqa: E402
from . import _mcp_relay as _relay  # noqa: E402
