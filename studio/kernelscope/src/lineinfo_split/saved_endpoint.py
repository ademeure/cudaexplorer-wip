"""How a saved record names the KernelBox endpoint a call went to: ``endpoint_id``, a keyed digest of
its URL, never the URL. The URL's host is live and private (a Modal app, an internal serve or gateway
address), and run records, ktime documents, SASS traces, sweep and pair records, the failed-run journal,
the pending-run records and the power ledger are kept, backed up and shared. Two records with one
``endpoint_id`` went to one endpoint, which is all a reader compares.

The digest is the first 16 hex digits of an HMAC-SHA256 of the whole URL (its scheme and host in lower
case, without a default port, and nothing else changed) under this install's own key, so nobody without
the key can test a guessed URL against it. The key is 32 random bytes in a file made once, owner-only,
where the install's secrets live and outside every store and backup: ``~/.config/kernelscope/endpoint-key``
(:func:`key_path`). A store, its hosted save, a self-host rollback snapshot, a pack export or a tutorial
bundle never holds it, so an ``endpoint_id`` in any of them, or in a pasted record, confirms no guessed
endpoint to its reader; only someone who can read the key file itself can. A host that loses the file makes
a new key, and every ``endpoint_id`` stored before then matches no endpoint again: the power ledger then
refuses those entries by name (serve/power_store.py:_through), never reaching them unchecked. The hosted
studio's container, which keeps no ``~/.config``, writes the file at each start from a Modal Secret
(studio/cloud/app.py:take_endpoint_key).

A person's serve on a shared studio reads no key file: its front gives it, in its start config, an HMAC of
the person's id under the install's key (:func:`person_key`, :func:`use_key`), so their records digest
under a key of their own that the front can make again at every start. A process that has no key stores
no ``endpoint_id`` (null).

``KSCOPE_KEEP_ENDPOINT_URLS=1`` keeps the URL beside the digest as ``endpoint``, without its user name,
password, query or fragment (rsi_core.mcp.redact_urls), for debugging only; any other value, unset
included, keeps the digest alone. The power ledger keeps the digest alone whatever it says.

:func:`saved` digests the ``endpoint`` of a stamp of where a call went alone (:data:`STAMP_KEYS`), so a
person's own field of that name stays a field. Words a record saves (:func:`saved`, :func:`redact_text`)
lose the endpoint too. A URL whose host is the
host of an endpoint this process's configuration names becomes ``the KernelBox endpoint <endpoint_id>``,
the id of that configured endpoint whatever path, query or user name the words give the URL, so words a
person wrote (a ``#error`` line, a define) never test a guessed URL against the key; and that host goes
wherever the words name it alone (a TLS error names the host alone, a connection pool ``host='...'``).
Any other URL in a failure's words becomes ``a URL``, with no digest, and its host goes from the rest of
those words too. Elsewhere such a URL keeps its own words without its user name, password, query or
fragment, but in the fields a person writes (``defines``, ``notes``), which stay byte for byte. A URL
percent-encoded inside another (``https%3A%2F%2F...``) counts as a URL. Words are redacted before they are
cut, so a cut never leaves part of a host. A redaction never raises."""
from __future__ import annotations

import contextlib
import hashlib
import hmac
import os
import re
import secrets
import stat
import urllib.parse
from typing import Optional

from rsi_core import mcp as _mcp

KEEP_URLS_ENV = "KSCOPE_KEEP_ENDPOINT_URLS"
KEY_FILE_ENV = "KSCOPE_ENDPOINT_KEY_FILE"
#: the value of KEY_FILE_ENV that keeps no key at all
NO_KEY = "off"
#: the words a saved text names an endpoint by, its endpoint_id after them
WORDS = "the KernelBox endpoint"
#: what a host those words replaced leaves where the words name it alone
HOST_WORDS = "the endpoint's host"
#: what a failure's words say in place of a URL whose host no configured endpoint has, and in place of
#: that host where they name it alone
URL_WORDS = "a URL"
OTHER_HOST_WORDS = "the URL's host"
#: the words and their endpoint_id, as a reader of shipped bytes finds them (tutorial_bundle.py)
WORDS_RE = re.compile(WORDS + r" [0-9a-f]{16}\b")
#: the keys whose values are a failure's words (:func:`saved`): every URL there is where a call went
ERROR_KEYS = frozenset({"error", "errors", "hint", "why", "copy_why", "gone", "detail", "stderr",
                        "message", "warning", "warnings", "dispatch_errors", "power_note", "full_error",
                        "run_error", "problem", "problems"})
#: the keys whose values a person writes, kept byte for byte but for an endpoint's URL
USER_KEYS = frozenset({"defines", "notes"})
#: the keys that mark a dict as a stamp of where a call went, whose ``endpoint`` is that call's URL: a
#: result's stamp and a batch's envelope (kbox_batch.py) and a power ledger line carry ``boundary`` or
#: ``endpoint_id`` beside it, and a run's provenance (mcp_result.run_provenance, ktime and sasstrace) always
#: carries ``transport``, even from before endpoint_id existed, when an unnamed single-URL boundary left
#: ``boundary`` out. Any other dict's ``endpoint`` is a person's own field (:func:`saved`)
STAMP_KEYS = frozenset({"boundary", "endpoint_id", "transport"})
_KEY_BYTES = 32
_DEFAULT_PORTS = {"http": "80", "https": "443"}
# An http(s) URL in a text. Its user name and password run to the last "@" before any whitespace, as
# rsi_core.mcp.redact_urls reads them, so a quote or an angle bracket in a password does not end the URL,
# but never past a quote that closes a string of compact JSON or Python (", or "} or ':), so a later "@"
# in the record is not taken for the URL's; the rest stops at a quote, an angle bracket or the
# punctuation that ends a sentence around it.
_URL_IN_TEXT = re.compile(r"https?://(?:(?:(?![\"'][,:;}\])>])[^\s@])*@)*[^\s\"'<>]*[^\s\"'<>.,;:!?)\]}]",
                          re.IGNORECASE)
# An http(s) URL percent-encoded inside another (a login page's ?next=), up to the "&" or the space that
# ends it
_ENCODED_URL = re.compile(r"https?%3A%2F%2F[^\s\"'<>&]*", re.IGNORECASE)
# the key of each file this process read or made, by path
_keys: dict = {}
# the key use_key gave this process, alone in the list, or nothing when it was given none
_given: list = []


class KeyUnavailable(RuntimeError):
    """The endpoint key can be neither read nor made; the words name KSCOPE_ENDPOINT_KEY_FILE."""


def key_path() -> str:
    """The key file: ``KSCOPE_ENDPOINT_KEY_FILE`` (absolute, else refused; ``off`` keeps none), else
    ``${XDG_CONFIG_HOME:-~/.config}/kernelscope/endpoint-key``, where a relative XDG_CONFIG_HOME is
    ignored, as the XDG base directory spec says."""
    raw = os.environ.get(KEY_FILE_ENV, "").strip()
    if raw == NO_KEY:
        raise KeyUnavailable(f"{KEY_FILE_ENV}={NO_KEY}: this process keeps no endpoint key")
    if raw:
        if not os.path.isabs(raw):
            raise KeyUnavailable(f"{KEY_FILE_ENV}={raw!r} is not an absolute path")
        return raw
    config = os.environ.get("XDG_CONFIG_HOME", "").strip()
    if not os.path.isabs(config):
        config = os.path.join(os.path.expanduser("~"), ".config")
    return os.path.join(config, "kernelscope", "endpoint-key")


def _read_key(path: str) -> Optional[bytes]:
    """The key file's 32 bytes, or None when there is none. Refuses (KeyUnavailable) a file that is not
    this user's regular file that nobody else may read or write, without following a link or waiting on
    a FIFO."""
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC)
    except FileNotFoundError:
        return None
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or st.st_uid != os.getuid() or st.st_mode & 0o077:
            raise KeyUnavailable(f"the endpoint key {path} is not a regular file of this user that only "
                                 f"it may read (mode 600); fix or remove it, or set {KEY_FILE_ENV}")
        data = os.read(fd, _KEY_BYTES + 1)
    finally:
        os.close(fd)
    if len(data) != _KEY_BYTES:
        raise KeyUnavailable(f"the endpoint key {path} is not {_KEY_BYTES} bytes; remove it to make a "
                             f"new one, or set {KEY_FILE_ENV}")
    return data


def _key() -> bytes:
    """This process's key: the one :func:`use_key` gave it, else the install's, made once
    (owner-only, never replaced) -> its bytes; raises KeyUnavailable."""
    if _given:
        if _given[0] is None:
            raise KeyUnavailable("this serve was given no endpoint key")
        return _given[0]
    path = key_path()
    if path in _keys:
        return _keys[path]
    try:
        key = _read_key(path)
        if key is None:
            # written whole beside it, then linked in, so no reader sees a part and the first
            # process to link wins
            folder, name = os.path.split(path)
            os.makedirs(folder, mode=0o700, exist_ok=True)
            tmp = os.path.join(folder, f".{name}.{secrets.token_hex(6)}.tmp")
            fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
            try:
                try:
                    os.write(fd, secrets.token_bytes(_KEY_BYTES))
                    os.fsync(fd)
                finally:
                    os.close(fd)
                with contextlib.suppress(FileExistsError):
                    os.link(tmp, path)
            finally:
                os.unlink(tmp)
            key = _read_key(path)
    except OSError as e:
        raise KeyUnavailable(f"the endpoint key {path} can be neither read nor made ({e}); set "
                             f"{KEY_FILE_ENV} to a file this process may write") from e
    if key is None:
        raise KeyUnavailable(f"the endpoint key {path} went away while it was read; set {KEY_FILE_ENV}")
    _keys[path] = key
    return key


def key_problem() -> Optional[str]:
    """Why this process has no endpoint key now, or None when it has one."""
    try:
        _key()
    except KeyUnavailable as e:
        return str(e)
    return None


def person_key(person: str) -> Optional[bytes]:
    """The key a person's serve digests endpoints under (:func:`use_key`): an HMAC of their id under
    this install's key, which the front makes again at each of their starts and which no file holds.
    None when this install has no key."""
    try:
        key = _key()
    except KeyUnavailable:
        return None
    return hmac.new(key, b"kernelscope/person-endpoint-key\0" + person.encode("utf-8", "replace"),
                    hashlib.sha256).digest()


def use_key(key: Optional[bytes]) -> None:
    """From now on this process digests under ``key`` alone, and under none when it is None (a person's
    serve, whose front's start config gives it, serve/personal_backend.py:_bootstrap), and so does every
    process it forks; it reads and makes no key file. A process it starts afresh inherits
    ``KSCOPE_ENDPOINT_KEY_FILE=off``, so it keeps no key either rather than make one in the person's home."""
    _keys.clear()
    _given[:] = [key if isinstance(key, bytes) and len(key) == _KEY_BYTES else None]
    os.environ[KEY_FILE_ENV] = NO_KEY


def _url_parts(url: str):
    """``(scheme, user and password up to their "@", host and port, the rest)`` of ``url``. The user
    name and password run to the last "@", as rsi_core.mcp.redact_urls reads them, and the host ends
    at the first "/", "?" or "#" after it. Never raises."""
    scheme, _, rest = url.partition("://")
    user, at, after = rest.rpartition("@")
    cut = min([i for i in (after.find("/"), after.find("?"), after.find("#")) if i >= 0] or [len(after)])
    return scheme, user + at, after[:cut], after[cut:]


def _host_port(scheme: str, hostport: str):
    """``(host in lower case, port)`` of a URL's host part, the port empty when it is the scheme's
    default. Never raises."""
    if hostport.startswith("[") and "]" in hostport:              # an IPv6 address
        host, _, port = hostport.partition("]")
        host, port = host + "]", port[1:] if port.startswith(":") else ""
    else:
        host, colon, port = hostport.rpartition(":")
        if not colon or not (port.isdigit() or port == ""):
            host, port = hostport, ""
    return host.lower(), "" if port == _DEFAULT_PORTS.get(scheme.lower()) else port


def _normal(url: str) -> str:
    """``url`` as its HMAC reads it: its scheme and host in lower case and without the scheme's default
    port, everything else (user, password, path, query and fragment) as it is."""
    url = url.strip()
    if "://" not in url:
        return url
    scheme, user, hostport, rest = _url_parts(url)
    host, port = _host_port(scheme, hostport)
    return f"{scheme.lower()}://{user}{host}{':' + port if port else ''}{rest}"


def _host(url: str) -> str:
    """The host of ``url`` in lower case, or ""."""
    scheme, _user, hostport, _rest = _url_parts(url.strip())
    return _host_port(scheme, hostport)[0]


def endpoint_id(url) -> Optional[str]:
    """The first 16 hex digits of the HMAC-SHA256 of ``url`` (:func:`_normal`) under this process's
    key, or None when there is no URL or no key."""
    if not isinstance(url, str) or not url:
        return None
    try:
        key = _key()
    except KeyUnavailable:
        return None
    return hmac.new(key, _normal(url).encode("utf-8", "replace"), hashlib.sha256).hexdigest()[:16]


def current_url() -> Optional[str]:
    """The URL the next call goes to, as a record names it: rsi_core.mcp.RELAY_URL in a worker whose
    calls go through a person's page (whose own KernelBox only that page knows), else the endpoint's."""
    return _mcp.RELAY_URL if _mcp.relayed() else _mcp.endpoint_url()


def keep_urls() -> bool:
    return os.environ.get(KEEP_URLS_ENV) == "1"


def fields(url) -> dict:
    """What a record keeps for ``url``: ``endpoint_id`` (None without a key), and ``endpoint`` only
    under the switch."""
    if not isinstance(url, str) or not url:
        return {}
    return {"endpoint_id": endpoint_id(url),
            **({"endpoint": _mcp.redact_urls(url)} if keep_urls() else {})}


def scrub(rec: dict, keep: Optional[bool] = None) -> dict:
    """``rec`` with a raw ``endpoint`` replaced by its ``endpoint_id``, in place. With ``keep`` (None
    reads the switch, :func:`keep_urls`) the URL stays beside it, redacted; the power ledger passes
    False."""
    if "endpoint" in rec:
        url = rec.pop("endpoint")
        if (keep_urls() if keep is None else keep) and isinstance(url, str):
            rec["endpoint"] = _mcp.redact_urls(url)
        if rec.get("endpoint_id") is None:
            rec["endpoint_id"] = endpoint_id(url)
    return rec


def undigested(rec) -> bool:
    """Whether ``rec`` names its endpoint by a URL that cannot be digested now (no key): a power
    ledger line, which keeps it until a key can be read (serve/power_store.py:_compact)."""
    url = rec.get("endpoint") if isinstance(rec, dict) else None
    return isinstance(url, str) and bool(url) and not rec.get("endpoint_id") and endpoint_id(url) is None


class _Redaction:
    """One saved record's redaction: the endpoints this process's configuration names, read once and
    only when a text needs them, and whether URLs are kept (``keep``, None reading the switch)."""

    def __init__(self, keep: Optional[bool] = None):
        self.keep = keep_urls() if keep is None else keep
        self._ids: Optional[dict] = None

    def endpoints(self) -> dict:
        """``{host: endpoint_id}`` of each configured endpoint, the id None when there is no key or
        when several configured URLs share the host, since words naming that host could mean any."""
        if self._ids is None:
            self._ids = {}
            with contextlib.suppress(Exception):          # a configuration that cannot be read names none
                urls: dict = {}
                for u in [*_mcp.configured_urls(), _mcp.endpoint_url()]:
                    if isinstance(u, str) and "://" in u:
                        urls.setdefault(_host(u), set()).add(_normal(u))
                urls.pop("", None)
                self._ids = {h: endpoint_id(next(iter(us))) if len(us) == 1 else None
                             for h, us in urls.items()}
        return self._ids

    def named(self, url: str) -> Optional[str]:
        """The words for ``url`` when its host is a configured endpoint's: that endpoint's id, whatever
        else the URL says, so no guessed URL is ever digested; None for any other host."""
        ids = self.endpoints()
        host = _host(url)
        if host not in ids:
            return None
        if self.keep:
            return _mcp.redact_urls(url)
        return f"{WORDS} {ids[host]}" if ids[host] else "a KernelBox endpoint"

    def urls(self, text: str, one) -> str:
        """``text`` with each URL, plain or percent-encoded, replaced by ``one(url, as written)``."""
        if "://" in text:
            text = _URL_IN_TEXT.sub(lambda m: one(m.group(0), m.group(0)), text)
        if "%3a%2f%2f" in text.lower():
            text = _ENCODED_URL.sub(lambda m: one(urllib.parse.unquote(m.group(0)), m.group(0)), text)
        return text

    @staticmethod
    def hosts_gone(text: str, hosts, words: str = HOST_WORDS) -> str:
        """``text`` with each of ``hosts`` named alone as ``words``, an IPv6 address with or without its
        brackets. A host of one label ("box") stays, because it is also an ordinary word and names
        nothing outside its network."""
        for host in sorted(set(hosts) - {""}, key=len, reverse=True):
            if host.startswith("[") and host.endswith("]"):
                pats = [r"(?<![\w.-])" + re.escape(host) + r"(?::\d+)?(?![\w-]|\.\w)",
                        r"(?<![\w:.])" + re.escape(host[1:-1]) + r"(?![\w]|\.\w)"]
            elif "." in host:
                pats = [r"(?<![\w.-])" + re.escape(host) + r"(?::\d+)?(?![\w-]|\.\w)"]
            else:
                continue
            for pat in pats:
                if host.strip("[]") in text.lower():
                    text = re.sub(pat, words, text, flags=re.IGNORECASE)
        return text

    def error(self, text: str) -> str:
        """A failure's words: a configured endpoint's URL becomes its words, any other URL
        :data:`URL_WORDS`, and the host of each configured endpoint, and of each other URL replaced,
        goes wherever the words name it alone."""
        replaced = set()

        def one(url: str, written: str) -> str:
            replaced.add(_host(url))
            got = self.named(url)
            return got if got is not None else _mcp.redact_urls(url) if self.keep else URL_WORDS
        text = self.urls(text, one)
        if self.keep or not (replaced or "." in text or ":" in text):
            return text
        text = self.hosts_gone(text, self.endpoints())
        return self.hosts_gone(text, replaced - set(self.endpoints()), OTHER_HOST_WORDS)

    def field(self, text: str, user: bool) -> str:
        """Any other saved words: a configured endpoint's URL becomes its words, its host goes wherever
        the words name it alone, and every other URL loses its user name, password, query and fragment,
        but in a field a person wrote (``user``) and in its percent-encoded form."""
        def one(url: str, written: str) -> str:
            got = self.named(url)
            return got if got is not None else written if user or written != url else _mcp.redact_urls(url)
        text = self.urls(text, one)
        if self.keep or not ("." in text or ":" in text):
            return text
        return self.hosts_gone(text, self.endpoints())


def redact_text(text, keep: Optional[bool] = None):
    """A failure's words (an error, a hint, a log of a failed call) as a saved record keeps them
    (:meth:`_Redaction.error`): a URL whose host is a configured endpoint's becomes ``the KernelBox
    endpoint <endpoint_id>``, and that host ``the endpoint's host`` wherever the words name it alone; any
    other URL becomes ``a URL``, and its host ``the URL's host``. With ``keep`` (None reads the switch)
    each URL is kept without its user name, password, query or fragment. Anything but a string as it is.
    Redact before a cut, never after."""
    if not isinstance(text, str):
        return text
    return _Redaction(keep).error(text)


def saved(obj, keep: Optional[bool] = None):
    """``obj`` as a saved record keeps it, a copy: the ``endpoint`` URL of each stamp of where a call went
    (a dict with a key of :data:`STAMP_KEYS`) becomes its ``endpoint_id`` (:func:`scrub`), the words under
    :data:`ERROR_KEYS` are a failure's (:func:`redact_text`), and any other string, a person's own
    ``endpoint`` field included, loses a configured endpoint's URL and host and keeps any other URL
    without its user name, password, query or fragment, but under :data:`USER_KEYS`. With ``keep`` (None
    reads the switch) URLs are kept without those; the power ledger passes False. A list is read with one
    look at the configuration for all of it."""
    return _saved(obj, _Redaction(keep), None)


def _saved(obj, r: _Redaction, mode: Optional[str]):
    if isinstance(obj, str):
        return r.error(obj) if mode == "error" else r.field(obj, mode == "user")
    if isinstance(obj, (list, tuple)):
        return [_saved(x, r, mode) for x in obj]
    if not isinstance(obj, dict):
        return obj
    stamp = mode != "user" and not STAMP_KEYS.isdisjoint(obj)
    out = {k: (v if stamp and k == "endpoint" else
               _saved(v, r, mode or ("error" if k in ERROR_KEYS else "user" if k in USER_KEYS else None)))
           for k, v in obj.items()}
    if stamp and isinstance(out.get("endpoint"), str) and "://" in out["endpoint"]:
        scrub(out, r.keep)
    return out
