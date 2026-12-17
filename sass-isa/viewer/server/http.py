"""The viewer's HTTP layer (VIEWER plan P3): the request Handler, its GET/HEAD dispatcher, and
shared plumbing (query and body parsing, identity validators and 304s, gzip paths). Route tables
stay in app.py."""
from __future__ import annotations

import base64
import contextvars
import email.utils
import functools
import gzip
import hashlib
import io
import ipaddress
import json
import os
import re
import shutil
import socketserver
import stat
import subprocess
import sys
import threading
import traceback
import zlib
from http.server import HTTPServer, SimpleHTTPRequestHandler
from types import SimpleNamespace
from urllib.parse import parse_qs

from rsi_core import distribution, launch_key, serve_mode
from viewer.server import config as VC, ptx_lean as PL, schema_pack as SP
from viewer.server.cache import LRU, PER_ARCH, FileMemo, stat_identity as _stat_identity


def carry_context(fn):
    """`fn` for a worker thread, run in a copy of the calling request's context, so the marks the
    request runs under (rsi_core.serve_mode.request_scope) reach the work it hands out."""
    ctx = contextvars.copy_context()
    return lambda *args, **kwargs: ctx.copy().run(fn, *args, **kwargs)


def _qs(query_string: str) -> dict:
    """Parse a GET query string; blank values drop (`?flag` never arrives)."""
    return parse_qs(query_string or "")


# Raw upload bodies advertise no JSON Content-Type in a preflight.
_RAW_BODY_POSTS = frozenset({"/api/upload"})


def _preflight(app, raw_path: str, query: str) -> "tuple[str, str | None] | None":
    """(methods, allowed headers or None) a CORS preflight for `raw_path` may advertise, or None:
    only what the path takes."""
    methods = []
    if raw_path in app.get_routes:
        methods.append('GET')
    if raw_path in app.post_routes:
        methods.append('POST')
    if not methods:
        return None
    json_post = 'POST' in methods and raw_path not in _RAW_BODY_POSTS
    return ', '.join(methods + ['OPTIONS']), ('Content-Type' if json_post else None)


def _limit_offset(qs: dict, default: int, cap: int) -> tuple[int, int]:
    """(limit, offset) of a paged GET, clamped; ValueError if not integers."""
    return (max(1, min(cap, int(qs.get("limit", [str(default)])[0]))),
            max(0, int(qs.get("offset", ["0"])[0])))


def _json_object(body: bytes) -> tuple[dict | None, dict | None]:
    """Decode an API body and require a JSON object, never a scalar or list."""
    try:
        req = json.loads(body)
    except (json.JSONDecodeError, UnicodeDecodeError) as e:
        return None, {"ok": False, "error": f"bad json: {e}"}
    except RecursionError:
        return None, {"ok": False, "error": "bad json: nesting too deep"}
    if not isinstance(req, dict):
        return None, {"ok": False, "error": "JSON body must be an object"}
    return req, None


def _str_field(req: dict, key: str) -> "tuple[str, dict | None]":
    """A JSON string field ('' when absent or null); another type is a named error."""
    value = req.get(key)
    if value is None:
        return "", None
    if not isinstance(value, str):
        return "", {"ok": False, "error": f"{key} must be a string"}
    return value, None


def _instruction_hex(value: str) -> tuple[str, dict | None]:
    """Ordinary instruction spelling; F2FP and Explain keep their grammars."""
    word = value.strip().lower().replace("0x", "").replace(" ", "")
    if len(word) != 32 or any(c not in "0123456789abcdef" for c in word):
        return "", {"ok": False, "error": "expected 32 hex chars"}
    return word, None


def _request_content_length(headers) -> int:
    """Parse HTTP body framing without allowing ambiguous/unbounded reads."""
    if headers.get("Transfer-Encoding"):
        raise ValueError("Transfer-Encoding is not supported")
    values = headers.get_all("Content-Length", [])
    if not values:
        return 0
    if len(values) != 1:
        raise ValueError("multiple Content-Length headers")
    raw = values[0].strip()
    if not raw or not raw.isascii() or not raw.isdecimal():
        raise ValueError("Content-Length must be a non-negative decimal integer")
    return int(raw)


def _accepts_encoding(headers, coding: str) -> bool:
    """RFC-style Accept-Encoding token/q matching for one content coding."""
    specific = wildcard = None
    for item in (headers.get("Accept-Encoding") or "").split(","):
        fields = [field.strip() for field in item.split(";")]
        token = fields[0].lower()
        if not token:
            continue
        quality = 1.0
        for param in fields[1:]:
            name, sep, value = param.partition("=")
            if sep and name.strip().lower() == "q":
                try:
                    quality = float(value.strip())
                except ValueError:
                    quality = 0.0
                if not 0.0 <= quality <= 1.0:
                    quality = 0.0
        if token == coding.lower():
            specific = max(specific or 0.0, quality)
        elif token == "*":
            wildcard = max(wildcard or 0.0, quality)
    return (specific if specific is not None else wildcard or 0.0) > 0.0


def _http_date(mtime: float) -> str:
    """RFC-7231 date for a validator header."""
    return email.utils.formatdate(mtime, usegmt=True)


def _identity_etag(st) -> str:
    """Weak ETag over _stat_identity: for bytes served as the file holds them."""
    ident = _stat_identity(st)
    return 'W/"' + hashlib.sha1(repr(ident).encode()).hexdigest()[:20] + '"'


# one random token per server process: the code that computes a derived payload is fixed only for
# the life of a process (made at import, so it is a constant of the process, not state)
_SERVER_TOKEN = os.urandom(8).hex()


def _derived_etag(st, kind: str) -> str:
    """Weak ETag for a payload this process computes from a file (a projection, a public view):
    the file's identity and this server process's, because the code that computes it is fixed
    only for the life of a process, and a browser must not keep an older server's answer."""
    ident = (_stat_identity(st), kind, _SERVER_TOKEN)
    return 'W/"' + hashlib.sha1(repr(ident).encode()).hexdigest()[:20] + '"'


def _etag_matches(headers, etag: str) -> bool:
    inm = (headers.get('If-None-Match') or '').strip()
    return inm == '*' or any(t.strip().removeprefix('W/') == etag.removeprefix('W/')
                             for t in inm.split(',') if t.strip())


def _not_modified(headers, etag: str) -> bool:
    """304 only on an ETag match: Last-Modified has one-second resolution."""
    return headers.get('If-None-Match') is not None and _etag_matches(headers, etag)


# The headers of a request that a proxy passed on, which names itself so (the studio's door adds
# X-Forwarded-Proto to every request it relays): the same list as KernelScope's serve/csp.py.
_FORWARDED = ("Forwarded", "X-Forwarded-For", "X-Forwarded-Host", "X-Forwarded-Prefix", "X-Forwarded-Proto")
# An http or https page's origin, its host[:port] the one group
_PAGE_ORIGIN = re.compile(r"https?://([^/?#]*)")


def _one_origin(headers) -> "str | None":
    """The request's Origin when it carries exactly one, else None."""
    values = headers.get_all('Origin') or []
    return values[0] if len(values) == 1 else None


def _answered_names(h) -> set:
    """The names the viewer answers requests for: those KSCOPE_ALLOWED_HOSTS lists (cfg.allowed_hosts, loopback
    among them) and those the server is reached by (ThreadingServer.own_names). The Host check and the atlas's
    framers take this set."""
    return {*h.server.own_names, *h.app.cfg.allowed_hosts}


def _page_allowed(h, origin: str) -> bool:
    """Whether `origin` is an http or https page whose pages may read the viewer's replies and send it POSTs: one
    on a name KSCOPE_ALLOWED_HOSTS lists (cfg.allowed_hosts, loopback among them) or on the full tailnet name main
    starts it for (ThreadingServer.page_names), which reaches only this computer. Not one on the address it listens
    on: on the browser's network that address can be another device's, as when a tunnel brings a LAN viewer to a
    laptop on another network."""
    page = _PAGE_ORIGIN.fullmatch(origin.lower())
    return page is not None and VC.name_answered(VC.host_of(page.group(1)),
                                                 {*h.server.page_names, *h.app.cfg.allowed_hosts})


def _ip_literal(name: str) -> bool:
    """Whether `name` (as VC.host_of gives it, an IPv6 address in brackets) is an IP address."""
    try:
        ipaddress.ip_address(name[1:-1] if name.startswith("[") else name)
        return True
    except ValueError:
        return False


# The GETs a viewer answers without its launch key (_launch_key_answered): the IDE's page reads them from its own
# port, and a browser sends no cookie with such a read. They answer from the public instruction tables alone.
# One list with the --ssh relay's, which lets the same GETs through (rsi_core.launch_key.admit).
_KEYLESS_GETS = launch_key.VIEWER_KEYLESS_GETS


def _host_answered(h) -> bool:
    """Whether the viewer answers this request's Host: an IP address, a name of cfg.allowed_hosts, or one the
    server is reached by (ThreadingServer.own_names), matched by VC.name_answered (a loopback name exactly, any
    other with or without one trailing dot). A page of another
    site whose name was made to resolve to this computer asks with its own name, and its browser then takes the
    viewer's replies for that site's own. An IP address is never such a name: a browser sends one only when it was
    sent to that address itself. A request with no Host is answered (a tool, not a browser: a browser always sends
    one), and one with two is not."""
    hosts = h.headers.get_all('Host') or []
    if not hosts:
        return True
    name = VC.host_of(hosts[0])
    if len(hosts) != 1 or not name:
        return False
    return _ip_literal(name) or VC.name_answered(name, _answered_names(h))


def _send_cors(h) -> None:
    """Which pages may read this reply. A public viewer's data is public, and so is a reply marked
    _cors_any, so any page may (*). Any other reply names the page that asked when it is a page on a
    name the viewer answers (_page_allowed), and no page otherwise, so a browser keeps the reply from a
    page on another name. Vary: Origin keeps a cache from giving one page's answer to another."""
    if h.app.cfg.public or getattr(h, '_cors_any', False):
        h.send_header('Access-Control-Allow-Origin', '*')
        return
    h.send_header('Vary', 'Origin')
    origin = _one_origin(h.headers)
    if origin is not None and _page_allowed(h, origin):
        h.send_header('Access-Control-Allow-Origin', origin)


def _send_schema_304(h, etag: str, last_modified: str) -> None:
    """The schema routes' 304: same validators and CORS as their 200."""
    h.send_response(304)
    h.send_header('Vary', 'Accept-Encoding')
    h.send_header('Last-Modified', last_modified)
    h.send_header('ETag', etag)
    _send_cors(h)
    h.end_headers()


def _send_blob(h, blob, *, code: int = 200, gz: bool = False,
               head_only: bool = False, length=None,
               last_modified: "str | None" = None,
               etag: "str | None" = None) -> None:
    """The one JSON response emitter: status, length, gzip/Vary, CORS, then the body unless HEAD."""
    h.send_response(code)
    h.send_header('Content-Type', 'application/json')
    if gz:
        h.send_header('Content-Encoding', 'gzip')
        h.send_header('Vary', 'Accept-Encoding')
    if last_modified is not None:
        h.send_header('Last-Modified', last_modified)
    if etag is not None:
        h.send_header('ETag', etag)
    if length is None and blob is not None:
        length = len(blob)
    if length is not None:
        h.send_header('Content-Length', str(length))
    _send_cors(h)
    h.end_headers()
    if not head_only and blob is not None:
        h.wfile.write(blob)


def _gz_cached(h, path: str, identity: tuple, raw_supplier) -> bytes:
    """Gzip `raw_supplier()` once per (path, *identity); stale entries for this path leave.

    The cache lock is held only for a lookup or a store, so a cached reply never waits on a cold build.
    Cold builds run one at a time under the build lock, as they did under the one lock before: a build
    may parse a whole schema (schema.diff.json's projection, about 14 bytes per byte of file), and the
    Compare SMs page asks for several arches at once. Two requests for one file build it once."""
    key = (path, *identity)
    with h._SCHEMA_GZ_LOCK:
        blob = h._SCHEMA_GZ_CACHE.get(key)
    if blob is not None:
        return blob
    with h._SCHEMA_GZ_BUILD_LOCK:
        with h._SCHEMA_GZ_LOCK:
            blob = h._SCHEMA_GZ_CACHE.get(key)
        if blob is None:
            blob = gzip.compress(raw_supplier(), compresslevel=6)
            # the memory step clears this cache under its own lock (memory.py _drop_memos), so the sweep
            # of this path's stale entries takes it too
            with h._SCHEMA_GZ_LOCK, h._SCHEMA_GZ_CACHE.lock:
                for k in [k for k in h._SCHEMA_GZ_CACHE if k[0] == path]:
                    del h._SCHEMA_GZ_CACHE[k]
                h._SCHEMA_GZ_CACHE[key] = blob
    return blob


def _gz_caches(app) -> SimpleNamespace:
    """What _gz_cached reads off a request handler (Handler._SCHEMA_GZ_*), over the server's own State."""
    s = app.http
    return SimpleNamespace(_SCHEMA_GZ_CACHE=s.schema_gz, _SCHEMA_GZ_LOCK=s.schema_gz_lock,
                           _SCHEMA_GZ_BUILD_LOCK=s.schema_gz_build_lock)


def _plain_source(app, path: str) -> str:
    """The file a browser's request for table `path` is answered from. A public viewer reads the file, else its
    stored .gz (_public_source). Any other sends a table's stored .gz when there is one (_send_schema_payload),
    and a schema.json's own bytes."""
    gz = path + '.gz'
    if app.cfg.public or not os.path.isfile(gz) or (os.path.basename(path) == 'schema.json' and os.path.isfile(path)):
        return _public_source(path)
    return gz


def _plain_json(app, path: str) -> bytes:
    """Table `path` as its plain address sends it: its public form on a public viewer, else the file's."""
    if app.cfg.public:
        return gzip.decompress(public_table_gz(app, path))
    src = _plain_source(app, path)
    with open(src, 'rb') as f:
        raw = f.read()
    return gzip.decompress(raw) if src.endswith('.gz') else raw


def _packed_schema(app, path: str) -> bytes:
    """Schema `path` as its plain address sends it (its public form on a public viewer), packed for the wire
    (schema_pack: each value table once, as runs). pack checks every table it writes against the one it read,
    and a schema it will not pack goes out plain, which the page reads as well (app/schema_pack.js). So does
    one holding a number past a double's range, which JSON has no way to write once it is parsed."""
    raw = _plain_json(app, path)
    packed = SP.pack(json.loads(raw))
    try:
        return raw if packed is None else json.dumps(packed, separators=(",", ":"), allow_nan=False).encode()
    except ValueError:
        return raw


def packed_schema_gz(app, h, path: str, identity: tuple) -> bytes:
    """The gzip of _packed_schema, which schema.json?pack=1 sends: built once per file version, in the cache
    `h` names (a request handler, or _gz_caches at the warm)."""
    return _gz_cached(h, path + '#pack', identity, lambda: _packed_schema(app, path))


def warm_schema_gz(app) -> None:
    """Gzip the primary's schema.json into the cache its /schema.json request reads, at boot, so the first
    visitor's request sends cached bytes instead of paying the gzip: 0.73 s of the first paint for sm_120a's
    38 MB schema. The entry is the one that request would leave (about 4.4 MiB), and a memory squeeze drops it
    as before (memory.py _drop_memos). The packed form the page asks for (packed_schema_gz) is built beside it."""
    path = app.arch_paths.get(app.arch)
    if not path or not os.path.isfile(path):
        return
    cache, identity = _gz_caches(app), _stat_identity(os.stat(path))

    def _read() -> bytes:
        with open(path, 'rb') as f:
            return f.read()
    _gz_cached(cache, path, identity, _read)
    packed_schema_gz(app, cache, path, identity)


# Public mode (VIEWER_PUBLIC): a table goes out without the record of how it was derived. Its _meta keeps only
# the identity the pages bind tables by (app/core.js schemaAssetBound and loadFactored, app/modifiers.js
# tokenEvidenceComplete, arch_diff.html); the server binds by the files on disk, so its own reads are unchanged.
_PUBLIC_DROP = frozenset({"_prov", "_layer_provenance", "_gen1_provenance"})
# with any key ending _sha256; token_evidence_* for app/modifiers.js:720-722
_PUBLIC_META_KEEP = frozenset({"arch", "archs", "target_arch", "schema", "status", "format", "version", "completeness",
                               "sha256", "schema_sha", "token_evidence_complete", "token_evidence_format"})
_PUBLIC_SCALAR = (str, int, float, bool, type(None))
# what an API answer must carry before it is filtered at all, so the others pay one byte scan
_PUBLIC_MARKS = tuple(f'"{k}"'.encode() for k in ("_meta", *sorted(_PUBLIC_DROP)))


def _public_meta_value(key: str, value) -> bool:
    """Whether a _meta entry goes out: a _PUBLIC_META_KEEP or *_sha256 key whose value is a scalar or a list of
    scalars (a dict, such as one keyed by input paths, stays home)."""
    return ((key in _PUBLIC_META_KEEP or key.endswith("_sha256"))
            and (isinstance(value, _PUBLIC_SCALAR)
                 or isinstance(value, list) and all(isinstance(v, _PUBLIC_SCALAR) for v in value)))


def _public_json(raw: bytes, *, notes: bool) -> bytes:
    """`raw`, a JSON document, with each _meta cut to what _public_meta_value keeps and the _PUBLIC_DROP keys
    gone at any depth, and with `notes` the note fields too (note, notes, *_note, *_notes: derivation prose in a
    table file, where an API answer's notes are sentences the page shows)."""
    def strip(d: dict) -> dict:
        for k in [k for k in d if k in _PUBLIC_DROP
                  or notes and (k in ("note", "notes") or k.endswith(("_note", "_notes")))]:
            del d[k]
        if isinstance(d.get("_meta"), dict):
            d["_meta"] = {k: v for k, v in d["_meta"].items() if _public_meta_value(k, v)}
        return d
    return json.dumps(json.loads(raw, object_hook=strip), separators=(",", ":")).encode()


def _public_source(path: str) -> str:
    """The file a table is read from: `path`, else its stored .gz."""
    return path if os.path.isfile(path) else path + ".gz"


def public_table_gz(app, path: str) -> bytes:
    """The gzip of table `path` in public form (_public_json); built once per file version (http.State.public_gz)
    and at start by warm_public_tables."""
    def build(src: str) -> bytes:
        with open(src, "rb") as f:
            raw = f.read()
        return gzip.compress(_public_json(gzip.decompress(raw) if src.endswith(".gz") else raw, notes=True),
                             compresslevel=6)
    return app.http.public_gz.get(_public_source(path), build)


def ptx_examples_gz(app, path: str) -> "tuple[bytes, dict, str] | None":
    """ptx_correlation.json `path` split for the wire (ptx_lean.split), from what its plain address sends: the
    gzip of the lean document, which ?lean=1 sends; per PTX key the gzip of that key's whole examples, which
    ?examples=<key> sends; and the table's mark, a hash of the plain document that the lean one carries as
    "$lean", so a page never puts one table's examples into another (?of=<mark>). Built once per file version
    (http.State.ptx_lean). None: a document split refuses, which goes out plain."""
    def build(_src: str):
        raw = _plain_json(app, path)
        parts = PL.split(json.loads(raw))
        if parts is None:
            return None
        lean, whole = parts
        lean[PL.LEAN] = mark = hashlib.sha256(raw).hexdigest()[:16]

        def gz(doc) -> bytes:
            return gzip.compress(json.dumps(doc, separators=(",", ":"), allow_nan=False).encode(), compresslevel=6)
        try:
            return gz(lean), {key: gz(examples) for key, examples in whole.items()}, mark
        except ValueError:                  # a number past a double's range, which JSON cannot write again
            return None
    # one at a time: a build parses the whole table, and a page's resting pointer asks for several keys at once
    with app.http.ptx_lean_lock:
        return app.http.ptx_lean.get(_plain_source(app, path), build)


def warm_public_tables(app) -> None:
    """Public mode: every arch's served tables in public form at start, the primary's first, so no first load
    waits for the filter (1.5 s for sm_120a's 38 MB schema.json and 5 s for its rw_synth on the shared server, 2026-11-29).
    It has its own thread, because the whole set takes about a minute. Each schema is packed as well
    (packed_schema_gz) and each PTX table split (ptx_examples_gz), since those are the forms the page asks for."""
    for a in sorted(app.arch_paths, key=lambda a: a != app.arch):
        paths = [app.arch_paths[a], *(AS._arch_asset_path(app, a, n) for n in sorted(AS._ARCH_ASSET_NAMES))]
        for path in filter(None, paths):
            try:
                public_table_gz(app, path)
                if path == app.arch_paths[a]:
                    packed_schema_gz(app, _gz_caches(app), path, _stat_identity(os.stat(path)))
                elif os.path.basename(path) == PL.TABLE:
                    ptx_examples_gz(app, path)
            except (OSError, ValueError, EOFError, RecursionError, zlib.error) as e:
                print(f"public warm: {path}: {type(e).__name__}: {e}", file=sys.stderr)


def _send_gz_file(h, gz_path: str, *, gz: bool, head_only: bool = False) -> None:
    """A stored .gz: as gzip when accepted, else streamed decompressed with unknown length and the
    connection closed after (an unframed body must not smear into the next response)."""
    if gz:
        size = os.path.getsize(gz_path)
        f = None if head_only else open(gz_path, 'rb')
        _send_blob(h, None, gz=True, length=size)
    else:
        f = None if head_only else gzip.open(gz_path, 'rb')
        h.close_connection = True
        h.send_response(200)
        h.send_header('Content-Type', 'application/json')
        h.send_header('Connection', 'close')
        h.send_header('Vary', 'Accept-Encoding')
        _send_cors(h)
        h.end_headers()
    if f is not None:
        try:
            with f:
                shutil.copyfileobj(f, h.wfile, 1 << 20)
        except OSError:
            h.close_connection = True


def _maybe_send_json_gz(h, raw_path: str, *, head_only: bool = False) -> bool:
    """A .gz sibling for large static JSON when gzip is accepted, else streamed decompression when
    only the .gz exists. True: sent."""
    fs_path = h.translate_path(raw_path)
    gz_path = fs_path + '.gz'
    gz = _accepts_encoding(h.headers, 'gzip')
    if not os.path.isfile(gz_path) or not (gz or not os.path.exists(fs_path)):
        return False
    try:
        _send_gz_file(h, gz_path, gz=gz, head_only=head_only)
    except OSError:
        return False
    return True


# Text gzip cached by file identity; no-cache stays because ?v= tokens are not content hashes.
_STATIC_GZ_MIN = 4096
_STATIC_GZ_MAX = 48 * 1024 * 1024
_STATIC_GZ_EXT = ('.js', '.mjs', '.css', '.html', '.svg', '.txt', '.md', '.json')
_STATIC_GZ_BUDGET = 32 * 1024 * 1024


class State:
    """Gzip caches: schema bodies by file identity and static text under a byte budget."""

    def __init__(self):
        self.schema_gz = LRU(PER_ARCH)
        self.schema_gz_lock = threading.Lock()
        # the lock cold builds run under, one at a time, each with its own second lookup and its store;
        # a request that finds its gzip cached on its first lookup never takes it (_gz_cached)
        self.schema_gz_build_lock = threading.Lock()
        self.static_gz = LRU(weigh=len, maxweight=_STATIC_GZ_BUDGET)
        # public mode's tables (public_table_gz): about 20 an arch, 9 MB of gzip for the largest schema
        self.public_gz = FileMemo(8 * PER_ARCH)
        # each arch's PTX table split for the wire (ptx_examples_gz): about 6 MB of gzip an arch
        self.ptx_lean = FileMemo(PER_ARCH)
        self.ptx_lean_lock = threading.Lock()


def _static_gz_body(cache: LRU, key, raw: bytes) -> bytes:
    """gzip `raw` once per file version; LRU entries leave past the budget."""
    hit = cache.lookup(key)
    if hit is None:
        hit = cache.put(key, gzip.compress(raw, compresslevel=6))
    return hit


def _maybe_send_static_gz(h, raw_path: str, *, head_only: bool = False) -> bool:
    """A gzipped viewer text asset when accepted; False for anything else (falls through to
    send_head)."""
    if not _accepts_encoding(h.headers, 'gzip'):
        return False
    fs = h.translate_path(raw_path)
    if raw_path.endswith('/') and os.path.isdir(fs):
        fs = os.path.join(fs, 'index.html')
        raw_path = raw_path + 'index.html'
    # The prefix gateway shims and compresses unencoded HTML itself.
    if raw_path.lower().endswith('.html') and h.headers.get('X-Forwarded-Prefix'):
        return False
    if not raw_path.lower().endswith(_STATIC_GZ_EXT):
        return False
    page = raw_path.lower().endswith('.html')
    # Identity from the open file: a replace after a stat would lie.
    try:
        with open(fs, 'rb') as f:
            st = os.fstat(f.fileno())
            if not stat.S_ISREG(st.st_mode) \
                    or not (_STATIC_GZ_MIN <= st.st_size <= _STATIC_GZ_MAX):
                return False
            etag, last_modified = _identity_etag(st), h.date_time_string(st.st_mtime)
            # A page is read before a 304 too, because its policy hashes the bytes; a read that fails or meets a
            # change answers 503 here (_page_bytes), never the stdlib's reopened copy.
            if page:
                raw = _page_bytes(h, f, st)
                if raw is None:
                    return True
                h._page_hashes = inline_script_hashes(raw)
            if _not_modified(h.headers, etag):
                h.send_response(304)
                h.send_header('ETag', etag)
                h.end_headers()
                return True
            if not page:
                raw = _whole_file(f, st)
                if raw is None:       # an asset that changed under the read goes the stdlib's way, as before
                    return False
    except OSError:
        return False
    # a page is compressed from the very bytes its policy hashed, never taken from the cache, which holds a
    # version by its file identity and could hold other bytes of the same identity (a rewrite in place)
    body = (gzip.compress(raw, compresslevel=6) if page
            else _static_gz_body(h.app.http.static_gz, (fs, *_stat_identity(st)), raw))
    h.send_response(200)
    h.send_header('Content-Type', h.guess_type(fs))
    h.send_header('Content-Length', str(len(body)))
    h.send_header('Content-Encoding', 'gzip')
    h.send_header('Vary', 'Accept-Encoding')
    h.send_header('Last-Modified', last_modified)
    h.send_header('ETag', etag)
    h.end_headers()
    if not head_only:
        try:
            h.wfile.write(body)
        except OSError:
            pass
    return True




# The policy every viewer page is sent with (Handler.end_headers): scripts only from the viewer's own files and the
# page's own inline scripts by hash, styles from its files and inline (the pages and the atlas set style attributes),
# requests and frames to the viewer alone, and no plugin, <base> or form to another site. {framers} are the pages
# that may frame it (_framers).
_PAGE_POLICY = ("default-src 'self'; script-src 'self'{scripts}; style-src 'self' 'unsafe-inline'; "
                "img-src 'self' data: blob:; font-src 'self' data:; connect-src 'self'; frame-src 'self'; "
                "worker-src 'none'; object-src 'none'; base-uri 'none'; form-action 'self'; frame-ancestors {framers}")
_INLINE_SCRIPT = re.compile(rb"<script\b([^>]*)>(.*?)</script\s*>", re.I | re.S)
_SCRIPT_SRC = re.compile(rb"\bsrc\s*=", re.I)
_SCRIPT_TYPE = re.compile(rb"""\btype\s*=\s*["']?([^"'\s>]+)""", re.I)
# a name a policy's source can carry; an IPv6 address cannot be one
_POLICY_NAME = re.compile(r"[a-z0-9]([a-z0-9.-]*[a-z0-9])?")


def inline_script_hashes(html: bytes) -> tuple:
    """The policy's word ('sha256-<base64>') for each inline script a browser runs in page `html`: each <script>
    with no src whose type, if it names one, is a module or JavaScript (a data block, such as application/json,
    never runs). A browser hashes a script's text after its parser has made every CR LF and lone CR an LF, so the
    hash is taken after the same, as KernelScope's serve/csp.py takes it, and a CRLF checkout's pages still run."""
    out = []
    for attrs, body in _INLINE_SCRIPT.findall(html):
        kind = _SCRIPT_TYPE.search(attrs)
        if _SCRIPT_SRC.search(attrs) or kind and kind.group(1).lower() not in (b"module", b"text/javascript",
                                                                               b"application/javascript"):
            continue
        text = body.replace(b"\r\n", b"\n").replace(b"\r", b"\n")
        out.append("sha256-" + base64.b64encode(hashlib.sha256(text).digest()).decode())
    return tuple(out)


def _framers(h, raw_path: str) -> str:
    """Which pages may frame page `raw_path`: the viewer's own pages, and for the atlas also a page on loopback or
    on any name the viewer answers by its settings (cfg.allowed_hosts and the server's own_names, as
    _host_answered), at any port and either scheme, because KernelScope's atlas pane frames it from its own origin
    (webui/atlaspane.js): on loopback at another port, on a name KSCOPE_ALLOWED_HOSTS lists, or behind the
    studio's door on the viewer's own origin. Nothing of the request goes in, so no reply repeats a name a request
    chose. An IPv6 address, [::1] included, cannot be named: Chromium refuses the source expression
    (frame-ancestors "does not support the source expression 'http://[::1]:*'", seen 2026-12-12), so a
    KernelScope page on [::1] frames the atlas only by a name such as localhost."""
    if raw_path != '/atlas.html':
        return "'self'"
    names = {n for n in _answered_names(h) if n and _POLICY_NAME.fullmatch(n)}
    return "'self'" + "".join(f" http://{n}:* https://{n}:*" for n in sorted(names))


def _whole_file(f, st) -> "bytes | None":
    """All of open file `f`, whose fstat is `st`, read once, or None when the read fails, comes back another length
    than `st` says, or the file's identity (_stat_identity: size, mtime and ctime among it) is another after the read
    than before it. The bytes then belong to `st`, so its ETag names them. A page's reply hashes, sends and
    compresses these very bytes, so its policy names exactly what the browser runs, and nothing of a broken read is
    kept."""
    try:
        body = f.read()
        after = os.fstat(f.fileno())
    except OSError:
        return None
    return body if len(body) == st.st_size and _stat_identity(after) == _stat_identity(st) else None


# A page is read whole into memory before its first byte goes out, so it has a ceiling. The largest shipped page is
# about 38 KB.
_PAGE_MAX = 4 * 1024 * 1024


def _page_bytes(h, f, st) -> "bytes | None":
    """The bytes of page file `f` (fstat `st`), read once by _whole_file, or None after answering 503 itself: for a
    page over _PAGE_MAX, with a line on stderr, since only the operator can fix that, and for a read that failed or
    met a change, which asking again mends."""
    if st.st_size > _PAGE_MAX:
        print(f"[viewer] {h.translate_path(h.path)} is {st.st_size} bytes, over the {_PAGE_MAX}-byte ceiling for a "
              "page: answered 503", file=sys.stderr)
        h.send_error(503, "this page is larger than the viewer serves")
        return None
    body = _whole_file(f, st)
    if body is None:
        h.send_error(503, "the page changed or could not be read; ask again")
    return body


def _page_policy(h) -> str:
    """The Content-Security-Policy of the page this reply sends ('/' or a .html the static rule serves): its inline
    scripts as the serving path hashed them from the bytes it sends (h._page_hashes; none for a page that was not
    found)."""
    path = h.path.split('?', 1)[0].split('#', 1)[0]
    scripts = getattr(h, '_page_hashes', ())
    return _PAGE_POLICY.format(scripts="".join(f" '{s}'" for s in scripts), framers=_framers(h, path))


def _truthy(val: str) -> bool:
    return (val or "").strip().lower() in ("1", "true", "yes", "on")


def _tailscale_self() -> tuple[str | None, str | None]:
    """Return (tailnet_ipv4, magicdns_name) for this host, or (None, None)."""
    try:
        res = subprocess.run(
            ["tailscale", "ip", "-4"], capture_output=True, text=True, timeout=5
        )
    except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
        return None, None
    if res.returncode != 0:
        return None, None
    ips = [ln.strip() for ln in (res.stdout or "").splitlines() if ln.strip()]
    ip = ips[0] if ips else None
    name = None
    try:
        st = subprocess.run(
            ["tailscale", "status", "--json"],
            capture_output=True, text=True, timeout=5,
        )
        if st.returncode == 0:
            name = (json.loads(st.stdout).get("Self") or {}).get("DNSName")
            if name:
                name = name.rstrip(".")
    except (FileNotFoundError, subprocess.TimeoutExpired, OSError,
            json.JSONDecodeError):
        pass
    return ip, name


def _resolve_bind(cfg) -> tuple[str, str, str | None]:
    """(host, mode_label, public_hostname): default 127.0.0.1; `tailnet` binds only the tailnet
    IP; `host` wins."""
    explicit = cfg.host
    if explicit:
        return explicit, f"explicit host ({explicit})", None
    if cfg.tailnet:
        ip, name = _tailscale_self()
        if ip:
            return ip, "tailnet", name
        print("VIEWER_TAILNET set but no Tailscale IP found — is tailscaled "
              "up? Falling back to local-only.", file=sys.stderr)
    return "127.0.0.1", "local-only", None


# Families after the shared helpers, so either side can load first.
from viewer.server import assets as AS, corpus as C, evidence as EV, memory as MEM  # noqa: E402


def _asset_missing_error(app, arch: str, fname: str) -> str:
    """The 404 for /schemas/<arch>/<fname>: a fleet arch without a shipped schema says why, a known
    arch names the missing asset ("unknown arch" would invite a wrong-arch retry)."""
    from rsi_core.arches import ALL_ARCHS
    if why := distribution.advanced_refusal(arch):
        return why
    if ((app.cfg.absent_arch_note or "").strip() and arch not in app.arch_paths
            and arch in ALL_ARCHS):
        return app.schema_request_error(arch)
    if arch in C._known_archs(app):
        return (f"architecture {arch!r} has no {fname} "
                "(asset not provisioned for this SM)")
    return f"unknown arch {arch!r} (see /api/archs)"

# Allowlisted repo docs only.
_DOC_PATHS = {"/docs/METRICS.md": ("docs", "METRICS.md")}
_EXAMPLE_PATH_RE = re.compile(
    r"/examples/trivial/(?:([a-z0-9_]+)/(add_one\.(?:cubin|ptx|sass))"
    r"|(add_one\.cu|manifest\.json|README\.md))")
_ARCH_FILE_RE = re.compile(r'/schemas/([a-z0-9_]+)/([a-z0-9_]+)\.json')
_ARCH_DIFF_RE = re.compile(r'/schemas/([a-z0-9_]+)/schema\.diff\.json')
# The static files a page loads (every src, href, import and fetch of the viewer's HTML and JS): a file
# of the viewer's root, app/ or atlas/, of one of these kinds. Nothing else under the viewer's folder is
# served: not server/, tests/, docs/ or db/, a script, a note, a dotfile or a folder's listing. The path
# is matched as the client sent it, so an escape (%2e), `..`, `//`, a trailing dot or upper case is no match.
_STATIC_PATH_RE = re.compile(r'/(?:(?:app|atlas)/)?[a-z0-9_]+(?:[.-][a-z0-9_]+)*\.(?:html|js|mjs|css|json)')


def log_exception(app, what: str) -> None:
    """The exception being handled, on stderr. Without `access_log` it is the frames and the
    exception's type only, because its message can quote the request (a mnemonic, a SASS line)."""
    if app.cfg.access_log:
        traceback.print_exc()
        return
    exc = sys.exc_info()[1]
    sys.stderr.write(f"{what}: {type(exc).__name__} (its message is logged only with access_log)\n"
                     + "".join(traceback.format_tb(exc.__traceback__)))


def _guarded(app, fn, arg) -> dict:
    """Run one API handler; an exception is a logged 500 JSON reply. Without `keep_requests` it runs
    as a request that keeps nothing it sent (rsi_core.serve_mode.keep_nothing), which the shared
    nvdisasm store and the tools' notes ask. It is one request of memory.py, so each arch it uses
    stays loaded until it returns, and a load past the ceiling answers 503 `memory_limit`."""
    try:
        with serve_mode.request_scope(not app.cfg.keep_requests), MEM.request(app):
            return fn(app, arg)
    except MEM.Refused as exc:          # the ceiling (memory.py): nothing past it loaded
        return {"ok": False, "code": "memory_limit", "error": str(exc), "_status": 503}
    except Exception as exc:
        log_exception(app, f"internal error in {getattr(fn, '__name__', 'a handler')}")
        return {"ok": False, "error": f"internal error: {type(exc).__name__}",
                "_status": 500}


class Handler(SimpleHTTPRequestHandler):
    # A slow client trickling a body cannot pin a thread.
    timeout = 30

    def __init__(self, request, client_address, server):
        super().__init__(request, client_address, server,
                         directory=server.app.viewer_dir)

    @property
    def app(self):
        """The App this connection serves: its server's."""
        return self.server.app

    def end_headers(self):
        self.send_header('Cache-Control', 'no-cache')
        # Every reply: a browser takes it as the type it is sent as, sends a viewer page's address to
        # the viewer alone, and lets only the viewer's own pages frame it. A page also carries its
        # policy (_page_policy), whose frame-ancestors lets pages on the names the viewer answers
        # frame the atlas, because KernelScope frames it from its own origin (webui/atlaspane.js);
        # X-Frame-Options cannot name them, so the atlas goes without it.
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.send_header('Referrer-Policy', 'same-origin')
        path = getattr(self, 'path', '').split('?', 1)[0].split('#', 1)[0]
        refused = getattr(self, '_status', None) == 421        # _refuse_host: no page went out
        if not refused and (path == '/' or path.endswith('.html') and _STATIC_PATH_RE.fullmatch(path)):
            self.send_header('Content-Security-Policy', _page_policy(self))
        if path != '/atlas.html':
            self.send_header('X-Frame-Options', 'SAMEORIGIN')
        if getattr(self, '_cors_any', False):
            # Public replies: ACAO * without credentials.
            self.send_header('Access-Control-Allow-Origin', '*')
        super().end_headers()

    def parse_request(self):
        # each request of a connection starts with no page hashes; the path that serves a page sets them, from the
        # bytes it sends, for its policy
        self._page_hashes = ()
        return super().parse_request()

    def send_response(self, code, message=None):
        self._sent_once = set()
        self._status = code
        super().send_response(code, message)

    def send_head(self):
        """The stdlib path for a regular file, with a file-identity ETag, from one open file. A page is read into
        memory once (_page_bytes), and its policy hashes, its body and its ETag are those bytes; one that changed
        under the read, could not be opened or read, or is over _PAGE_MAX answers 503 and keeps nothing. Only a path
        with no file of ours to read (none there, a directory, one we may not read) is the stdlib's, which then never
        opens a file, because it would send a page without its policy's hashes."""
        path = self.translate_path(self.path)
        if os.path.isdir(path) and self.path.split('?', 1)[0].endswith('/'):
            path = os.path.join(path, 'index.html')
        try:
            f = open(path, 'rb')
        except (FileNotFoundError, NotADirectoryError, IsADirectoryError, PermissionError, ValueError):
            return super().send_head()          # the stdlib's 404, or a directory's redirect
        except OSError:                         # a moment's failure (EIO, EMFILE, ...): ask again
            self.send_error(503, "the file could not be read; ask again")
            return None
        try:
            st = os.fstat(f.fileno())
            if not stat.S_ISREG(st.st_mode):
                f.close()
                return super().send_head()
            etag = _identity_etag(st)
            if path.endswith('.html'):
                body = _page_bytes(self, f, st)
                f.close()
                if body is None:      # answered 503
                    return None
                self._page_hashes = inline_script_hashes(body)
                f = io.BytesIO(body)
            if _not_modified(self.headers, etag):
                f.close()
                self.send_response(304)
                self.send_header('ETag', etag)
                self.end_headers()
                return None
            self.send_response(200)
            self.send_header('Content-type', self.guess_type(path))
            self.send_header('Content-Length', str(st.st_size))
            self.send_header('Last-Modified', self.date_time_string(st.st_mtime))
            self.send_header('ETag', etag)
            self.end_headers()
            return f
        except BaseException:
            f.close()
            raise

    # The headers a reply carries once, whoever sends one first: two values of ACAO ("*, *") fail
    # CORS, and a second of the others only repeats the first.
    _ONE_VALUE = ('access-control-allow-origin', 'x-content-type-options', 'referrer-policy',
                  'x-frame-options', 'content-security-policy')

    def send_header(self, keyword, value):
        k = keyword.lower()
        if k == 'access-control-allow-credentials':
            return
        if k in self._ONE_VALUE:
            sent = getattr(self, '_sent_once', None)
            if sent is None:
                sent = self._sent_once = set()
            if k in sent:
                return
            sent.add(k)
        super().send_header(keyword, value)

    def do_GET(self):
        self._dispatch("GET")

    def do_HEAD(self):
        self._dispatch("HEAD")

    def do_POST(self):
        self._dispatch("POST")

    def _dispatch(self, method: str) -> None:
        """The dispatcher. A request for a name the viewer does not answer is refused first
        (_host_answered). HEAD is GET without a body and runs no API route (HEAD /api/<route> is
        the static 404 the served goldens pin). POST runs app.post_routes."""
        if not _host_answered(self):
            self._refuse_host(head_only=method == "HEAD")
            return
        if not self._launch_key_answered(method):
            return
        if method == "POST":
            self._dispatch_post()
            return
        head_only = method == "HEAD"
        app = self.app
        raw_path = self.path.split('?', 1)[0].split('#', 1)[0]
        q = self.path.split('?', 1)[1] if '?' in self.path else ''
        query = q.split('#', 1)[0]
        optional = 'optional=1' in query.split('&')
        packed = 'pack=1' in query.split('&')        # a schema packed for the wire (_send_packed_schema)
        # the PTX table without its example bodies, or one PTX key's bodies of the table marked `of`
        # (_send_ptx_examples): (None, None), or (key, mark or None)
        asked = parse_qs(query, keep_blank_values=True)
        ptx_part = ((asked['examples'][0], asked.get('of', [None])[0]) if 'examples' in asked
                    else (None, None) if 'lean=1' in query.split('&') else None)
        if raw_path == '/coverage_by_variant.json':
            self._send_coverage_payload(
                app.arch, EV._coverage_path(app, app.arch), app.schema_path,
                head_only=head_only, optional=optional)
            return
        # The boot payload is the schema the process decodes, not a viewer-root copy.
        if raw_path == '/schema.json':
            self._send_schema_payload(app.arch, head_only=head_only, packed=packed)
            return
        if raw_path[1:] in AS._ARCH_ASSET_NAMES:
            self._send_flat_asset(raw_path[1:], head_only=head_only,
                                  optional=optional)
            return
        m = _ARCH_FILE_RE.fullmatch(raw_path)
        if m and (m.group(2) == 'schema'
                  or m.group(2) + '.json' in AS._ARCH_ASSET_NAMES):
            self._send_schema_payload(m.group(1), m.group(2) + '.json', head_only=head_only,
                                      optional=optional, packed=packed, ptx_part=ptx_part)
            return
        m = _ARCH_DIFF_RE.fullmatch(raw_path)
        if m:
            self._send_diff_schema_payload(m.group(1), head_only=head_only)
            return
        m = _EXAMPLE_PATH_RE.fullmatch(raw_path)
        if m:
            self._send_example_payload(m, head_only=head_only)
            return
        if raw_path in _DOC_PATHS:
            self._send_doc(_DOC_PATHS[raw_path], head_only=head_only)
            return
        route = None if head_only else app.get_routes.get(raw_path)
        if route is not None:
            # An API names its architecture in arch (agent/diff in a and b). A CUDA-only one gets the same
            # answer from every route, as the viewer answers other arch errors (ok false).
            keys = ("a", "b") if raw_path == "/api/agent/diff" else ("arch",)
            if why := distribution.advanced_refusal(*(v for k in keys
                                                       for v in [v for v in asked.get(k, ()) if v.strip()][:1])):
                self._send_json({"ok": False, "code": "cuda_only_arch", "error": why})
                return
            fn, heavy = route
            if heavy and not app.heavy.acquire(timeout=20):
                self._send_json({"ok": False, "error": "server busy — retry"},
                                503)
                return
            try:
                self._send_json(_guarded(app, fn, q))
            finally:
                if heavy:
                    app.heavy.release()
            MEM.after_request(app)
            return
        if raw_path != '/' and not _STATIC_PATH_RE.fullmatch(raw_path):
            self.send_error(404, "File not found")      # the stdlib's reply for a file that is not there
            return
        if raw_path.endswith('.json') and app.cfg.public and self._send_public_table(
                self.translate_path(raw_path), head_only=head_only):
            return
        if raw_path.endswith('.json') and _maybe_send_json_gz(
                self, raw_path, head_only=head_only):
            return
        if _maybe_send_static_gz(self, raw_path, head_only=head_only):
            return
        return super().do_HEAD() if head_only else super().do_GET()

    def _send_json(self, obj: dict, code: int = 200,
                   *, head_only: bool = False) -> None:
        if isinstance(obj, dict) and "_status" in obj:
            code = obj.pop("_status")
        raw = json.dumps(obj).encode()
        if self.app.cfg.public and any(m in raw for m in _PUBLIC_MARKS):
            raw = _public_json(raw, notes=False)
        # Below the threshold headers outweigh the saving.
        gz = len(raw) >= _STATIC_GZ_MIN and _accepts_encoding(self.headers, 'gzip')
        _send_blob(self, gzip.compress(raw, compresslevel=5) if gz else raw,
                   code=code, gz=gz, head_only=head_only)

    @property
    def _SCHEMA_GZ_CACHE(self):
        return self.app.http.schema_gz

    @property
    def _SCHEMA_GZ_LOCK(self):
        return self.app.http.schema_gz_lock

    @property
    def _SCHEMA_GZ_BUILD_LOCK(self):
        return self.app.http.schema_gz_build_lock

    def _send_coverage_payload(self, arch: str, path: str, schema_path: str,
                               *, head_only: bool = False,
                               optional: bool = False) -> None:
        data, raw, identity, reasons = EV._read_fresh_coverage(
            self.app, path, arch, schema_path)
        if data is None or raw is None or identity is None:
            self._send_json(
                {"ok": False, "unavailable": True,
                 "error": "stale coverage: " + EV._coverage_message(self.app, reasons)},
                200 if optional else 409, head_only=head_only)
            return
        if self.app.cfg.public and self._send_public_table(path, head_only=head_only):
            return
        accepts_gz = _accepts_encoding(self.headers, 'gzip')
        blob = (_gz_cached(self, path, identity, lambda: raw)
                if accepts_gz else raw)
        _send_blob(self, blob, gz=accepts_gz, head_only=head_only)

    def _send_flat_asset(self, name: str, *, head_only: bool = False,
                         optional: bool = False) -> None:
        """Serve a flat viewer-root evidence URL as the PRIMARY arch's own."""
        app = self.app
        path = AS._primary_flat_asset(app, name)
        if path is None:
            self._send_json(
                {"ok": False, "unavailable": True,
                 "error": f"architecture {app.arch!r} has no {name} "
                          "(asset not provisioned for this SM)"},
                200 if optional else 404, head_only=head_only)
            return
        if name == 'coverage_by_variant.json':
            self._send_coverage_payload(app.arch, path, app.schema_path,
                                        head_only=head_only, optional=optional)
            return
        self._send_schema_payload(app.arch, name, head_only=head_only,
                                  optional=optional, path=path)

    def _send_public_table(self, path: str, *, head_only: bool = False) -> bool:
        """Public mode: table `path` in public form (public_table_gz) under an ETag of its own, never the file
        as it is (a stored .gz beside it may be older). False only when the file is absent."""
        src = _public_source(path)
        if not os.path.isfile(src):
            return False
        try:
            st = os.stat(src)
            blob = public_table_gz(self.app, path)
        except (OSError, ValueError, EOFError, RecursionError, zlib.error) as exc:
            self._send_json({"ok": False, "error": f"read fail: {exc}"}, 500, head_only=head_only)
            return True
        last_modified, etag = _http_date(st.st_mtime), _derived_etag(st, 'public')
        if _etag_matches(self.headers, etag):
            _send_schema_304(self, etag, last_modified)
            return True
        gz = _accepts_encoding(self.headers, 'gzip')
        _send_blob(self, blob if gz else gzip.decompress(blob), gz=gz, head_only=head_only,
                   last_modified=last_modified, etag=etag)
        return True

    def _send_proof_payload(self, path: str, *, head_only: bool = False) -> None:
        """proof.json in its public form (`public_proof`: the stored record names the earning
        machine's paths); unparseable is refused (500), being invalid and not known path-free."""
        src = path if os.path.isfile(path) else path + '.gz'
        try:
            st = os.stat(src)
            with open(src, 'rb') as f:
                raw = f.read()
            if src != path:
                raw = gzip.decompress(raw)
        except (OSError, EOFError, zlib.error) as exc:  # BadGzipFile is an OSError.
            self._send_json({"ok": False, "error": f"read fail: {exc}"}, 500,
                            head_only=head_only)
            return
        ident = _stat_identity(st)
        last_modified = _http_date(st.st_mtime)
        etag = _derived_etag(st, 'public')
        if _etag_matches(self.headers, etag):
            _send_schema_304(self, etag, last_modified)
            return
        try:
            doc = json.loads(raw)
        except (ValueError, RecursionError) as exc:
            self._send_json({"ok": False, "error": f"proof.json is not JSON ({exc})"},
                            500, head_only=head_only)
            return
        public = EV.VER.public_proof(doc)
        blob = raw if public == doc else (
            json.dumps(public, indent=1, sort_keys=True) + "\n").encode()
        gz = _accepts_encoding(self.headers, 'gzip')
        if gz:
            blob = _gz_cached(self, path + '#public', ident, lambda: blob)
        _send_blob(self, blob, gz=gz, head_only=head_only,
                   last_modified=last_modified, etag=etag)

    def _send_diff_schema_payload(self, arch: str, *,
                                  head_only: bool = False) -> None:
        """GET /schemas/<arch>/schema.diff.json: arch_diff_projection of the served schema, gzipped
        and memoised by identity; the primary refuses once its disk bytes leave the boot
        snapshot."""
        app = self.app
        if arch == app.arch and EV._primary_schema_changed(app):
            self._send_json({"ok": False, "error": EV._PRIMARY_SCHEMA_CHANGED},
                            409, head_only=head_only)
            return
        path = app.arch_paths.get(arch)
        if path is None or not os.path.isfile(path):
            self._send_json({"ok": False,
                             "error": app.schema_request_error(arch)}, 404,
                            head_only=head_only)
            return
        try:
            st = os.stat(path)
            last_modified, etag = _http_date(st.st_mtime), _derived_etag(st, 'arch_diff')
            if _etag_matches(self.headers, etag):
                _send_schema_304(self, etag, last_modified)
                return
            blob = _gz_cached(self, path + '#arch_diff', _stat_identity(st),
                              lambda: AS._arch_diff_projection_bytes(path))
            gz = _accepts_encoding(self.headers, 'gzip')
            _send_blob(self, blob if gz else gzip.decompress(blob), gz=gz,
                       head_only=head_only, last_modified=last_modified,
                       etag=etag)
        except (OSError, ValueError) as exc:
            self._send_json({"ok": False, "error": f"read fail: {exc}"}, 500,
                            head_only=head_only)

    def _send_packed_schema(self, path: str, *, head_only: bool = False) -> None:
        """schema.json?pack=1: the schema packed for the wire (packed_schema_gz), under an ETag of its own."""
        try:
            st = os.stat(path)
            last_modified, etag = _http_date(st.st_mtime), _derived_etag(st, 'pack')
            if _etag_matches(self.headers, etag):
                _send_schema_304(self, etag, last_modified)
                return
            blob = packed_schema_gz(self.app, self, path, _stat_identity(st))
        except (OSError, ValueError, EOFError, RecursionError, zlib.error) as exc:
            self._send_json({"ok": False, "error": f"read fail: {exc}"}, 500, head_only=head_only)
            return
        gz = _accepts_encoding(self.headers, 'gzip')
        _send_blob(self, blob if gz else gzip.decompress(blob), gz=gz, head_only=head_only,
                   last_modified=last_modified, etag=etag)

    def _send_ptx_examples(self, path: str, key: "str | None", of: "str | None",
                           *, head_only: bool = False) -> bool:
        """ptx_correlation.json?lean=1 (`key` is None) or ?examples=<key>[&of=<mark>]: a part of the table split
        for the wire (ptx_examples_gz), under an ETag of its own. A key the table lacks is a 404, and a mark that
        is not this table's a 409: the page holds an older table. False: the table is not split, and a request
        for the lean one goes out plain."""
        try:
            st = os.stat(_plain_source(self.app, path))
            last_modified, etag = _http_date(st.st_mtime), _derived_etag(st, 'ptx-lean')
            if _etag_matches(self.headers, etag):          # before the build, which a revalidation must not pay
                _send_schema_304(self, etag, last_modified)
                return True
            parts = ptx_examples_gz(self.app, path)
        except (OSError, ValueError, EOFError, RecursionError, MemoryError, zlib.error) as exc:
            if key is None:                                # the plain table needs no build
                return False
            self._send_json({"ok": False, "error": f"read fail: {type(exc).__name__}: {exc}"}, 500,
                            head_only=head_only)
            return True
        if parts is None and key is None:
            return False
        if parts is not None and of is not None and of != parts[2]:
            self._send_json({"ok": False, "error": "the PTX table has changed since the page loaded it"},
                            409, head_only=head_only)
            return True
        blob = None if parts is None else parts[0] if key is None else parts[1].get(key)
        if blob is None:
            self._send_json({"ok": False, "error": f"no examples under the PTX key {key!r}"}, 404, head_only=head_only)
            return True
        gz = _accepts_encoding(self.headers, 'gzip')
        _send_blob(self, blob if gz else gzip.decompress(blob), gz=gz, head_only=head_only,
                   last_modified=last_modified, etag=etag)
        return True

    def _send_schema_payload(self, arch: str, fname: str = 'schema.json',
                             *, head_only: bool = False,
                             optional: bool = False, packed: bool = False,
                             ptx_part: "tuple | None" = None,
                             path: "str | None" = None) -> None:
        app = self.app
        if arch == app.arch and fname == 'schema.json' \
                and EV._primary_schema_changed(app):
            self._send_json({"ok": False, "error": EV._PRIMARY_SCHEMA_CHANGED},
                            409, head_only=head_only)
            return
        if path is None:
            if fname == 'schema.json':
                path = app.arch_paths.get(arch)
            elif arch in C._known_archs(app):
                path = AS._arch_asset_path(app, arch, fname)
        if path is None or not (os.path.isfile(path)
                                or os.path.isfile(path + '.gz')):
            error = _asset_missing_error(app, arch, fname)
            self._send_json({"ok": False, "error": error},
                            404, head_only=head_only)
            return
        if packed and fname == 'schema.json' and os.path.isfile(path):
            self._send_packed_schema(path, head_only=head_only)
            return
        if (ptx_part is not None and fname == PL.TABLE
                and self._send_ptx_examples(path, *ptx_part, head_only=head_only)):
            return
        if fname == 'coverage_by_variant.json':
            if arch not in app.arch_paths:
                self._send_json(
                    {"ok": False,
                     "error": f"architecture {arch!r} has no ISA schema"},
                    404, head_only=head_only)
                return
            self._send_coverage_payload(
                arch, path, app.arch_paths[arch], head_only=head_only,
                optional=optional)
            return
        if fname == 'proof.json':
            self._send_proof_payload(path, head_only=head_only)
            return
        if app.cfg.public and self._send_public_table(path, head_only=head_only):
            return
        accepts_gz = _accepts_encoding(self.headers, 'gzip')
        # Raw schema bytes outrank an unproved .gz sibling.
        gz_path = path + '.gz'
        if (not (fname == 'schema.json' and os.path.isfile(path))
                and os.path.isfile(gz_path)
                and (accepts_gz or not os.path.isfile(path))):
            try:
                _send_gz_file(self, gz_path, gz=accepts_gz, head_only=head_only)
            except OSError as exc:
                self._send_json(
                    {"ok": False, "error": f"read fail: {exc}"}, 500,
                    head_only=head_only)
            return
        try:
            st = os.stat(path)
            ident = _stat_identity(st)
            # Revalidate by identity: mtimes can be preserved.
            last_modified, etag = _http_date(st.st_mtime), _identity_etag(st)
            if _etag_matches(self.headers, etag):
                _send_schema_304(self, etag, last_modified)
                return
            if head_only:
                length = st.st_size
                if accepts_gz:
                    # gz length only if cached: no compression for a HEAD.
                    with self._SCHEMA_GZ_LOCK:
                        cached = self._SCHEMA_GZ_CACHE.get((path, *ident))
                    length = len(cached) if cached is not None else None
                _send_blob(self, None, gz=accepts_gz, head_only=True,
                           length=length, last_modified=last_modified, etag=etag)
                return
            if accepts_gz:
                def _read() -> bytes:
                    with open(path, 'rb') as f:
                        return f.read()
                blob = _gz_cached(self, path, ident, _read)
            else:
                blob = None
        except OSError as e:
            self._send_json({"ok": False, "error": f"read fail: {e}"}, 500,
                            head_only=head_only)
            return
        if blob is None:
            _send_blob(self, None, length=st.st_size,
                       last_modified=last_modified, etag=etag)
            try:
                with open(path, 'rb') as f:
                    shutil.copyfileobj(f, self.wfile, 1 << 20)
            except OSError:
                self.close_connection = True  # Headers are on the wire.
            return
        _send_blob(self, blob, gz=True, last_modified=last_modified, etag=etag)

    def _send_doc(self, rel, *, head_only: bool = False) -> None:
        """One allowlisted repo doc as UTF-8; 404 when not shipped."""
        try:
            with open(os.path.join(self.app.repo_dir, *rel), 'rb') as f:
                blob = f.read()
        except OSError:
            self._send_json({"ok": False, "error": f"this deployment ships no {'/'.join(rel)}"},
                            404, head_only=head_only)
            return
        self.send_response(200)
        self.send_header('Content-Type', 'text/markdown; charset=utf-8')
        self.send_header('Content-Length', str(len(blob)))
        self.end_headers()
        if not head_only:
            self.wfile.write(blob)

    def _send_example_payload(self, m, *, head_only: bool = False) -> None:
        """Example fixtures outside the static root, allowlisted by _EXAMPLE_PATH_RE; 404 when the
        arch ships none."""
        name = m.group(2) or m.group(3)
        path = os.path.join(self.app.repo_dir, "examples", "trivial",
                            m.group(1) or "", name)
        try:
            with open(path, 'rb') as f:
                blob = f.read()
        except OSError:
            self._send_json({"ok": False,
                             "error": f"no trivial example file {name}"},
                            404, head_only=head_only)
            return
        self.send_response(200)
        self.send_header('Content-Type', 'application/octet-stream'
                         if name.endswith('.cubin') else 'application/json'
                         if name.endswith('.json') else 'text/plain; charset=utf-8')
        self.send_header('Content-Length', str(len(blob)))
        _send_cors(self)
        self.end_headers()
        if not head_only:
            self.wfile.write(blob)

    def _launch_key_answered(self, method: str) -> bool:
        """Whether the request goes on past the launch key its launcher may require (rsi_core.launch_key: on a Mac,
        where nothing tells which account a program that calls on loopback runs as). It goes on when no key is
        required, when it carries the key, and when it is a GET of _KEYLESS_GETS. A GET or HEAD whose query carries
        the key gets the page that keeps it in a cookie and moves on without it; any other request gets a 401."""
        key = launch_key.configured()
        if key is None or launch_key.carried(self.headers, key):
            return True
        if method == "GET" and self.path.split('?', 1)[0].split('#', 1)[0] in _KEYLESS_GETS:
            return True
        self.close_connection = True
        onward = launch_key.from_query(self.path, key) if method in ("GET", "HEAD") else None
        if onward is None:
            self._send_json(launch_key.refusal("ISA viewer"), 401, head_only=method == "HEAD")
            return False
        page = launch_key.landing_page(onward)
        self.send_response(200)
        self.send_header('Set-Cookie', launch_key.cookie_header(key))
        self.send_header('Content-Type', 'text/html; charset=utf-8')
        self.send_header('Content-Length', str(len(page)))
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        if method == "GET":
            self.wfile.write(page)
        return False

    def do_OPTIONS(self):
        """A CORS preflight: a JSON POST from another origin (a dev KernelScope) is preflighted and
        never sent without an answer. Only what the path takes, and only to a page _send_cors names
        (a page on another name gets no ACAO, so its browser sends nothing); runs nothing."""
        if not _host_answered(self):
            self._refuse_host()
            return
        raw_path, _, query = self.path.split('#', 1)[0].partition('?')
        allowed = _preflight(self.app, raw_path, query)
        if allowed is None:
            self.send_response(404)
            self.send_header('Content-Length', '0')
            self.end_headers()
            return
        methods, headers = allowed
        self.send_response(204)
        _send_cors(self)
        self.send_header('Access-Control-Allow-Methods', methods)
        if headers:
            self.send_header('Access-Control-Allow-Headers', headers)
        self.send_header('Access-Control-Max-Age', '600')
        self.send_header('Content-Length', '0')
        self.end_headers()

    def _refuse_host(self, *, head_only: bool = False) -> None:
        """421 for a request _host_answered refuses, before anything runs or a body is read."""
        self.close_connection = True        # an unread body would parse as the next request
        # The reply never repeats the request's Host, so a page cannot have the viewer echo text of its choosing.
        two = len(self.headers.get_all('Host') or []) > 1
        self._send_json({"ok": False, "code": "host_not_allowed",
                         "error": "this request carried more than one Host, so nothing ran" if two else
                                  "this viewer does not answer the name this request was made for, so nothing "
                                  "ran: it answers an IP address, localhost, the full tailnet name it listens on "
                                  "and the names KSCOPE_ALLOWED_HOSTS lists",
                         "hint": "send one Host" if two else
                                 "To reach the viewer by a DNS name of your own, or through a reverse proxy that "
                                 "passes on the browser's Host, add that name to KSCOPE_ALLOWED_HOSTS in the "
                                 "environment the viewer is started with."},
                        421, head_only=head_only)

    def _foreign_post(self) -> bool:
        """Whether this POST comes from a page on a name that a viewer which is not public does not
        answer. A browser sends a form's POST to another site without asking first, so such a POST is
        refused before it runs. A POST runs with no Origin (a tool, not a browser), from the viewer's
        own origin (its Origin names the request's Host, a name _host_answered took), through a proxy
        that names itself (_FORWARDED: the studio's door, which judges the page), or from a page
        _page_allowed names."""
        if self.app.cfg.public:
            return False
        origins = self.headers.get_all('Origin') or []
        if not origins:
            return False
        if len(origins) > 1:
            return True
        if any(name in self.headers for name in _FORWARDED):
            return False
        page = _PAGE_ORIGIN.fullmatch(origins[0].lower())
        if page is not None and page.group(1) == (self.headers.get('Host') or '').strip().lower():
            return False
        return not _page_allowed(self, origins[0])

    def _dispatch_post(self) -> None:
        raw_path = self.path.split('?', 1)[0]
        if self._foreign_post():
            # Unread body: close, or it parses as the next request.
            self.close_connection = True
            self._send_json({"ok": False, "code": "origin_not_allowed",
                             "error": "this viewer runs a POST only from its own pages and from pages "
                                      "on the names it answers, and this one came from a page on "
                                      "another name; nothing ran",
                             "hint": "to let pages on another name use this viewer, add the name to "
                                     "KSCOPE_ALLOWED_HOSTS, a comma list, in the environment the "
                                     "viewer is started with, and start it again"}, 403)
            return
        try:
            length = _request_content_length(self.headers)
        except ValueError as e:
            self.close_connection = True
            self._send_json({"ok": False, "error": str(e)}, 400)
            return
        route = self.app.post_routes.get(raw_path)
        if route is None:
            # Unread body: close, or it parses as the next request.
            self.close_connection = True
            self._send_json({"ok": False, "error": "unknown endpoint"}, 404)
            return
        handler, cap, heavy = route
        if length > cap:
            # Never drain a declared giant body.
            self.close_connection = True
            self._send_json({"ok": False, "error": "request too large"}, 413)
            return
        # Heavy slot before reading a big body.
        if heavy and not self.app.heavy.acquire(timeout=20):
            self.close_connection = True
            self._send_json({"ok": False,
                             "error": "server busy (too many concurrent heavy "
                                      "requests) — retry shortly"}, 503)
            return
        try:
            body = self.rfile.read(length) if length else b""
            self._send_json(_guarded(self.app, handler, body))
        finally:
            if heavy:
                self.app.heavy.release()
        MEM.after_request(self.app)

    def log_message(self, fmt, *args):
        # Request and error lines name the client and quote what it sent: access_log only.
        if self.app.cfg.access_log:
            sys.stderr.write(f"{self.address_string()} {fmt % args}\n")


def _own_names(bind: str, names) -> frozenset:
    """The names a server listening on `bind` is reached by, which _host_answered accepts beside
    cfg.allowed_hosts: `bind` unless it is every address, and each of `names` (the full tailnet name main binds
    for), without one trailing dot. Nothing is derived from them: a short name ("box" for box.tail1234.ts.net) or
    this computer's own name is answered by whatever resolver the browser's network gives it, which a page of
    another site on that network can answer first with its own address, so such a name is answered only when
    KSCOPE_ALLOWED_HOSTS lists it."""
    bracketed = (f"[{n}]" if ":" in n else n for n in (bind, *names) if n)
    # each without one trailing dot, as cfg.allowed_hosts holds its names (VC.name_answered)
    return frozenset((VC.host_of(n) or "").removesuffix(".") for n in bracketed) - {"", "0.0.0.0", "[::]"}


class ThreadingServer(socketserver.ThreadingMixIn, HTTPServer):
    """One listening socket serving one App; Handler reads it as self.app. `names` are more names it is
    reached by (the tailnet name main binds for); own_names (_own_names) are those and the address it listens
    on, as given and as bound, which _host_answered accepts beside cfg.allowed_hosts and any IP address;
    page_names are `names` alone, whose pages _page_allowed lets read and post as loopback's."""
    daemon_threads = True
    allow_reuse_address = True
    # A page opens a burst of connections. The default backlog of 5 resets some on macOS, and a reset
    # module script leaves the page loading forever.
    request_queue_size = 128

    def __init__(self, addr, handler, app, names=()):
        self.app = app
        self.connections = threading.BoundedSemaphore(app.cfg.max_connections)
        super().__init__(addr, handler)
        self.own_names = _own_names(self.server_address[0], (addr[0], *names))
        self.page_names = _own_names("", names)

    def process_request(self, request, client_address):
        """A thread per connection, up to max_connections at once: one more is answered 503 and
        closed here, because each holds a thread and its stack."""
        if not self.connections.acquire(blocking=False):
            try:
                request.sendall(b"HTTP/1.1 503 Service Unavailable\r\nRetry-After: 5\r\n"
                                b"Content-Length: 0\r\nConnection: close\r\n\r\n")
            except OSError:
                pass
            self.shutdown_request(request)
            return
        try:
            super().process_request(request, client_address)
        except Exception:
            self.connections.release()
            raise

    def process_request_thread(self, request, client_address):
        try:
            super().process_request_thread(request, client_address)
        finally:
            self.connections.release()

    def handle_error(self, request, client_address):
        """A client that left before its reply is no server error: no traceback."""
        if isinstance(sys.exc_info()[1], (BrokenPipeError, ConnectionResetError)):
            return
        if self.app.cfg.access_log:
            super().handle_error(request, client_address)
        else:
            log_exception(self.app, "error while serving a request")
