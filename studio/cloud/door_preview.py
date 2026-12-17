"""The preview a visitor with no account gets at the door: a snapshot of the guest starter's page, held in memory.

A snapshot is a folder that a release builds once: ``preview.json`` lists the requests the page makes while someone
looks around that kernel, and ``blobs/`` holds each reply's bytes under their sha256. The door answers a
visitor's request only when its method, its path with the query, and (for a POST) its JSON body are one of those
entries, and with the recorded bytes, or when it asks for one file of a recorded pack of the page's own files by
the pack's token, with that file's bytes out of the pack (Snapshot.packed_file: what the shell asks for when a
browser cannot run the pack). So the list of what a visitor may ask is the snapshot itself, everything
else is refused, and no visitor's request reaches the serve, MCP or KernelBox, or makes the box compile or run
anything (frontdoor.py:Door._preview). Under a "public" preview a visitor's reads of the ISA viewer
go on to it (Door._visitor_isa, ISA_POSTS), as do a visitor's guest builds and share-link reads where the install
lets them (GUEST_PATHS, SHARE_PATH).

``inputs`` is :func:`inputs_hash` of the tree the snapshot was built from (preview_build.py builds it), and the door
loads a snapshot only when the tree it runs from hashes the same, so a page that changed never shows an older
snapshot. docs/ops/PREVIEW_MODE.md says what goes into the hash and how a snapshot is built and checked.

    preview.json  {"schema": "kernelgod-preview@1", "kernel": NAME, "inputs": HASH, "entries": [ENTRY, ...]}
    ENTRY         {"method": "GET" | "POST", "path": "/lineinfo/...", "body": {...} (POST only), "status": 200,
                   "type": "application/json", "sha256": HEX, "headers": {NAME: VALUE} (optional, KEPT_HEADERS)}
"""
from __future__ import annotations

import gzip
import hashlib
import html
import html.parser
import json
import os
import re
import threading
import time
import tomllib
import zlib
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

SCHEMA = "kernelgod-preview@1"
MANIFEST = "preview.json"
BLOBS = "blobs"
#: the code of the door's refusal of a visitor's request that is not in the snapshot, on which the page opens its
#: sign-in box; its words are the owner's, in KernelScope's webui/first_words.md (frontdoor.py FIRST_WORDS)
SIGN_IN_CODE = "preview_sign_in"
#: the page's reads are a few hundred bytes of JSON, so a visitor's larger body is refused unread
MAX_BODY = 16 << 10
#: a snapshot larger than this is not loaded: it lives in the door's memory
MAX_BYTES = 256 << 20
#: the only paths a snapshot may answer: the KernelScope page and the ISA viewer's reads for the Atlas
BASES = ("/lineinfo/", "/isa/")
#: the ISA viewer's POSTs a visitor of a "public" preview may send on to it, besides its GETs (frontdoor.py
#: Door._visitor_isa): a decode and an assembly, which keep nothing. Its other POSTs, an upload and the heavy
#: witness, synthesis and cross-decode routes, stay for people who sign in.
ISA_POSTS = ("/api/decode", "/api/decode_batch", "/api/assemble")
#: The Rust helper or ripgrep matches q alone. In sass-isa/viewer/server/search.py, Python's backtracking regex
#: engine matches file and dir and can match both instruction patterns when q2 is present. One such pattern can
#: hold a viewer thread for minutes. Visitors may use only the options for a single instruction search.
ISA_SEARCH = "/api/search"
#: each a visitor's highest value: the page asks for 100 results a page and 20 examples in its detail panel
#: (viewer/app/corpus.js, detail.js)
ISA_SEARCH_LIMITS = {"limit": 100, "offset": 1000, "context": 1, "examples": 20}
ISA_SEARCH_PARAMS = frozenset(("q", *ISA_SEARCH_LIMITS, "nocase", "arch", "ctrl", "ptx", "src"))
#: the ISA viewer's page and data files a visitor may GET besides its API, by suffix (isa_visitor_get): never its
#: server's source, a script, a folder's listing, or a file of ISA_HIDDEN_FOLDERS, which the viewer's static fallback
#: serves too
ISA_FILE_SUFFIXES = (".html", ".js", ".mjs", ".css", ".json", ".gz", ".svg", ".png", ".ico", ".woff", ".woff2",
                     ".ttf")
ISA_HIDDEN_FOLDERS = ("server", "tests", "docs")
#: the docs the viewer serves on their own (viewer/server/http.py _DOC_PATHS), which its coverage report links to
ISA_DOC_PATHS = ("/docs/METRICS.md",)
#: the viewer's scripts and styles, which a visitor reads with turns of their own kind (frontdoor.py Door._visitor_isa,
#: VISITOR_ISA_FILES_AT_ONCE): an Atlas pane's frame loads about 30 of them before it can say ready. Each is under
#: 256 KiB (test_door_public_isa.py checks), where a data file (.json, .gz) or an /api/ answer reaches megabytes
ISA_CODE_SUFFIXES = (".js", ".mjs", ".css")
#: a page's counters, which differ on every request and mean nothing to the reply
VOLATILE = ("req_id", "cancel_id")
#: the reply headers a snapshot may carry besides its type, so the page keeps the policy the serve sent it with
KEPT_HEADERS = ("content-security-policy", "referrer-policy", "x-frame-options", "cross-origin-opener-policy",
                "cross-origin-resource-policy")
#: requests one address may make within WINDOW_S: a first visit makes about 40 reads and loads about 20 files, its
#: own scripts and stylesheets in four packs (KernelScope's serve/shellpack.py), where it loaded about 250 before them
VISITS, WINDOW_S = 3000, 600.0
#: A door whose preview lets visitors build (install.sh --preview-builds) sends a visitor's requests for these, and
#: only these, to the serve: a compile-only build of one file, the two SASS columns drawn from its rows, and the page's
#: ask whether the compiler is still starting after an update (frontdoor.py Door._visitor_build). Its page is marked
#: BUILDS_MARK.
BUILD_PATH = "/lineinfo/api/guest_build"
STATUS_PATH = "/lineinfo/api/guest_status"
PANE_PATH = "/lineinfo/api/sass_pane"
GUEST_PATHS = (BUILD_PATH, PANE_PATH, "/lineinfo/api/sass_pipes", STATUS_PATH)
#: the visitor's requests that come gzipped when their JSON is over MAX_BUILD_BODY: a build, and the SASS pane's read of
#: a big link's listing (2026-12-16: the Llama megakernel's, 206,157 bytes, was refused and its columns stayed empty)
PACKED_PATHS = (BUILD_PATH, PANE_PATH)
BUILDS_MARK = "data-kg-preview-builds"
#: A door whose people may share a kernel by a link (install.sh --share-links) sends a visitor's read of one link on to
#: the serve's people front, which keeps the links (frontdoor.py Door._visitor_share): a GET of SHARE_PATH with no body,
#: its token in a header (KernelScope's share_store.SHARE_HEADER), so no URL holds it. Its page is marked SHARES_MARK.
SHARE_PATH = "/lineinfo/api/share"
SHARES_MARK = "data-kg-share-links"
#: the largest plain body of a guest request the door reads: a build of a few dozen KiB of source as JSON, or one of its
#: SASS columns. A bigger build or pane read comes gzipped (MAX_PACKED_BODY).
MAX_BUILD_BODY = 96 << 10
#: A visitor's build whose JSON is over MAX_BUILD_BODY comes gzipped (Content-Encoding: gzip, webui/preview.js
#: packBody), as does the SASS pane's read of a big link's listing, at most MAX_PACKED_BODY on the wire (without
#: it a 244 KiB Llama megakernel link could not be built). The door unpacks it to at most this,
#: the whole JSON body KernelScope's serve reads (8 MiB), which holds the source of any share link: a link holds at most
#: 8 MiB in all (share_store.MAX_INFLATED_BYTES), its source twice among it. The people front takes as much on a build
#: alone (serve/guests.py MAX_BUILD_BODY), which must stay equal to it.
MAX_UNPACKED_BUILD = 8 << 20
#: A gzipped build or pane read (PACKED_PATHS) may be this long on the wire, so a visitor can build every link the store
#: keeps: a link's gzip (level 9) is at most 512 KiB (share_store.MAX_STORED_BYTES) and holds the link's source, and a
#: browser's gzip of that source, at its own level, fits with room to spare. At 96 KiB a stored link of a few MiB of
#: source could not be built. It stays under 1,000,000 bytes, the longest Content-Length the door reads (body_length).
#: It unpacks to MAX_UNPACKED_BUILD at most, as before, and the door counts these bytes in its room for bodies too
#: (_frontdoor_preview._visitor_build). A gateway in front of the door must let as much through on these paths.
MAX_PACKED_BODY = 960 << 10
#: what a visitor's build too big for this preview is told, the door's and the guest build's words alike
TOO_BIG = "Too big to build here."
#: the builds one network may ask for within BUILD_WINDOW_S
BUILDS, BUILD_WINDOW_S = 60, 600.0
#: the gzipped SASS pane reads one network may send within BUILD_WINDOW_S, counted apart from its builds, so a big
#: link's scoreboard clicks, each of which posts its listing again, never spend a visitor's builds
PANE_READS = 60
_SHA = re.compile(r"[0-9a-f]{64}")
_HEADER_VALUE = re.compile(r"[\x20-\x7e]*")
_LENGTH = re.compile(r"[0-9]{1,6}")
_GZIP_TYPES = ("text/", "application/json", "application/javascript")
#: A browser that names zstd in its Accept-Encoding (Chrome 123+ and Firefox 126+, over HTTPS only; Safari never) gets
#: each compressible reply but a page as zstd at this level, once Snapshot.compress has made it: a guest's first visit
#: was 3.56 MB where gzip -9 sends 4.50 MB, for 5 s of one core once per door start (lane PAGE-LOAD-GB,
#: kit/pl_sizes.py). Its window is 8 MiB, the most a browser decodes (RFC 8878). A page stays gzip,
#: because a gateway in front of the door may write into one (kg-edge's shim) and undoes only gzip to do it.
ZSTD_LEVEL = 19
_ZSTD_LOCK = threading.Lock()                        # one Snapshot.compress at a time, so a reply is made once
#: the box marks of Snapshot.for_box on the <html> tag
#: the mark of Snapshot.in_line, on the page a person waiting for a seat gets
LINE_MARK = "data-kg-line"
#: the person a page of the line is served to (for_person), the name their own workspace's shell carries as
#: data-kg-person (kernelscope serve/handler.py _storage_owner)
LINE_PERSON_MARK = "data-kg-line-person"
_LINE_AT = f' {LINE_MARK}="1"'.encode()
_STORAGE_NAME = re.compile(r"[A-Za-z0-9_-]{1,64}")
#: the door's words for a person in line, on the line's pages from their first moment (Snapshot.in_line): the quiet
#: line of a pane for what the demo does not hold (kernelscope webui/preview.js), and the Welcome's note (welcome.js)
LINE_QUIET_MARK, LINE_WELCOME_MARK = "data-kg-line-quiet", "data-kg-line-welcome"
#: what a visitor can do about registering at this door (Snapshot.at_door, frontdoor.py show_preview):
#: "open", "invite" (sign-up by invite only) or "closed"; with "invite", the owner's line on how to ask for one
REGISTRATION_MARK, CONTACT_MARK = "data-kg-registration", "data-kg-registration-contact"
#: a door whose preview is public relays a visitor's reads of the ISA viewer (frontdoor.py Door._visitor_isa), so its
#: page's Atlas pane embeds the viewer once the visitor opens it (kernelscope webui/atlaspane.js available)
ISA_MARK = "data-kg-preview-isa"
#: a door that makes temporary accounts (frontdoor.py Door._temporary) offers one to a visitor, whose page then shows
#: the button that makes it (kernelscope webui/preview.js)
TEMPORARY_MARK = "data-kg-temporary"
#: The door stamps the same ordered list as door_film.Film.line, three names for each Welcome film it holds.
FILM_MARK = "data-kg-film"
_DOOR_MARKS = (REGISTRATION_MARK, CONTACT_MARK, ISA_MARK, TEMPORARY_MARK, FILM_MARK)
_BOX_MARKS = ("data-kg-cpu-only", "data-kg-preview-gpu", "data-kg-preview-arch", BUILDS_MARK, SHARES_MARK, LINE_MARK,
              LINE_PERSON_MARK, LINE_QUIET_MARK, LINE_WELCOME_MARK) + _DOOR_MARKS
#: How every HTML page a visitor gets begins, as the builder writes it (preview_build.py stamp_shell): "<!doctype
#: html>", HTML's white space, and the <html> tag, whose attributes are lower-case names, each once, with
#: double-quoted printable ASCII values holding no '"' and no '&' at all. Right after the doctype a browser makes this
#: tag the root element whatever follows, and these bytes say its attributes without any parsing of HTML, whose
#: readings by Python and by a browser differ in many corners.
_PAGE_HEAD = re.compile(rb'(?i:<!doctype html>)[ \t\n\f\r]*'
                        rb'(<html((?: [a-z][a-z0-9-]*="[\x20\x21\x23-\x25\x27-\x7e]*")*)>)')
_HEAD_ATTR = re.compile(rb' ([a-z][a-z0-9-]*)="([^"]*)"')
#: The content types a snapshot entry may have, as the serve sends them, alone or with "; charset=utf-8" (in the
#: spellings _known_type takes): the page's own HTML, and kinds a browser never builds a document out of markup
#: from, so no XML type, SVG included. Any other is refused when a snapshot is made ("text/plain,
#: text/html", XML types and SVG gave a browser a root that the door, checking text/html only, never read).
_TYPES = ("text/html", "text/javascript", "application/javascript", "application/json", "text/css", "text/markdown",
          "text/plain", "text/csv", "text/x-python", "image/png", "image/jpeg", "image/gif", "image/webp",
          "image/x-icon", "image/vnd.microsoft.icon", "video/mp4", "video/webm", "font/woff", "font/woff2",
          "application/wasm", "application/gzip", "application/x-hdf5", "application/octet-stream")
#: The serve names the page's own scripts and stylesheets in packs (KernelScope's serve/shellpack.py): one script that
#: puts in each file in turn, each an entry after a line that names its form, its file and how many bytes the entry
#: holds after that line, in its form's words. These are shellpack.py's PACK_HEAD, STYLE, SCRIPT, CODE, PACK_TAIL,
#: _ENTRY and suffix(), and change with them (test_preview_build.py checks they agree). The builder takes a pack only
#: in exactly this form (preview_build.pack_of_page_files), and the door answers each file of a pack it holds
#: (Snapshot.packed_file).
PACK_HEAD = (b"// The shell's own files in its order, each a style, an inline script or a function of its own "
             b"(lineinfo_split/serve/shellpack.py)\n")
PACK_WORDS = {
    "style": (b'document.currentScript.before(Object.assign(document.createElement("style"), {textContent: ',
              b"}));\n"),
    "script": (b'{ const el = document.createElement("script"); el.textContent = ',
               b"; document.currentScript.before(el); el.remove(); }\n"),
    "code": (b"try { (function () {\n", b"\n}).call(this); } catch (e) { reportError(e); }\n")}
PACK_TAIL = b'document.currentScript.dataset.ran = "1";\n'
_PACK_NAME = r"[A-Za-z0-9_][A-Za-z0-9_.-]*\.(?:js|css)"
PACK_ENTRY = re.compile(rb"// ks-pack (style|script|code) (%s) (\d{1,9})\n" % _PACK_NAME.encode())
#: a pack's path at the shell's mount: its files' token (v), its form (p) and its files (f)
PACK_PATH = re.compile(r"/lineinfo/pack\.js\?v=([0-9a-f]+)&p=[0-9a-f]{8}&f=(%s(?:,%s)*)" % (_PACK_NAME, _PACK_NAME))
#: When a browser could not run a pack (a file in it does not parse there, as on Safari before 16.4), the shell's
#: FALLBACK asks for each of the pack's files by its name and the pack's token, which no snapshot records, since the
#: builder's browser runs the packs: the door answers it from the pack it holds (Snapshot.packed_file).
PACKED_FILE = re.compile(r"/lineinfo/(%s)\?v=([0-9a-f]+)" % _PACK_NAME)


def pack_suffix(name: str) -> str:
    """What a style's or an inline script's text ends with in a pack (shellpack.suffix)."""
    return f"\n/*# sourceURL={name} */" if name.endswith(".css") else f"\n//# sourceURL={name}"


def pack_entries(data: bytes) -> "list[tuple[str, str, int, int]]":
    """(form, name, start, end) of each entry of the pack ``data``, in its order: the file in its form's words is
    data[start:end], a code's file as it is and a style's or a script's as a JSON string. ValueError for bytes that
    are not a pack."""
    if not (data.startswith(PACK_HEAD) and data.endswith(PACK_TAIL)):
        raise ValueError("no pack's first or last words")
    out, at, end = [], len(PACK_HEAD), len(data) - len(PACK_TAIL)
    while at < end:
        m = PACK_ENTRY.match(data, at)
        if m is None:
            raise ValueError(f"no entry's first line at byte {at}")
        form, name, size = m.group(1).decode(), m.group(2).decode(), int(m.group(3))
        head, tail = PACK_WORDS[form]
        at = m.end() + size
        if at > end or size < len(head) + len(tail) or not (data.startswith(head, m.end())
                                                            and data.endswith(tail, m.end(), at)):
            raise ValueError(f"{name}'s entry is not its form's words")
        out.append((form, name, m.end() + len(head), at - len(tail)))
    return out


def _packed_files(replies: dict) -> dict:
    """{(token, name): (the pack's Reply, form, start, end)} for each file of each pack among ``replies`` whose
    entries are the files its path names, in that order (pack_entries); any other reply adds nothing."""
    out = {}
    for (method, path, _key), r in replies.items():
        m = PACK_PATH.fullmatch(path) if method == "GET" else None
        if m is None:
            continue
        try:
            entries = pack_entries(r.data)
        except ValueError:
            continue
        if [name for _form, name, _start, _end in entries] == m.group(2).split(","):
            for form, name, start, end in entries:
                out.setdefault((m.group(1), name), (r, form, start, end))
    return out


def body_key(raw: bytes) -> "str | None":
    """A POST body as the snapshot keys it: the JSON object without the page's counters, written one way. None for
    a body that is not a JSON object, which no entry matches."""
    try:
        obj = json.loads(raw) if raw else {}
    except (ValueError, RecursionError):
        return None
    if not isinstance(obj, dict):
        return None
    return json.dumps({k: v for k, v in obj.items() if k not in VOLATILE}, sort_keys=True, separators=(",", ":"))


def isa_visitor_get(path: str) -> bool:
    """Whether a visitor may GET or HEAD ``path`` under /isa regardless of its query. The corpus search takes only
    a GET and checks its query separately (isa_visitor_search). Page and data files must have a suffix in
    ISA_FILE_SUFFIXES and be outside ISA_HIDDEN_FOLDERS, but for the docs of ISA_DOC_PATHS. The door refuses paths
    with an escape, a backslash, an empty segment or a segment that starts with a dot or an underscore."""
    if path == "/" or path in ISA_DOC_PATHS:
        return True
    parts = path.split("/")[1:]
    if "%" in path or "\\" in path or any(not p or p.startswith((".", "_")) for p in parts):
        return False
    if path.startswith("/api/"):
        return path != ISA_SEARCH
    return parts[-1].endswith(ISA_FILE_SUFFIXES) and not set(parts[:-1]) & set(ISA_HIDDEN_FOLDERS)


def isa_code_file(path: str) -> bool:
    """Whether ``path`` under /isa is one of the viewer's scripts or styles (ISA_CODE_SUFFIXES) that a visitor may GET
    (isa_visitor_get): never an /api/ read, a page or a data file."""
    return path.endswith(ISA_CODE_SUFFIXES) and not path.startswith("/api/") and isa_visitor_get(path)


def isa_visitor_search(target: str) -> bool:
    """Check the whole query after the first '?' as the viewer passes it to search (viewer/server/http.py).
    Check every value, even when a name is repeated or its value is blank."""
    path, _, query = target.partition("?")
    if path != ISA_SEARCH or "#" in query:
        return False
    params = parse_qs(query, keep_blank_values=True)
    if not params.keys() <= ISA_SEARCH_PARAMS or any(len(q) > 256 for q in params.get("q", ())):
        return False
    for name, cap in ISA_SEARCH_LIMITS.items():
        for value in params.get(name, ()):
            try:
                if not value.isascii() or not value.isdecimal() or int(value) > cap:
                    return False
            except ValueError:
                # Python refuses to convert very long strings of digits.
                return False
    return True


def body_length(headers) -> "int | None":
    """The length of the body a request with no sign-in declares, or None for one the door will not read: any
    Transfer-Encoding, more than one Content-Length (a proxy in front and the door could each believe a different
    one), or a length that is not a few plain digits. Anything but 0 ends the connection after a refusal."""
    lengths = headers.get_all("Content-Length") or ["0"]
    length = lengths[0].strip(" \t")
    if headers.get("Transfer-Encoding") is not None or len(lengths) != 1 or _LENGTH.fullmatch(length) is None:
        return None
    return int(length)


def unpack_body(body: bytes, path: str = BUILD_PATH) -> "tuple[bytes | None, str]":
    """The JSON of a visitor's gzipped request ``body`` to ``path``, one of PACKED_PATHS -> (its bytes, ""), or
    (None, why): "big" when it unpacks to more than MAX_UNPACKED_BUILD, "bad" when it is not one whole gzip member or
    not the shape of such a request (body_shape_ok: a build's, or a SASS pane listing's). It unpacks at most one byte
    past the cap, so a small body that would unpack to far more costs no more than the largest build."""
    unpack = zlib.decompressobj(16 + zlib.MAX_WBITS)
    try:
        data = unpack.decompress(body, MAX_UNPACKED_BUILD + 1)
    except zlib.error:
        return None, "bad"
    if len(data) > MAX_UNPACKED_BUILD or unpack.unconsumed_tail:
        return None, "big"
    shape = (MAX_PANE_SHAPE, MAX_PANE_STRINGS) if path == PANE_PATH else (MAX_BUILD_SHAPE, MAX_BUILD_SHAPE)
    # UTF-8 JSON never holds a NUL byte, while UTF-16 or UTF-32, which json.loads also reads, holds one in every ASCII
    # character and may hold a quote's byte in another, which the byte scan would read as a string's edge
    if not unpack.eof or unpack.unused_data or b"\x00" in data or not body_shape_ok(data, *shape):
        return None, "bad"
    return data, ""


# A build is a few keys of strings, so a body with more than MAX_BUILD_SHAPE bytes outside its strings, or more strings,
# is no build: 8 KiB of gzip unpacks to 8 MiB of [[],[],...], which would parse into some 200 MB of lists (2026-12-16).
# A SASS pane's listing is rows of structure, some 30 bytes outside its strings and 8 strings a row (the Llama
# megakernel's 1,629 rows posted 206,157 bytes), so it may hold twice what the guest serve analyses for a visitor, 16,384
# rows (KernelScope's serve/sass_pane_ops.py MAX_VISITOR_ROWS), and its parse stays some tens of MB.
MAX_BUILD_SHAPE = 4096
MAX_PANE_SHAPE, MAX_PANE_STRINGS = 1 << 20, 256 << 10
# Visitors' unpacked builds share this much of the door's room for bodies (_frontdoor_proxy.BodyRoom), as one sender,
# so builds that wait on the compiler never hold the room people's own uploads need.
# Four at once, each its unpacked JSON and its gzip.
VISITOR_BUILD_SENDER, VISITOR_BUILD_ROOM = "visitor builds", 4 * (MAX_UNPACKED_BUILD + MAX_PACKED_BODY)
# one JSON string, once the escapes are out: a run of anything but a quote, which the regex reads with no backtracking
_STRING = re.compile(rb'"[^"]*"')


def body_shape_ok(data: bytes, outside_most: int = MAX_BUILD_SHAPE, strings_most: int = MAX_BUILD_SHAPE) -> bool:
    """Whether unpacked JSON ``data`` has at most ``outside_most`` bytes outside its strings and at most
    ``strings_most`` strings, and so at most about as many values, checked before anything parses it. Its escaped
    backslashes and then its escaped quotes come out first, as JSON pairs them, so each quote left opens or closes a
    string; the strings are counted by their quotes, and the bytes outside them measured, each in one linear pass that
    keeps no copy of what it reads."""
    plain = data.replace(b"\\\\", b"").replace(b'\\"', b"")
    if plain.count(b'"') > 2 * strings_most + 1:
        return False
    return len(plain) - sum(m.end() - m.start() for m in _STRING.finditer(plain)) <= outside_most


def _asks_for(accept_encoding: str, coding: str) -> bool:
    """Whether an Accept-Encoding names ``coding`` without forbidding it (``;q=0``). A ``*`` counts for neither."""
    return any(part.split(";")[0].strip().lower() == coding and re.search(r";\s*q=0(\.0*)?\s*$", part, re.I) is None
               for part in accept_encoding.split(","))


class Reply:
    """One recorded reply. ``gz`` is its gzip, made once at load so that serving it is a copy, or None. ``zst`` is its
    zstd, made after load by Snapshot.compress: None until it is tried, and b"" once tried for a reply that keeps none
    (a page, or a zstd no smaller than the gzip), so it is not tried again."""

    def __init__(self, status: int, ctype: str, data: bytes, gz: "bytes | None", sha256: str, headers: tuple,
                 versioned: bool):
        self.status, self.ctype, self.data, self.gz, self.headers = status, ctype, data, gz, headers
        self.zst = None
        self.tag = sha256[:32]
        # A file the page names with its version never changes under that name. Everything else is asked for
        # again and answered 304, so a new release's page never mixes with an older one's replies.
        self.cache = "private, max-age=86400, immutable" if versioned else "private, no-cache"

    def choose(self, accept_encoding: str, if_none_match: str) -> "tuple[bytes | None, str | None, str]":
        """What to send a client with these two headers: the body, or None when the client already holds it
        (304); its Content-Encoding, zstd, gzip or None; and the ETag, which differs with the encoding."""
        zst = self.zst
        coding = ("zstd" if zst and _asks_for(accept_encoding, "zstd") else
                  "gzip" if self.gz is not None and _asks_for(accept_encoding, "gzip") else None)
        etag = '"%s%s"' % (self.tag, {"zstd": "-zst", "gzip": "-gz", None: ""}[coding])
        if if_none_match.strip() == "*" or etag in {t.strip().removeprefix("W/") for t in if_none_match.split(",")}:
            return None, coding, etag
        return {"zstd": zst, "gzip": self.gz, None: self.data}[coding], coding, etag


class Snapshot:
    """The entries of one snapshot folder. ``reply`` is the whole of what a visitor can read. Every reply has one of
    the serve's content types (_known_type), however the snapshot was made: by load, by for_box, or by a caller."""

    def __init__(self, kernel: str, inputs: str, replies: dict):
        replies = dict(replies)                      # a copy, checked and kept, so adding to or taking from the
        for key, r in replies.items():               # caller's dict later changes nothing served (the Reply
            _known_type(f"the preview's reply at {key[1]}", r.ctype)      # objects are shared, as they are within)
        self.kernel, self.inputs = kernel, inputs
        self._replies = replies                      # (method, path with query, body key) -> Reply
        self._packed = _packed_files(replies)        # (token, name) -> where a pack holds that file (packed_file)
        self._posts = {(m, p) for m, p, _ in replies if m == "POST"}
        self.visits = Visits()
        self.builds = Visits(BUILDS, BUILD_WINDOW_S)     # each network's guest builds (Door._visitor_build)
        self.panes = Visits(PANE_READS, BUILD_WINDOW_S)  # and its gzipped SASS pane reads
        # the marks for_box gave it, which a door requires (show_preview): a guard against showing a snapshot as it
        # loaded by mistake, not against code in this process, which could set it
        self.box = None
        self._unmarked = replies

    def takes_post(self, target: str) -> bool:
        """Whether some entry is a POST to ``target``, so its body is worth reading."""
        return ("POST", target) in self._posts

    def reply(self, method: str, target: str, body: bytes = b"") -> "Reply | None":
        if method == "GET":
            return self._replies.get(("GET", target, "")) or self.packed_file(target)
        key = body_key(body) if method == "POST" else None
        return None if key is None else self._replies.get(("POST", target, key))

    def packed_file(self, target: str) -> "Reply | None":
        """The file the shell's FALLBACK asks for at ``target`` (PACKED_FILE), out of a pack of that token this
        snapshot holds, or None. So a browser that cannot parse one file of a pack still gets the pack's other files
        one by one, as the full serve gives them. The reply is made from the pack's bytes at each request and kept by
        nobody, so it costs no memory, and goes as it is, without gzip, so it costs no CPU: only such a browser asks,
        about 220 times on its first visit (under VISITS)."""
        m = PACKED_FILE.fullmatch(target)
        at = self._packed.get((m.group(2), m.group(1))) if m else None
        if at is None:
            return None
        pack, form, start, end = at
        name, data = m.group(1), pack.data[start:end]
        if form != "code":                          # a style's or a script's text, as a JSON string with its suffix
            try:
                text = json.loads(data)
                if type(text) is not str or not text.endswith(pack_suffix(name)):
                    return None
                data = text[:len(text) - len(pack_suffix(name))].encode("utf-8")
            except ValueError:                       # not UTF-8, not JSON, or a lone surrogate
                return None
        ctype = "text/css; charset=utf-8" if name.endswith(".css") else pack.ctype
        return Reply(200, ctype, data, None, hashlib.sha256(f"{pack.tag} {name}".encode()).hexdigest(), pack.headers,
                     versioned=True)

    def takes_builds(self) -> bool:
        """Whether this box's page lets visitors build (for_box's ``builds``), so the door sends GUEST_PATHS on."""
        return self.box is not None and self.box.get(BUILDS_MARK) == "1"

    def takes_shares(self) -> bool:
        """Whether this box's people share kernels by links (for_box's ``shares``), so the door sends a visitor's read
        of one on."""
        return self.box is not None and self.box.get(SHARES_MARK) == "1"

    def keys(self) -> list:
        """Every (method, path, body key) the snapshot recorded, for the tests and the docs; it also answers each file
        of a recorded pack by its name and token (packed_file)."""
        return sorted(self._replies)

    def compress(self) -> threading.Thread:
        """Start making each gzipped reply's zstd (ZSTD_LEVEL) on a thread of its own, and return it. A reply is
        served as before until its zstd is made, and keeps none that is no smaller than its gzip. Replies are shared
        between a snapshot and the copies for_box, at_door and in_line make of it, so one call serves them all."""
        replies = [r for r in self._replies.values()
                   if r.gz is not None and r.zst is None and not r.ctype.startswith("text/html")]

        def work():
            try:
                import zstandard
            except ImportError:                      # a venv without it: the gzip goes on being sent
                return
            with _ZSTD_LOCK:
                made = {}                            # one zstd per body: replies may share their bytes
                for r in replies:
                    if r.zst is None:
                        if r.tag not in made:
                            z = zstandard.ZstdCompressor(level=ZSTD_LEVEL).compress(r.data)
                            made[r.tag] = z if len(z) < len(r.gz) else b""
                        r.zst = made[r.tag]

        t = threading.Thread(target=work, name="door-zstd", daemon=True)
        t.start()
        return t

    def for_box(self, gpu: "str | None", arch: "str | None" = None, builds: bool = False,
                shares: bool = False) -> "Snapshot":
        """This snapshot as this box shows it: the page's HTML says what a person who signs in here gets, which the
        recording (made on a CPU-only throwaway serve) cannot. ``gpu`` is None when they get no GPU, and the shell
        gets the live page's own cpu-only mark, data-kg-cpu-only="1"; else it is the GPU's name as nvidia-smi gives
        it (data-kg-preview-gpu), which the page's GPU chip shortens as it does a signed-in person's (boundary.js
        boardName), with its ``arch`` (data-kg-preview-arch) when known. The <html> tag is written anew, the box
        marks first and then its own attributes as they are, less any box mark it already had, so it carries exactly
        one, and the result is read again before it is served. Each marked reply gets a new ETag and gzip, made here
        once, so serving stays a copy, and is served no-cache even under a versioned name, so a browser always asks
        whether its shell is still this box's. With ``builds`` the page is marked data-kg-preview-builds="1" too: a
        visitor may compile one file there (takes_builds), and the page offers its compile-only mode. With ``shares``
        it is marked data-kg-share-links="1": a visitor may open a person's share link there (takes_shares).

        Raises ValueError for HTML that is not the builder's plain page (_page_head): a visitor only ever gets a page
        that knows it is a preview from its first line, so a page that is a preview by its status alone is a person's
        own tab whose session ended (studio/kernelscope/docs/VISITOR_PREVIEW.md). The snapshot on disk is not changed."""
        return self._marked({**({"data-kg-cpu-only": "1"} if gpu is None else
                                {"data-kg-preview-gpu": gpu, **({"data-kg-preview-arch": arch} if arch else {})}),
                             **({BUILDS_MARK: "1"} if builds else {}), **({SHARES_MARK: "1"} if shares else {})})

    def in_line(self, quiet: str, welcome: str) -> "Snapshot":
        """This box's snapshot (for_box) as a person waiting for a seat at the door sees it: the same replies, its
        page's <html> tag marked data-kg-line="1" beside the box marks, so the page shows the line over the demo
        (frontdoor.py Door._in_line), and carrying the door's ``quiet`` and ``welcome``
        words for the person, which the page shows before it has asked the door anything (round
        three)."""
        if self.box is None:
            raise ValueError("a snapshot is shown in line only as marked for its box (for_box)")
        # marked from the pages as they loaded, as for_box marks them: a marked tag may hold an escaped GPU name,
        # whose '&' a page as the builder writes it never has (_page_head). A person in line is no visitor, so their
        # page offers no build of a visitor's (BUILDS_MARK), no person's share link (SHARES_MARK) and none of the
        # door's words to a visitor (_DOOR_MARKS).
        marks = {**{k: v for k, v in self.box.items() if k not in (BUILDS_MARK, SHARES_MARK) + _DOOR_MARKS},
                 LINE_MARK: "1", LINE_QUIET_MARK: quiet, LINE_WELCOME_MARK: welcome}
        out = Snapshot(self.kernel, self.inputs, self._unmarked)._marked(marks)
        out.visits, out.builds, out.panes = self.visits, self.builds, self.panes
        return out

    def at_door(self, registration: str, contact: str = "", isa: bool = False, temporary: bool = False,
                film: str = "") -> "Snapshot":
        """This box's snapshot (for_box) as its door shows it to a visitor, its page's <html> tag also saying what a
        visitor can do about registering here (REGISTRATION_MARK): "open", "invite" (sign-up by invite only) or
        "closed", which the page's prompts read (kernelscope webui/preview.js). With "invite" it carries the owner's
        ``contact`` line on how to ask for an invite, if there is one (CONTACT_MARK), escaped. With ``isa`` it is
        marked ISA_MARK: the door lets a visitor read the ISA viewer. With ``temporary`` it is marked TEMPORARY_MARK:
        the door makes a visitor a temporary account. FILM_MARK carries the full list of Welcome files in ``film``.
        Marked from the pages as they loaded, as in_line marks them, since the line may hold an '&'."""
        if self.box is None:
            raise ValueError("a snapshot says who may register only as marked for its box (for_box)")
        if registration not in ("open", "invite", "closed"):
            raise ValueError(f"registration is open, invite or closed, not {registration!r}")
        marks = {**{k: v for k, v in self.box.items() if k not in _DOOR_MARKS},
                 REGISTRATION_MARK: registration, **({CONTACT_MARK: contact} if registration == "invite" and contact
                                                     else {}), **({ISA_MARK: "1"} if isa else {}),
                 **({TEMPORARY_MARK: "1"} if temporary else {}), **({FILM_MARK: film} if film else {})}
        out = Snapshot(self.kernel, self.inputs, self._unmarked)._marked(marks)
        out.visits, out.builds, out.panes = self.visits, self.builds, self.panes
        return out

    def _marked(self, marks: dict) -> "Snapshot":
        replies = dict(self._replies)
        for key, r in self._replies.items():
            if _known_type(f"the preview's reply at {key[1]}", r.ctype) == "text/html":       # a POST's too
                start, tag, attrs = _page_head(key[1], r)
                data = r.data[:start] + _html_tag(marks, attrs) + r.data[start + len(tag):]
                again = html_start_tags(data)
                if len(again) != 1 or not stamped_for_a_visitor(again[0][2]) \
                        or any(dict(again[0][2]).get(k) != v.encode().decode("latin-1") for k, v in marks.items()):
                    raise ValueError(f"the preview's page at {key[1]} does not read back as marked for this box")
                # served as UTF-8 in its header, which a browser takes over a <meta charset> in a page with no
                # byte-order mark (_page_head), so it decodes the bytes the door read (with no
                # charset, a <meta> naming ISO-2022-JP gave the root other attributes)
                gz = gzip.compress(data, compresslevel=9, mtime=0) if r.gz is not None else None
                replies[key] = Reply(r.status, "text/html; charset=utf-8", data, gz, hashlib.sha256(data).hexdigest(),
                                     r.headers, versioned=False)
        out = Snapshot(self.kernel, self.inputs, replies)
        out.visits, out.builds, out.panes = self.visits, self.builds, self.panes   # one count, whatever the box says
        out.box = marks
        out._unmarked = self._unmarked               # the replies as they loaded, which in_line marks again
        return out


def _page_head(path: str, r: Reply) -> "tuple[int, bytes, list]":
    """The <html> tag of a page a visitor may get, as (offset, its bytes, its attributes), or ValueError. The page was
    recorded as text/html, with charset=utf-8 or no charset (_known_type takes no other, and for_box serves it as
    UTF-8 either way); it begins as _PAGE_HEAD says; it holds "<html" once in all its bytes, so no later tag can add
    attributes to the root as a browser lets it; its tag names each attribute once, as a browser keeps it; and that
    tag is stamped data-kg-preview="1" and names no person."""
    count = r.data.lower().count(b"<html")
    if count != 1:
        raise ValueError(f"the preview's page at {path} has {count} <html> tags, not one")
    m = _PAGE_HEAD.match(r.data)
    if m is None:
        raise ValueError(f"the preview's page at {path} does not start with <!doctype html> and a plain <html> tag, "
                         "as `cudaexplorer preview-build` writes it")
    attrs = [(name.decode(), value.decode()) for name, value in _HEAD_ATTR.findall(m.group(2))]
    if not stamped_for_a_visitor(attrs):
        raise ValueError(f"the preview's page at {path} is not stamped data-kg-preview=\"1\" or names a person; "
                         "`cudaexplorer preview-build` records a stamped one")
    names = [name for name, _ in attrs]
    if len(set(names)) != len(names):
        raise ValueError(f"the preview's page at {path} names an attribute of its <html> tag twice, which a browser "
                         "reads once")
    return m.start(1), m.group(1), attrs


def _known_type(what: str, ctype: str) -> str:
    """``ctype``'s media type when it is one of _TYPES, alone or with "; charset=utf-8", else ValueError. Case is
    ignored, and spaces and tabs only at the ends and around ";", where a browser's parse skips them too: it takes a
    type only up to a space, so "text/ plain" is no type of the list, and "charset = utf-8" names no charset to it
   . Every snapshot checks every reply (Snapshot), and for_box uses the result to find the
    HTML ones."""
    media = re.sub(r"[ \t]*;[ \t]*", ";", ctype.strip(" \t").lower()).removesuffix(";charset=utf-8")
    if media not in _TYPES:
        raise ValueError(f"{what} has the type {ctype!r}, not text/html; charset=utf-8 or another type the serve sends")
    return media


def _html_tag(marks: dict, attrs: list) -> bytes:
    """An <html> tag with ``marks`` first, escaped, then ``attrs`` less any box mark, as _page_head read them: plain
    ASCII with nothing to escape, so their bytes are the page's own."""
    head = "".join(f' {k}="{html.escape(v, quote=True)}"' for k, v in marks.items())
    rest = "".join(f' {name}="{value}"' for name, value in attrs if name not in _BOX_MARKS)
    return f"<html{head}{rest}>".encode()


class _HtmlStartTags(html.parser.HTMLParser):
    """Every <html> start tag a page holds as markup, as html.parser finds it: its line and column, its text, and its
    attributes in order (names in lower case, repeats kept). An <html> inside a comment or a script is text, not a
    tag, and a quoted ">" in an attribute does not end the tag. The builder stamps the tag this finds
    (preview_build.py stamp_shell), and the door reads its marked tag back with it."""

    # A visitor's browser runs scripts, so it reads a <noscript>'s content as text, as it does a <plaintext>'s
    # (html.parser reads both as markup unless told): an <html> in either is no element.
    CDATA_CONTENT_ELEMENTS = html.parser.HTMLParser.CDATA_CONTENT_ELEMENTS + ("noscript", "plaintext")

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.tags = []

    def handle_starttag(self, tag, attrs):
        if tag == "html":
            self.tags.append((self.getpos(), self.get_starttag_text(), attrs))

    handle_startendtag = handle_starttag


def html_start_tags(page: bytes) -> "list[tuple[int, bytes, list]]":
    """The <html> start tags of ``page`` as markup: (byte offset, the tag's bytes, its attributes). The page is
    read as latin-1, so a character is a byte, and html.parser counts lines by "\\n" alone."""
    text = page.decode("latin-1")
    parser = _HtmlStartTags()
    parser.feed(text)
    parser.close()
    line_starts = [0] + [m.end() for m in re.finditer("\n", text)]
    return [(line_starts[line - 1] + column, tag.encode("latin-1"), attrs)
            for (line, column), tag, attrs in parser.tags]


def for_person(reply: Reply, pid: str) -> Reply:
    """``reply``, one of the demo's marked for the line (Snapshot.in_line), as the person ``pid`` who waits gets it. A
    page's <html> tag names them right after its data-kg-line="1" (LINE_PERSON_MARK), so the page keeps the
    browser storage that is theirs already and takes over anyone else's (kernelscope webui/personstore.js).
    It is made at each load, about 66 KB, under an ETag of its own and without gzip. Any other
    reply is returned as it is."""
    if _known_type("a reply of the line's demo", reply.ctype) != "text/html":
        return reply
    if not _STORAGE_NAME.fullmatch(pid):
        raise ValueError("a person in line is named by their id, letters, digits, - and _")
    # in the <html> tag, the page's first, whose marked values hold no '>' (_html_tag escapes them)
    end = reply.data.index(b">", reply.data.lower().index(b"<html"))
    at = reply.data.find(_LINE_AT, 0, end)
    if at < 0:
        raise ValueError("a page of the line's demo is marked data-kg-line=\"1\" (Snapshot.in_line)")
    at += len(_LINE_AT)
    data = reply.data[:at] + f' {LINE_PERSON_MARK}="{pid}"'.encode() + reply.data[at:]
    return Reply(reply.status, reply.ctype, data, None, hashlib.sha256(data).hexdigest(), reply.headers,
                 versioned=False)


def stamped_for_a_visitor(attrs: list) -> bool:
    """Whether the attributes of a page's <html> element are the preview's (preview_build.py stamp_shell) as a
    browser reads them: one data-kg-preview, whose value is exactly 1, and no data-kg-person (personstore.js). A
    browser keeps the first of two equal attributes, so a second data-kg-preview is refused rather than guessed at."""
    names = [name for name, _ in attrs]
    return (names.count("data-kg-preview") == 1 and "data-kg-person" not in names
            and dict(attrs)["data-kg-preview"] == "1")


def load(folder, inputs: str) -> Snapshot:
    """Read a snapshot folder into memory, or raise ValueError saying what is wrong with it. Nothing is taken on
    trust: every blob must hash to its name, and every path must be under BASES. ``inputs`` is :func:`inputs_hash`
    of the tree the door runs from, and a snapshot built from other page inputs is refused, so a stale page never
    shows."""
    folder = Path(folder)
    try:
        doc = json.loads((folder / MANIFEST).read_bytes())
    except (OSError, ValueError) as exc:
        raise ValueError(f"the preview snapshot's {MANIFEST} cannot be read: {exc}") from None
    if not isinstance(doc, dict) or doc.get("schema") != SCHEMA or not isinstance(doc.get("entries"), list) \
            or not isinstance(doc.get("kernel"), str) or not isinstance(doc.get("inputs"), str):
        raise ValueError(f"the preview snapshot's {MANIFEST} is not a {SCHEMA} object with a kernel, its inputs "
                         "and entries")
    if doc["inputs"] != inputs:
        raise ValueError("the preview snapshot was built from other page inputs than this release's")
    replies, blobs, gzips, total = {}, {}, {}, 0
    for n, e in enumerate(doc["entries"]):
        what = f"entry {n} of the preview snapshot"
        if not isinstance(e, dict) or set(e) - {"method", "path", "body", "status", "type", "sha256", "headers"}:
            raise ValueError(f"{what} is not an object of the known keys")
        method, path, sha, ctype, status = (e.get(k) for k in ("method", "path", "sha256", "type", "status"))
        headers = e.get("headers", {})
        if method not in ("GET", "POST") or (method == "GET") == ("body" in e):
            raise ValueError(f"{what} must be a GET without a body or a POST with one")
        if not isinstance(path, str) or not path.startswith(BASES) or urlsplit(path).fragment \
                or re.fullmatch(r"[\x21-\x7e]+", path) is None or "/../" in path + "/":
            raise ValueError(f"{what} has a path outside {' and '.join(BASES)}")
        if not isinstance(sha, str) or _SHA.fullmatch(sha) is None or not isinstance(ctype, str) or not ctype \
                or _HEADER_VALUE.fullmatch(ctype) is None or type(status) is not int or not 200 <= status < 300:
            raise ValueError(f"{what} needs a sha256, a type and a 2xx status")
        _known_type(what, ctype)
        if not isinstance(headers, dict) or any(k not in KEPT_HEADERS or not isinstance(v, str)
                                                or _HEADER_VALUE.fullmatch(v) is None
                                                for k, v in headers.items()):
            raise ValueError(f"{what} carries a header other than {', '.join(KEPT_HEADERS)}")
        key = body_key(json.dumps(e["body"]).encode()) if method == "POST" else ""
        if key is None:
            raise ValueError(f"{what} has a body that is not a JSON object")
        if (method, path, key) in replies:
            raise ValueError(f"{what} repeats an earlier entry's request")
        if sha not in blobs:
            blob = folder / BLOBS / sha
            try:
                if blob.is_symlink() or not blob.is_file():
                    raise OSError("not a plain file")
                data = blob.read_bytes()
            except OSError as exc:
                raise ValueError(f"{what}: its blob cannot be read: {exc}") from None
            if hashlib.sha256(data).hexdigest() != sha:
                raise ValueError(f"{what}: its blob does not hash to its name")
            blobs[sha] = data
            total += len(data)
        if sha not in gzips and len(blobs[sha]) >= 1024 and ctype.startswith(_GZIP_TYPES):
            gzips[sha] = gzip.compress(blobs[sha], compresslevel=9, mtime=0)
            total += len(gzips[sha])
        if total > MAX_BYTES:                      # the gzips count too: the door holds both
            raise ValueError(f"the preview snapshot is larger than {MAX_BYTES >> 20} MiB")
        versioned = method == "GET" and "v" in parse_qs(urlsplit(path).query)
        compress = ctype.startswith(_GZIP_TYPES)
        replies[(method, path, key)] = Reply(status, ctype, blobs[sha], gzips.get(sha) if compress else None, sha,
                                             tuple(sorted(headers.items())), versioned)
    return Snapshot(doc["kernel"], doc["inputs"], replies)


# --- the inputs hash -------------------------------------------------------------------------------------------

KSCOPE = "studio/kernelscope"
WEBUI = KSCOPE + "/webui"
#: the starting kernels' list, naming the guest kernel and the default (lineinfo_split/starting_kernels.py reads it)
STARTING = KSCOPE + "/demos/starting/starting_kernels.toml"
#: the files that pin the compiler a release ships besides the page's own: the toolkit's version and epochs, the
#: NVIDIA wheels' pins, and the bundle's nvdisasm override. A release's lock/nvidia.txt is made from these three by
#: selfhost/build_bundle.py:nvidia_pins and lies outside the tree a release runs from, so it is not hashed itself.
TOOLCHAIN = ("core/rsi_core/toolkit.py", "studio/kerneltools/python/kerneltools/cuda_toolchain.py",
             "studio/cloud/selfhost/build_bundle.py")
#: the builder and this file, whose rules shape every snapshot
BUILDER = ("studio/cloud/preview_build.py", "studio/cloud/door_preview.py")
#: never page inputs: the serve's default store under the page's folder, and Python's caches
_SKIP_DIRS = {WEBUI + "/data", "__pycache__"}


def preview_starting(root) -> "tuple[str, str]":
    """The starting kernel a guest sees in the preview under ``root``: the list's guest row (``guest = true``), else its
    default, as its name and its source folder relative to ``root``. Raises ValueError, in words, when the list names
    no single such row."""
    try:
        doc = tomllib.loads((Path(root) / STARTING).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"the starting kernels' list {STARTING} cannot be read: {exc}") from None
    listed = [r for r in doc.get("kernel", []) if isinstance(r, dict)]
    rows = [r for r in listed if r.get("guest") is True] or [r for r in listed if r.get("default") is True]
    if len(rows) != 1 or not isinstance(rows[0].get("name"), str) or not isinstance(rows[0].get("source"), str):
        raise ValueError(f"{STARTING} names {len(rows)} guest or default kernels, not one with a name and a source")
    return rows[0]["name"], f"{KSCOPE}/demos/{rows[0]['source']}"


def _files(root: Path, rel: str, keep=lambda name: True):
    """Every file under ``root/rel`` (or ``rel`` itself when it is a file) as a path relative to ``root``. A symlink
    is listed as itself and never followed, and _SKIP_DIRS are left out."""
    top = root / rel
    if top.is_symlink() or top.is_file():
        yield rel
        return
    for d, dirs, names in os.walk(top):
        here = os.path.relpath(d, root).replace(os.sep, "/")
        # os.walk lists directory links in dirs but does not descend into them.
        names.extend(x for x in dirs if os.path.islink(os.path.join(d, x)))
        dirs[:] = [x for x in dirs if x not in _SKIP_DIRS and f"{here}/{x}" not in _SKIP_DIRS]
        for name in names:
            if keep(name):
                yield f"{here}/{name}"


#: the arch a snapshot's kernel is built for when its box names none: a cpu-only install's own (selfhost/kernelgod.py
#: SEED_ARCH). A box with a GPU shows its GPU's arch, so the SASS a visitor reads is the SASS they would get there
DEFAULT_ARCH = "sm_90a"
_ARCH = re.compile(r"sm_[0-9]{2,3}a?")


def checked_arch(value) -> "tuple[str, str | None]":
    """``value`` as a snapshot's arch, and None; or DEFAULT_ARCH and the line that says why, for anything that is not
    an arch's name (sm_<digits>[a]). Every place an arch comes in (the builder's option, an install.json, the release
    leg's read) passes it through here before it reaches a hash, a command or a path."""
    if value is None:
        return DEFAULT_ARCH, None
    if isinstance(value, str) and _ARCH.fullmatch(value):
        return value, None
    return DEFAULT_ARCH, f"{str(value)[:40]!r} is no arch (sm_<digits>[a]), so the preview is {DEFAULT_ARCH}'s"


def inputs_hash(root, arch: str = DEFAULT_ARCH) -> str:
    """As below, for a snapshot whose kernel is built for ``arch``. DEFAULT_ARCH adds nothing, so every snapshot made
    before the arch was a choice keeps its hash; any other arch counts as one more line.

    The sha256 of what the preview page is made of under the tree ``root``: every file of the page (webui/, but
    its data/ store), every .py of lineinfo_split, the guest starting kernel's files and the starting list, the
    builder and this file, and TOOLCHAIN. Each file counts by its path relative to ``root``, sorted, and the sha256 of
    its bytes; a missing one counts as missing. A symlink counts by its target's text, and by its target's bytes too
    when it names a file, because the serve hands out the target (webui/tooltips.js is the ISA viewer's). Nothing
    else counts: not a file's time, not where the tree is, and not git, so a release tree and the checkout it came
    from hash alike. Reads about 75 MB, a tenth of a second on a warm disk."""
    root = Path(root)
    _name, kernel = preview_starting(root)
    paths = set()
    for rel, keep in ((WEBUI, lambda n: True), (KSCOPE + "/src/lineinfo_split", lambda n: n.endswith(".py")),
                      (kernel, lambda n: True)):
        paths.update(_files(root, rel, keep))
    paths.update((STARTING, *TOOLCHAIN, *BUILDER))
    h = hashlib.sha256(b"kernelgod-preview-inputs@1\n")
    for rel in sorted(paths):
        p = root / rel
        if p.is_symlink():
            what = "link " + os.readlink(p)
            if p.is_file():
                what += " " + hashlib.sha256(p.read_bytes()).hexdigest()
        elif p.is_file():
            what = hashlib.sha256(p.read_bytes()).hexdigest()
        else:
            what = "missing"
        h.update(f"{rel}\0{what}\n".encode())
    if arch != DEFAULT_ARCH:
        if not _ARCH.fullmatch(arch):
            raise ValueError(f"{arch!r} is no arch")
        h.update(f"arch\0{arch}\n".encode())        # no file's line: a path never starts "arch\0"
    return h.hexdigest()


class Visits:
    """Visitors' requests by address, in windows of WINDOW_S: one number per address, because a visitor makes
    hundreds of requests and door_logins.Fails keeps a time for each try. The table keeps the newest addresses."""

    def __init__(self, limit: int = VISITS, window_s: float = WINDOW_S, max_keys: int = 4096):
        self.limit, self.window_s, self.max_keys = limit, window_s, max_keys
        self._seen: "dict[str, list]" = {}             # address -> [its window's start, requests in it]
        self._lock = threading.Lock()

    def take(self, addr: str) -> bool:
        """Count one request of ``addr``, or False when it has used up its window. '' is a door that cannot tell
        its clients apart, which counts nobody (the proxy in front limits by address then)."""
        if not addr:
            return True
        now = time.monotonic()
        with self._lock:
            row = self._seen.pop(addr, None)
            if row is None or now - row[0] >= self.window_s:
                row = [now, 0]
            self._seen[addr] = row
            while len(self._seen) > self.max_keys:
                del self._seen[next(iter(self._seen))]
            if row[1] >= self.limit:
                return False
            row[1] += 1
            return True
