"""The shell's own files in packs, so a page load asks for four files where it asked for about 220.

The app shell (webui/index.html) names about 190 scripts and 30 stylesheets of its own. Over HTTP/1.1, which every
proxy in front of a hosted serve speaks, a browser fetches six at a time, so a cold load waited about 40 round trips
for them: 6.5 s at 150 ms of latency on a throwaway serve (2026-11-29, Chromium's emulated network). The serve
writes each run of the shell's own script and stylesheet tags, with only white space and comments between them, as
one ``<script src="pack.js?v=<token>&p=<form>&f=<names>">`` (packed_shell). That URL answers a script that runs each
file where the run stood, in order (pack). The URL names the files, the token their bytes
(page_identity.webui_token) and FORM the pack's own words, so the pack is immutable and a warm load asks for nothing.

A comment that starts with CUT ends a run, so the files on each side of it come as packs of their own. The body's
scripts come in three parts of about 1/6, 1/3 and 1/2 of their bytes: a browser runs a pack only once all of it is
in, so one pack of 6.8 MB left the page idle while it came, and with parts the first ones run while the later ones
still come. The parts grow, because over HTTP/1.1 they come side by side on one link and the smallest lands first.
That made both panes show about 0.23 s sooner for a first-time guest on a 20 Mbit/s link and on a 50 Mbit/s link with
180 ms of latency, against one pack (lane PAGE-SCRIPTS-GB).

Each file is one entry of the pack, in one of three forms:

- ``style``: a stylesheet goes back as a ``<style>`` of its own, which stays, so one file's unclosed rule cannot
  swallow the next one's.
- ``code``: a script that declares no name at its top level runs as the code of a function of its own, called with
  the page as ``this``. The pack's own words are sloppy, so a file's own "use strict" decides its mode, and a throw is
  reported as an uncaught one and stops no other file. The browser compiles this code with the pack, as it does any
  script it fetched, so it can keep the compiled code between loads (V8's code cache), which an inline script never
  gets: about 7.3 of the shell's 8.5 MB of script took this form on 2026-12-07.
- ``script``: a script that may declare a global name (declares_globals: a line that starts with a declaration, or a
  ``var`` anywhere, as in a block at the top level) goes in as an inline ``<script>`` of its own, as before, since a
  function would make the name its own: it runs as it goes in and is then taken out, and its top-level names are
  globals, as when it was a file.

The page's policy runs no inline script it does not name, so the shell's Content-Security-Policy names each script
of the ``script`` form by its sha256 (csp.policy). A run with a file that cannot be read, or that is not UTF-8, keeps
its tags.

A pack is one script, so a file in it that this browser cannot parse stops the whole pack, where it stopped only
itself as a file. So the pack's last words mark its tag (PACK_TAIL), and the shell follows each pack's tag with an
inline script (FALLBACK) that, when the pack left no mark (it did not parse, or did not load), writes the run's own
tags in its place: each file then runs or fails alone, as it did linked.

Each entry starts with a line that names its form, its file and how many bytes of the pack the entry holds after that
line, so a reader splits a pack exactly (files). The visitor preview records the packs as the page asks for them, and
its builder keeps a pack only when it is this format with each file its committed bytes, a script's with the lines
that hold only a // comment emptied by jscomments.py, which the builder runs too (studio/cloud/preview_build.py
pack_of_page_files, emptied_pages). PACK_HEAD, the entries' words (entry), PACK_TAIL and suffix() are a format both
read, so change them together.
"""
from __future__ import annotations

import hashlib
import json
import re

from .. import jscomments
from . import csp

PACK_PATH = "/pack.js"
PACK_HEAD = (b"// The shell's own files in its order, each a style, an inline script or a function of its own "
             b"(lineinfo_split/serve/shellpack.py)\n")
#: the words of each form around a file (entry): a style's text and a script's are one JSON string, a code's is as is
STYLE = (b'document.currentScript.before(Object.assign(document.createElement("style"), {textContent: ', b"}));\n")
SCRIPT = (b'{ const el = document.createElement("script"); el.textContent = ',
          b"; document.currentScript.before(el); el.remove(); }\n")
CODE = (b"try { (function () {\n", b"\n}).call(this); } catch (e) { reportError(e); }\n")
#: the pack's last words: it ran to its end, so the shell's FALLBACK leaves it be
PACK_TAIL = b'document.currentScript.dataset.ran = "1";\n'
#: The inline script after each pack's tag in the shell: when the pack left no mark (PACK_TAIL), the files its URL
#: names go in as the tags they were (the ?v= rewrite's), each a script or a stylesheet of its own. The pack's tag is
#: the nearest one before it, not always the element before it: what the pack's files add to the head or the body as
#: they run (a preload link, a style) lands after the pack's tag, since the parser has not reached this one yet.
FALLBACK = (b'{ let pack = document.currentScript;\n'
            b'  do pack = pack.previousElementSibling;\n'
            b'  while (pack && !(pack.localName === "script" && /[/]pack[.]js[?]/.test(pack.src)));\n'
            b'  const url = pack && !pack.dataset.ran ? new URL(pack.src) : null, v = url && url.searchParams.get("v");\n'
            b'  if (url) for (const name of url.searchParams.get("f").split(","))\n'
            b'    document.write(name.endsWith(".css")\n'
            b'      ? \'<link rel="stylesheet" href="\' + name + "?v=" + v + \'">\'\n'
            b'      : \'<script src="\' + name + "?v=" + v + \'"><\\/script>\'); }')
#: What a pack URL of another token answers: its shell came from before a release that changed the files, and the
#: shell's policy names their old hashes, so their texts as they are now would be refused and the page would not boot.
#: It loads the page again, at most once a minute, so a serve whose token keeps moving cannot make it loop. It marks
#: its tag as a pack does, so the shell does not put the files in one by one.
STALE_PACK = (b'"use strict";\n'
              b"// this page's shell is older than its files (lineinfo_split/serve/shellpack.py STALE_PACK)\n"
              b'document.currentScript.dataset.ran = "stale";\n'
              b"try {\n"
              b'  if (Date.now() - (+sessionStorage.getItem("ks-pack-stale") || 0) > 60000) {\n'
              b'    sessionStorage.setItem("ks-pack-stale", String(Date.now()));\n'
              b"    location.reload();\n"
              b"  }\n"
              b"} catch (e) {}\n")
#: a name a pack may hold: a top-level file of the web UI, with nothing an HTML attribute or a query must escape
_NAME = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]*\.(?:js|css)")
#: an entry's first line: its form, its file, and how many bytes the entry holds after this line
_ENTRY = re.compile(rb"// ks-pack (style|script|code) (%s) (\d{1,9})\n" % _NAME.pattern.encode())
#: a line that starts with a declaration, which at the top level of a script makes a global name, or a var anywhere,
#: which does so in a block at the top level too (themeboot.js's, in its try)
_DECLARES = re.compile(r"^(?:let|const|class|function|async[ \t]+function)\b|(?:^|[^\w$.])var[ \t\n]+[\w$\[{]", re.M)
# Away from byte zero, every possible match requires one of these literal substrings.
# Scan for them in C before trying the expression at every position in a large script.
_LATER = ("\nlet", "\nconst", "\nclass", "\nfunction", "\nasync", "var ", "var\t", "var\n")
#: how a comment of the shell that ends a run of its own tags starts, so the files after it come in a pack of their own
CUT = b"<!-- ks-pack cut"
# the shell's own tags, as written or as handler.py's ?v= rewrite leaves them, and a run of two or more of them with
# only white space and comments between them, a CUT comment not among them
_OWN = (rb'<script src="([A-Za-z0-9_][A-Za-z0-9_.-]*\.js)(?:\?v=[0-9a-f]+)?"></script>'
        rb'|<link rel="stylesheet" href="([A-Za-z0-9_][A-Za-z0-9_.-]*\.css)(?:\?v=[0-9a-f]+)?">')
_OWN_RE = re.compile(_OWN)
# one comment, which never runs on past its own end: a lazy <!--.*?--> may, when the rest of a run needs it to, and
# then a run took in the markup up to a later comment's end, or a CUT just after another comment
_COMMENT = re.compile(rb"<!--(?:(?!-->).)*-->", re.S)
_RUN = re.compile(rb"(?:%s)(?:(?:\s|(?!%s)%s)*(?:%s))+" % (_OWN, re.escape(CUT), _COMMENT.pattern, _OWN), re.S)


def suffix(name: str) -> str:
    """What a style's or an inline script's text ends with, so the browser's tools show it under its own name. A
    function's code has none: the pack is one script, which a sourceURL anywhere in it would rename."""
    return f"\n/*# sourceURL={name} */" if name.endswith(".css") else f"\n//# sourceURL={name}"


#: The pack's form, which every pack URL names (p=), since the token pins only its files: a browser that kept a pack
#: of another form under the same files' token would put in texts whose hashes the shell's policy no longer names.
FORM = hashlib.sha256(b"".join((PACK_HEAD, *STYLE, *SCRIPT, *CODE, PACK_TAIL, _ENTRY.pattern,
                                _DECLARES.pattern.encode(), b"jscomments %d" % jscomments.VERSION,
                                (suffix("a.js") + suffix("a.css")).encode()))).hexdigest()[:8]


def declares_globals(text: str) -> bool:
    """Whether a script may declare a global name, so it cannot run as a function's code: it has a line that starts
    with a declaration (let, const, class, function), which at its top level makes one, or a var anywhere, which does
    so in a top-level block too. A let, const, class or function declared with an indent in a top-level block, or after
    another statement on its line, is not seen: test_page_load_ui.py checks the real shell's globals are the same
    packed as linked."""
    if _DECLARES.match(text):
        return True
    return any(part in text for part in _LATER) and bool(_DECLARES.search(text))


def entry(form: str, name: str, data: bytes) -> bytes:
    """The pack's entry for the file ``name`` of bytes ``data`` (UTF-8) in ``form`` (style, script or code)."""
    if form == "code":
        body = CODE[0] + data + CODE[1]
    else:
        words = STYLE if form == "style" else SCRIPT
        body = words[0] + json.dumps(data.decode("utf-8") + suffix(name), ensure_ascii=False).encode() + words[1]
    return b"// ks-pack %s %s %d\n" % (form.encode(), name.encode(), len(body)) + body


def pack(names, read) -> "tuple[bytes, tuple]":
    """The pack of the web UI files ``names``, each read by ``read(name) -> bytes``, and the CSP hash of each of its
    inline scripts. A script goes in with each line that holds only a // comment emptied (jscomments.py), its form
    chosen by its text as it is. OSError, or UnicodeDecodeError, when a file cannot go in one."""
    parts, hashes = [PACK_HEAD], []
    for name in names:
        data = read(name)
        text = data.decode("utf-8")
        form = "style" if name.endswith(".css") else "script" if declares_globals(text) else "code"
        if form != "style":
            text = jscomments.empty_line_comments(text)
            data = text.encode("utf-8")
        parts.append(entry(form, name, data))
        if form == "script":
            hashes.append(csp.script_hash((text + suffix(name)).encode()))
    return b"".join(parts) + PACK_TAIL, tuple(hashes)


def files(body: bytes) -> "list[tuple[str, str, bytes]]":
    """(form, name, bytes) of each file in the pack ``body``, in its order, or ValueError for bytes that are not a
    pack of this FORM (a test reads one to change it, and puts it back with PACK_HEAD, entry() and PACK_TAIL)."""
    if not (body.startswith(PACK_HEAD) and body.endswith(PACK_TAIL)):
        raise ValueError("no pack's first or last words")
    out, at, end = [], len(PACK_HEAD), len(body) - len(PACK_TAIL)
    while at < end:
        m = _ENTRY.match(body, at)
        if m is None:
            raise ValueError(f"no entry's first line at byte {at}")
        form, name, size = m.group(1).decode(), m.group(2).decode(), int(m.group(3))
        piece, at = body[m.end():min(m.end() + size, end)], m.end() + size
        words = {"style": STYLE, "script": SCRIPT, "code": CODE}[form]
        if len(piece) != size or size < len(words[0]) + len(words[1]) or not (
                piece.startswith(words[0]) and piece.endswith(words[1])):
            raise ValueError(f"{name}'s entry is not its form's words")
        inner = piece[len(words[0]):len(piece) - len(words[1])]
        if form != "code":
            text = json.loads(inner.decode("utf-8"))
            if type(text) is not str or not text.endswith(suffix(name)):
                raise ValueError(f"{name}'s entry is not one string that ends with its name")
            inner = text[:len(text) - len(suffix(name))].encode("utf-8")
        out.append((form, name, inner))
    if at != end:
        raise ValueError("the last entry runs into the pack's last words")
    return out


def token(path: str) -> str:
    """The token a pack request names (v=), or ''."""
    query = path.partition("?")[2]
    return dict(kv.partition("=")[::2] for kv in query.split("&")).get("v", "")


def names(path: str) -> "tuple | None":
    """The files a pack request of this FORM names (``/pack.js?v=<token>&p=<FORM>&f=<a.js>,<b.css>``), or None."""
    route, _, query = path.partition("?")
    if route != PACK_PATH:
        return None
    asked = dict(kv.partition("=")[::2] for kv in query.split("&"))
    if asked.get("p") != FORM:
        return None
    files = tuple(asked.get("f", "").split(","))
    if not all(_NAME.fullmatch(n) for n in files) or len(set(files)) != len(files):
        return None
    return files


def _names_of(run: bytes) -> tuple:
    return tuple((a or b).decode() for a, b in _OWN_RE.findall(_COMMENT.sub(b"", run)))


def runs(shell: bytes) -> list:
    """The names of each run of ``shell``'s own files: the packs it names, and so the only ones a serve makes."""
    return [_names_of(m.group(0)) for m in _RUN.finditer(shell)]


def packed_shell(shell: bytes, token: bytes, hashes_of) -> "tuple[bytes, tuple]":
    """``shell`` with each run of its own tags as one pack, and the CSP hashes of the packed inline scripts.
    ``hashes_of(names)`` gives a pack's hashes, or OSError or UnicodeDecodeError for one that cannot be made, whose
    run keeps its tags."""
    hashes = []

    def one(m):
        run = _names_of(m.group(0))
        if len(set(run)) != len(run):
            return m.group(0)                   # a file named twice runs twice, which no pack URL says (names)
        try:
            hashes.extend(hashes_of(run))
        except (OSError, UnicodeDecodeError):
            return m.group(0)
        url = b"pack.js?v=%s&amp;p=%s&amp;f=%s" % (token, FORM.encode(), ",".join(run).encode())
        return b'<script src="%s"></script><script>%s</script>' % (url, FALLBACK)
    packed = _RUN.sub(one, shell)
    # each pack's tag is followed by the same FALLBACK, which the policy names once
    return packed, tuple(hashes) + ((csp.script_hash(FALLBACK),) if packed != shell else ())
