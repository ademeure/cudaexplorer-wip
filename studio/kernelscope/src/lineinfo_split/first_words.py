"""The words of KernelScope's first messages to a person, which its owner edits in one file, webui/first_words.md.

The file holds one section per message, each under a line ``# <heading>`` whose heading is one of MESSAGES. The
Welcome's section is the Welcome dialog's own format (docs/WELCOME.md), which webui/welcome.js reads whole, and so is
the Public introduction's, the Welcome of www.cudaexplorer.com, which a button in the Welcome shows in its place.
Every other section is a few ``key: value`` lines, a line ``---``, then its text: paragraphs, **bold**, `code` and
[a link](url), and for the sign-in dialog one ``:::name`` block per kind of preview. Lines before the first section
are the file's own notes and show nowhere. docs/FIRST_WORDS.md says where each message shows.

Two readers share this module. The serve puts the About's and the sign-in dialog's words in every index.html it
serves, as JSON (shell_tag, read by webui/first_words.js), so they cost the page no request and a visitor preview's
recorded shell carries them. The Welcome fetches the file itself (webui/welcome.js).
The front door (studio/cloud/frontdoor.py) builds its sign-in page and its refusals of a visitor from them when it
starts. html() escapes every character of the file before it applies its few forms, so the file can put no markup of
its own on a page.
"""
from __future__ import annotations

import html as _html
import json
import os
import re
import sys
from pathlib import Path

NAME = "first_words.md"
#: the shipped file, in the monorepo layout (<root>/studio/kernelscope/webui)
PATH = Path(__file__).resolve().parents[2] / "webui" / NAME

#: each message: its heading in the file -> (its name in code, the keys its head must give, the blocks its text holds)
MESSAGES = {
    "Welcome": ("welcome", (), ()),
    "Public introduction": ("public-introduction", (), ()),
    "About": ("about", ("title",), ()),
    "Login page": ("login", ("title",), ()),
    "Sign in to do this": ("sign-in", ("title", "refused", "refused-invite", "stopped", "stopped-invite"),
                           ("preview", "compile-only")),
}
#: the messages in the Welcome's own format, which welcome.js reads whole
WELCOMES = ("Welcome", "Public introduction")
#: a message a file may leave out: an operator's copy from before it was added still reads, and its Welcome has no
#: button to the public introduction
OPTIONAL = ("Public introduction",)
_HEADING = re.compile(r"# (%s)[ \t]*" % "|".join(re.escape(h) for h in MESSAGES))
_KEY = re.compile(r"([a-z][a-z-]*)[ \t]*:[ \t]*(.*)")
_BLOCK = re.compile(r":::[ \t]*([a-z][a-z-]*)[ \t]*")


class FirstWordsError(ValueError):
    """The file does not hold every message whole; the words say what is wrong and where."""


def split(text: str) -> dict:
    """Each message's text by its heading: the lines after its ``# <heading>`` line, up to the next such line."""
    sections, name = {}, None
    for line in text.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        m = _HEADING.fullmatch(line)
        if m:
            name = m.group(1)
            if name in sections:
                raise FirstWordsError(f"the message '# {name}' is in the file twice")
            sections[name] = []
        elif name is not None:
            sections[name].append(line)
    missing = [h for h in MESSAGES if h not in sections and h not in OPTIONAL]
    if missing:
        raise FirstWordsError("the file has no " + " and no ".join(f"'# {h}' line" for h in missing))
    return {h: "\n".join(lines).strip("\n") + "\n" for h, lines in sections.items()}


def _inline(text: str) -> str:
    """One paragraph's text as HTML: escaped first, then `code`, [a label](url) and **bold**. A code span's text has
    its quotes escaped too, and a link whose url holds a code span or ** is left as its label, so nothing the file
    holds can reach an attribute."""
    codes = []

    def code(m):
        codes.append("<code>" + m.group(1).replace('"', "&quot;") + "</code>")
        return "\0%d\0" % (len(codes) - 1)

    def link(m):
        label, url = m.group(1), _html.unescape(m.group(2))
        # a page beside this one, or http(s): never javascript:, data: or any other scheme
        if ("\0" in url or "**" in url or not re.match(r"https?://|[^:/?#]*(?:[/?#]|$)", url)
                or url.startswith("//")):
            return label
        return '<a href="%s" target="_blank" rel="noopener">%s</a>' % (_html.escape(url, quote=True), label)
    # a NUL is the code spans' own mark, so the file's own NULs go first
    out = re.sub(r"`([^`]+)`", code, _html.escape(text.replace("\0", ""), quote=False))
    out = re.sub(r"\[([^\]]+)\]\(([^)\s]+)\)", link, out)
    out = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", out)
    return re.sub(r"\0(\d+)\0", lambda m: codes[int(m.group(1))], out)


def html(text: str) -> str:
    """``text`` as HTML: each run of lines between blank lines one paragraph. Nothing of the file passes unescaped."""
    paras = re.split(r"\n[ \t]*\n", text.strip())
    return "".join("<p>" + _inline(" ".join(line.strip() for line in p.split("\n"))) + "</p>"
                   for p in paras if p.strip())


def _message(heading: str, text: str) -> dict:
    """One message other than the Welcome: its head's keys as written, ``html`` for its text, and each block's HTML."""
    _name, keys, blocks = MESSAGES[heading]
    head, sep, body = ("\n" + text).partition("\n---\n")
    if not sep:
        raise FirstWordsError(f"'# {heading}' has no line '---' after its keys")
    words = {}
    for line in head.split("\n"):
        if not line.strip() or line.lstrip().startswith("#"):
            continue                    # a blank line or a note
        m = _KEY.fullmatch(line.strip())
        if not m or m.group(1) not in keys:
            raise FirstWordsError(f"'# {heading}' takes only the keys {', '.join(keys)} above its '---': "
                                  f"{line.strip()!r} is none of them")
        words[m.group(1)] = m.group(2).strip()
    for k in keys:
        if not words.get(k):
            raise FirstWordsError(f"'# {heading}' has no '{k}:' line, or it is empty")
    # its blocks, then what is left is its text
    lines, rest, i = body.split("\n"), [], 0
    while i < len(lines):
        m = _BLOCK.fullmatch(lines[i].strip())
        if not m:
            rest.append(lines[i])
            i += 1
            continue
        end = next((j for j in range(i + 1, len(lines)) if lines[j].strip() == ":::"), None)
        if m.group(1) not in blocks or end is None:
            raise FirstWordsError(f"'# {heading}' has a block ':::{m.group(1)}' that "
                                  + ("has no closing ':::' line" if m.group(1) in blocks else
                                     f"it does not take (it takes {', '.join(blocks) or 'none'})"))
        if m.group(1) in words:
            raise FirstWordsError(f"'# {heading}' has the block ':::{m.group(1)}' twice")
        words[m.group(1)] = html("\n".join(lines[i + 1:end]))
        i = end + 1
    for b in blocks:
        if not words.get(b):
            raise FirstWordsError(f"'# {heading}' has no block ':::{b}', or it is empty")
    words["html"] = html("\n".join(rest))
    return words


def parse(text: str) -> dict:
    """Every message of the file's ``text``, by its name in code: each of WELCOMES as ``{"text": its section}``, each
    other as _message reads it. FirstWordsError when one is missing or does not read."""
    sections = split(text)
    return {MESSAGES[h][0]: {"text": t} if h in WELCOMES else _message(h, t) for h, t in sections.items()}


_MEMO: dict = {}
_SAID: dict = {}                        # each path's last failure, said once


def read(path=PATH) -> dict:
    """parse() of the file at ``path``, read again only when its size or time changes. OSError when it cannot be
    read, FirstWordsError when it does not read as the messages."""
    from .statkey import from_stat
    key = (str(path), *from_stat(os.stat(path)))
    if key not in _MEMO:
        with open(path, encoding="utf-8") as f:
            words = parse(f.read())
        _MEMO.clear()                   # a serve reads one or two files: its own and an overlay
        _MEMO[key] = words
    return _MEMO[key]


#: the messages the page reads from its shell. The login page's are the door's alone, and the Welcome's are fetched as
#: the page file first_words.md (webui/welcome.js), because a word of theirs such as "password" in every shell would
#: match a builder's secret of that name in the visitor preview's scan (preview_build.scan), which reads a page file as
#: the repo's own bytes. studio/cloud/tests/test_door_first_words.py holds these two to what that scan passes.
PAGE_MESSAGES = ("about", "sign-in")


def shell_tag(paths) -> bytes:
    """The page's words for its shell, ``<script type="application/json" id="ksFirstWords">``, from the first of
    ``paths`` that reads whole (an operator's overlay, then the serve's web UI copy), else from the shipped file. The
    shipped file reads whole in every release, because tests/test_first_words.py refuses one that does not and
    testing/essential.txt never samples it away, so the page always has its words. Each failed path is said on
    stderr."""
    for path in [p for p in paths if p is not None] + [PATH]:
        try:
            words = read(path)
        except (OSError, UnicodeDecodeError, FirstWordsError) as e:
            if _SAID.get(str(path)) != str(e):
                _SAID[str(path)] = str(e)
                print(f"first words: {path} is not used: {e}", file=sys.stderr, flush=True)
            continue
        page = {k: words[k] for k in PAGE_MESSAGES}
        # no "<" in the JSON, so nothing in it can close the element or open a comment
        data = json.dumps(page, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
        return b'<script type="application/json" id="ksFirstWords">%s</script>\n' % data.encode()
    return b""
