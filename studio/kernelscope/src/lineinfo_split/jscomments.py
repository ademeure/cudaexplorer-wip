"""The page's own scripts with each line that holds only a // comment emptied, as the shell's packs send them.

About a fifth of the page's own script bytes are such lines (1.75 of 8.47 MB on 2026-12-07), which a browser downloads
and scans but never runs. Emptying them sent a guest's first visit 0.5 MB less, 14 % of it, on top of zstd (lane
PAGE-LOAD-GB, kit/pl_lexblank.mjs). A line is emptied, not removed, so every line keeps its number: a stack trace, the
browser's tools and the per-function profile read the same.

A // inside a string, a template literal or a regular expression is text, not a comment, so the scan knows those
(monaco_loader.js has a line that starts with // inside a template literal). It is fast because the regular
expression engine skips ordinary code, and Python only looks at strings, comments, template literals and slashes.
These stay as they are:
- every comment line in a run of adjacent ones that names a licence or a copyright (LICENCE), so a notice stays whole;
- a pragma line, //# or //@ (sourceURL, sourceMappingURL);
- block comments;
- a whole script that ends a line in any way but \n (a \r, U+2028 or U+2029, OTHER_LINE_ENDS), since the scan splits
  lines only at \n and would empty the code after such a line end along with the comment before it.

Whether a / starts a regular expression or is a division depends on the token before it, which the scan reads from
the character before the /, past blanks and comments (_regex_may_start). A ++ or -- is postfix when an operand ends
just before it on the same line (`x++ / 2`), and prefix otherwise (a line that starts `++/re/.lastIndex`). After a
closing ), the scan finds its ( and reads a regular expression only after if (...), while (...), for (...) or
with (...). After a closing } (a block's or an object literal's), and after of, yield or await, which can be names,
it cannot tell, and a wrong guess could make a template literal's text look like code. A regular expression ends on
its own line, so the two readings reach the line's end alike unless the rest of the line holds what can run past it.
When it does, the scan empties nothing in that script (_guess_matters). The V8 check described next would catch a line
of the page's scripts emptied by a wrong guess.

Only the shell's own files go in a pack (serve/shellpack.py), so vendored files (Monaco's) are never emptied. The
visitor preview's builder checks a pack with this same function (studio/cloud/preview_build.py pack_of_page_files),
and tests/test_jscomments.py checks against V8 that each line it empties in the web UI's scripts is code: with "@" in
its place, the file no longer compiles.
"""
from __future__ import annotations

import re

#: Raise it whenever what empty_line_comments makes of some text changes: it is in the packs' form (shellpack.FORM),
#: so a browser that holds a pack made the old way under the same files' token asks for the new one.
VERSION = 3
#: a comment line naming one of these keeps its whole run of adjacent comment lines
LICENCE = re.compile(r"copyright|licen[cs]e|spdx|@preserve", re.I)
#: a word after which a / starts a regular expression, not a division
_KEYWORDS = frozenset(("return", "typeof", "case", "do", "else", "in", "instanceof", "new", "delete", "void", "throw"))
#: a word after which a / starts a regular expression as a keyword, or is a division as a name
_KEYWORDS_OR_NAMES = frozenset(("yield", "await", "of"))
#: a word whose (...) a statement follows, so a / after its ) starts a regular expression
_CONDITIONS = frozenset(("if", "while", "for", "with"))
#: line ends that JavaScript knows besides \n; a script holding one is sent as it is
OTHER_LINE_ENDS = ("\r", chr(0x2028), chr(0x2029))
# in code, what changes the scan: a line or block comment, a string, a template literal's start, a slash; inside a
# template literal's ${ }, its braces too
_CODE = re.compile(r"""//[^\n]*|/\*.*?(?:\*/|\Z)|'(?:[^'\\\n]|\\.)*'?|"(?:[^"\\\n]|\\.)*"?|`|/""", re.S)
_CODE_IN_TEMPLATE = re.compile(_CODE.pattern + r"|[{}]", re.S)
# a template literal's text, to its end (`) or to an expression's start (${); a lone \ at the text's end too
_TEMPLATE = re.compile(r"(?:[^`\\$]|\\.?|\$(?!\{))*(?:`|\$\{|\Z)", re.S)
_REGEX = re.compile(r"/(?:[^/\\\[\n]|\\.|\[(?:[^\]\\\n]|\\.)*\])+/[A-Za-z]*")
_BLANK = " \t\r\f\v\u00a0\ufeff"


def _word_char(c: str) -> bool:
    return c.isalnum() or c in "_$" or ord(c) > 127


def _back(text: str, i: int, tokens: dict, newlines: bool = True) -> int:
    """The offset of the last character at or before ``i`` that is neither a blank nor in a comment the scan has met
    (in ``tokens``), or -1. With ``newlines`` false, a newline met first, or a comment that holds one, gives -1 too."""
    while i >= 0:
        if i + 1 in tokens and text.startswith(("//", "/*"), tokens[i + 1]):
            if not newlines and "\n" in text[tokens[i + 1]:i + 1]:
                return -1
            i = tokens[i + 1] - 1
        elif text[i] == "\n" and not newlines:
            return -1
        elif text[i] in _BLANK or text[i] == "\n":
            i -= 1
        else:
            break
    return i


def _word_at(text: str, i: int) -> "tuple[str, bool]":
    """The name, number or keyword that ends at ``i``, and whether a . comes before it (a property's name)."""
    j = i
    while j >= 0 and _word_char(text[j]):
        j -= 1
    return text[j + 1:i + 1], j >= 0 and text[j] == "."


def _ends_operand(text: str, i: int) -> bool:
    """Whether the token that ends at ``i`` ends an operand: a name or a number (not a keyword such as return), a
    string, a template literal, or a closing ) or ]."""
    if text[i] in ")]'\"`":
        return True
    if not _word_char(text[i]):
        return False
    word, member = _word_at(text, i)
    return member or word not in _KEYWORDS


def _opens(text: str, i: int, tokens: dict) -> int:
    """The offset of the ( that the ) at ``i`` closes, or -1, walking back past the tokens the scan has skipped whole
    (``tokens``), whose parentheses are text."""
    depth = 0
    while i >= 0:
        if i + 1 in tokens:
            i = tokens[i + 1] - 1
            continue
        if text[i] == ")":
            depth += 1
        elif text[i] == "(":
            depth -= 1
            if not depth:
                return i
        i -= 1
    return -1


def _regex_may_start(text: str, at: int, tokens: dict) -> "bool | None":
    """Whether the / at ``at`` starts a regular expression: True after an operator, a bracket that opens, a
    statement's end, a keyword such as return, a prefix ++ or --, or the ) of if (...) and its kind; False after an
    operand (_ends_operand), a postfix ++ or -- or another ); None where the token before cannot tell: a closing },
    a word of _KEYWORDS_OR_NAMES, or a ) whose ( the scan does not find. The token before is looked for past blanks
    and past the comments the scan has met (``tokens``, each token it skipped whole: its end offset to its start)."""
    i = _back(text, at - 1, tokens)
    if i < 0:
        return True
    c = text[i]
    if c == ")":
        opening = _opens(text, i, tokens)
        if opening < 0:
            return None
        before = _back(text, opening - 1, tokens)
        if before < 0 or not _word_char(text[before]):
            return False
        word, member = _word_at(text, before)
        return not member and word in _CONDITIONS
    if c == "}":
        return None
    if c in "+-" and i > 0 and text[i - 1] == c:
        first = i
        while first > 0 and text[first - 1] == c:
            first -= 1
        if (i + 1 - first) % 2:                       # a + or - of its own comes last, as in a+++/re/
            return True
        before = _back(text, first - 1, tokens, newlines=False)
        return not (before >= 0 and _ends_operand(text, before))
    if _word_char(c):
        word, member = _word_at(text, i)
        if not member and word in _KEYWORDS_OR_NAMES:
            return None
    return not _ends_operand(text, i)


def _guess_matters(text: str, at: int, in_expression: bool) -> bool:
    """Whether reading the / at ``at`` as a division or as a regular expression's start can change which lines hold
    only a comment. A regular expression ends on its own line, so both readings reach the line's end in code unless
    the rest of the line holds what can run past it: a quote (a string a backslash continues), a backtick, a /*, or,
    inside a template literal's ${ }, a brace, which decides where the expression ends. A // there is left out: it
    changes at most which comment a later line's slash looks back past."""
    end = text.find("\n", at)
    rest = text[at + 1:end if end >= 0 else len(text)]
    return any(c in rest for c in "'\"`") or "/*" in rest or (in_expression and any(c in rest for c in "{}"))


def comment_lines(text: str) -> "list[tuple[int, int, int]]":
    """(line start, the comment's start, line end) of each line of ``text`` that holds only a // comment, its end
    being the offset of its newline (or of the text's end); none at all when a slash's reading decides which lines
    those are and the scan cannot tell it (_guess_matters)."""
    found, pos, n = [], 0, len(text)
    depths: list = []                # for each open ${ of a template literal, the braces open inside it
    tokens: dict = {}                # each token skipped whole (a comment, a string, a regular expression, a template
                                     # literal's text from its ` or } to its end or ${): its end offset to its start

    def template(at: int) -> int:    # from inside a template literal's text: past its end, or into a ${
        m = _TEMPLATE.match(text, at)
        if m.group().endswith("${"):
            depths.append(0)
        return m.end()

    while pos < n:
        m = (_CODE_IN_TEMPLATE if depths else _CODE).search(text, pos)
        if m is None:
            break
        tok, start, pos = m.group(), m.start(), m.end()
        if tok == "`":
            pos = template(pos)
        elif tok == "{":
            depths[-1] += 1
            continue
        elif tok == "}":
            if depths[-1]:
                depths[-1] -= 1
                continue
            depths.pop()
            pos = template(pos)
        elif tok == "/":
            regex = _regex_may_start(text, start, tokens)
            r = None if regex is False else _REGEX.match(text, start)
            if r is None:
                continue
            if regex is None and _guess_matters(text, start, bool(depths)):
                return []
            pos = r.end()
        elif tok.startswith("//"):
            line = text.rfind("\n", 0, start) + 1
            if not text[line:start].strip(_BLANK):
                found.append((line, start, pos))
        tokens[pos] = start
    return found


def empty_line_comments(text: str) -> str:
    """``text`` with each line that holds only a // comment emptied, its newline kept, but for a licence's run of
    lines and a pragma (the module's docstring). A text that ends a line in any other way comes back as it is, and so
    does one whose slash the scan cannot read for sure (comment_lines)."""
    if any(end in text for end in OTHER_LINE_ENDS):
        return text
    lines = comment_lines(text)
    kept, run = set(), []

    def close():
        if any(LICENCE.search(text, s, e) for s, _c, e in run):
            kept.update(run)

    for ln in lines:
        if run and ln[0] != run[-1][2] + 1:
            close()
            run = []
        run.append(ln)
    close()
    out, at = [], 0
    for ln in lines:
        s, c, e = ln
        if ln in kept or text.startswith(("//#", "//@"), c):
            continue
        out.append(text[at:s])
        at = e
    out.append(text[at:])
    return "".join(out)
