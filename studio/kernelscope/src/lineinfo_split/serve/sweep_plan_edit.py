"""The Sweep tab's axis editor (docs/PLAN_SWEEPS.md, "Editing a sweep from the page"): ``sweep_plan_edit``
shows, and with ``save`` writes, an edit of one kernel's ``[sweep]`` table (its named ``points``, its
generated axes ``product`` and its ``max_points``) in the plan text that defines it, which stays the one
truth: nothing else is stored.

Where the edit goes (:func:`_target`):

- the plan file ``<workdir>/<name>/plans/<stem>.toml`` when it sets a [sweep] key, when it is a named plan,
  or when neither it nor the kernel's ``#plan`` block sets one. It is saved through the plan save
  (plan_files.install_and_evaluate under the plan's evaluation lock), and a plan that does not evaluate is
  refused unsaved;
- the kernel's own ``#plan`` block in its one ``<name>.cu`` when the block sets a [sweep] key and the plan file
  sets none (or the block is the kernel's whole plan). The edit stays inside the block's lines, and the save is
  one rebuild through recompile, with the source text and the kernel version the form read.

A Python plan, a project's plan, a twin, a multi-file (tree) source and a block in an included file are refused
by name, and so is a saved ``.cu`` that is not the text its last build recorded (``unbuilt_source``), because
the serve reads a block from the last build, never from the live file.

The text editor (:func:`edit_sweep`) is a line editor for the [sweep] table alone. It replaces only the lines
of the keys it changes (a value over several lines is replaced whole, and an inline comment after it is kept;
a value with comments inside it is refused, never dropped), changes only the touched axes of ``product``, adds
a missing key at the end of the table and a missing table at the end of the text, removes a key set to null,
and never renders the plan again. The edited text is parsed back (:func:`_read_back`) and must give the
asked sweep with every other key as it was, else ``sweep_edit_mismatch`` and nothing is written.

A save works the edit out again from the text on disk and refuses ``plan_changed`` when that text's sha256 is
not the preview's ``base_sha256``. There is no force key. A save's refusal before anything could be written says
so, and an in-file save that fails after its text went to the build says what the source on disk holds
(:func:`_disk_state`), and nothing else does.
"""
from __future__ import annotations

import difflib
import errno
import hashlib
import json
import math
import os
import re
from contextlib import contextmanager
from dataclasses import dataclass
from typing import List, Optional, Tuple

from .. import plan_eval
from ..inline_sass.rewrite import KSCOPE_TOKENS
from ..plan_infile import InfilePlanError, new_layer, scan_file, scan_plan_blocks
from ..plan_task import SWEEP_BASE_SHAPE, SWEEP_KEYS, SWEEP_MAX_POINTS, expand_sweep, plan_shape_names
from .plan_infile_layer import kernel_base_names
from .plan_names import MAIN_PLAN, MAX_SOURCE_BYTES, is_own_ref, named_plan_missing, plan_owner, shape_not_found
from .plan_render import _toml_key, toml_value
from ..nofollow import RefusedFile, SymlinkRefused, read_regular
from .validate import (_MAX_BODY, _OpConfig, _atomic_output, _req_name, bool_arg, checked, raise_refusal, refuse,
                       returns_refusals, unknown_keys, Refusal)

Reply = Tuple[int, dict]

SWEEP_PLAN_EDIT_KEYS = frozenset({"name", "function", "plan", "sweep", "base_sha256", "version_id", "save",
                                  "inline_artifact"})
# the [sweep] keys the form edits; draw is shown and kept as text
EDITABLE = ("points", "product", "max_points")
DIFF_CONTEXT = 2
STRING_VALUE_MAX = 256

PLAN_CHANGED = "plan_changed"
UNBUILT_SOURCE = "unbuilt_source"
SWEEP_EDIT_MISMATCH = "sweep_edit_mismatch"
# the seam recompile_prepare.prepare_build refuses with when the saved .cu moved before the build wrote it
SAVED_SOURCE_MOVED = "saved_source_moved"

PLAN_CHANGED_WORDS = ("The plan changed since this form read it, so nothing was written. Show the change again to "
                      "see the new text.")
SOURCE_MOVED_WORDS = ("The kernel's source changed while this save waited for its build, so the edit was not built. "
                      "Show the change again to see the new text.")
NOTHING_WRITTEN = "Nothing was written."
UNBUILT_WORDS = ("The kernel's saved source is not the text its last build used, so this form cannot edit it "
                 "safely. Build or discard those changes, then open this form again.")
MISMATCH_WORDS = ("The edited plan did not read back as the sweep you asked for, so nothing was written. Edit the "
                  "sweep in the plan text itself.")
COMMENTS_INSIDE_WORDS = ("{what} has comments inside it, which this form would drop, so nothing was written. Change "
                         "it in the plan text itself, or remove those comments first.")
EMPTIED_WORDS = ("This edit would leave the kernel's #plan block with no setting, and an empty block is no plan: "
                 "it would also stop the blocks below it from taking settings from the ones above. Delete the "
                 "block in the source editor instead.")


def _no(http: int, code: str, words: str, **extra) -> Refusal:
    return Refusal(refuse(http, "plan", code, words, **extra))


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# ---------------------------------------------------------------------------------------------
# The request's sweep values


def _asked(sweep) -> dict:
    """``{key: value, or None to remove it}`` of the request's ``sweep``, each value checked as the form may
    send it. ``product`` is a patch of its axes, ``{axis: [values], or None to remove it}``, and an empty patch
    changes nothing. The sweep's own rules (dims, the point ceiling, a point named twice) are the plan's,
    checked on the edited plan (:func:`_check_sweep`)."""
    if sweep is None:
        return {}
    if not isinstance(sweep, dict):
        raise _bad("'sweep' must be an object of the sweep values to change: points, product, max_points")
    if "draw" in sweep:
        raise _bad("The random draw of the sweep is shown here but not edited by this form: change it in the "
                   "plan's text.")
    other = sorted(k for k in sweep if k not in EDITABLE)
    if other:
        raise _bad(f"'sweep' takes points, product and max_points, not {', '.join(map(str, other))}")
    out = {}
    for key, value in sweep.items():
        out[key] = None if value is None else _CHECKS[key](value)
    if out.get("product") == {}:
        del out["product"]                       # no axis named: nothing changes
    return out


def _bad(words: str) -> Refusal:
    return _no(400, "sweep_edit_bad_value", words)


def _points(value) -> list:
    if not isinstance(value, list) or any(not isinstance(p, str) or not p for p in value):
        raise _bad("The points must be a list of the plan's shape names.")
    return list(value)


def _scalar(value) -> bool:
    if isinstance(value, float):
        return math.isfinite(value)
    if isinstance(value, int):
        return isinstance(value, bool) or abs(value) < 1 << 63
    return isinstance(value, str) and len(value) <= STRING_VALUE_MAX


def _product(value) -> dict:
    if not isinstance(value, dict):
        raise _bad("The generated axes must be sent as an object of the axes to change, {axis: [values]}, with "
                   "null for an axis to remove.")
    for axis, values in value.items():
        if not isinstance(axis, str) or not axis.strip():
            raise _bad("Every axis needs a name.")
        if values is None:
            continue
        if not isinstance(values, list) or not values or len(values) > SWEEP_MAX_POINTS:
            raise _bad(f"The axis {axis} needs a list of 1 to {SWEEP_MAX_POINTS} values, or null to remove it.")
        if not all(_scalar(v) for v in values):
            raise _bad(f"The values of the axis {axis} must be numbers, true or false, or short text.")
    return {axis: None if values is None else list(values) for axis, values in value.items()}


def _max_points(value) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= SWEEP_MAX_POINTS:
        raise _bad(f"The most points must be a whole number from 1 to {SWEEP_MAX_POINTS}.")
    return value


_CHECKS = {"points": _points, "product": _product, "max_points": _max_points}


# ---------------------------------------------------------------------------------------------
# The line editor


class _Unreadable(ValueError):
    """The text's TOML statements cannot be told apart, at this 1-based line."""


class _Layout(ValueError):
    """The [sweep] table is written in a way a line edit cannot change safely; the words say how."""


class _CommentsInside(ValueError):
    """A value the edit would replace or remove has comments inside it, which the edit would drop: the setting's
    words, such as "points" or "the product's axis n"."""


def _lines(text: str) -> List[str]:
    """``text`` as lines that keep their endings, split at ``\\n`` alone, so ``"".join`` gives it back."""
    parts = text.split("\n")
    return [p + "\n" for p in parts[:-1]] + ([parts[-1]] if parts[-1] else [])


def _spans(lines: List[str]) -> List[Tuple[int, int, Optional[int], bool]]:
    """``[(first, end, comment, inner)]``: the line range (``end`` exclusive) of each TOML statement, a table
    header, a ``key = value`` that may run over several lines, or a blank or comment line, where an inline
    comment after its value starts in its last line (outside every string and bracket), or None, and whether a
    comment sits inside its value (inside a bracket)."""
    out: list = []
    first, depth, quote, inner = 0, 0, None, False
    for n, line in enumerate(lines):
        i, comment = 0, None
        while i < len(line):
            c = line[i]
            if quote is not None:
                if c == "\\" and quote[0] == '"':
                    i += 2                       # an escape: a literal string has none
                elif line.startswith(quote, i):
                    i += len(quote)
                    run = 0                      # a multi-line string may end in up to two more quotes
                    while len(quote) == 3 and i < len(line) and line[i] == quote[0] and run < 2:
                        i, run = i + 1, run + 1
                    quote = None
                else:
                    i += 1
                continue
            if c == "#":
                comment = i if depth == 0 else None
                inner = inner or depth > 0
                break
            if c in "\"'":
                quote = c * 3 if line.startswith(c * 3, i) else c
                i += len(quote)
                continue
            depth += (c in "[{") - (c in "]}")
            if depth < 0:
                raise _Unreadable(n + 1)
            i += 1
        if quote is not None and len(quote) == 1:
            raise _Unreadable(n + 1)             # a one-line string never closed
        if depth == 0 and quote is None:
            out.append((first, n + 1, comment, inner))
            first, inner = n + 1, False
    if depth or quote is not None:
        raise _Unreadable(len(lines))
    return out


_ONE_KEY = r"""(?:[A-Za-z0-9_-]+|"(?:[^"\\\n]|\\.)*"|'[^'\n]*')"""
_KEY_RE = re.compile(rf"[ \t]*{_ONE_KEY}(?:[ \t]*\.[ \t]*{_ONE_KEY})*[ \t]*=")


@dataclass
class _Statement:
    first: int                  # its first line, 0-based
    end: int                    # one past its last line
    comment: Optional[int]      # where an inline comment starts in its last line, or None
    kind: str = "blank"         # "blank" (blank and comment lines), "table" or "key"
    path: tuple = ()            # a table's own path, or a key's path inside its table (root and [sweep] only)
    table: tuple = ()           # the table a key sits in
    array: bool = False         # an array of tables, [[...]]
    key_text: str = ""          # a key as written, before its "="
    inner: bool = False         # a comment sits inside its value


def _path_of(doc) -> tuple:
    """The key path one parsed statement sets: ``("a", "b")`` for ``[a.b]``, ``a.b = 0`` or ``[[a.b]]``."""
    path = []
    while isinstance(doc, dict) and len(doc) == 1:
        key = next(iter(doc))
        path.append(key)
        doc = doc[key]
        if isinstance(doc, list) and doc and isinstance(doc[-1], dict):
            doc = doc[-1]
    return tuple(path)


def _scan(lines: List[str]) -> List[_Statement]:
    import tomllib
    out, table = [], ()
    try:
        for first, end, comment, inner in _spans(lines):
            head = lines[first].lstrip(" \t")
            st = _Statement(first, end, comment, inner=inner)
            if not head.strip() or head.startswith("#"):
                pass
            elif head.startswith("["):
                st.kind, st.array = "table", head.startswith("[[")
                st.path = table = _path_of(tomllib.loads("".join(lines[first:end])))
            else:
                st.kind, st.table = "key", table
                if table in ((), ("sweep",)):
                    m = _KEY_RE.match(lines[first])
                    if m is None:
                        raise _Unreadable(first + 1)
                    st.key_text = m.group(0)[:-1].strip()
                    st.path = _path_of(tomllib.loads(st.key_text + " = 0"))
            out.append(st)
    except tomllib.TOMLDecodeError as e:
        raise _Unreadable(0) from e
    return out


def _key_line(lines: List[str], st: _Statement, value) -> str:
    """The one line that replaces ``st``'s lines: its indent and key as written, the new value, and the inline
    comment after its old value, if any."""
    first, last = lines[st.first], lines[st.end - 1]
    ending = last[len(last.rstrip("\r\n")):]
    line = re.match(r"[ \t]*", first).group(0) + f"{st.key_text} = {toml_value(value)}"
    if st.comment is not None:
        gap = re.search(r"[ \t]*$", last[:st.comment]).group(0) or " "
        line += gap + last[st.comment:].rstrip("\r\n")
    return line + ending


@dataclass
class _Entry:
    lo: int                     # where its text starts, its key first
    hi: int                     # one past its value's end
    val_lo: int                 # where its value starts
    axis: str
    comments: bool              # a comment sits inside its value


_SPACE = " \t\r\n"


def _inline_entries(text: str, brace: int) -> Tuple[List[_Entry], int]:
    """The entries of the inline table whose "{" is ``text[brace]`` -> ``(entries, close)``, ``close`` the index of
    its "}". The same lexer rules as :func:`_spans`: strings, brackets, and comments inside an array."""
    import tomllib
    entries, depth, quote, seg, comments, i = [], 0, None, brace + 1, False, brace + 1

    def done(lo: int, hi: int) -> None:
        while lo < hi and text[lo] in _SPACE:
            lo += 1
        while hi > lo and text[hi - 1] in _SPACE:
            hi -= 1
        if lo == hi:
            return
        m = _KEY_RE.match(text, lo)
        if m is None:
            raise _Unreadable(text.count("\n", 0, lo) + 1)
        path = _path_of(tomllib.loads(text[lo:m.end() - 1].strip() + " = 0"))
        if len(path) != 1:
            raise _Layout("This plan writes an axis of the sweep's product as a dotted key, so this form cannot "
                          "change the axes one by one. Write each axis as axis = [values], or change the product "
                          "in the plan's text.")
        val_lo = m.end()
        while val_lo < hi and text[val_lo] in " \t":
            val_lo += 1
        entries.append(_Entry(lo, hi, val_lo, path[0], comments))

    while i < len(text):
        c = text[i]
        if quote is not None:
            if c == "\\" and quote[0] == '"':
                i += 2
            elif text.startswith(quote, i):
                i += len(quote)
                run = 0
                while len(quote) == 3 and i < len(text) and text[i] == quote[0] and run < 2:
                    i, run = i + 1, run + 1
                quote = None
            else:
                i += 1
            continue
        if c == "#":
            comments = True
            i = text.find("\n", i)
            i = len(text) if i < 0 else i
            continue
        if c in "\"'":
            quote = c * 3 if text.startswith(c * 3, i) else c
            i += len(quote)
            continue
        if depth == 0 and c in ",}":
            done(seg, i)
            seg, comments = i + 1, False
            if c == "}":
                return entries, i
        else:
            depth += (c in "[{") - (c in "]}")
        i += 1
    raise _Unreadable(text.count("\n") + 1)


def _patched(product: dict, patch: dict) -> dict:
    """``product`` (``{axis: values}``) with ``patch`` (``{axis: values, or None to remove it}``) made in it."""
    out = dict(product)
    for axis, values in patch.items():
        if values is None:
            out.pop(axis, None)
        else:
            out[axis] = values
    return out


def _patch_product(lines: List[str], st: _Statement, patch: dict) -> Optional[str]:
    """The text that replaces ``st``, a ``product = { axis = [values], ... }`` statement, with ``patch`` made in
    it: an axis the patch leaves out, or sends with its values as they are, keeps its text byte for byte, a
    changed one gets the new values, one sent as null goes with the comma after it (or before it, for the last
    one), and a new one goes after the last. None when no axis is left, so the key goes too. Raises
    :class:`_CommentsInside` for a changed or removed axis with comments inside it."""
    import tomllib
    text = "".join(lines[st.first:st.end])
    brace = _KEY_RE.match(text).end()
    while brace < len(text) and text[brace] in " \t":
        brace += 1
    if not text.startswith("{", brace):
        raise _Layout("This plan writes the sweep's product as something other than one { axis = [values] } "
                      "table, so this form cannot change its axes one by one. Change it in the plan's text.")
    entries, close = _inline_entries(text, brace)
    named = {e.axis: e for e in entries}
    values_of = {e.axis: tomllib.loads("v = " + text[e.val_lo:e.hi])["v"] for e in entries}
    patch = {a: v for a, v in patch.items()
             if not (a in named and v is not None and _canon(v) == _canon(values_of[a]))
             and not (a not in named and v is None)}
    for axis in patch:
        if axis in named and named[axis].comments:
            raise _CommentsInside(f"the product's axis {axis}")
    if not patch:
        return text
    kept = [e for e in entries if not (e.axis in patch and patch[e.axis] is None)]
    added = [f"{_toml_key(a)} = {toml_value(v)}" for a, v in patch.items() if a not in named]
    if not kept and not added:
        return None
    # what follows each entry in the text: the comma and spaces before the next one, or the spaces before "}"
    after = {id(e): text[e.hi:(entries[k + 1].lo if k + 1 < len(entries) else close)] for k, e in enumerate(entries)}
    sep = next((after[id(e)] for e in entries[:-1]), ", ")
    parts = [(text[e.lo:e.val_lo] + toml_value(patch[e.axis]) if e.axis in patch else text[e.lo:e.hi]) for e in kept]
    parts += added
    tails = [after[id(e)] for e in kept[:-1]] + ([sep] * len(added) if kept else [sep] * (len(added) - 1))
    tail = after[id(entries[-1])] if entries else " "
    lead = text[brace + 1:entries[0].lo] if entries else " "
    body = "".join(p + t for p, t in zip(parts, tails + [tail]))
    return text[:brace + 1] + lead + body + text[close:]


def _value_of(lines: List[str], st: _Statement):
    import tomllib
    return tomllib.loads("".join(lines[st.first:st.end]))[st.path[0]]


def edit_sweep(text: str, edits: dict, eol: str = "\n", product_base: Optional[dict] = None) -> str:
    """``text`` (a TOML plan, or a block's TOML) with ``edits`` made in its [sweep] table, every other line as it
    was. ``edits`` is ``{key: value, or None to remove it}`` for keys of EDITABLE, where ``product``'s value is a
    patch of its axes (:func:`_patch_product`), made on ``product_base`` when the table has no product of its
    own. A value sent as it is written changes nothing. New lines end in ``eol``. A [sweep] table that ends up
    with no key and no sub-table loses its header too, so the plan reads as one without a sweep; a comment after
    the header stays, on a line of its own. Raises :class:`_Unreadable`, :class:`_Layout` or
    :class:`_CommentsInside`, which refuses replacing or removing a value with comments inside it."""
    lines = _lines(text)
    stmts = _scan(lines)
    tables = [s for s in stmts if s.kind == "table"]
    if any(s.path == ("sweep",) and s.array for s in tables) or any(
            s.kind == "key" and s.table == () and s.path[:1] == ("sweep",) for s in stmts):
        raise _Layout("This plan writes its sweep as a value at the top of the plan rather than as a [sweep] "
                      "table, so this form cannot change it line by line. Write it as a [sweep] table, or change "
                      "it in the plan's text.")
    head = next((i for i, s in enumerate(stmts) if s.kind == "table" and s.path == ("sweep",)), None)
    subtables = {s.path[1] for s in tables if len(s.path) > 1 and s.path[0] == "sweep"}
    region = []
    if head is not None:
        for s in stmts[head + 1:]:
            if s.kind == "table":
                break
            region.append(s)
    keys = [s for s in region if s.kind == "key"]
    own = {s.path[0]: s for s in keys if len(s.path) == 1}
    for k in edits:
        if k in subtables or any(s.path[:1] == (k,) and len(s.path) > 1 for s in keys):
            raise _Layout(f"This plan writes the sweep's {k} as a table of its own or as dotted keys, so this form "
                          f"cannot change it line by line. Write it as one line, {k} = ..., in the [sweep] table, "
                          "or change it in the plan's text.")
    swap, added = {}, []
    for k in EDITABLE:
        if k not in edits:
            continue
        value, st = edits[k], own.get(k)
        if k == "product" and value is not None:
            if st is not None:
                new = _patch_product(lines, st, value)
                if new != "".join(lines[st.first:st.end]):
                    swap[id(st)] = [] if new is None else [new]
            elif _patched(product_base or {}, value):
                added.append(f"{_toml_key(k)} = {toml_value(_patched(product_base or {}, value))}{eol}")
            continue
        if st is not None:
            if value is not None and _canon(value) == _canon(_value_of(lines, st)):
                continue                         # the value as it is written: its text stays
            if st.inner:
                raise _CommentsInside(k)
            swap[id(st)] = [] if value is None else [_key_line(lines, st, value)]
        elif value is not None:
            added.append(f"{_toml_key(k)} = {toml_value(value)}{eol}")
    if not swap and not added:
        return text
    if head is None:
        out = list(lines)
        if out and not out[-1].endswith("\n"):
            out[-1] += eol
        if out and out[-1].strip():
            out.append(eol)                      # a blank line before the new table
        return "".join(out + ["[sweep]" + eol] + added)
    left = [s for s in keys if swap.get(id(s)) != []]
    drop_head = not left and not added and not subtables
    after = keys[-1] if keys else stmts[head]     # the new keys go after the table's last key
    indent = re.match(r"[ \t]*", lines[keys[-1].first]).group(0) if keys else ""
    out = []
    for s in stmts:
        if id(s) in swap:
            out += swap[id(s)]
        elif not (drop_head and s is stmts[head]):
            out += lines[s.first:s.end]
        elif s.comment is not None:
            line = lines[s.first]                 # the header goes, its comment stays on its own line
            out.append(line[:len(line) - len(line.lstrip(" \t"))] + line[s.comment:])
        if s is after and added:
            if out and not out[-1].endswith("\n"):
                out[-1] += eol
            out += [indent + a for a in added]
    return "".join(out)


def _eol(text: str) -> str:
    """The text's own line ending: CRLF when its first line ends so, else LF."""
    n = text.find("\n")
    return "\r\n" if n > 0 and text[n - 1] == "\r" else "\n"


# ---------------------------------------------------------------------------------------------
# The target: which text the edit goes in


def _read_file(path: str) -> bytes:
    """The bytes of the regular file at ``path``, never through a symlink (refused in the open itself) and never a
    FIFO or a file over ``_MAX_BODY``, the most a request may carry (nofollow.read_regular)."""
    return read_regular(path, max_bytes=_MAX_BODY)


def _unread_words(e: OSError, what: str) -> str:
    """Why ``_read_file`` refused ``what`` (its error ``e``), in words."""
    if isinstance(e, SymlinkRefused):
        return f"{what} is a link to another file"
    if isinstance(e, RefusedFile) and e.errno == errno.EFBIG:
        return f"{what} is over {_MAX_BODY} bytes"
    if isinstance(e, RefusedFile):
        return f"{what} is not a regular file"
    if isinstance(e, FileNotFoundError):
        return f"{what} is gone"
    return f"{what} cannot be read ({e.strerror or e})"


def _read_bytes(path: str, what: str) -> bytes:
    try:
        return _read_file(path)
    except OSError as e:
        raise _no(409, "sweep_edit_unreadable", f"{_unread_words(e, what)}, so this form does not edit it. Change "
                                                "the sweep in its text, or check the file and open this form "
                                                "again.") from e


def _decode(data: bytes, what: str) -> str:
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError as e:
        raise _no(409, "sweep_edit_unreadable", f"{what} is not UTF-8 text, so this form cannot edit it. Change "
                                                "the sweep in its text.") from e


def _state_of(text: str, what: str) -> dict:
    try:
        return plan_eval.load_toml_state(text)
    except plan_eval.PlanError as e:
        raise _no(409, "sweep_edit_unreadable", f"{what} does not parse ({e}), so this form cannot edit it. "
                                                "Fix it in the Plan tab first.") from e


def _block_state(layer: dict) -> dict:
    try:
        return plan_eval.block_state(layer)
    except plan_eval.PlanError as e:
        raise _no(409, "sweep_edit_unreadable", f"The kernel's #plan block does not parse ({e}), so this form "
                                                "cannot edit it. Fix it in the source first.") from e


def _sweep_keys(state: dict) -> list:
    sweep = state.get("sweep")
    return [k for k in SWEEP_KEYS if isinstance(sweep, dict) and k in sweep]


def _target(cfg: _OpConfig, name: str, function: str, plan_value) -> dict:
    """The text the edit goes in, read whole -> ``{where, name, function, path, data, text, own, explicit,
    layer, ...}``. ``own`` is the target's own plan state (the file's, or the block's), ``explicit`` the plan
    file's state (``{}`` with no file) and ``layer`` the kernel's in-file layer, or None."""
    t = _resolve(cfg, name, function, plan_value)
    if t["where"] == "infile":
        t.update(_source_block(cfg, name, t["layer"]))
    return t


def _resolve(cfg: _OpConfig, name: str, function: str, plan_value) -> dict:
    """:func:`_target` up to where the edit goes: for a block, without reading the kernel's source."""
    from . import plan_lookup
    from .run import artifact_function_names, normalize_plan_ref
    ref = checked(*normalize_plan_ref(plan_value))
    if ref is False:
        raise _no(400, "bad_request", "plan: false names no plan, so there is no sweep to edit. Name the plan, or "
                                      "leave plan out for the kernel's main plan.")
    if not is_own_ref(ref):
        raise _no(409, "sweep_edit_project", "This form edits a kernel's own plan. A project's plan is changed "
                                             "in the project's plan, in its text.")
    if isinstance(ref, dict):
        ref = {k: v for k, v in ref.items() if k != "shape"} or True      # an edit is of the plan, not a shape
    owner = plan_owner(cfg, name)
    if owner != name:
        raise _no(409, "sweep_edit_twin", f"{name} is a reference twin and runs its kernel's plan, so its sweep is "
                                          f"edited on that kernel, {owner}.")
    loc = checked(*plan_lookup.locate(cfg, name, function, ref, artifact_function_names(cfg, name)))
    if loc is None:
        raise_refusal(named_plan_missing(ref, function))
        raise _no(409, "sweep_edit_no_plan", f"{function} has no launch plan yet, so it has no sweep to edit. Save "
                                             "a plan for it in the Plan tab first.")
    if "project" in loc["body"]:
        raise _no(409, "sweep_edit_project", "This kernel runs its project's plan, which this form does not edit. "
                                             "Change the sweep in the project's plan, in its text.")
    if loc["fmt"] == "python":
        raise _no(409, "sweep_edit_python", "This kernel's plan is a Python plan, and this form edits TOML plans "
                                            "only. Change the sweep in the plan's code.")
    named = loc["plan_name"] != MAIN_PLAN
    has_file = loc["src"] is not None
    if named and not has_file:
        raise_refusal(named_plan_missing(ref, function))
    # a named plan sits on the kernel's blocks too (plan_infile_layer.read_layer), but its sweep is its file's
    layer = loc["infile"]
    if not has_file and layer is None:
        raise _no(409, "sweep_edit_no_plan", f"{function} has no launch plan yet, so it has no sweep to edit. Save "
                                             "a plan for it in the Plan tab first.")
    t = {"name": name, "function": loc["body"]["function"], "loc": loc, "layer": layer, "explicit": {}}
    block_keys = _sweep_keys(_block_state(layer)) if layer is not None else []
    if has_file:
        data = _read_bytes(loc["path"], "The plan file")
        t.update(data=data, text=_decode(data, "The plan file"))
        t["explicit"] = _state_of(t["text"], "The plan file")
    if has_file and (named or _sweep_keys(t["explicit"]) or not block_keys):
        t.update(where="file", path=loc["path"], own=t["explicit"])
        if block_keys:
            t["block_sweep"] = _block_state(layer).get("sweep")
        return t
    t.update(where="infile", own=_block_state(layer))
    return t


def _source_block(cfg: _OpConfig, name: str, layer: dict) -> dict:
    """The kernel's saved ``.cu`` and its block, once it is the text the last build recorded -> ``{path, data,
    text, start, stop, version_id}``: ``text[start:stop]`` is the block's TOML."""
    from .. import versions
    from . import tree_record
    from .recompile import _project_artifact_refusal
    if _project_artifact_refusal(cfg, name) is not None:
        raise _no(409, "sweep_edit_project", "This kernel is the build of a project's target, and a save would "
                                             "rebuild it outside its project. Change the sweep in the project's "
                                             "files.")
    rec = tree_record.read(cfg.workdir, name)
    if rec is None or not isinstance(rec.get("files"), dict):
        raise _no(409, "sweep_edit_unverified", "This kernel's last build kept no record of its source, so this form "
                                                "cannot check the text it would edit. Build the kernel once, then "
                                                "open this form again.")
    if "source" not in rec:
        raise _no(409, "sweep_edit_tree", "This kernel is built from several files, and this form edits a block in "
                                          "a kernel's one source file only. Change the sweep in the block's text.")
    if layer["file"] != rec["source"]:
        raise _no(409, "sweep_edit_included", f"This kernel's sweep is set in a #plan block in {layer['file']}, a "
                                              "file its source includes, and this form edits only the kernel's own "
                                              f"source file. Change the sweep in {layer['file']}.")
    source = rec["source"]
    path = os.path.join(cfg.workdir, name, source)
    if source + ".orig" in rec["files"] or os.path.lexists(path + ".orig"):
        raise _no(409, "sweep_edit_rewritten", "This kernel's saved source is the inline-SASS rewrite of the text "
                                               "that was built, so this form cannot edit it safely. Change the sweep "
                                               "in the source editor.")
    data = _read_bytes(path, "The kernel's source")
    sha = _sha(data)
    if rec["files"].get(source) != sha:
        raise _no(409, UNBUILT_SOURCE, UNBUILT_WORDS)
    if not rec.get("posted_sha256"):
        raise _no(409, "sweep_edit_unverified", "This kernel's last build did not record the text it was given, so "
                                                "this form cannot check the text it would edit. Build the kernel "
                                                "once, then open this form again.")
    if rec["posted_sha256"] != sha:
        raise _no(409, "sweep_edit_rewritten", "This kernel's saved source is a rewrite of the text that was built "
                                               "(its loops were unrolled), so this form cannot edit it safely. Change "
                                               "the sweep in the source editor.")
    text = _decode(data, "The kernel's source")
    from .recompile_prepare import _saved_source_changed
    if _saved_source_changed(cfg, name, os.path.dirname(path), text, text) is not None:
        raise _no(409, UNBUILT_SOURCE, UNBUILT_WORDS)          # a tree saved since, or the .orig twin moved
    from .unroll_view import unroll_mode
    if unroll_mode(cfg, name) is not None:
        raise _no(409, "sweep_edit_rewritten", "This kernel's build settings force how its loops unroll, which "
                                               "rewrites the source a build compiles, so this form cannot save into "
                                               "it safely. Change the sweep in the source editor.")
    try:
        blocks = scan_plan_blocks(text)
    except InfilePlanError as e:
        raise _no(409, UNBUILT_SOURCE, UNBUILT_WORDS) from e
    block = next((b for b in blocks if b.open_line == layer["open_line"]), None)
    if block is None or (block.close_line, block.body_line, block.body) != (
            layer["close_line"], layer["body_line"], layer["text"]):
        raise _no(409, UNBUILT_SOURCE, UNBUILT_WORDS)         # the last build read another block there
    lines = _lines(text)
    start = sum(len(ln) for ln in lines[:block.body_line - 1])
    stop = start + len(block.body)
    if block.body_line > block.close_line or text[start:stop] != block.body:
        raise _no(409, "sweep_edit_layout", "This kernel's #plan block is written in a way this form cannot edit "
                                            "line by line. Change the sweep in the source editor.")
    vid = versions.alias_version_id(cfg.data_dir, name + ".json")
    if not vid:
        raise _no(409, "sweep_edit_unverified", "This kernel has no saved version to rebuild from. Build the "
                                                "kernel once, then open this form again.")
    return {"path": path, "data": data, "text": text, "start": start, "stop": stop, "version_id": vid,
            "blocks": blocks}


# ---------------------------------------------------------------------------------------------
# The edit, read back and checked


def _expected(state: dict, edits: dict, product_base: Optional[dict] = None) -> dict:
    """``state`` as the edit should leave it: the [sweep] keys changed, the product's axes patched (on
    ``product_base`` when ``state`` has no product), the rest as it was."""
    sweep = dict(state.get("sweep") or {})
    for k, v in edits.items():
        if k == "product" and v is not None:
            v = _patched(sweep["product"] if isinstance(sweep.get("product"), dict) else product_base or {}, v)
            v = v or None                         # no axis left: no product
        if v is None:
            sweep.pop(k, None)
        else:
            sweep[k] = v
    out = dict(state)
    if sweep:
        out["sweep"] = sweep
    else:
        out.pop("sweep", None)
    return out


def _canon(state) -> str:
    """One spelling of a plan state for an exact comparison: a nan equals a nan, 1 is not 1.0 nor true, and
    key order does not count."""
    return json.dumps(state, sort_keys=True, default=repr, allow_nan=True)


def _mismatch() -> Refusal:
    return _no(409, SWEEP_EDIT_MISMATCH, MISMATCH_WORDS)


def _product_base(t: dict) -> Optional[dict]:
    """The product a patch of the axes is made on when the target sets none: for a plan file that sets other
    sweep keys, the block's product, which the file's would replace whole."""
    block = t.get("block_sweep") or {}
    return block.get("product") if isinstance(block.get("product"), dict) else None


def _edited_text(text: str, edits: dict, product_base: Optional[dict], where: str) -> str:
    """:func:`edit_sweep`, its refusals by name."""
    try:
        return edit_sweep(text, edits, _eol(text), product_base)
    except _Unreadable as e:
        raise _no(409, "sweep_edit_unreadable", f"This form cannot tell the {where}'s lines apart, so it cannot edit "
                                                "them safely. Change the sweep in its text.") from e
    except _Layout as e:
        raise _no(409, "sweep_edit_layout", str(e)) from e
    except _CommentsInside as e:
        what = str(e)
        raise _no(409, "sweep_edit_comments_inside",
                  COMMENTS_INSIDE_WORDS.format(what=what[:1].upper() + what[1:])) from e


def _edit(t: dict, edits: dict) -> dict:
    """The edited text of the target and what it reads back as -> ``{text, own, layer}`` (``layer``: the edited
    block's, for a block). Every refusal leaves the text unwritten."""
    base = _product_base(t)
    if t["where"] == "file":
        old = t["text"]
        new = _edited_text(old, edits, base, "plan file")
        if new == old:
            return {"text": old, "own": t["own"], "layer": t["layer"]}
        _size(new)
        own = _read_back(lambda: plan_eval.load_toml_state(new), t["own"], edits, base)
        return {"text": new, "own": own, "layer": t["layer"]}
    old, start, stop = t["text"], t["start"], t["stop"]
    body = old[start:stop]
    tail = body[body.rfind("\n") + 1:]
    tail = tail if not tail.strip() else ""       # the spaces before a */ on its own line stay before it
    new_body = _edited_text(body[:len(body) - len(tail)], edits, base, "#plan block") + tail
    layer = t["layer"]
    if new_body == body:
        return {"text": old, "own": t["own"], "layer": layer, "by": 0}
    if "*/" in new_body:
        raise _bad("A value of the sweep holds */, which would end the #plan comment in the source. Choose a value "
                   "without it.")
    if any(tok in new_body for tok in KSCOPE_TOKENS):
        raise _bad("A value of the sweep holds a CUDA Explorer token such as __sass__ or __mark__, which would make "
                   "every build rewrite the kernel's source. Choose a value without it.")
    _size(new_body)
    by = new_body.count("\n") - body.count("\n")
    edited = new_layer(layer["file"], layer["open_line"], layer["close_line"] + by, layer["body_line"], new_body,
                       parent=layer.get("parent"))
    new = old[:start] + new_body + old[stop:]
    _same_blocks(t, new, edited, by)
    own = _read_back(lambda: plan_eval.block_state(edited), t["own"], edits, base)
    return {"text": new, "own": own, "layer": edited, "by": by}


def _size(text: str) -> None:
    if len(text.encode("utf-8")) > MAX_SOURCE_BYTES:
        raise _no(400, "sweep_edit_too_big", f"The edited plan would be over {MAX_SOURCE_BYTES} bytes, the most a "
                                             "plan may hold, so nothing was written. Name fewer points or axis "
                                             "values, or change the sweep in the plan's text.")


def _read_back(parse, before: dict, edits: dict, product_base: Optional[dict] = None) -> dict:
    """The edited text's state (``parse()``), when it is ``before`` with exactly the asked [sweep] values and
    every other key as it was; else the mismatch refusal."""
    try:
        after = parse()
    except plan_eval.PlanError as e:
        raise _mismatch() from e
    if _canon(after) != _canon(_expected(before, edits, product_base)):
        raise _mismatch()
    return after


def _same_blocks(t: dict, new: str, edited: dict, by: int) -> None:
    """The edited ``.cu`` scans as the saved one did: the same blocks with the same text, the edited one's text
    new, and every kernel under the same block, the lines past the block moved by ``by``. A block the edit leaves
    with no key is refused by name, because an empty block gives no plan and ends the stack below it."""
    moved = lambda line: line + by if line > t["layer"]["close_line"] else line     # noqa: E731
    try:
        blocks = scan_plan_blocks(new)
        kernels_new = scan_file(new).kernels
        kernels_old = scan_file(t["text"]).kernels
    except InfilePlanError as e:
        raise _mismatch() from e
    if any(b.empty for b in blocks if b.open_line == edited["open_line"]):
        raise _no(409, "sweep_edit_emptied", EMPTIED_WORDS)
    want = [(moved(b.open_line), b.body) if b.open_line != edited["open_line"] else (b.open_line, edited["text"])
            for b in t["blocks"]]
    if [(b.open_line, b.body) for b in blocks] != want:
        raise _mismatch()
    shape = lambda kernels, shift: {k: (shift(line), shift(b.open_line) if b else None)       # noqa: E731
                                    for k, (line, b) in kernels.items()}
    if shape(kernels_new, lambda x: x) != shape(kernels_old, moved):
        raise _mismatch()


def _check_sweep(t: dict, e: dict, name: str, function: str) -> None:
    """The edited plan's sweep, worked out as an evaluation works it out (the plan file over the kernel's
    blocks, then plan_task.expand_sweep): a point the plan does not have, or a sweep that does not evaluate,
    refuses before anything is written."""
    try:
        if t["where"] == "file":
            state = plan_eval.stacked_plan(e["layer"], e["own"])[0] if e["layer"] else e["own"]
        else:
            state = plan_eval.stacked_plan(e["layer"], t["explicit"])[0]
        shapes = plan_shape_names(state)
        for point in (state.get("sweep") or {}).get("points") or []:
            if point not in (shapes or [SWEEP_BASE_SHAPE]):
                raise_refusal(shape_not_found(point, shapes, f"the plan of {name} · {function}"))
        expand_sweep(state)
    except plan_eval.PlanError as err:
        raise _no(409, "sweep_edit_invalid", f"The sweep after this edit would not run: {err}. Change the values, "
                                             "then show the change again.") from err


# ---------------------------------------------------------------------------------------------
# The reply


def _shown(state: dict) -> dict:
    """The [sweep] values of ``state`` as strict JSON: a nan or inf as its TOML spelling, a date as its text."""
    sweep = state.get("sweep") if isinstance(state.get("sweep"), dict) else {}

    def safe(v):
        if isinstance(v, float) and not math.isfinite(v):
            return toml_value(v)
        if isinstance(v, (list, tuple)):
            return [safe(x) for x in v]
        if isinstance(v, dict):
            return {str(k): safe(x) for k, x in v.items()}
        return v if isinstance(v, (str, int, float, bool)) or v is None else str(v)
    return {k: safe(sweep[k]) for k in SWEEP_KEYS if k in sweep}


def _diff(old: str, new: str, lo: int = 0, hi: Optional[int] = None) -> list:
    """The changed lines of ``old`` -> ``new`` with DIFF_CONTEXT lines around each, numbered as the file numbers
    them; ``lo:hi`` bounds the old lines compared (a block and its context), the rest being the same."""
    a, b = _lines(old), _lines(new)
    hi = len(a) if hi is None else hi
    b_hi = hi + len(b) - len(a)
    rows = []
    text = lambda ln: ln.rstrip("\r\n")      # noqa: E731
    matcher = difflib.SequenceMatcher(None, a[lo:hi], b[lo:b_hi], autojunk=False)
    for group in matcher.get_grouped_opcodes(DIFF_CONTEXT):
        for tag, i1, i2, j1, j2 in group:
            if tag == "equal":
                rows += [{"kind": "same", "old": lo + i + 1, "new": lo + j + 1, "text": text(a[lo + i])}
                         for i, j in zip(range(i1, i2), range(j1, j2))]
                continue
            rows += [{"kind": "del", "old": lo + i + 1, "new": None, "text": text(a[lo + i])} for i in range(i1, i2)]
            rows += [{"kind": "add", "old": None, "new": lo + j + 1, "text": text(b[lo + j])} for j in range(j1, j2)]
    return rows


def _reply(t: dict, e: dict, function: str) -> dict:
    """The preview: where the edit goes, the sweep before and after, and the exact text diff."""
    out = {"ok": True, "stage": "preview", "name": t["name"], "function": function, "where": t["where"],
           "base_sha256": _sha(t["data"]),
           "sweep_before": _shown(t["own"]), "sweep_after": _shown(e["own"]),
           "changed": e["text"] != t["text"]}
    if t["where"] == "file":
        out["where_words"] = "the plan file"
        if t.get("block_sweep") is not None:
            out["where_words"] = ("the plan file, whose sweep settings win over the ones in the kernel's source, "
                                  "key by key")
            out["block_sweep"] = _shown({"sweep": t["block_sweep"]})
        out["diff"] = _diff(t["text"], e["text"]) if out["changed"] else []
        return out
    layer = t["layer"]
    first, last = layer["open_line"], layer["close_line"]
    out["where_words"] = f"the kernel's source, lines {first} to {last}"
    out["version_id"] = t["version_id"]
    out["diff"] = (_diff(t["text"], e["text"], max(0, first - 1 - DIFF_CONTEXT), last + DIFF_CONTEXT)
                   if out["changed"] else [])
    total = len(_lines(t["text"]))
    out["lines_moved"] = ({"after_line": last + 1, "by": e["by"]} if e["by"] and last < total else None)
    own = kernel_base_names([t["function"]]).get(t["function"])
    out["also_applies_to"] = sorted(k for k, (_line, b) in scan_file(t["text"]).kernels.items()
                                    if b is not None and b.open_line == first and k != own)
    out["overridden_by_file"] = _sweep_keys(t["explicit"])
    return out


# ---------------------------------------------------------------------------------------------
# The op


@returns_refusals
def op_sweep_plan_edit(cfg: _OpConfig, body: dict) -> Reply:
    """Show, or with save write, an edit of a kernel's [sweep] points, product axes and max_points in the plan text that sets them: its plan file (saved and evaluated as a plan save is), or the #plan block of its source (saved by one rebuild); save needs the preview's base_sha256 and refuses plan_changed when the text moved."""
    if not isinstance(body, dict):
        return refuse(400, "request", "bad_request", "the request body must be a JSON object")
    raise_refusal(unknown_keys(body, SWEEP_PLAN_EDIT_KEYS, "sweep_plan_edit"))
    save = bool_arg(body, "save", "'save' must be true, false or absent")
    inline = bool_arg(body, "inline_artifact", "'inline_artifact' must be true, false or absent")
    edits = _asked(body.get("sweep"))
    base = body.get("base_sha256")
    if save and not (isinstance(base, str) and re.fullmatch(r"[0-9a-f]{64}", base)):
        return refuse(400, "request", "bad_request", "A save needs the preview it saves: show the change first.")
    version = body.get("version_id")
    if version is not None and not (isinstance(version, str) and version):
        return refuse(400, "request", "bad_request", "The version must be the one the preview read.")
    name = checked(*_req_name(body))
    if not name:
        return refuse(400, "request", "bad_request", "missing 'name' (the kernel)")
    function = body.get("function")
    if not isinstance(function, str) or not function.strip() or len(function) > 512:
        return refuse(400, "request", "bad_request", "missing 'function' (the kernel whose sweep this is)")
    function = function.strip()
    plan_value = body.get("plan", True)
    if not save:
        t = _target(cfg, name, function, plan_value)
        e = _edit(t, edits)
        if e["text"] != t["text"]:
            _check_sweep(t, e, name, function)
        return 200, _reply(t, e, function)
    with _refused_unwritten():
        _base_first(cfg, name, function, plan_value, base)
        t = _target(cfg, name, function, plan_value)
    if t["where"] == "file":
        return _save_file(cfg, t, edits, base, plan_value, function)
    return _save_infile(cfg, t, edits, base, inline, function, version)


def _base_first(cfg: _OpConfig, name: str, function: str, plan_value, base: str) -> None:
    """On a save, before any refusal of the kernel's state: the preview's ``base_sha256`` against every text on
    disk a preview of this kernel's sweep can have read (its source and its plan file), so a text that changed
    since the preview always refuses ``plan_changed``. The save checks its own target's text again later."""
    from . import plan_lookup
    from .run import artifact_function_names, normalize_plan_ref
    paths = [os.path.join(cfg.workdir, name, name + ".cu")]
    try:
        ref = checked(*normalize_plan_ref(plan_value))
        if isinstance(ref, dict):
            ref = {k: v for k, v in ref.items() if k != "shape"} or True
        if ref is not False and is_own_ref(ref):
            loc = checked(*plan_lookup.locate(cfg, name, function, ref, artifact_function_names(cfg, name)))
            if loc is not None and loc["src"] is not None:
                paths.append(loc["path"])
    except Refusal:
        pass                                     # no plan file to read: the target's refusal comes next
    for path in paths:
        try:
            if _sha(_read_file(path)) == base:
                return
        except OSError:
            continue                             # a link, a file gone or unreadable: no text a preview read
    raise _no(409, PLAN_CHANGED, PLAN_CHANGED_WORDS)


@contextmanager
def _refused_unwritten():
    """A save's refusal raised in this block, from before anything could be written, its words saying so."""
    try:
        yield
    except Refusal as r:
        code, payload = r.reply
        words = str(payload.get("error") or "")
        if "nothing was written" not in words.lower():
            payload = dict(payload, error=f"{words} {NOTHING_WRITTEN}".strip())
        raise Refusal((code, payload)) from None


def _disk_state(path: str, base: str, edited: str) -> dict:
    """What the kernel's source file holds after an in-file save whose text went to its build and that did not
    succeed: ``disk_holds`` is "before" (the text the preview read, whose sha256 is ``base``), "edit" (the edited
    text) or "other", and with "edit" or "other", ``source_on_disk`` is that exact text, or ``source_on_disk_why``
    says in words why the reply leaves it out. It reads as ``_read_bytes`` does, so a link is never followed: a
    link, a file gone or one that cannot be read is "other", with words and no text."""
    what, reload = "The kernel's source", "so the reply leaves it out. Reload the kernel to see it."
    try:
        data = _read_file(path)
    except OSError as e:
        return {"disk_holds": "other", "source_on_disk_why": f"{_unread_words(e, what)}, {reload}"}
    if _sha(data) == base:
        return {"disk_holds": "before"}
    holds = "edit" if data == edited.encode("utf-8") else "other"
    try:
        return {"disk_holds": holds, "source_on_disk": data.decode("utf-8")}
    except UnicodeDecodeError:
        return {"disk_holds": holds, "source_on_disk_why": f"{what} is not UTF-8 text, {reload}"}


def _with_disk(r: Refusal, path: str, base: str, edited: str) -> Refusal:
    code, payload = r.reply
    return Refusal((code, dict(payload, **_disk_state(path, base, edited))))


def _save_file(cfg: _OpConfig, t: dict, edits: dict, base: str, plan_value, function: str) -> Reply:
    """Under the plan's evaluation lock: the file read again, its sha256 checked, the edit made again, and the
    text installed and evaluated as a plan save does, a plan that does not evaluate refused unsaved. A refusal
    before the install says nothing was written."""
    from . import plan_files
    with _refused_unwritten():
        loc = t["loc"]
        sub = checked(*plan_files.subject_of(cfg, dict(loc["body"]), op="plan"))
        sub["dir"], sub["stem"] = loc["dir"], loc["stem"]
    with plan_files.eval_lock(sub["dir"], sub["stem"], announce=True):
        with _refused_unwritten():
            now = _target(cfg, t["name"], function, plan_value)
            if now["where"] != "file" or now["path"] != t["path"] or _sha(now["data"]) != base:
                raise _no(409, PLAN_CHANGED, PLAN_CHANGED_WORDS)
            e = _edit(now, edits)
            out = _reply(now, e, function)
            if not out["changed"]:
                return 200, dict(out, stage="done", saved=False)
            _check_sweep(now, e, t["name"], function)
        err, moved, ev = plan_files.install_and_evaluate(cfg, sub, "toml", e["text"], keep_broken=False,
                                                         lock_held=True)
        raise_refusal(err)
    out.update(stage="done", saved=True, base_sha256=_sha(e["text"].encode("utf-8")), eval=ev,
               broken=not (ev or {}).get("ok"))
    if moved:
        out["retired"] = moved
    return 200, out


def _save_infile(cfg: _OpConfig, t: dict, edits: dict, base: str, inline: bool, function: str,
                 version: Optional[str]) -> Reply:
    """One rebuild of the edited source through recompile, recorded as a build is, with the version the form
    read (``expect_version``: the preview's ``version_id`` when the request sends it, else the one read now) and
    the saved text it read (the build refuses when the file moved before it writes). An agent with its own copy
    of a person's kernel is sent to its copy, as for any build. A build that fails after it wrote puts the saved
    source back, so the source editor and the disk agree: prepare_build notes the file it wrote
    (``_saved_write``), under the build lock, so only that very file is put back.

    A refusal before the edited text goes to the build says nothing was written and nothing about the disk,
    because this save cannot have written it. Once the text has gone to the build, every reply but a success
    says what the disk holds (``_disk_state``)."""
    from . import exptree, recompile
    from .agent_copy import use_your_copy
    with _refused_unwritten():
        if _sha(t["data"]) != base:
            raise _no(409, PLAN_CHANGED, PLAN_CHANGED_WORDS)
        raise_refusal(use_your_copy(cfg.workdir, "recompile", {"name": t["name"]}, cfg.actor))
        e = _edit(t, edits)
        out = _reply(t, e, function)
        if not out["changed"]:
            return 200, dict(out, stage="done", saved=False)
        _check_sweep(t, e, t["name"], function)
    name = t["name"]
    wrote = {}                                     # prepare_build's note of the file it wrote, if it wrote
    build = {"name": name, "source": e["text"], "expect_version": version or t["version_id"],
             "_expect_saved_sha256": base, "_saved_write": wrote}
    # the kernel builds in the mode its current build was asked for (look_measure.kept_verify)
    from .look_measure import kept_verify
    mode = kept_verify(cfg.data_dir, name)
    if mode is not None:
        build["verify"] = mode
    if inline:
        build["inline_artifact"] = True
    # the hand-over: from here this save's build may write the kernel's source
    try:
        code, built = exptree.recorded_build(cfg, name, lambda: recompile._op_recompile(cfg, build))
    except Refusal as r:
        raise _with_disk(r, t["path"], base, e["text"]) from None
    if not (isinstance(built, dict) and built.get("ok") is True):
        if isinstance(built, dict) and built.get("code") == SAVED_SOURCE_MOVED:
            _put_back(cfg, t, e["text"], wrote.get("file"))      # a retry's first attempt may have written
            raise _with_disk(_no(409, PLAN_CHANGED, SOURCE_MOVED_WORDS), t["path"], base, e["text"])
        put_back = _put_back(cfg, t, e["text"], wrote.get("file"))
        return code, dict(built if isinstance(built, dict) else {"ok": False}, saved=False, source_put_back=put_back,
                          **_disk_state(t["path"], base, e["text"]))
    del out["version_id"]                          # the build's own is the new version
    reply = dict(built)
    reply.update(out, stage="done", saved=True, base_sha256=_sha(e["text"].encode("utf-8")))
    layer = t["layer"]                             # the block's lines as the saved text has them
    reply["where_words"] = f"the kernel's source, lines {layer['open_line']} to {layer['close_line'] + e['by']}"
    return code, reply


def _put_back(cfg: _OpConfig, t: dict, written: str, mine: Optional[tuple]) -> bool:
    """After a build of the edited source that failed: the saved text back, under the build lock, when the file
    is still the one this save's own build wrote (``mine``, its identity just after that write; None when the
    build never wrote, as a refusal of the request does not) and holds that text. A build leaves its text on disk;
    another build's write, even of the same text, and an edit since are kept. The check and the write hold the
    kernel's source lock too (items.heads.source_lock), which a person's save holds for its own read,
    write and re-check (handler_api._watch_sync), so a save waits for the put-back and never lands between its
    check and its write. That lock takes no family hold: the build lock outside it does."""
    from .. import items
    from ..items import buildlock
    from .recompile_prepare import file_identity
    with buildlock.build_lock(cfg.data_dir, t["name"]):
        with items.heads.source_lock(cfg.data_dir, t["name"]):
            if mine is None or file_identity(t["path"]) != mine:
                return False
            try:
                with open(t["path"], "rb") as f:
                    if f.read() != written.encode("utf-8"):
                        return False
                with _atomic_output(t["path"], "wb") as f:
                    f.write(t["data"])
            except OSError:
                return False
    return True
