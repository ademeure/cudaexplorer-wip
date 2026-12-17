"""batch_result's selected view: some items, some of their fields, under a byte budget.

A batch whose items carry a coredump, a sanitizer report, numscope or compiled SASS
can be 40 to 115 KB whole, more than an MCP client keeps of one reply, while the
compact view leaves exactly those fields out. The selectors pick items by
their summary index (#n), fields by key path, and keep the reply under max_bytes.
Items that do not fit are left to a next call. An item that alone does not fit has
its big fields listed by size, each with the call that returns it, and one value that
alone does not fit is paged by offset.
"""
import json

import pydantic_core
from rsi_core import exact_ints

from kernelbox.mcp import run_summary

#: the budget when a selector is given without max_bytes: the compact view's own cap
DEFAULT_MAX_BYTES = run_summary.SUMMARY_CAP_BYTES
#: room for the reply's own keys, a field table and the calls for the rest
MIN_MAX_BYTES = 8_000
#: with MAX_PATH_CHARS, keeps the echoed selectors and calls to a few KB
MAX_FIELDS = 16
MAX_PATH_CHARS = 80
#: a field this size or smaller stays when its item does not fit; bigger ones are listed
_SMALL_FIELD_BYTES = 400
#: the reply's own key on each row; a stored key of this name comes back as stored_item
_INDEX = "item"


def _short(v) -> str:
    """A refused argument as the refusal echoes it: a long one is cut."""
    text = repr(v)
    return text if len(text) <= 120 else text[:117] + "..."


def wanted(item, fields, max_bytes, offset) -> bool:
    return any(v is not None for v in (item, fields, max_bytes)) or bool(offset)


def delivered(reply: dict, pages: dict) -> dict:
    """``{item: the keys of it}`` a selected reply (:func:`select`) holds whole: each row's keys, which leave out
    the big fields of an item too big alone (too_big), and a paged value's key once the pages its caller got of it
    cover all of it. ``pages``: those spans so far, ``{(item, field): [(start, end)]}`` in characters, which this
    adds the reply's page to. Rows a reply leaves to a next call (more_items) are not in it. Were an
    item counted whole once any one reply held it, the first field's pages of an item with two big fields would
    mark the whole result read, and a paged value is whole only once its pages cover it, not at its last page."""
    got = {}
    for row in reply.get("results") or ():
        got.setdefault(row[_INDEX], set()).update(k for k in row if k != _INDEX)
    page = reply.get("page")
    if page is not None:
        key = (page["item"], page["field"])
        spans = pages[key] = _merged(pages.get(key, []) + [(page["offset"], page["offset"] + page["chars"])])
        if spans[0][0] == 0 and spans[0][1] >= page["total_chars"]:
            got.setdefault(page["item"], set()).add(page["field"])
    return got


def _merged(spans: list) -> list:
    """``spans`` of (start, end) with those that touch or overlap joined, in order."""
    out = []
    for start, end in sorted(spans):
        if out and start <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], end))
        else:
            out.append((start, end))
    return out


def whole(result, got: dict) -> bool:
    """Whether the keys a caller got of each item over its calls (:func:`delivered`) cover every key of every
    item of the stored ``result``, as a row holds them (a key path inside one counts for nothing)."""
    listed = isinstance(result, dict) and isinstance(result.get("results"), list)
    rows = [_as_row(r) for r in (result["results"] if listed else [result])]
    return all(set(r) <= got.get(i, set()) for i, r in enumerate(rows))


def parse(item, fields, max_bytes, offset) -> tuple:
    """The selectors checked before any job state is read, so a bad one names
    itself even while the job runs."""
    if item is not None:
        items = [item] if not isinstance(item, list) else item
        if not items or not all(isinstance(i, int) and not isinstance(i, bool)
                                and i >= 0 for i in items):
            raise ValueError(f"item must be an item's index (#n in the compact "
                             f"lines, from 0) or a list of them, got {_short(item)}")
        item = list(dict.fromkeys(items))
    if fields is not None:
        paths = [fields] if isinstance(fields, str) else fields
        if (not isinstance(paths, list) or not paths or len(paths) > MAX_FIELDS
                or not all(isinstance(p, str) and 0 < len(p) <= MAX_PATH_CHARS
                           for p in paths)):
            raise ValueError(
                f"fields must be a list of 1 to {MAX_FIELDS} key paths of up to "
                f'{MAX_PATH_CHARS} characters, such as "coredump" or '
                f'"compiled.cubins.0.sass", got {_short(fields)}')
        if _INDEX in paths:
            raise ValueError(f'fields cannot name "{_INDEX}": every row of the '
                             f"reply carries its item's index under that key")
        fields = list(dict.fromkeys(paths))
    if max_bytes is None:
        max_bytes = DEFAULT_MAX_BYTES
    elif (not isinstance(max_bytes, int) or isinstance(max_bytes, bool)
          or max_bytes < MIN_MAX_BYTES):
        raise ValueError(f"max_bytes must be an int >= {MIN_MAX_BYTES} (the "
                         f"reply's JSON bytes), got {_short(max_bytes)}")
    if not isinstance(offset, int) or isinstance(offset, bool) or offset < 0:
        raise ValueError(f"offset must be an int >= 0 (a character of one paged "
                         f"value, or a row of one item's field table), got "
                         f"{_short(offset)}")
    return item, fields, max_bytes, offset


_MISSING = object()


def _at(value, path: str):
    """The value at a key path; a top-level key that itself holds a dot is
    matched whole first."""
    if isinstance(value, dict) and path in value:
        return value[path]
    for key in path.split("."):
        if isinstance(value, dict):
            value = value.get(key, _MISSING)
        elif isinstance(value, list) and key.isdigit() and int(key) < len(value):
            value = value[int(key)]
        else:
            return _MISSING
        if value is _MISSING:
            return _MISSING
    return value


def _size(out) -> int:
    """The bytes the MCP tool sends: after app._bind's exact_reply, which turns
    an int past 2**53 - 1 into a string and adds big_ints."""
    return run_summary._summary_size(exact_ints.exact_reply(out))


class _View:
    """One selection's fixed parts: the envelope, the selectors, the budget."""

    def __init__(self, sid: str, ok, count: int, fields, max_bytes: int, source: str):
        self.sid, self.ok, self.count = sid, ok, count
        self.fields, self.max_bytes, self.source = fields, max_bytes, source
        #: {path: items that lack it}, from the rows before a page or too_big trims them
        self.lacking: dict = {}

    def call(self, items, fields, offset: int = 0) -> str:
        """The next call, its strings as JSON strings so any key survives."""
        parts = [f"submission_id: {json.dumps(self.sid)}", "compact: false",
                 f"item: {items[0] if len(items) == 1 else items}"]
        if fields is not None:
            parts.append("fields: [" + ", ".join(
                json.dumps(f, ensure_ascii=False) for f in fields) + "]")
        if self.max_bytes != DEFAULT_MAX_BYTES:
            parts.append(f"max_bytes: {self.max_bytes}")
        if offset:
            parts.append(f"offset: {offset}")
        return "batch_result {" + ", ".join(parts) + "}"

    def more(self, rest) -> dict:
        return ({"more_items": {"count": len(rest),
                                "call": self.call(rest, self.fields)}}
                if rest else {})

    def reply(self, rows, **extra) -> dict:
        out = {"ok": self.ok, "submission_id": self.sid, "count": self.count,
               "results": rows, "selected": {
                   "items": [r[_INDEX] for r in rows], "fields": self.fields,
                   "max_bytes": self.max_bytes, "source": self.source}}
        here = {r[_INDEX] for r in rows}
        absent = {p: [i for i in ix if i in here] for p, ix in self.lacking.items()}
        absent = {p: ix for p, ix in absent.items() if ix}
        if absent:
            out["absent"] = absent
        out.update(extra)
        return out

    def fits(self, out) -> bool:
        return _size(out) <= self.max_bytes


def select(result, sid: str, item, fields, max_bytes: int, offset: int) -> dict:
    """The selected items and fields of a stored result, under max_bytes of the
    JSON the MCP tool sends. Each row is {item, ok, <path>: value}, or the item
    whole with its index when fields is not given. A result with no results
    list (run_cubin, profile_cubin) is item 0."""
    listed = isinstance(result, dict) and isinstance(result.get("results"), list)
    results = [_as_row(r) for r in (result["results"] if listed else [result])]
    n = len(results)
    if not n and (item is not None or fields is not None or offset):
        raise ValueError("this result has no items to select from")
    if item is not None and max(item) >= n:
        raise ValueError(f"item {max(item)} is past this result's {n} item(s) "
                         f"(#0 to #{n - 1})")
    items = item if item is not None else list(range(n))
    view = _View(sid, result.get("ok") if isinstance(result, dict) else None,
                 n, fields, max_bytes, "results" if listed else "result")
    rows = []
    for i in items:
        r = results[i]
        if fields is None:
            row = {_INDEX: i, **r}
        else:
            row = {_INDEX: i, "ok": r.get("ok")}
            for path in fields:
                v = _at(r, path)
                if v is not _MISSING:
                    row[path] = v
        rows.append(row)
    # a path no item has is a typo; one the selected rows lack is in absent, so a
    # more_items call for the rest never refuses what the first call took
    nowhere = [p for p in fields or () if rows and all(
        _at(r, p) is _MISSING for r in results)]
    if nowhere:
        keys = sorted(results[items[0]])
        named = ", ".join(k if len(k) <= 40 else k[:37] + "..." for k in keys[:20])
        more = f" and {len(keys) - 20} more" if len(keys) > 20 else ""
        raise ValueError(f"no item has {', '.join(map(repr, nowhere))}; item "
                         f"{items[0]}'s keys are {named}{more} (a path such as "
                         f'"compiled.cubins.0.sass" reaches inside one)')
    view.lacking = {p: [r[_INDEX] for r in rows if p not in r] for p in fields or ()}

    if offset:
        if len(rows) == 1 and fields is None:
            return _table(view, rows[0], [], offset)
        if len(rows) != 1 or fields is None or len(fields) != 1:
            raise ValueError("offset pages one value (one item and one field) or "
                             "one item's field table (one item, no fields), as "
                             "the reply that named this offset did")
        return _page(view, rows[0], fields[0], offset)
    whole = view.reply(rows)
    if view.fits(whole):
        return whole
    keep = []
    for k, row in enumerate(rows):
        if not view.fits(view.reply(keep + [row], **view.more(items[k + 1:]))):
            break
        keep.append(row)
    if keep:
        return view.reply(keep, **view.more(items[len(keep):]))
    if len(rows) == 1 and fields is not None and len(fields) == 1:
        return _page(view, rows[0], fields[0], 0)
    return _too_big(view, rows[0], items[1:])


def _as_row(r) -> dict:
    """A stored item as a row's fields: a non-object is {value}, and a stored key
    named like the reply's index moves to a free stored_item key."""
    if not isinstance(r, dict):
        return {"value": r}
    if _INDEX not in r:
        return r
    key = "stored_item"
    while key in r:
        key += "_"
    return {**{k: v for k, v in r.items() if k != _INDEX}, key: r[_INDEX]}


def _too_big(view: _View, row: dict, rest) -> dict:
    """An item too big alone: its small fields stay and its big ones are listed
    by size, the biggest first, each with its call. When that does not fit, the
    item's whole field table comes in pages (_table)."""
    i = row[_INDEX]
    sizes = {k: _size(v) for k, v in row.items() if k not in (_INDEX, "ok")}
    order = sorted(sizes, key=sizes.get, reverse=True)
    big = [k for k in order if sizes[k] > _SMALL_FIELD_BYTES]
    total = _size(row)
    out = view.reply([{k: v for k, v in row.items() if k not in big}],
                     too_big=_table_block(view, i, total, sizes, big),
                     **view.more(rest))
    if view.fits(out):
        return out
    return _table(view, row, rest, 0, sizes, total)


def _table_block(view: _View, i: int, total: int, sizes: dict, keys: list) -> dict:
    named = [k for k in keys if len(k) <= MAX_PATH_CHARS]
    block = {"item": i, "bytes": total, "fields": {k: sizes[k] for k in keys},
             "calls": {k: view.call([i], [k]) for k in named}}
    if len(named) < len(keys):
        block["uncalled"] = (f"keys over {MAX_PATH_CHARS} characters have no call; "
                             f"compact: false returns them with the whole result")
    return block


def _table(view: _View, row: dict, rest, start: int, sizes: dict | None = None,
           total: int | None = None) -> dict:
    """One item's field table from row start on, as many rows as fit: every field
    by size, the biggest first, each with its call; next pages the rest."""
    i = row[_INDEX]
    if sizes is None:
        sizes = {k: _size(v) for k, v in row.items() if k not in (_INDEX, "ok")}
    if total is None:
        total = _size(row)
    order = sorted(sizes, key=sizes.get, reverse=True)
    if start and start >= len(order):
        raise ValueError(f"offset {start} is past item {i}'s {len(order)} fields")

    def build(n: int) -> dict:
        block = _table_block(view, i, total, sizes, order[start:start + n])
        block.update(first_row=start, rows=len(order))
        if start + n < len(order):
            block["next"] = view.call([i], None, start + n)
        return view.reply([{_INDEX: i, "ok": row.get("ok")}], too_big=block,
                          **view.more(rest))
    if view.fits(build(len(order) - start)):
        return build(len(order) - start)
    lo, hi = 0, len(order) - start         # the most table rows that fit, by bisection
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if view.fits(build(mid)):
            lo = mid
        else:
            hi = mid - 1
    if lo == 0:
        raise ValueError(f"max_bytes {view.max_bytes} cannot hold even one row of "
                         f"item {i}'s field table: raise it")
    return build(lo)


def _page(view: _View, row: dict, path: str, offset: int) -> dict:
    """One value cut into pages: a string as its own text, anything else as its
    compact JSON text. offset and chars count characters, and next is the call
    for the page after this one."""
    i = row[_INDEX]
    v = row.get(path, _MISSING)
    if v is _MISSING:
        raise ValueError(f"item {i} has no {path!r}")
    big = None
    if isinstance(v, str):
        text, encoding = v, "text"
    else:
        # the JSON text is a string, so exact_reply never sees its ints: convert them here
        v, count, at = exact_ints.stringify(v)
        text, encoding = pydantic_core.to_json(v, fallback=str).decode(), "json"
        big = exact_ints.marker(count, at) if count else None
    total = len(text)
    if offset and offset >= total:
        raise ValueError(f"offset {offset} is at or past the end of the value's "
                         f"{total} characters")

    def build(n: int) -> dict:
        end = offset + n
        page = {"item": i, "field": path, "encoding": encoding, "offset": offset,
                "chars": n, "total_chars": total, "eof": end >= total,
                "text": text[offset:end]}
        if big:
            page["big_ints"] = big           # pointers into the joined value
        if end < total:
            page["next"] = view.call([i], [path], end)
        return view.reply([{_INDEX: i, "ok": row.get("ok")}], page=page)

    if total - offset <= view.max_bytes:     # a character costs at least one byte
        out = build(total - offset)
        if view.fits(out):
            return out
    # a character costs 1 to 12 bytes once escaped: the most that fits, by bisection
    lo, hi = 0, min(total - offset, view.max_bytes)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if view.fits(build(mid)):
            lo = mid
        else:
            hi = mid - 1
    if lo == 0:
        raise ValueError(f"max_bytes {view.max_bytes} leaves no room for the "
                         f"value's text: raise it")
    return build(lo)
