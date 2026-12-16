"""Exact integers in a JSON reply read by JavaScript: an int above SAFE_MAX (2**53 - 1) is sent as its
decimal string, and the reply gains a top-level big_ints block naming where (JSON pointers of the
first AT_MAX). JSON.parse would otherwise round it silently. Floats are never touched."""
from __future__ import annotations

import re

#: Number.MAX_SAFE_INTEGER: the largest magnitude every JSON reader keeps
SAFE_MAX = 2 ** 53 - 1
#: the ``big_ints.encoding`` value
ENCODING = "decimal-string"
#: the reply's marker key
MARKER = "big_ints"
#: how many JSON pointers ``big_ints.at`` lists
AT_MAX = 16


def is_big(v) -> bool:
    """An int (not a bool) that a JavaScript reader would round."""
    return (isinstance(v, int) and not isinstance(v, bool)
            and (v > SAFE_MAX or v < -SAFE_MAX))


def _token(key) -> str:
    if key is True:
        text = "true"
    elif key is False:
        text = "false"
    elif key is None:
        text = "null"
    elif isinstance(key, float):
        import json
        text = json.dumps(key)
    else:
        text = str(key)
    return text.replace("~", "~0").replace("/", "~1")


def _pointer(path) -> str:
    return "".join("/" + _token(p) for p in path)


def stringify(obj, at_max: int = AT_MAX):
    """(new_obj, count, pointers): obj with every big int a decimal string. Copy on write,
    iterative, never mutates obj."""
    return _swap(obj, lambda v: str(int(v)) if is_big(v) else _END, at_max)


#: str(int) of a big int and nothing else; 40 digits hold any 128-bit value, and the bound keeps
#: a long digit string from reaching int(), which refuses past 4300 digits
_DIGITS = re.compile(r"-?[1-9][0-9]{15,39}")


def _big_digits(v):
    """The int a decimal string of the rule's own spelling states, else _END."""
    if isinstance(v, str) and _DIGITS.fullmatch(v):
        n = int(v)
        if is_big(n):
            return n
    return _END


def restore(payload):
    """payload with an incoming big_ints block undone: a reply another server sent through this
    rule (its decimal strings and its block) gets its ints back, so exact_reply re-derives the
    block for what is sent next (an outline, a page of it). Without the block it is unchanged.

    The block's ``at`` pointers name the strings when it lists all of them (``count`` at most
    AT_MAX), so a reply's own string field that spells a big number stays a string. Past AT_MAX
    the list is cut, so every string in the rule's spelling of a big int is read as one: the
    limit is that a native string field spelling one, in a reply with more than AT_MAX big ints,
    comes back as an int (and is sent as the same string, now listed in big_ints)."""
    block = payload.get(MARKER) if isinstance(payload, dict) else None
    if not isinstance(block, dict) or block.get("encoding") != ENCODING:
        return payload
    rest = {k: v for k, v in payload.items() if k != MARKER}
    at, count = block.get("at"), block.get("count")
    if isinstance(at, list) and isinstance(count, int) and count <= len(at):
        return _restore_at(rest, at)
    new, _count, _at = _swap(rest, _big_digits, 0)
    return new


def _restore_at(root: dict, pointers: list) -> dict:
    """``root`` (a fresh dict) with the string at each JSON pointer read back as its int, the
    containers on the way copied so the caller's reply is never mutated; a pointer that does not
    resolve to such a string changes nothing."""
    copied = {id(root)}

    def slot(container, tok):
        if isinstance(container, dict):
            return tok if tok in container else None
        if isinstance(container, list) and tok.isdigit() and int(tok) < len(container):
            return int(tok)
        return None

    for ptr in pointers:
        if not isinstance(ptr, str) or not ptr.startswith("/"):
            continue
        toks = [t.replace("~1", "/").replace("~0", "~") for t in ptr[1:].split("/")]
        parent = root
        for tok in toks[:-1]:
            key = slot(parent, tok)
            child = parent[key] if key is not None else None
            if not isinstance(child, (dict, list)):
                parent = None
                break
            if id(child) not in copied:
                child = dict(child) if isinstance(child, dict) else list(child)
                copied.add(id(child))
                parent[key] = child
            parent = child
        key = slot(parent, toks[-1]) if parent is not None else None
        if key is not None:
            n = _big_digits(parent[key])
            if n is not _END:
                parent[key] = n
    return root


def _swap(obj, swap, at_max):
    """(new_obj, count, pointers): obj with each value ``swap`` replaces (it returns _END to keep
    one) replaced, and the JSON pointers of the first ``at_max`` (None: all). Copy on write,
    iterative, never mutates obj."""
    found: list = []
    count = 0
    top = swap(obj)
    if top is not _END:
        return top, 1, [""]
    if not isinstance(obj, (dict, list, tuple)):
        return obj, 0, []

    def items(o):
        return iter(o.items()) if isinstance(o, dict) else enumerate(o)

    # a frame: [original, copy or None, item iterator, path, parent frame, key]
    root = [obj, None, items(obj), (), None, None]
    stack = [root]

    def put(frame, key, value):
        if frame[1] is None:
            o = frame[0]
            frame[1] = dict(o) if isinstance(o, dict) else list(o)
        frame[1][key] = value

    while stack:
        frame = stack[-1]
        nxt = next(frame[2], _END)
        if nxt is _END:
            stack.pop()
            if frame[1] is not None and frame[4] is not None:
                put(frame[4], frame[5], frame[1])
            continue
        k, v = nxt
        got = swap(v)
        if got is not _END:
            count += 1
            if at_max is None or len(found) < at_max:
                found.append(_pointer(frame[3] + (k,)))
            put(frame, k, got)
        elif isinstance(v, (dict, list, tuple)) and v:
            stack.append([v, None, items(v), frame[3] + (k,), frame, k])
    return (root[1] if root[1] is not None else obj), count, found


_END = object()


def marker(count: int, pointers: list) -> dict:
    """The ``big_ints`` block for a reply with ``count`` converted ints."""
    return {"encoding": ENCODING, "above": SAFE_MAX, "count": int(count),
            "at": list(pointers)}


def exact_reply(payload):
    """payload as an MCP reply sends it: big ints as strings, plus big_ints on a dict reply (an
    existing block is kept)."""
    new, count, at = stringify(payload)
    if count and isinstance(new, dict) and MARKER not in new:
        new = dict(new)
        new[MARKER] = marker(count, at)
    return new

