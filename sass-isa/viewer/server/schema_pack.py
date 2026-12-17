"""A schema for the wire: its value tables as runs (`sass-isa/schema-pack@1`).

Nine tenths of a schema.json are tables that map every value of a bit field to its name, such as
`modifier_groups[].values`: up to 2**17 integer keys in a row, with the same name over long runs and
the same table under many variants. `pack` writes each such table once, as runs, and `unpack` gives
back a document equal to the one packed. The page's copy of `unpack` is viewer/app/schema_pack.js.

    {"a": {"0": "X", "1": "X", "2": "X", "3": "X", "4": "X", "5": "X", "6": "Y", "9": "X"}}
    -> {"a": {"$t": 0}, "$tables": [{"s": ["X", "Y"], "k": [0, 0, 2], "n": [6, 1, 1], "i": [0, 1, 0]}], "$pack": 1}

A table is a dict of at least MIN_ENTRIES entries whose keys are all array indexes and whose values
are all strings; the document itself is never one. A JavaScript object lists array-index keys in
ascending order however it was built, so the runs need not carry the order the file had them in. `s`
holds the table's distinct names, and run j covers `n[j]` keys in a row that all carry `s[i[j]]`,
starting `k[j]` keys after the end of run j-1 (for the first run, `k[0]` is its first key).

One limit: the page tells a packed document by `"$pack": 1` at its top. No schema carries that name,
and one that did would be sent plain (pack refuses it) and misread by the page.
"""
from __future__ import annotations

PACK, TABLES, REF = "$pack", "$tables", "$t"
VERSION = 1
MIN_ENTRIES = 8
_MAX_INDEX = 2 ** 32 - 2          # the largest array index: a larger integer key lists in insertion order


class _Refused(Exception):
    """This document is not packed: it goes out plain."""


def _index(key: str) -> bool:
    """Whether `key` is a canonical array index, the keys a JavaScript object lists first and in order."""
    return (key.isascii() and key.isdigit() and (key == "0" or key[0] != "0")
            and len(key) <= 10 and int(key) <= _MAX_INDEX)


def _table(d: dict) -> bool:
    return len(d) >= MIN_ENTRIES and all(type(v) is str for v in d.values()) and all(map(_index, d))


def _runs(d: dict) -> dict:
    names, s, k, n, i = {}, [], [], [], []
    end, last = 0, None                         # the key after the previous run, and that run's name
    for key in sorted(map(int, d)):
        name = d[str(key)]
        if n and key == end and name == last:
            n[-1] += 1
        else:
            if name not in names:
                names[name] = len(s)
                s.append(name)
            k.append(key - end)
            n.append(1)
            i.append(names[name])
            last = name
        end = key + 1
    return {"s": s, "k": k, "n": n, "i": i}


def _expand(t: dict) -> dict:
    out, end = {}, 0
    for gap, count, name in zip(t["k"], t["n"], t["i"]):
        start, value = end + gap, t["s"][name]
        for key in range(start, start + count):
            out[str(key)] = value
        end = start + count
    return out


def pack(doc: dict) -> "dict | None":
    """`doc` with every table replaced by {"$t": <index into "$tables">}, or None when `doc` is not to be
    packed: it is no dict, it already uses one of the three names, or a table's runs do not give the
    table back (each is checked, so what unpack returns equals `doc`)."""
    if not isinstance(doc, dict) or PACK in doc or TABLES in doc or REF in doc:
        return None
    tables, seen = [], {}

    def walk(node):
        if isinstance(node, dict):
            if REF in node:
                raise _Refused
            if _table(node):
                runs = _runs(node)
                if _expand(runs) != node:
                    raise _Refused
                key = (tuple(runs["s"]), tuple(runs["k"]), tuple(runs["n"]), tuple(runs["i"]))
                if key not in seen:
                    seen[key] = len(tables)
                    tables.append(runs)
                return {REF: seen[key]}
            return {k: walk(v) for k, v in node.items()}
        if isinstance(node, list):
            return [walk(v) for v in node]
        return node

    try:
        out = {k: walk(v) for k, v in doc.items()}
    except _Refused:
        return None
    out[TABLES] = tables
    out[PACK] = VERSION
    return out


def unpack(doc: dict) -> dict:
    """The document `pack` was given. A document that is not packed comes back as it is."""
    if not isinstance(doc, dict) or doc.get(PACK) != VERSION:
        return doc
    tables = doc[TABLES]

    def walk(node):
        if isinstance(node, dict):
            if REF in node:
                return _expand(tables[node[REF]])
            return {k: walk(v) for k, v in node.items()}
        if isinstance(node, list):
            return [walk(v) for v in node]
        return node

    return {k: walk(v) for k, v in doc.items() if k not in (PACK, TABLES)}
