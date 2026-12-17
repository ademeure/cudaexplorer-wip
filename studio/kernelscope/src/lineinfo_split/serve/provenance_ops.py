"""Hermetic ``POST /api/sass_provenance``: where each SASS instruction comes
from (docs/SASS_PROVENANCE.md), as ``lineinfo-split provenance --json`` prints it.
format lines and the match and own filters are the op's alone; the CLI has no flags for them.
"""
from __future__ import annotations

import json
import re
from typing import Tuple

from .. import items, provenance
from .listing_src import current_file
from .validate import _OpConfig, _req_name, keys_hint, refuse, unknown_keys

_PROVENANCE_KEYS = frozenset({"name", "function", "by", "plain", "tail",
                              "key", "format", "top", "rows", "opcodes", "match", "own"})
_FORMATS = ("json", "text", "lines")
_MATCH_MAX = 200
_MAX_KEYS_SHOWN = 200

# (HTTP status, stage) per refusal: no match is 404, an unreadable or empty
# artifact is a state (409), the rest are malformed requests (400)
_REFUSAL = {"unknown_function": (404, "request"),
            "unknown_group": (404, "request"),
            "unsupported_schema": (409, "artifact"),
            "no_functions": (409, "artifact"),
            "no_listing": (409, "artifact")}


def _bad(error: str) -> Tuple[int, dict]:
    return refuse(400, "request", "bad_request", error,
                  hint=keys_hint("sass_provenance"))


def _op_sass_provenance(cfg: _OpConfig, body: dict) -> Tuple[int, dict]:
    """Every SASS instruction's inline source stack and, per frame, its rank k/N in the group of rows sharing that sub-expression or line; nothing runs."""
    err = unknown_keys(body, _PROVENANCE_KEYS, "sass_provenance")
    if err is not None:
        return err
    raw = body.get("name")
    if not isinstance(raw, str) or not raw.strip():
        return _bad("missing 'name': the artifact whose SASS to explain")
    name, err = _req_name(body)
    if err is not None:
        return _bad(err[1]["error"])
    function = body.get("function")
    if function is not None and (not isinstance(function, str) or not function):
        return _bad("'function' must be a kernel name (a key of the "
                    "artifact's functions) or absent")
    by = body.get("by", "part")
    if by not in provenance.BY:
        return _bad(f"'by' must be one of {', '.join(provenance.BY)}, "
                    f"not {by!r}")
    plain = body.get("plain", False)
    if not isinstance(plain, bool):
        return _bad("'plain' must be a boolean")
    tail = body.get("tail", False)
    if not isinstance(tail, bool):
        return _bad("'tail' must be a boolean")
    key = body.get("key")
    if key is not None and (not isinstance(key, str) or not key):
        return _bad("'key' must be a group key (p:<part>, l:<path>:<line> "
                    "or r:<file>:<line>; <path> is the project path in a project "
                    "build) or absent")
    fmt = body.get("format", "json")
    if fmt not in _FORMATS:
        return _bad(f"'format' must be one of {', '.join(_FORMATS)}, "
                    f"not {fmt!r}")
    top = body.get("top", 20)
    if isinstance(top, bool) or not isinstance(top, int) or top < 0:
        return _bad("'top' must be a non-negative integer")
    opcodes = body.get("opcodes", False)
    if not isinstance(opcodes, bool):
        return _bad("'opcodes' must be a boolean")
    # match and own keep only some rows, on the server: a regex over each row's SASS, and the group
    # key a row is attributed to (its primary key), so a template call site does not own every row
    match, own = body.get("match"), body.get("own")
    rx = None
    if match is not None:
        # literal alternatives, not a regex: a backtracking pattern over 10,000 rows held the kernel's
        # worker until the op's 60 s timeout killed it; escaped literals cost each row linear time
        if not isinstance(match, str) or not match or len(match) > _MATCH_MAX:
            return _bad(f"'match' must be SASS text to find, 1 to {_MATCH_MAX} characters: words joined "
                        "by | (any of them), each starting with ^ to match only at the row's start")
        alts = [a.strip() for a in match.split("|")]
        if not all(a.lstrip("^") for a in alts):
            return _bad("'match' has an empty alternative: words joined by |, such as HMMA|UTCHMMA")
        rx = re.compile("|".join(("^" + re.escape(a[1:])) if a.startswith("^") else re.escape(a)
                                 for a in alts))
    if own is not None and (not isinstance(own, str) or not own):
        return _bad("'own' must be a group key (groups[].key): the rows attributed to that group")
    if (rx is not None or own is not None) and (body.get("rows") is False or opcodes):
        return _bad("'match' and 'own' keep some of the rows, so they need the rows: drop rows: false "
                    "and opcodes")
    if fmt == "lines" and (body.get("rows") is False or opcodes):
        return _bad("format lines lists the rows, so it needs them: drop rows: false and opcodes")
    # rows: false = groups only; [lo, hi] = that idx range; absent or true = all.
    # opcodes: false counts rows instead of listing them
    rows = body.get("rows", True)
    groups_only = rows is False and not opcodes
    window = None
    if not isinstance(rows, bool):
        why = provenance.rows_error(rows)
        if why:
            return _bad(f"'rows' must be false (the groups only), true (every row) or "
                        f"[lo, hi]; {why}")
        window = rows

    path = current_file(cfg.data_dir, name)
    if path is None:
        said = "" if name == raw else (f" ({raw!r} reads as {name!r}: "
                                       "`name` is the artifact's name, its "
                                       "file without .json)")
        return refuse(404, "request", "unknown_artifact",
                      f"no artifact {name!r} in the data dir{said}",
                      hint="GET /api/status lists the catalog under `kernels`")
    try:
        art = json.loads(items.read_payload(path))
    except (OSError, ValueError) as e:
        return refuse(500, "artifact", "unreadable_artifact",
                      f"artifact {name}.json is unreadable: "
                      f"{type(e).__name__}: {e}")
    # a plain or demangled kernel name reads its one mangled function; several refuse
    fns = art.get("functions") if isinstance(art, dict) else None
    if function is not None and isinstance(fns, dict) and function not in fns:
        from ..entries import resolve_among
        sym, why = resolve_among(list(fns), function)
        if why:
            return refuse(400, "request", "ambiguous_function", why,
                          detail={"functions": list(fns)}, name=name)
        function = sym or function
    try:
        if own is not None:
            # own names a group of the whole listing, as key does: build's own check, with its hints (a
            # key only the dead tail holds, a p: key read by line), before the rows are cut to own's
            provenance.build(art, function=function, by=by, plain=plain, key=own, tail=tail,
                             groups_only=True)
        doc = provenance.build(art, function=function, by=by, plain=plain,
                               key=key, tail=tail, rows=window,
                               groups_only=groups_only, opcodes=opcodes)
    except provenance.ProvenanceError as e:
        detail = None
        if e.code in ("function_required", "unknown_function"):
            detail = {"functions": e.choices}
        elif e.code == "unknown_group":
            # the valid keys, capped: a refusal never falls back to every group's rows
            keys = list(e.choices or ())
            detail = {"groups": len(keys), "keys": keys[:_MAX_KEYS_SHOWN]}
            if len(keys) > _MAX_KEYS_SHOWN:
                detail["keys_note"] = (f"the first {_MAX_KEYS_SHOWN} of "
                                       f"{len(keys)}; {{rows: false}} lists "
                                       "every group")
        http, stage = _REFUSAL.get(e.code, (400, "request"))
        return refuse(http, stage, e.code, str(e), detail=detail, name=name)
    if rx is not None or own is not None:
        before = len(doc["rows"])
        doc["rows"] = [r for r in doc["rows"]
                       if (own is None or r.get("primary_key") == own)
                       and (rx is None or rx.search(r.get("sass") or ""))]
        doc["filtered"] = {**({"match": match} if rx is not None else {}),
                           **({"own": own} if own is not None else {}),
                           "kept": len(doc["rows"]), "of": before}
        if own is not None and not doc["rows"]:
            # a real group that owns none of these rows, such as a template's call site, whose rows are
            # all attributed to the lines it inlines
            doc["filtered"]["note"] = (f"no row of this read is attributed to {own}; key {own!r} lists "
                                       "the rows whose stack holds it")
    out = {"ok": True, "stage": "done", "name": name, **doc}
    if fmt == "lines":
        # the compact listing in place of the JSON rows and groups, which it would repeat
        out["lines"], out["stacks"] = provenance.render_lines(doc)
        groups = out.pop("groups")
        out.setdefault("groups_total", len(groups))      # build's own count when key trimmed the groups
        del out["rows"]
        out["row_keys"] = ("lines: idx, the SASS, then S<n> naming its stack in stacks (frames outermost "
                           "› innermost, * the one it is attributed to, and their group keys); '-' has no "
                           "lineinfo, and idx '?' is a row with none")
        return 200, out
    if doc.get("rows"):
        # two indexes per row, easily misread as one
        out["row_keys"] = ("idx: the instruction's 0-based index, as sass_range, sass_deps, "
                           "the text and groups[].idx use it; i: the row's position in the "
                           "listing, labels counted, so it runs ahead of idx after a label")
    if fmt == "text":
        out["text"] = provenance.render_text(doc, top=top)
    return 200, out
