"""Fast, compact agent ISA endpoints (/api/agent/{index,family,op,diff,search}).

Backed by `isa_skim` (`sass-isa/tools/isa_skim.py`) reading the prebuilt
`skim.json` digest with zero subprocess spawns and sub-millisecond warm lookups.
"""
from __future__ import annotations

import isa_skim
from viewer.server.http import _qs


def _first(qs: dict, key: str, default: str = "") -> str:
    vals = qs.get(key)
    return (vals[0] if vals else default).strip()


def _load_or_err():
    try:
        return isa_skim.load_skim(), None
    except OSError:
        return None, {"ok": False, "error": "ISA skim digest unavailable", "_status": 503}


def _arch_or_default(app, qs: dict) -> str:
    raw = _first(qs, "arch")
    if raw:
        return raw.lower()
    primary = getattr(app, "arch", None)
    return primary if primary in isa_skim.ALL_ARCHES else isa_skim.DEFAULT_ARCH


def _format_reply(data: dict, qs: dict) -> dict:
    fmt = _first(qs, "format", "json").lower()
    if fmt in ("", "json"):
        return {"ok": True, **data}
    if fmt in ("md", "markdown"):
        return {"ok": True, "schema": data["schema"], "kind": data["kind"],
                "format": "md", "markdown": isa_skim.render_markdown(data)}
    return {"ok": False, "error": f"unsupported format {fmt!r}; expected 'json' or 'md'", "_status": 400}


def api_agent_index(app, query_string: str = "") -> dict:
    """GET /api/agent/index[?arch=sm_120a&format=md|json]."""
    qs = _qs(query_string)
    skim, err = _load_or_err()
    if err:
        return err
    try:
        data = isa_skim.query_index(skim, arch=_arch_or_default(app, qs))
    except ValueError as exc:
        return {"ok": False, "error": str(exc), "_status": 400}
    return _format_reply(data, qs)


def api_agent_family(app, query_string: str = "") -> dict:
    """GET /api/agent/family?name=tensor[&arch=sm_100a&format=md|json]."""
    qs = _qs(query_string)
    name = _first(qs, "name") or _first(qs, "family")
    if not name:
        return {"ok": False, "error": "missing required query parameter 'name'", "_status": 400}
    skim, err = _load_or_err()
    if err:
        return err
    try:
        data = isa_skim.query_family(skim, name, arch=_arch_or_default(app, qs))
    except ValueError as exc:
        return {"ok": False, "error": str(exc), "_status": 400}
    return _format_reply(data, qs)


def api_agent_op(app, query_string: str = "") -> dict:
    """GET /api/agent/op?op=F2FP[&arch=sm_120a&all_arches=1&format=md|json]."""
    qs = _qs(query_string)
    op = _first(qs, "op")
    if not op:
        return {"ok": False, "error": "missing required query parameter 'op'", "_status": 400}
    skim, err = _load_or_err()
    if err:
        return err
    all_arches = _first(qs, "all_arches") in ("1", "true", "yes")
    try:
        data = isa_skim.query_op(skim, op, arch=_arch_or_default(app, qs), all_arches=all_arches)
    except KeyError as exc:
        return {"ok": False, "error": str(exc), "_status": 404}
    except ValueError as exc:
        return {"ok": False, "error": str(exc), "_status": 400}
    return _format_reply(data, qs)


def api_agent_diff(app, query_string: str = "") -> dict:
    """GET /api/agent/diff?a=sm_100a&b=sm_120a[&format=md|json]."""
    qs = _qs(query_string)
    a = _first(qs, "a")
    b = _first(qs, "b")
    if not a or not b:
        return {"ok": False, "error": "missing required query parameters 'a' and 'b'", "_status": 400}
    skim, err = _load_or_err()
    if err:
        return err
    try:
        data = isa_skim.query_diff(skim, a, b)
    except ValueError as exc:
        return {"ok": False, "error": str(exc), "_status": 400}
    return _format_reply(data, qs)


def api_agent_search(app, query_string: str = "") -> dict:
    """GET /api/agent/search?q=E2M1[&arch=sm_120a&format=md|json]."""
    qs = _qs(query_string)
    q = _first(qs, "q") or _first(qs, "pattern")
    if not q:
        return {"ok": False, "error": "missing required query parameter 'q'", "_status": 400}
    skim, err = _load_or_err()
    if err:
        return err
    raw_arch = _first(qs, "arch")
    try:
        data = isa_skim.query_search(skim, q, arch=raw_arch.lower() if raw_arch else None)
    except ValueError as exc:
        return {"ok": False, "error": str(exc), "_status": 400}
    return _format_reply(data, qs)
