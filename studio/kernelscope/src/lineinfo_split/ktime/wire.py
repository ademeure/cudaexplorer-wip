"""Lossless, opt-in column transport for large warp tables; storage stays
JSON.

* ``warp_format: "columns-v1"``: warps travel as columns under ``ktime_wire`` from
  ``COLUMNS_MIN_WARPS`` warps.
* ``warps_page: {"offset": o, "limit": n}``: only warps o..o+n travel, always as columns, with
  ``offset``, ``limit`` and ``total`` in ``ktime_wire`` (``limit: 0`` is the header only); the
  rest comes page by page from ``/api/ktime_get``.

Without either the reply is the whole ``ktime@1`` document up to WHOLE_DOC_MAX_BYTES; over it
 the document goes without its per-warp records plus a named ``warps_withheld``
refusal (:func:`withhold_warps`): a browser parses and draws the whole document or nothing.
"""
from __future__ import annotations

import json
from typing import Optional, Tuple

COLUMNS_FORMAT = "columns-v1"
# Below this many warps a whole-document reply stays in row form.
COLUMNS_MIN_WARPS = 1024
PAGE_MAX = 65536
# What a client asking for "a page" without a size gets.
PAGE_DEFAULT = 4096


def columnar(values, depth=0):
    if not values:
        return {"values": []}
    first = values[0]
    if (first is None or isinstance(first, (str, int, bool))) and all(
            type(v) is type(first) and v == first for v in values):
        return {"constant": first}
    if depth < 4 and all(isinstance(v, dict) for v in values):
        keys = list(dict.fromkeys(k for v in values for k in v))
        cols, missing = [], {}
        for j, key in enumerate(keys):
            cols.append(columnar([v.get(key) for v in values], depth + 1))
            absent = [i for i, v in enumerate(values) if key not in v]
            if absent:
                missing[str(j)] = absent
        return {"keys": keys, "columns": cols, **({"missing": missing} if missing else {})}
    if depth < 4 and isinstance(first, list) and len(first) <= 256 and all(
            isinstance(v, list) and len(v) == len(first) for v in values):
        return {"columns": [columnar([v[i] for v in values], depth + 1)
                            for i in range(len(first))]}
    return {"values": values}


def page_format(page, warp_format):
    """The warp format a request gets: a page always travels as columns."""
    return COLUMNS_FORMAT if page is not None and warp_format is None else warp_format


def validate_warps_page(page, warp_format) -> Tuple[Optional[dict], Optional[str]]:
    """``(normalized page, error)``; ``None, None`` when no page was asked. A page beside a
    format other than columns is a contradiction, refused."""
    if page is None:
        return None, None
    if page_format(page, warp_format) != COLUMNS_FORMAT:
        return None, ("'warps_page' travels as columns: send 'warp_format': "
                      "\"columns-v1\", or leave it out")
    if not isinstance(page, dict):
        return None, "'warps_page' must be an object {offset, limit}"
    offset = page.get("offset", 0)
    limit = page.get("limit", PAGE_DEFAULT)
    if isinstance(offset, bool) or not isinstance(offset, int) or offset < 0:
        return None, "'warps_page.offset' must be an int >= 0"
    if isinstance(limit, bool) or not isinstance(limit, int) \
            or not 0 <= limit <= PAGE_MAX:
        return None, f"'warps_page.limit' must be an int 0..{PAGE_MAX}"
    return {"offset": offset, "limit": limit}, None


def encode_reply(payload, requested, page: Optional[dict] = None):
    """Opted-in clients restore the document before rendering; nothing is lost. ``page`` slices
    the warps, and a paged reply is always in column form."""
    doc = payload.get("ktime")
    if requested != COLUMNS_FORMAT or not isinstance(doc, dict):
        return payload
    warps = doc.get("warps")
    if not isinstance(warps, list):
        return payload
    if page is None and len(warps) < COLUMNS_MIN_WARPS:
        return payload
    header = {k: v for k, v in doc.items() if k != "warps"}
    wire = {"format": COLUMNS_FORMAT, "document": header}
    if page is None:
        chosen = warps
        wire["count"] = len(warps)
    else:
        o, n = page["offset"], page["limit"]
        chosen = warps[o:o + n]
        wire.update(count=len(chosen), offset=o, limit=n, total=len(warps))
    wire["warps"] = columnar(chosen)
    return {**{k: v for k, v in payload.items() if k != "ktime"},
            "ktime_wire": wire}


# the largest document (as :func:`measure` counts it) a whole-document reply carries
# with its per-warp records. Not paged: the browser draws every warp at once, and a window of
# warps would make never-fired coverage lie. MEASURED in Playwright's headless
# Chromium on the real page, with p2a (llama32_1b_decode) cut or repeated: the renderer dies
# near 537 MB (V8's longest string) and the Timeline heap (~8.6x the document) reaches
# V8's ~4 GB near 460 MB, so 100 MB keeps a 4.5x margin to both.
WHOLE_DOC_MAX_BYTES = 100_000_000


def compact_bytes(obj) -> int:
    """``obj``'s size as the serve sends it: compact JSON, non-ASCII escaped."""
    return len(json.dumps(obj, separators=(",", ":")))


def measure(doc: dict) -> dict:
    """``{bytes, head, warp_bytes}`` of a document as a reply sends it (``bytes`` exactly
    ``compact_bytes(doc)``, ``head`` without ``warps``, each warp record's size) in one pass;
    the refusal's advice is computed from the per-warp sizes."""
    warps = doc.get("warps")
    warps = warps if isinstance(warps, list) else []
    slim = {k: v for k, v in doc.items() if k != "warps"}
    head = compact_bytes(slim)
    sizes = [compact_bytes(w) for w in warps]
    total = head
    if "warps" in doc:
        # ,"warps":[w0,w1,...] (no leading comma when it is the only key)
        total += (1 if slim else 0) + len('"warps":') + 2 + sum(sizes) + max(0, len(sizes) - 1)
    return {"bytes": total, "head": head, "warp_bytes": sizes}


def _mb(n: int) -> str:
    return f"{n / 1e6:.1f} MB" if n >= 1e6 else f"{n / 1e3:.1f} KB"


def _recapture(doc: dict, sized: dict, limit: int) -> str:
    """The recapture advice for the capture's own mode, sized from its warps."""
    mode = doc.get("capture_mode") or "detailed"
    req = ((doc.get("instrumentation_plan") or {}).get("request") or {})
    if mode == "hang":
        return ("A hang capture stores every warp of the grid and takes no warp "
                "filter, so a smaller one needs a smaller grid.")
    if mode == "detailed" and req.get("loops") == "immediate":
        return ('A detailed capture with loops "immediate" takes no warp filter; '
                'with loops "last" a warps CTA range applies.')
    # Whole CTAs in id order from the first captured, while those warps alone stay under limit.
    per_cta: dict = {}  # cta -> [bytes with a comma each, warps]
    for w, n in zip(doc.get("warps") or [], sized["warp_bytes"]):
        cta = w.get("cta") if isinstance(w, dict) else None
        if not isinstance(cta, int) or isinstance(cta, bool):
            per_cta = {}
            break
        c = per_cta.setdefault(cta, [0, 0])
        c[0] += n + 1
        c[1] += 1
    frame = len(',"warps":[]')
    room = limit - sized["head"] - frame
    first = min(per_cta) if per_cta else None
    used, last, kept = 0, None, 0
    for cta in sorted(per_cta):
        if used + per_cta[cta][0] > room:
            break
        used, last, kept = used + per_cta[cta][0], cta, kept + per_cta[cta][1]
    if last is None:
        return ("Not even the first CTA's warps fit under the limit, so no CTA "
                "range would draw here.") if per_cta else (
                "Its warps carry no CTA id, so no CTA range can be sized here.")
    came = (f"the {kept:,} warps of those CTAs came to "
            f"{_mb(sized['head'] + frame + used - 1)} in this capture")
    if mode == "probe":
        if first != 0:
            return (f"probe.ctas records the first N CTAs; this capture starts at CTA "
                f"{first}, so no probe.ctas can be sized from it.")
        return f'To draw it here, capture fewer CTAs: probe: {{"ctas": {last + 1}}} ({came}).'
    return (f'To draw it here, capture fewer warps: warps: {{"ctas": [{first}, {last}]}} '
            f"(Capture settings, warps, CTAs; {came}).")


def _page_limit(doc: dict, sized: dict, limit: int) -> int:
    """The largest ``warps_page.limit`` whose every page's ``ktime_wire`` fits ``limit`` (from
    the pages' own column encoding), or 0. Kept on ``sized`` per limit."""
    memo = sized.setdefault("page_limit", {})
    if limit in memo:
        return memo[limit]
    warps = doc.get("warps") or []
    total = len(warps)
    # The wire around the columns, its numbers at their widest.
    fixed = compact_bytes({"format": COLUMNS_FORMAT,
                           "document": {k: v for k, v in doc.items() if k != "warps"},
                           "count": total, "offset": total, "limit": total,
                           "total": total, "warps": None}) - len("null")
    room = limit - fixed
    n = 0
    if total and room > 0:
        # A first guess from the row sizes, then every page's own columns.
        n = max(1, min(PAGE_MAX, total, room // max(sized["warp_bytes"] or [1])))
        while n >= 1:
            worst = max(compact_bytes(columnar(warps[o:o + n])) for o in range(0, total, n))
            if worst <= room:
                break
            n = min(n - 1, n * room // worst)
    memo[limit] = max(0, n)
    return memo[limit]


def _page_advice(doc: dict, sized: dict, limit: int) -> str:
    """warps_page's advice for an API client, with a page size that fits."""
    n = _page_limit(doc, sized, limit)
    if n < 1:
        return ("An API client cannot page it either: one warp's page is already "
                "over the limit.")
    return (f'An API client can page the warps: warps_page {{"offset": 0, "limit": {n}}} '
            f'(warp_format "columns-v1"; every page of {n} warps is under the limit).')


def withhold_warps(payload, sized=None):
    """``payload`` itself while its document is at most WHOLE_DOC_MAX_BYTES, else a copy whose
    ``ktime`` lacks ``warps``, beside ``warps_withheld: {bytes, warps, points, limit, why,
    alternative}``; the source is never changed. ``sized``: :func:`measure` of the document,
    its exact byte count, or None. Paged and summary-only replies are bounded already."""
    doc = payload.get("ktime") if isinstance(payload, dict) else None
    if not isinstance(doc, dict) or not isinstance(doc.get("warps"), list):
        return payload
    limit = WHOLE_DOC_MAX_BYTES
    if isinstance(sized, int) and not isinstance(sized, bool):
        if sized <= limit:
            return payload
        sized = None  # over: the advice needs each warp's size
    if not isinstance(sized, dict):
        sized = measure(doc)
    if sized["bytes"] <= limit:
        return payload
    n = len(doc["warps"])
    rid = payload.get("run_id")
    ref = '"run_id": ' + json.dumps(rid if isinstance(rid, str) and rid else "<this run_id>")
    why = (f"This capture's document is {_mb(sized['bytes'])} with its {n:,} per-warp "
           f"records, over the {_mb(limit)} a whole reply carries: a browser tab parses "
           f"and draws the whole document or nothing. Everything else is here: the "
           f"summary, the points and the warnings.")
    # Every {...} below is JSON (tests/test_ktime_withheld.py parses each).
    alternative = (f'Ask the server about the warps: ktime_query {{{ref}, "sql": "SELECT * '
                   f'FROM warps"}} (SQL over every warp, point and firing; the sql '
                   f'".schema" lists the tables), or ktime_report {{{ref}, "warp_table": '
                   f'"slowest:20"}} for a warp table. ' + _recapture(doc, sized, limit) + " "
                   + _page_advice(doc, sized, limit))
    out = dict(payload, ktime={k: v for k, v in doc.items() if k != "warps"})
    out["warps_withheld"] = {"bytes": sized["bytes"], "warps": n,
                             "points": len(doc.get("points") or []), "limit": limit,
                             "why": why, "alternative": alternative}
    return out
