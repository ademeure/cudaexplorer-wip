"""The PTX ↔ SASS table for the wire, with its examples apart (`ptx_correlation.json?lean=1`).

Four fifths of a ptx_correlation.json are examples: under each PTX key and SASS head, a few corpus windows
(`pair_examples`) and co-occurrence windows (`triple_examples`). The page draws every pair's badges from
them, and shows a window only when a person opens it. `split` gives the two parts the page asks for:

- the lean document: the table with each pair example cut to the one row its suspicion badge reads
  (app/ptx.js pairSuspicion: the DWARF target row's `ptx`, `ptx_raw` and whether it has SASS), each triple
  list cut to its length, and the mark `"$lean"` (1 here; the server puts the table's hash there, and the page
  sends it back with each request for examples, http.py ptx_examples_gz);
- per PTX key, that key's whole examples (`?examples=<key>`), which the page puts back in the place of the
  cut ones when a person goes to open one.

Putting every key's examples back into the lean document gives the document that was split.
"""
from __future__ import annotations

TABLE = "ptx_correlation.json"
LEAN = "$lean"
PARTS = ("pair_examples", "triple_examples")


def _cut_pair(ex):
    """A pair example as pairSuspicion reads it: its target row alone, with at most one SASS line. An example
    with no target row is the empty example, and one of any shape JavaScript might read otherwise stays whole."""
    if not isinstance(ex, dict):
        return ex
    ctx, i = ex.get("ptx_ctx") or [], ex.get("target_idx")
    if not isinstance(ctx, list) or not (i is None or type(i) is int):
        return ex
    row = ctx[i] if i is not None and 0 <= i < len(ctx) else None
    if row is None:
        return {}
    if not isinstance(row, dict) or not isinstance(row.get("sass") or [], list):
        return ex
    cut = {k: row[k] for k in ("ptx", "ptx_raw") if k in row}
    if row.get("sass"):
        cut["sass"] = row["sass"][:1]
    return {"target_idx": 0, "ptx_ctx": [cut]}


def _cut(part: str, by_head):
    """One PTX key's examples of `part`, cut. Lists are cut and anything else stays as it is."""
    if not isinstance(by_head, dict):
        return by_head
    if part == "pair_examples":
        return {head: [_cut_pair(ex) for ex in exs] if isinstance(exs, list) else exs for head, exs in by_head.items()}
    # an empty list stays a list: the page marks a row by `!!list`, and only a shown window reads its length
    return {head: {other: len(exs) if isinstance(exs, list) and exs else exs for other, exs in by_other.items()}
                  if isinstance(by_other, dict) else by_other
            for head, by_other in by_head.items()}


def split(doc) -> "tuple[dict, dict] | None":
    """(the lean document, {PTX key: {part: that key's whole examples}}), or None when `doc` is not to be split:
    it is no dict, it already carries "$lean", or it has no example part that is a dict."""
    if not isinstance(doc, dict) or LEAN in doc:
        return None
    parts = [p for p in PARTS if isinstance(doc.get(p), dict)]
    if not parts:
        return None
    lean, whole = dict(doc), {}
    for part in parts:
        lean[part] = {key: _cut(part, by_head) for key, by_head in doc[part].items()}
        for key, by_head in doc[part].items():
            whole.setdefault(key, {})[part] = by_head
    lean[LEAN] = 1
    return lean, whole


def join(lean: dict, whole: dict) -> dict:
    """The document `split` was given."""
    doc = {k: v for k, v in lean.items() if k != LEAN}
    for part in PARTS:
        if isinstance(doc.get(part), dict):
            doc[part] = {key: whole[key][part] for key in doc[part]}
    return doc
